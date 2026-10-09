"""`jev-planner`: Jev chooses a goal, code routes to it.

Every agent before this one was purely reactive - it answered "which way now?" from
the current frame and kept no notion of what it was trying to do. That shows up in
the measurements as dithering: the composite Jev rungs took 2.5-3.5 decisions per
distinct tile and accepted only 56% of their turns, at latency identical to the
agents that did neither.

This rung splits the problem along the line the data supports.

**Code owns the arithmetic and the priors.** Exact dot counts per region, exact
breadth-first distances through the maze, exact ghost positions and frightened
flags, the 199 attributed deaths, and the measured occupancy in
`samples/ghost-occupancy.json`. None of that is ever asked of a model - we know it
precisely, and asking would only add a chance to be wrong. Earlier Jev rungs asked
it to *estimate distances off an ASCII grid*, which is why their scores came back in
narrow mid-scale bands with 0.05-0.34 confidence.

**Jev owns the judgement arithmetic cannot settle:** given those numbers, which plan
is worth committing to. That question has stable meaning across boards, which is
what `criteria` is built for, and is the thing `ghost-aware` has no opinion about -
its docstring files energizer timing under "deliberately left out".

**Code owns execution**, reusing `ghost-aware`'s danger weighting so there is one
source of truth for what "dangerous" costs: breadth-first search to the goal's
targets, plus a penalty for destinations near a killer.

The conditional prior
---------------------
Occupancy measured from one policy's games is conditional on that policy. The
bottom-left reads **3% occupied early** - but conditioning blinky's quadrant on
Pac-Man's shows presence rising to **20% once Pac-Man goes there**, because ghosts
follow. A planner choosing against the 3% would be choosing against a board that
stops existing the moment it acts.

So both numbers go in the state, and the question says to judge with the second.
That is the single most useful thing a model can contribute here, because it is a
judgement about a world that responds.

Two loops, not one
------------------
The split above is worth nothing if the executor still waits for the planner, and
the first version of this file did: `decide` called Jev inline, so each replan froze
input for the whole round trip. Measured, that was a p95 of **248 ms against the
code-only control's 4 ms** - about fifteen frames of Pac-Man coasting on stale
input, 23 times a game.

So the loops run at their own speeds:

* **the executor** answers every state packet, routing to the plan it currently
  holds. It never waits for anything.
* **the planner** runs on its own thread, one request at a time. When an answer
  lands it is left in `_pending`, and the next decision swaps it in.

What makes this sound is a property of *goals* specifically: **a direction chosen
twelve frames ago is wrong, because Pac-Man has left the tile, but "clear the
bottom-left" is just as true twelve frames later.** Latency stops being a constraint
on model choice precisely because the slow half of the agent was made coarse. The
cost of a slow model is now paid in plan freshness - `plan_lag` records it - rather
than in frames of lost control.

Two guards keep staleness from becoming incoherence. A plan older than
:data:`PLAN_MAX_AGE_FRAMES` is discarded, and so is one whose frightened mode has
passed, since a plan to hunt is worthless once the window has closed. Both are
counted in `plans_discarded`. One request in flight at a time, because `stale` fires
on a timer and would otherwise queue a fresh request every decision behind a slow
reply.

The single exception is the first plan of a life, which *is* waited for: with no
plan there is nothing to execute, and HOLD is not a neutral alternative - it steers
Pac-Man into the nearest wall and holds him there. Priming normally means this never
happens during play.

What this is
------------
A hybrid, deliberately. The routing and the danger penalty are `ghost-aware`'s, so a
good score is partly `ghost-aware`'s. The claim on offer is narrow and should stay
stated: **whether a model choosing tactical goals beats a reactive policy with the
same execution.** A code-only planner is the control that separates "planning helps"
from "a model choosing plans helps": `code-planner`, which shares every line of this
file except `_choose`.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import config as _config  # noqa: F401  (side effect: loads .env)
from ..game import ghost_model, maze, pathing
from ..game.memory_map import GameMode
from ..game.state import GameView
from ..mame.protocol import Direction
from .base import Instruction
from .ghost_aware import DANGER_OCCUPIED, DANGER_RADIUS, DANGER_WEIGHT
from .llm_stateless import flip_tile

#: ghost-aware's penalty one step from a killer, which the stretched ramp below
#: preserves: the reach changes, the peak does not.
PLAN_DANGER_PEAK = DANGER_WEIGHT * (DANGER_RADIUS - 1)
from .jev import JevClient, jev_state

Tile = tuple[int, int]

PLANNER_FILE = Path(__file__).resolve().parents[3] / "prompts" / "jev-planner.json"
#: The endgame variant, for `jev-endgame-tactics` only: `jev-planner.json` plus
#: `the_endgame`, a sharper `finish_level` template and one worked choice.
ENDGAME_PLANNER_FILE = PLANNER_FILE.with_name("jev-planner-endgame.json")
#: The risk variant, for `jev-planner-risk` only: `jev-planner.json` plus `the_death_risk`
#: and a `{death_risk}` sentence in each template.
RISK_PLANNER_FILE = PLANNER_FILE.with_name("jev-planner-risk.json")
#: Both: the risk prompt plus exactly what the endgame variant adds, for
#: `jev-planner-risk-endgame` only.
RISK_ENDGAME_PLANNER_FILE = PLANNER_FILE.with_name("jev-planner-risk-endgame.json")
OCCUPANCY_FILE = (
    Path(__file__).resolve().parents[3] / "samples" / "ghost-occupancy.json"
)

#: Quadrants in **raw** maze coordinates, matching how the occupancy data was
#: measured. Not the screen-flipped frame the text models are shown.
REGIONS = ("top-l", "top-r", "bot-l", "bot-r")

#: Raw-coordinate region key -> the half of the screen it actually is.
#:
#: The cabinet is rotated 90°, so the board is rendered to the model as
#: ``FLIP_COLUMN - column`` (see `llm_stateless`). A region selected on raw
#: ``col < 14`` is therefore the **right** half of the picture Jev is looking at,
#: and calling it "-l" labelled the opposite side of the board from the one meant -
#: the third time this rotation has caught this project out, after `maze.STEPS` and
#: the model-facing tile coordinates.
#:
#: The keys stay raw because the measured occupancy in
#: `samples/ghost-occupancy.json` and `tools/analyse_ghost_traces.py` are keyed that
#: way, and re-labelling data to match a view is how the two drift apart. Only what
#: the model is *shown* is translated, at this one boundary.
SCREEN_REGION = {"top-l": "top-right", "top-r": "top-left",
                 "bot-l": "bot-right", "bot-r": "bot-left"}

#: A region with fewer than this many dots left is not worth crossing the maze for;
#: it stops being offered as a goal and whatever remains gets swept up incidentally.
REGION_FLOOR = 4

#: Ask again after this many frames even if nothing has changed, so a goal that
#: cannot be reached cannot wedge the agent for a whole life.
#:
#: This is the dominant trigger, not the game events: replaying the triggers against
#: 100 recorded games gives 15.2 `stale` replans against 6.0 for mode changes, ~22 a
#: game in total, or about a quarter of all junction decisions. Raising it makes the
#: agent more committed and cheaper; lowering it makes it more reactive.
MAX_GOAL_FRAMES = 240

#: Seconds for one plan request, and how many extra attempts. Deliberately tight.
#: `JevClient`'s 20 s default was set for a 179 ms call and would, with its three
#: retries, spend up to 80 s on one lost packet - under `realtime` that is ~4,800
#: frames, the whole game, with Pac-Man coasting on his last direction. Measured
#: plan calls run 180-800 ms, so 2 s is already generous.
PLAN_TIMEOUT_S = 2.0
PLAN_RETRIES = 1

#: A plan that lands later than this many frames after it was requested is thrown
#: away. Goals tolerate staleness far better than directions do - "clear the
#: bottom-left" is as true twelve frames later, where a *direction* twelve frames
#: late is simply wrong - but a plan chosen for a board two seconds gone is not
#: describing this one.
PLAN_MAX_AGE_FRAMES = 150

#: Delay that makes `jev-planner` as slow as `haiku-planner`, for the throttle test.
#: Measured from the directed-routing runs as request-to-adoption lag in frames:
#: Jev p10/p25/p50/p75/p90 = 16/18/22/35/64, Haiku = 42/50/57/68/100. The shift is
#: ~35 frames at nearly every quantile, so a fixed delay reproduces the profile.
#: In play 35 frames fell ~8 short (3-game check: 38/42/48/66/91), so it is set
#: from that measurement rather than the arithmetic.
THROTTLE_DELAY_S = 43 / 60

#: Attempts allowed at the opening plan. The play loop calls `prime` on every
#: pre-play frame and there are ~460 of them, so a request that fails would
#: otherwise retry hundreds of times during one coin-up. Pre-play is free time, so a
#: couple of retries is worth having; unbounded is not. After this the blocking
#: first decision covers it.
PRIME_ATTEMPTS = 3

#: How hard a `clear_region` goal pulls towards the bulk of its remaining dots.
#:
#: Breadth-first distance to the *nearest* remaining target is the cost
#: `ghost-aware` uses, and inside the region being cleared it is **flat**: every
#: neighbouring tile holds a dot, so every move scores 0 and the goal exerts no
#: gradient at all. The tie then fell to the first entry of `legal_moves`, which is
#: `UP`, and Pac-Man walked out of the safe bottom towards the ghost house because
#: of list order - measured as two primed games losing life 1 for 160 points to
#: Pinky in the 94%-occupied top quadrant.
#:
#: So the cost gains a second term: steps to the region's uncleared centre of mass.
#: That has a slope everywhere, including inside the region. Both terms are in maze
#: steps, which is what lets them be added - and what lets `ghost-aware`'s danger
#: constants keep their meaning. At 0.5 the pull decides when the nearest-dot term
#: ties and biases, rather than overrides, when it does not.
REGION_PULL = 0.5

#: The planner's own danger ramp, deliberately not `ghost-aware`'s.
#:
#: `DANGER_RADIUS = 4` is right for `ghost-aware`, where the dot term is a
#: board-wide gradient and danger *modifies* it. Here the goal term is nearly flat
#: inside a region, so danger was the only discriminator - and beyond three steps
#: there was none at all, about half a second of warning. The ramp is stretched to
#: eight steps while keeping ghost-aware's peak penalty at one step away, so this is
#: a longer reach rather than a stronger reaction.
PLAN_DANGER_RADIUS = 8

#: What crossing an uneaten energizer costs a route that is not trying to eat one.
#:
#: Two of the four energizers sit on raw row 24 - **Pac-Man's own starting row** - in
#: the bottom corners, so the bottom sweep walked straight over them. They were being
#: spent at 17-28 dots with inky and clyde still in the house, and no `energizer`
#: goal ever chose them: energizers are not members of `view.dots`, so they were
#: never targets, only collateral on the way to a region.
#:
#: A toll rather than a veto, because the maze has corridors with no alternative and
#: a goal that cannot be reached is worse than a pellet spent early. At 20 the route
#: goes around whenever the detour is shorter than twenty steps, which covers every
#: corner in this maze, and pays up when it genuinely has no choice.
ENERGIZER_TOLL = 20

#: How far forward a forced run is followed. The maze's longest corridor between
#: decision points is far shorter; the cap exists only so the tunnel wrap cannot
#: loop forever.
FORCED_RUN_LIMIT = 32

#: Dots remaining at or below which `finish_level` is offered as a plan.
#:
#: Measured over ten games: no game ever reached level 2, the best stopped ten dots
#: short, and `achieved` fired **seven times across all ten games** - goals almost
#: never completed, they timed out. There was no goal that meant "clear the board",
#: so the last scattered dots belonged to nobody: a region under `REGION_FLOOR` is
#: neither offered nor pursued, and with all four under it `candidates()` returned
#: nothing at all.
#:
#: Gated rather than always offered, because an ungated "eat every remaining dot"
#: is just `dot-seeker` and would dissolve the regional structure that made the
#: planner work. It is also offered whenever no region qualifies, which is the hole
#: that let Pac-Man patrol a quadrant he had already cleared.
FINISH_DOTS = 60

#: A killer that is closing gets its danger multiplied by this.
#:
#: The ramp was a function of distance alone, so a ghost five steps away and
#: receding scored exactly like one five steps away closing head-on in the same
#: corridor - where the gap shuts at two tiles a step. Twenty of thirty deaths over
#: ten games ate no dots at all in their final segment, and those segments ran
#: 112-198 frames: Pac-Man was travelling a long way into trouble, not grabbing one
#: dot too many.
PLAN_DANGER_CLOSING = 1.75

#: A killer this close is a threat whether or not the gap is currently shrinking.
#:
#: Defining pursuit as a one-step derivative was wrong, and the records say so
#: exactly. Blinky's gap before one death ran **9, 9, 9, 9, 9, 3, 3, 3, 4, 4 ->
#: dead**: flagged for a single decision on the 9->3 step, then silent for four more
#: while the ghost sat three or four steps away. A ghost *holding station* is the
#: most dangerous state in the game and a derivative cannot see it. Five of ten
#: games died with the same signature - blinky at gap 4, "not closing".
HOLDING_GAP = 5

#: How many decisions back the gap trend is measured over, so a pursuer that pauses
#: for one decision does not read as having given up.
TREND_WINDOW = 4

#: With `escape_tunnel_abort`: once an escape's move into the tunnel loses its race, the
#: escape is dropped and not re-chosen for this many frames (~2 seconds). Over 100
#: `code-planner-tactics` games, 11 of the 15 life-1 deaths in the bottom-left pocket
#: were an escape that kept running after the tunnel was refused (AGENT-LADDER 9.10,
#: "Next steps", item 5).
ESCAPE_BLOCK_FRAMES = 120

#: With `threat_replan`: a threatening ghost this close (steps) is a threat. The
#: decision on which one first appears triggers a plan. In 200 exploration games, 398
#: of the 472 deaths that followed a flagged threat had no plan made between the threat
#: appearing and the death, ~200 frames later (AGENT-LADDER 9.11, steps 2-3).
THREAT_REPLAN_GAP = 6

#: A killer within this many steps makes a committed corridor dangerous.
COMMIT_GAP = 6

#: Tiles of a forced run that are free before the commitment itself is charged for.
COMMIT_FREE = 2

#: Cost per committed tile beyond that, while a killer is within `COMMIT_GAP`.
#:
#: At gap 3 in a corridor every legal move carries the same penalty, so the choice is
#: already irrelevant - Pac-Man is trapped, and the decision that killed him was
#: entering the corridor several decisions earlier. `forced_run` already knows how far
#: a move commits him with no say in the matter; it was being used for energizers and
#: not for ghosts.
COMMIT_WEIGHT = 3.0

#: `escape` is achieved once the nearest killer is at least this far off.
#:
#: It used to be achievable only by timing out, and it eats nothing by construction
#: - its targets are the tunnel row. Over ten games it took 215 decisions (14.8%),
#: killed Pac-Man five times, and **two games ended in sustained escape** with 31
#: and 41 dots still on the board. Breaking contact is a means, not a destination.
ESCAPE_CLEAR = 8


#: The corridor race (`race_check`): a move is charged if a killer can reach the far
#: end of the corridor it commits to no later than Pac-Man can.
#:
#: The death census (AGENT-LADDER §9.10) found 340 of the 348 opening-trap deaths - 14%
#: of all deaths over 800 games - came from one commitment: entering the six-tile
#: corridor below the tunnel row (screen 21,15 DOWN) with Pinky 12 tiles away and
#: closing *from the other end*. `COMMIT_GAP` only charges a killer near the entrance,
#: so the router could not see a ghost racing for the exit. Distances are compared in
#: tiles because ghosts measured no slower than Pac-Man in a clear corridor
#: (`tools/measure_speeds.py`).
RACE_PENALTY = 200.0

#: Tiles of slack in the race: arriving one tile ahead of a ghost is still a collision.
RACE_MARGIN = 1.0

#: Tiles of delay per dot eaten on the way. Eating costs Pac-Man one frame in ~eight,
#: about an eighth of a tile per dot (measured 3-6% slower while eating).
DOT_DRAG = 0.125


#: The lookahead race (`lookahead`): charged when a move wins its own corridor race
#: but arrives at a junction from which no onward corridor can be escaped either.
#:
#: Over 100 `code-planner-tactics` games, 261 of 302 deaths (86%) came at a decision
#: where *every* option had already lost the race, and the last decision that still
#: had a safe option was 1-4 decisions earlier - where Pac-Man took the safe move in
#: all 302 cases. The race check looked one corridor ahead; the traps were two to four
#: deep. Below `RACE_PENALTY` because the trap closes a corridor later.
TRAP_PENALTY = 150.0

#: Graded slack (`graded`): instead of a fixed charge for a lost race or a trap, a move
#: is charged `SLACK_WEIGHT` per tile its slack falls short of `SLACK_SAFE`. Slack is
#: the killers' time to a junction minus Pac-Man's, less `RACE_MARGIN`; a move's slack
#: is its best path's worst junction (maximin) over `lookahead` onward corridors.
#:
#: The binary lookahead flagged every option at 26% of decisions with a choice, at
#: which point a uniform penalty stops discriminating. Graded, the least-dangerous
#: option still wins when all are dangerous. At slack 0 the charge is 50; at -3, 200 -
#: the old fixed race penalty.
SLACK_WEIGHT = 50.0
SLACK_SAFE = 1.0

#: Onward corridors searched beyond the first. The last way out was at most four
#: decisions before death, so the first move plus three onward covers it.
LOOKAHEAD_DEPTH = 3


#: The predicted-ghost race (`predict`): instead of assuming every killer reaches every
#: junction by its shortest path, roll each killer forward with the arcade targeting
#: logic (`game/ghost_model.py`), its target recomputed from where Pac-Man will be on
#: the candidate route, and charge the route if a ghost meets him on it.
#:
#: Offline the model places a ghost on the exact tile 78% of the time sixteen tiles
#: ahead when its target follows Pac-Man's path, where "anywhere within sixteen" allows
#: 107 tiles - the pessimism that made the worst-case lookahead flag every option at 26%
#: of decisions. Onward corridors searched beyond the first:
PREDICT_DEPTH = 2

#: Killers this close keep the worst-case race: the model is ~90% right a few tiles out,
#: and a miss that close is a death.
NEAR_RANGE = 4

#: Ghost speed as a fraction of Pac-Man's in a clear corridor, by level, and the
#: tunnel's further slowdown - measured from per-frame pixels (AGENT-LADDER §9.10).
GHOST_SPEED = {1: 0.96, 2: 1.02}
TUNNEL_FACTOR = 0.55


#: The two corridor tiles directly above the ghost-house gate (raw). With
#: `wide_threats`, a threat source while a ghost that can kill is inside the house -
#: it will come out here.
DOOR_TILES = frozenset({(13, 12), (14, 12)})


#: The tunnel as an escape (`tunnel_escape`). Ghosts cross it at 0.55 of their speed
#: (measured from pixels) and no planner death has happened in it. Over 100
#: `code-planner-tactics` games, under pursuit (a threatening, closing killer within
#: `PURSUIT_RADIUS`), taking a corridor into the tunnel was followed by no death in 25
#: cases; passing one up, by death within five decisions 14% of the time (22 of 162).
#: Most pursuits start where the tunnel is not one corridor away, so it is a *pull*:
#: each move pays `TUNNEL_WEIGHT` per tile of directed distance from its destination to
#: the tunnel, scaled by how close the pursuer is - three times `REGION_PULL`, well
#: below the danger and race terms, so it steers and never overrides.
TUNNEL_TILES = frozenset(
    t for t in maze.all_open_tiles()
    if t[1] == maze.TUNNEL_ROW and (t[0] <= 5 or t[0] >= 22))
TUNNEL_WEIGHT = 1.5
PURSUIT_RADIUS = 6
#: Beyond this many tiles the pull would drag Pac-Man across the board, through
#: whatever else is out there; the race check still vetoes losing corridors either way.
#: The default for `tunnel_reach`. Over 100 `code-planner-tunnel` games, 91% of pull
#: episodes never reached the tunnel, and those that started 5-8 tiles out and fell
#: short were followed by death within five decisions 25% of the time.
TUNNEL_REACH = 12
_TUNNEL_FIELD: dict | None = None

#: The tunnel's two sides (raw), each by the tile Pac-Man enters it at. With
#: `tunnel_race`, the pull is aimed at one side only: the side whose entrance
#: Pac-Man wins the race to, so the pursuer is behind him and not between him and
#: the way out. Over 100 `code-planner-tunnel` games 91% of pull episodes never
#: reached the tunnel, and those that started 5-8 tiles out and fell short were
#: followed by death within five decisions 25% of the time.
TUNNEL_SIDES = {
    "left": (frozenset(t for t in TUNNEL_TILES if t[0] <= 5), (5, maze.TUNNEL_ROW)),
    "right": (frozenset(t for t in TUNNEL_TILES if t[0] >= 22), (22, maze.TUNNEL_ROW)),
}
_SIDE_FIELDS: dict[str, dict] = {}


def _side_field(side: str) -> dict:
    if side not in _SIDE_FIELDS:
        _SIDE_FIELDS[side] = pathing.directed_field(TUNNEL_SIDES[side][0])
    return _SIDE_FIELDS[side]


def _tunnel_field() -> dict:
    global _TUNNEL_FIELD
    if _TUNNEL_FIELD is None:
        _TUNNEL_FIELD = pathing.directed_field(TUNNEL_TILES)
    return _TUNNEL_FIELD


def _percent_of(part: int, whole: int) -> str:
    """Formatted the same way as the occupancy figures, so the two compare."""
    return "unknown" if not whole else f"{part / whole:.0%}"


def forced_run(origin: Tile, destination: Tile) -> list[Tile]:
    """The tiles Pac-Man will cross before he next gets a say.

    Decisions only happen at junctions and corners, so entering a corridor commits
    to traversing it. That is why tolling the *route* was not enough to stop the
    corner energizers being eaten: raw (26,24) is a corner, so the first decision
    taken on it is the one after it has been swallowed, and the junction before it
    sees a perfectly good dot one step in that could be reached without crossing the
    pellet. Momentum did the rest.
    """
    run = [destination]
    previous, current = origin, destination
    while len(run) < FORCED_RUN_LIMIT:
        # One onward neighbour means no choice, so keep walking. Deliberately not
        # `maze.is_decision_point`: Pac-Man cannot reverse, so a tile the maze calls
        # a junction can still offer exactly one legal move. Raw (24,24) is one -
        # entered from below it has only LEFT, which commits to the energizer corner
        # two tiles on. Stopping at every nominal decision point missed that, and
        # the pellet kept going at ~10 dots.
        onward = [t for t in maze.neighbours(current) if t != previous]
        if len(onward) != 1:
            break
        previous, current = current, onward[0]
        run.append(current)
    return run


def region_of(tile: Tile) -> str:
    col, row = tile
    return ("top" if row < 16 else "bot") + "-" + ("l" if col < 14 else "r")


#: Candidate goal kinds (AGENT-LADDER 9.11, step 2): offered only to an exploring
#: chooser, never to the ranking's own choice, so they collect history without being
#: scored as an arm. Both are target sets the existing router follows.
CANDIDATE_KINDS = frozenset({"clear_half", "energizer_sweep"})

#: `energizer_sweep`: the dots within this many steps of the pellet are swept after it.
SWEEP_RADIUS = 8


def half_of(tile: Tile) -> str:
    """`inner` (towards the centre column) or `outer` (towards the side wall) half of
    a tile's quadrant. A quadrant is ~60 dots and one goal; halves let a plan take
    the safer side first."""
    col, _row = tile
    outer = col <= 6 if col < 14 else col >= 21
    return "outer" if outer else "inner"


def occupancy_sample(view: GameView) -> dict | None:
    """One sample of the occupancy prior: the level phase, Pac-Man's quadrant and
    every quadrant holding a live ghost, in raw coordinates.

    The same quantity `tools/analyse_ghost_traces.py` built `ghost-occupancy.json`
    from - a ghost is live if it is on an open tile, which excludes the house -
    but sampled at decisions rather than every fourth frame, because decisions are
    when the agent sees the board.
    """
    if view.tile is None or view.dots_left is None:
        return None
    return {
        "phase": phase_of(view.dots_left),
        "pacman": region_of(view.tile),
        "live": sorted({region_of(g.tile) for g in view.ghosts if g.on_playfield}),
    }


def _run_time(run: list[Tile], dots: frozenset) -> float:
    """Pac-Man's time along a corridor, in tiles: its length plus the dot drag."""
    return len(run) + DOT_DRAG * sum(1 for tile in run if tile in dots)


def _in_tunnel(tile: Tile) -> bool:
    col, row = tile
    return row == maze.TUNNEL_ROW and (col <= 5 or col >= 22)


def _slack(threat: dict, tile: Tile, arrive: float) -> float:
    """Tiles to spare at ``tile``: the nearest killer's distance minus Pac-Man's
    arrival, less `RACE_MARGIN`. Infinite when no killer can reach it."""
    ghost = pathing.distance_to_nearest(threat, tile)
    if ghost == pathing.UNREACHABLE:
        return float("inf")
    return ghost - arrive - RACE_MARGIN


def _lost(threat: dict, tile: Tile, arrive: float) -> list[float] | None:
    """[Pac-Man's arrival, the nearest killer's] if a killer reaches ``tile`` no later
    than Pac-Man (within `RACE_MARGIN`), else None."""
    ghost = pathing.distance_to_nearest(threat, tile)
    if ghost == pathing.UNREACHABLE or ghost > arrive + RACE_MARGIN:
        return None
    return [round(arrive, 2), float(ghost)]


def _heading_into(origin: Tile, run: list[Tile]) -> Direction:
    """The direction Pac-Man is moving as he arrives at the end of ``run``."""
    before = run[-2] if len(run) > 1 else origin
    for direction in maze.STEPS:
        if maze.step(before, direction) == run[-1]:
            return direction
    return Direction.NONE


def phase_of(dots_left: int | None) -> str:
    if dots_left is None:
        return "early"
    return "early" if dots_left > 180 else "mid" if dots_left > 90 else "late"


def load_planner(path: Path = PLANNER_FILE) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    for field in ("instructions", "criteria_templates"):
        if not doc.get(field):
            raise ValueError(f"{path} is missing {field}")
    for kind in ("clear_region", "finish_level", "energizer", "hunt", "escape"):
        if kind not in doc["criteria_templates"]:
            raise ValueError(f"{path} has no template for {kind!r}")
    return doc


def load_occupancy(path: Path = OCCUPANCY_FILE) -> dict:
    """Measured priors. Absent is tolerable - the agent then offers no conditional
    and Jev chooses on the live numbers alone - but it is worth knowing when."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        return {}


@dataclass(frozen=True)
class Goal:
    """A commitment. `targets` are the tiles that satisfy it."""

    name: str
    kind: str
    targets: frozenset[Tile]
    facts: dict
    #: Where each prior-derived fact came from ("live" or "frozen"), for the
    #: decision record. Kept out of `facts` on purpose: facts are shown to the
    #: model, and recording provenance must not change the prompt.
    sources: dict = field(default_factory=dict, compare=False)

    def achieved(self, view: GameView, flashing: bool | None = None) -> bool:
        """Whether this goal has stopped being a thing to pursue.

        ``flashing`` is passed in latched rather than read from the view, so a
        hunting goal is not abandoned and resumed on every flicker.
        """
        if self.kind in ("clear_region", "clear_half"):
            dots = view.dots or frozenset()
            # Below the floor the region stops being worth crossing the maze for.
            # That is only safe because `finish_level` owns the remnant; without it
            # these dots belonged to nobody and Pac-Man patrolled cleared ground.
            return len(self.targets & dots) < REGION_FLOOR
        if self.kind == "finish_level":
            return not (view.dots or frozenset())
        if self.kind == "energizer":
            return not (self.targets & (view.energizers or frozenset()))
        if self.kind == "energizer_sweep":
            pellet = self.targets & maze.ENERGIZER_TILES
            if pellet & (view.energizers or frozenset()):
                return False
            # Swept while the window lasts; once it closes the plan has done its job.
            return not (self.targets - pellet) & (view.dots or frozenset()) or not view.frightened
        if self.kind == "hunt":
            flash = view.frightened_flashing if flashing is None else flashing
            return not view.frightened or flash
        if self.kind == "escape":
            # Breaking contact is a means, not a destination. It used to be
            # achievable only by timing out, and over ten games two games *ended*
            # in sustained escape with 31 and 41 dots still on the board.
            killers = frozenset(
                g.tile for g in view.threats if g.on_playfield
            )
            if not killers:
                return True
            if view.tile is None:
                return False
            gap = pathing.distance_to_nearest(
                pathing.distance_field(killers), view.tile
            )
            return gap == pathing.UNREACHABLE or gap >= ESCAPE_CLEAR
        return False


def _deaths_by_region() -> dict[str, int]:
    """The 199 attributed deaths, bucketed. Read once from the recorded games."""
    counts = dict.fromkeys(REGIONS, 0)
    root = Path(__file__).resolve().parents[3] / "runs"
    if not root.is_dir():
        return counts
    for path in root.glob("*/game_*.jsonl"):
        try:
            for line in path.open():
                record = json.loads(line)
                if record.get("record") != "summary":
                    continue
                for tile in record.get("death_tiles") or []:
                    counts[region_of(tuple(tile))] += 1
        except (OSError, json.JSONDecodeError):
            continue
    return counts


class JevPlannerAgent:
    """Chooses a tactical goal via Jev, then routes to it in code."""

    def __init__(
        self,
        seed: int = 1337,
        client: JevClient | None = None,
        planner: dict | None = None,
        occupancy: dict | None = None,
        deaths: dict[str, int] | None = None,
        name: str = "jev-planner",
        blocking: bool = False,
        plan_delay_s: float = 0.0,
        race_check: bool = False,
        lookahead: int = 0,
        graded: bool = False,
        predict: bool = False,
        predict_lookahead: bool = False,
        wide_threats: bool = False,
        tunnel_escape: bool = False,
        tunnel_reach: int = TUNNEL_REACH,
        tunnel_race: bool = False,
        escape_tunnel_abort: bool = False,
        escape_ignores_trailing: bool = False,
        escape_same_ghost: bool = False,
        endgame_energizers: bool = False,
        scatter_timing: bool = False,
        log_menu: bool = False,
        explore_rate: float = 0.0,
        offer_candidates: bool = False,
        threat_replan: bool = False,
        threat_energizer: bool = False,
        offer_escape: bool = True,
        death_model: str | None = None,
        safety_margin: float = 0.10,
        risk_facts: bool = False,
    ) -> None:
        self.name = name
        #: Charge corridor commitments that a killer can win the race to the far end
        #: of (:data:`RACE_PENALTY`). A Tactical Loop change only: the goals, facts
        #: and choice are untouched. Off by default, so every measured agent is
        #: unchanged until an arm says otherwise.
        self.race_check = race_check
        #: Onward corridors to search for a way out after a move's own race is won
        #: (:data:`TRAP_PENALTY`); 0 is off. Only meaningful with `race_check`.
        self.lookahead = lookahead
        #: Charge by slack (:data:`SLACK_WEIGHT`) instead of the fixed race and trap
        #: penalties. Only meaningful with `race_check`.
        self.graded = graded
        #: Race against predicted ghost paths rather than worst-case distances
        #: (:data:`PREDICT_DEPTH`). Only meaningful with `race_check`.
        self.predict = predict
        #: Keep the worst-case one-step race and use predicted ghosts only to look
        #: further: a move whose own race is won is charged `TRAP_PENALTY` if a
        #: predicted ghost meets Pac-Man on it or on every continuation
        #: `PREDICT_DEPTH` corridors on. Prediction can add warnings, never remove one.
        self.predict_lookahead = predict_lookahead
        #: Count the killers `GameView.threats` cannot see. It returns *no* ghost
        #: while the frightened flag is set, so for a whole window the router had no
        #: threat field - though a ghost eaten and back out of the house is lethal
        #: again, and every ghost is once the window ends. Replaying
        #: `code-planner-predict`'s misses: 7 of 8 came in a frightened window, 3 with
        #: the killer off the board. See :meth:`_killer_tiles`.
        self.wide_threats = wide_threats
        #: Pull towards the tunnel while chased (:data:`TUNNEL_WEIGHT`).
        self.tunnel_escape = tunnel_escape
        #: Furthest the tunnel may be, in directed tiles, for the pull to apply.
        self.tunnel_reach = tunnel_reach
        #: Pull only towards a tunnel entrance Pac-Man wins the race to, and once
        #: pulled, keep pulling to that side until he is in, the race there is lost,
        #: or it is out of reach (:data:`TUNNEL_SIDES`). Only meaningful with
        #: `tunnel_escape`.
        self.tunnel_race = tunnel_race
        #: With `tunnel_race`: the side being escaped to, and the pull it began with.
        self._tunnel_side: str | None = None
        self._tunnel_hold = 0.0
        #: End an escape whose move into the tunnel loses its race, and keep it off
        #: the menu for :data:`ESCAPE_BLOCK_FRAMES` (read by the code ranking).
        self.escape_tunnel_abort = escape_tunnel_abort
        self._escape_blocked_until = -1
        #: Do not start an escape from a pursuer that is only trailing: behind
        #: Pac-Man, outside `HOLDING_GAP`, and making no new low (read by the code
        #: ranking; see :meth:`only_trailing`).
        self.escape_ignores_trailing = escape_ignores_trailing
        #: Measure an escape's pressure from the nearest *threatening* killer, not the
        #: nearest killer of any kind (read by the code ranking). The rule took its
        #: distance from one ghost and its threat from another: in the bottom-left
        #: trap an escape was licensed by Blinky at 6, not threatening, while the
        #: threatening ghost was Pinky at 12.
        self.escape_same_ghost = escape_same_ghost
        #: Spend the remaining energizers early in the endgame, while the board is
        #: calm (read by the code ranking; see its `ENDGAME_ENERGIZER_VALUE`).
        self.endgame_energizers = endgame_energizers
        #: Track the scatter/chase clock so the code ranking can time the top-right
        #: quadrant to scatter (see :meth:`scatter_left` and its `SCATTER_BONUS`).
        self.scatter_timing = scatter_timing
        #: Record every plan's whole menu in the decision record (AGENT-LADDER 9.11,
        #: step 1): each goal on offer with its facts and the chooser's value for it,
        #: the goal chosen and its probability, and the state it was chosen in. Play
        #: is unchanged; it only writes. See :meth:`_menu`.
        self.log_menu = log_menu
        #: Menus waiting to be written into the next decision record. A list, not a
        #: slot: the opening plan is chosen before play and the first decision
        #: usually plans again, which overwrote it in the first functional check.
        self._menu_notes: list[dict] = []
        #: Built when a plan is chosen, written when it is adopted or discarded.
        self._pending_menu: dict | None = None
        #: The chooser's value for each goal at the last choice, by name, and the
        #: probability the chosen goal had. A deterministic chooser has 1.0;
        #: an exploring one sets its own.
        self._last_values: dict[str, float] = {}
        self._last_choice_p = 1.0
        #: Exploration (AGENT-LADDER 9.11, step 2): with this probability a plan is
        #: drawn at random - a goal kind uniformly, then a goal of that kind - and
        #: its probability logged. Read by the code ranking.
        self.explore_rate = explore_rate
        self._explore_rng = random.Random(f"explore-{seed}")
        self._last_explored = False
        #: Add the `CANDIDATE_KINDS` goals to the menu, for the exploration draw only.
        self.offer_candidates = offer_candidates
        #: Plan again on the decision a threat first appears (`THREAT_REPLAN_GAP`),
        #: once per threat - not on every threatened decision.
        self.threat_replan = threat_replan
        self._was_threatened = False
        #: Under a threat, value a near energizer above escape (read by the ranking).
        self.threat_energizer = threat_energizer
        #: Offer `escape` at all. Begun at threat onset it died within 300 frames 43%
        #: of the time, against 28% for keeping the calm plan (AGENT-LADDER 9.11);
        #: off, a threat is left to the executor inside whatever plan is in force.
        self.offer_escape = offer_escape
        #: The death model (`agents.death_model`), loaded from this path; read by the
        #: code ranking, which keeps its own pick unless another option is predicted at
        #: least `safety_margin` less likely to end in death (AGENT-LADDER 9.11, step 4).
        self.death_model = None
        if death_model is not None:
            from .death_model import DEFAULT_PATH, DeathModel
            self.death_model = DeathModel.load(DEFAULT_PATH if death_model == "default"
                                               else death_model)
        self.safety_margin = safety_margin
        #: Give the model chooser each goal's predicted `death_risk` as a fact, from
        #: `death_model` (AGENT-LADDER 9.11, step 5). Needs a prompt whose templates
        #: use it (`RISK_PLANNER_FILE`).
        self.risk_facts = risk_facts
        self._last_risks: dict[str, float] = {}
        #: This window: ghosts seen on the board, and those that then went into the
        #: house - eaten, so lethal again when they come out.
        self._window_seen: set[str] = set()
        self._window_eaten: set[str] = set()
        #: Per ghost, its last tile and heading, for the rollouts.
        self._ghost_track: dict[str, tuple[Tile, Direction | None]] = {}
        #: Frames into the current life spent unfrightened, for scatter/chase.
        self._life_key: tuple | None = None
        self._life_start = 0
        self._fright_frames = 0
        self._seen_frame: int | None = None
        #: Each ghost's tile at the last decision, for the record - so a tactic can be
        #: replayed offline against the real positions, not just the gaps.
        self._ghost_tiles: dict[str, list[int] | None] = {}
        #: Artificial latency added to every in-game plan call, for the throttle
        #: test: does `jev-planner` fall to `haiku-planner`'s score when it is made
        #: as slow as Haiku? Not applied to priming, which runs in pre-play dead
        #: time where latency costs nothing.
        self.plan_delay_s = plan_delay_s
        #: Wait for each plan instead of running it alongside execution. Off by
        #: default; kept so the two can be compared, since blocking is what the
        #: first 3,810 game did.
        self.blocking = blocking
        self.seed = seed
        self.doc = planner if planner is not None else load_planner()
        self.occupancy = occupancy if occupancy is not None else load_occupancy()
        self.deaths = deaths if deaths is not None else _deaths_by_region()
        self.client = client if client is not None else JevClient(
            timeout=PLAN_TIMEOUT_S, retries=PLAN_RETRIES
        )
        self.model = self.client.model

        #: The commitment currently being executed.
        self.goal: Goal | None = None
        self._goal_frame = 0
        self._last_mode: tuple[bool, bool] | None = None
        #: Latched flash. `frightened_flashing` is instantaneous and oscillates
        #: roughly every 14 frames (see `game/ghosts.py`), so using it raw made
        #: every flicker a mode change and bought a plan request: the first game
        #: showed bursts of five calls in 25 frames, 18 of its 23 calls in one life.
        #: `ghost-aware-frightened` latches it for the same reason.
        self._flashed = False

        #: Decisions made (every junction), versus plans chosen (rarely). The gap is
        #: the point: deliberation is affordable because it is not per junction.
        self.decisions = 0
        self.plans = 0
        self.errors = 0
        self.confidence: list[float] = []
        self.cost = 0.0
        #: Why each replan happened, so the trigger set can be judged.
        self.replan_reasons: dict[str, int] = collections.Counter()
        #: Plan requests that failed and were absorbed by carrying on with the
        #: existing plan. Not fatal, but a run with many of them is not measuring
        #: what it thinks it is.
        self.plan_failures = 0
        #: Whether a plan was in hand before play began.
        self.primed = False
        #: Pre-play frames where Pac-Man's tile was not yet readable.
        self.prime_no_tile = 0
        #: Opening-plan requests made, capped at :data:`PRIME_ATTEMPTS`.
        self.prime_attempts = 0
        #: Frame of the most recent decision, so `note()` can say how long the
        #: current goal has been held.
        self._last_frame = 0
        #: Gap to each live killer at the previous decision, and which of them are
        #: closing now. See :meth:`_track_ghosts`.
        self._gaps: dict[str, int] = {}
        self._closing: frozenset[str] = frozenset()
        #: Killers that are near, or closing over the trend window, or both. This is
        #: what the router and the facts use; `_closing` is kept for the records.
        self._threatening: frozenset[str] = frozenset()
        #: Recent gaps per ghost, for the trend. Kept across frightened windows.
        self._history: dict[str, collections.deque] = {}
        #: Frame the current frightened window opened, or None.
        self._window_opened: int | None = None
        #: What `_route` saw on the most recent decision. See :meth:`note`.
        self._last_route: dict = {}
        self._last_sample: dict | None = None
        #: Decisions where at least one killer was near or closing. Zero would mean
        #: the tracker never fired and the danger term is dead weight.
        self.threatening_seen = 0

        # --- the asynchronous planner ---------------------------------------
        # The executor must never wait for a plan. A synchronous request stalled
        # Pac-Man for the whole round trip: jev-planner's p95 was 248 ms against the
        # code-only control's 4 ms, which is ~15 frames of coasting per replan. So a
        # request runs on its own thread and the plan is swapped in whenever it
        # lands; meanwhile routing continues on the plan already in hand.
        self._lock = threading.Lock()
        self._inflight = False
        self._pending: tuple[Goal, int, tuple[bool, bool]] | None = None
        #: Plans that landed and were adopted, and plans discarded as too old or as
        #: answering a situation that had already changed.
        self.plans_adopted = 0
        self.plans_discarded = 0
        #: Frames between requesting a plan and adopting it - the staleness the
        #: executor absorbed rather than waited for.
        self.plan_lag: list[int] = []
        #: How many plans of each kind were chosen. `energizer` and `hunt` being
        #: non-zero is this rung doing something no earlier agent did.
        self.goal_kinds: dict[str, int] = collections.Counter()

    # -- building the candidate goals -------------------------------------

    def candidates(self, view: GameView) -> list[Goal]:
        """Every goal worth offering, each with exact facts attached.

        Updates the flash latch itself rather than relying on a caller having done
        so - `_flashed` would otherwise be stale for anyone calling this directly,
        and a hunting goal would be offered during a flash.
        """
        _frightened, flashing = self._mode(view)
        dots = view.dots or frozenset()
        energizers = view.energizers or frozenset()
        phase = phase_of(view.dots_left)
        goals: list[Goal] = []

        killers = frozenset(g.tile for g in view.threats if g.on_playfield)
        nearest_killer = self._distance(view, killers) if killers else -1
        threat = pathing.distance_field(killers) if killers else {}
        housed = self._housed(view)
        threatening = sorted(self._threatening)

        by_region: dict[str, set[Tile]] = {r: set() for r in REGIONS}
        for tile in dots:
            by_region[region_of(tile)].add(tile)

        for region, tiles in by_region.items():
            if len(tiles) < REGION_FLOOR:
                continue
            risk, crossed = self._route_risk(view, frozenset(tiles), threat)
            goals.append(Goal(
                # Named for the screen, looked up by the raw key. See SCREEN_REGION.
                name=f"clear_{SCREEN_REGION[region]}", kind="clear_region",
                targets=frozenset(tiles),
                facts={
                    "region": SCREEN_REGION[region], "dots": len(tiles),
                    # The fact the occupancy prior had no counterweight. Over ten
                    # games the two top regions were the plan for 13 of 775
                    # region decisions - 1.7% - because they read 46-65% occupied
                    # against the bottom's 3-13%. They also hold 110 of the 239
                    # dots. Nothing told the planner that, so it avoided its way
                    # out of ever finishing a board.
                    "share_of_remaining_dots": _percent_of(len(tiles), len(dots)),
                    "distance": self._distance(view, tiles),
                    "route_danger": risk,
                    "route_crosses": crossed,
                    "ghosts_now": self._occupancy_now(phase, region),
                    "ghosts_if_committed": self._occupancy_committed(phase, region),
                    "deaths": self.deaths.get(region, 0),
                },
                sources={
                    "ghosts_now": self._prior_source("any_live_ghost", phase, region),
                    "ghosts_if_committed": self._prior_source(
                        "any_live_ghost_if_committed", phase, region),
                },
            ))

        # Something has to own the whole board, or the last scattered dots belong
        # to nobody. Offered late, and whenever no region clears the floor.
        if dots and (len(dots) <= FINISH_DOTS or not goals):
            risk, crossed = self._route_risk(view, dots, threat)
            spread = {
                SCREEN_REGION[region]: len(tiles)
                for region, tiles in sorted(by_region.items()) if tiles
            }
            goals.append(Goal(
                name="finish_level", kind="finish_level", targets=frozenset(dots),
                facts={"dots": len(dots), "distance": self._distance(view, dots),
                       "where_they_are": spread, "route_danger": risk,
                       "route_crosses": crossed,
                       "energizers_left": len(energizers)},
            ))

        for tile in sorted(energizers):
            # Named and reported in the screen-aligned frame, like the regions and
            # like everything else the model is shown - `flip_tile` is imported
            # rather than restated so the flip has one definition.
            shown = flip_tile(tile)
            risk, crossed = self._route_risk(view, frozenset({tile}), threat)
            goals.append(Goal(
                name=f"energizer_{shown[0]}_{shown[1]}", kind="energizer",
                targets=frozenset({tile}),
                facts={"tile": shown, "distance": self._distance(view, {tile}),
                       "ghost_distance": nearest_killer,
                       # Eight of thirty deaths over ten games happened under an
                       # energizer goal, several in the top corners, with pellets
                       # chosen from as far as 29 steps away. The facts described
                       # the destination and said nothing about the journey.
                       "route_danger": risk,
                       "route_crosses": crossed,
                       # The fault this fixes: `ghost_distance` only counts ghosts
                       # on the playfield, so a board with two ghosts still in the
                       # house was indistinguishable from an empty one - and read
                       # as -1, maximum safety, rather than "the level has not
                       # started". Energizers were being spent at 40-55 dots, with
                       # clyde not leaving until 60, and bought one ghost each.
                       "ghosts_housed": len(housed),
                       "housed": sorted(g.name for g in housed),
                       "ghosts_loose": len(killers),
                       "ghosts_threatening": threatening},
            ))

        prey = frozenset(g.tile for g in view.prey if g.on_playfield)
        if view.frightened and not flashing and prey:
            # Seven of twenty-six windows over ten games scored no ghost points at
            # all, and windows are 39% of everything scored. There is no frightened
            # timer in RAM, so the window's age is tracked here instead - without
            # it nothing distinguished a ghost that could be caught from one that
            # could not.
            reach = sorted(self._distance(view, {t}) for t in prey)
            goals.append(Goal(
                name="hunt", kind="hunt", targets=prey,
                facts={"distance": self._distance(view, prey),
                       "prey_distances": reach,
                       "edible_ghosts": len(prey),
                       "window_age_frames": self._window_age(view),
                       "flashing": bool(view.frightened_flashing)},
            ))

        if killers and self.offer_escape:
            # The tunnel row, which ghosts traverse slowly - but preferring the
            # stretches of it that still have dots, so breaking contact is not
            # automatically a pause in scoring.
            tunnel = frozenset(
                t for t in maze.all_open_tiles() if t[1] == maze.TUNNEL_ROW
            )
            feeding = frozenset(tunnel & dots)
            goals.append(Goal(
                name="escape", kind="escape", targets=feeding or tunnel,
                facts={"ghost_distance": nearest_killer,
                       "ghosts_threatening": threatening,
                       "dots_on_the_way": len(feeding),
                       "clear_at": ESCAPE_CLEAR},
            ))
        if self.offer_candidates:
            goals += self._candidate_goals(view, by_region, phase, threat,
                                           nearest_killer, threatening, housed, killers)
        return goals

    def _candidate_goals(self, view: GameView, by_region: dict, phase: str, threat: dict,
                         nearest_killer: int, threatening: list, housed: list,
                         killers: frozenset) -> list[Goal]:
        """The `CANDIDATE_KINDS` goals, with facts in the same shape as their parents'."""
        dots = view.dots or frozenset()
        goals: list[Goal] = []
        for region, tiles in by_region.items():
            halves: dict[str, set[Tile]] = {"inner": set(), "outer": set()}
            for tile in tiles:
                halves[half_of(tile)].add(tile)
            for half, part in halves.items():
                if len(part) < REGION_FLOOR:
                    continue
                risk, crossed = self._route_risk(view, frozenset(part), threat)
                goals.append(Goal(
                    name=f"clear_{SCREEN_REGION[region]}-{half}", kind="clear_half",
                    targets=frozenset(part),
                    facts={"region": SCREEN_REGION[region], "half": half,
                           "dots": len(part),
                           "share_of_remaining_dots": _percent_of(len(part), len(dots)),
                           "distance": self._distance(view, part),
                           "route_danger": risk, "route_crosses": crossed,
                           "ghosts_now": self._occupancy_now(phase, region),
                           "ghosts_if_committed": self._occupancy_committed(phase, region),
                           "deaths": self.deaths.get(region, 0)},
                ))
        if view.frightened:
            return goals
        for tile in sorted(view.energizers or ()):
            field = pathing.distance_field({tile})
            near = frozenset(t for t in dots
                             if pathing.distance_to_nearest(field, t) <= SWEEP_RADIUS)
            if not near:
                continue
            shown = flip_tile(tile)
            risk, crossed = self._route_risk(view, frozenset({tile}), threat)
            goals.append(Goal(
                name=f"sweep_{shown[0]}_{shown[1]}", kind="energizer_sweep",
                targets=frozenset({tile}) | near,
                facts={"tile": shown, "distance": self._distance(view, {tile}),
                       "sweep_dots": len(near), "ghost_distance": nearest_killer,
                       "route_danger": risk, "route_crosses": crossed,
                       "ghosts_housed": len(housed), "ghosts_loose": len(killers),
                       "ghosts_threatening": threatening},
            ))
        return goals

    @staticmethod
    def _ramp(field: dict, destination: Tile) -> float:
        """ghost-aware's penalty, at its original peak one step out, stretched to
        eight steps. One definition, used for both the all-killers field and the
        closing-killers field."""
        danger = pathing.distance_to_nearest(field, destination)
        if danger == pathing.UNREACHABLE or danger >= PLAN_DANGER_RADIUS:
            return 0.0
        return PLAN_DANGER_PEAK * (
            (PLAN_DANGER_RADIUS - danger) / (PLAN_DANGER_RADIUS - 1)
        )

    def _route_risk(
        self, view: GameView, targets: frozenset[Tile], threat: dict
    ) -> tuple[int, list[str]]:
        """How dangerous getting there is, and which halves of the board it crosses.

        Every goal's facts described its *destination*. Eight of thirty deaths over
        ten games happened while travelling to an energizer, several of them in the
        top corners with pellets chosen from up to 29 steps away, because fetching a
        pellet across the 65%-occupied top scored exactly like one five steps away
        in the safe bottom.

        Returns the smallest gap to a live killer anywhere on the shortest path -
        `-1` when no killer is on the playfield - and the screen regions the path
        passes through.
        """
        if view.tile is None or not targets:
            return -1, []
        route = pathing.path_to_nearest(view.tile, targets)
        if not route:
            return -1, []
        crossed = sorted({SCREEN_REGION[region_of(t)] for t in route})
        if not threat:
            return -1, crossed
        gaps = [
            pathing.distance_to_nearest(threat, tile)
            for tile in route
            if pathing.distance_to_nearest(threat, tile) != pathing.UNREACHABLE
        ]
        return (min(gaps) if gaps else -1), crossed

    def _window_age(self, view: GameView) -> int:
        """Frames since the frightened window opened, or -1 outside one.

        There is no frightened timer at any verified address, so this is tracked
        rather than read. It is an age, not a remaining time, because the window's
        length varies by level and guessing the length would be inventing a number.
        `flashing` remains the exact signal for "the window is ending".
        """
        if not view.frightened or self._window_opened is None:
            return -1
        return max(0, view.frame - self._window_opened)

    def _track_ghosts(self, view: GameView) -> None:
        """Work out which killers are a threat, from the gap and from its trend.

        Two corrections to the first version, both of which the records caught:

        **Smallness counts as much as shrinkage.** "Closing" was a one-step
        derivative, and blinky's gap before one death ran 9, 9, 9, 9, 9, 3, 3, 3, 4,
        4 - flagged for exactly one decision, then silent for four while the ghost
        held station three steps away. A pursuer keeping pace is not safe. So a gap
        at or inside :data:`HOLDING_GAP` is a threat regardless of trend, and the
        trend itself is measured over :data:`TREND_WINDOW` decisions rather than one,
        so a ghost that pauses for a moment does not read as having given up.

        **The history is kept through a frightened window.** It used to be wiped,
        which left the first decisions after a window with nothing to compare
        against - every ghost read as harmless at the moment they were most
        dangerous. Seven of eight "nothing closing" deaths happened exactly there.
        Gaps are now measured for every ghost on the playfield whatever its state;
        only whether it *threatens* depends on being edible.
        """
        if view.frightened and self._window_opened is None:
            self._window_opened = view.frame
        if not view.frightened:
            self._window_opened = None
        if view.tile is None:
            return

        reach = pathing.distance_field({view.tile})
        gaps: dict[str, int] = {}
        threatening: set[str] = set()
        closing: set[str] = set()
        for ghost in view.ghosts:
            if ghost.tile is None or not ghost.on_playfield:
                continue
            gap = pathing.distance_to_nearest(reach, ghost.tile)
            if gap == pathing.UNREACHABLE:
                continue
            gaps[ghost.name] = gap
            past = self._history.setdefault(
                ghost.name, collections.deque(maxlen=TREND_WINDOW)
            )
            if past and gap < max(past):
                closing.add(ghost.name)
            # Edible ghosts are opportunities, not threats - but their gaps are
            # still tracked, so the history is warm when the window ends.
            if not view.frightened and (gap <= HOLDING_GAP or ghost.name in closing):
                threatening.add(ghost.name)
            past.append(gap)

        self._gaps = gaps
        self._ghost_tiles = {g.name: list(g.tile) if g.tile else None for g in view.ghosts}
        self._closing = frozenset(closing)
        self._threatening = frozenset(threatening)
        if threatening:
            self.threatening_seen += 1

    def _distance(self, view: GameView, targets) -> int:
        if not targets or view.tile is None:
            return -1
        field = pathing.distance_field(targets)
        value = pathing.distance_to_nearest(field, view.tile)
        return -1 if value == pathing.UNREACHABLE else value

    def _occupancy_now(self, phase: str, region: str) -> str:
        table = (self.occupancy.get("any_live_ghost") or {}).get(phase) or {}
        value = table.get(region)
        return "unknown" if value is None else f"{value:.0%}"

    def _occupancy_committed(self, phase: str, region: str) -> str:
        """What that region historically becomes once Pac-Man commits to it:
        P(at least one live ghost in R | Pac-Man in R).

        **Deliberately in the same units and the same phase as**
        :meth:`_occupancy_now`. Getting that wrong twice is instructive. Averaging
        the four ghosts' individual conditionals gave the top-right as 94% now and
        56% committed; fixing the units but blending phases still gave 94% against
        74%, because the top-right's decay from early to late was masquerading as
        committing being safe. Two numbers a model is asked to compare must match on
        every axis, not just the obvious one.
        """
        table = (self.occupancy.get("any_live_ghost_if_committed") or {}).get(phase) or {}
        value = table.get(region)
        return "unknown" if value is None else f"{value:.0%}"

    def _prior_source(self, table: str, phase: str, region: str) -> str:
        """"live" or "frozen" for one prior cell. A snapshot built by
        `memory.priors` labels every cell; the frozen file labels none, so it
        reads as frozen throughout."""
        sources = ((self.occupancy.get("sources") or {}).get(table) or {}).get(phase) or {}
        return sources.get(region, "frozen")

    # -- choosing a plan ---------------------------------------------------

    def _question(self, goals: list[Goal]) -> dict:
        templates = self.doc["criteria_templates"]
        criteria = {}
        for goal in goals:
            template = templates[goal.kind]
            criteria[goal.name] = {
                key: value.format(**goal.facts) for key, value in template.items()
            }
        return {
            "type": "choice",
            "instructions": self.doc["instructions"],
            "criteria": criteria,
        }

    def _mode(self, view: GameView) -> tuple[bool, bool]:
        """Frightened state, with the flash latched so it cannot chatter.

        Once a flash is seen the window counts as ending until frightened mode
        itself clears - which also covers eating every ghost, where the window ends
        early and never flashes at all.
        """
        if not view.frightened:
            self._flashed = False
        elif view.frightened_flashing:
            self._flashed = True
        return (view.frightened, self._flashed)

    def threatened_now(self) -> bool:
        """A threatening ghost within `THREAT_REPLAN_GAP`, as of `_track_ghosts`."""
        gaps = [self._gaps[n] for n in self._threatening if n in self._gaps]
        return bool(gaps) and min(gaps) <= THREAT_REPLAN_GAP

    def _replan_reason(self, view: GameView) -> str | None:
        mode = self._mode(view)
        if self.threat_replan:
            onset = self.threatened_now() and not self._was_threatened
            self._was_threatened = self.threatened_now()
        else:
            onset = False
        if self.goal is None:
            return "no_goal"
        if onset:
            return "threat_onset"
        if mode != self._last_mode and not (
                self.goal.kind == "energizer_sweep"
                and not self.goal.achieved(view, flashing=mode[1])):
            # A sweep eats its pellet and then works the window that opens, so the
            # mode change its own pellet causes must not end it.
            return "mode_changed"
        if self.goal.achieved(view, flashing=mode[1]):
            return "achieved"
        if (self.escape_tunnel_abort and self.goal.kind == "escape"
                and view.frame < self._escape_blocked_until):
            return "escape_blocked"
        if view.frame - self._goal_frame > MAX_GOAL_FRAMES:
            return "stale"
        return None

    #: Who makes the choice, for the menu record.
    chooser = "model"

    def _choose(self, view: GameView, goals: list[Goal]) -> Goal:
        self._last_values = {}
        self._last_risks = {}
        self._last_choice_p = 1.0
        self._last_explored = False
        if self.risk_facts and self.death_model is not None:
            state = self.plan_state(view)
            for g in goals:
                risk = self.death_model.risk(g.kind, g.facts, state)
                self._last_risks[g.name] = round(risk, 4)
                g.facts["death_risk"] = f"{round(risk * 100)}%"
        if len(goals) == 1:
            self.goal_kinds[goals[0].kind] += 1
            return goals[0]
        answers = self.client.ask(jev_state(view) | {
            "goals": {g.name: g.facts for g in goals},
        }, {"plan": self._question(goals)})
        self.cost += float((answers.pop("_usage", None) or {}).get("cost") or 0.0)
        answer = answers.get("plan") or {}
        self.confidence.append(float(answer.get("confidence") or 0.0))
        chosen = str(answer.get("choice") or "")
        for goal in goals:
            if goal.name == chosen:
                self.goal_kinds[goal.kind] += 1
                return goal
        # The API picks from `criteria`, so this should be unreachable; falling back
        # to the first candidate beats raising mid-game.
        self.goal_kinds[goals[0].kind] += 1
        return goals[0]

    # -- executing it ------------------------------------------------------

    def decide(self, view: GameView):
        if view.tile is None or view.mode is not GameMode.PLAYING:
            # Not playing yet - the coin-and-start sequence, or the gap between
            # lives. Spend it choosing the opening plan, so the first junction of
            # the life does not stall waiting for one. The board here is the real
            # starting board, and nothing is moving, so the call is free.
            self._tunnel_side = None
            self.prime(view)
            return Instruction.HOLD

        moves = view.legal_moves
        if not moves:
            return Instruction.HOLD

        self.decisions += 1
        self._last_frame = view.frame
        self._last_sample = occupancy_sample(view)
        if (self.predict or self.predict_lookahead or self.scatter_timing or self.log_menu
                or self.death_model is not None):
            self._track(view)
        if self.wide_threats:
            self._watch_window(view)
        # Once per decision, on this thread: `candidates` and `_route` only read
        # the result, so nothing here races the planner thread.
        self._track_ghosts(view)
        self._adopt_pending(view)
        reason = self._replan_reason(view)
        if reason is not None:
            # With no plan in hand there is nothing to execute, so this one request
            # is waited for. HOLD is not a neutral alternative: an instruction to
            # hold drives Pac-Man into the nearest wall and keeps him there, which
            # is how a stalled agent looked earlier in this project. Priming means
            # this normally never happens during play.
            self._request(view, reason, wait=self.goal is None)
        self._last_mode = self._mode(view)

        if self.goal is None:
            return Instruction.HOLD
        return self._route(view, moves, self.goal)

    def prime(self, view: GameView) -> None:
        """Choose an opening plan before play starts, so the first junction does not
        stall waiting for one.

        Called by the play loop on pre-play frames - the coin-and-start sequence -
        because the runner only asks an agent to `decide` while `view.in_play`. That
        is why this is a public hook and not a branch of `decide`: as a branch it
        was unreachable and never ran in any game.

        Dead time with nothing moving, so the call is free. During the attract demo
        the tilemap is the demo's, but that board is the same fresh maze, and the
        plan is replaced at the first real trigger anyway.
        """
        if self.goal is not None or self.primed:
            return
        if view.tile is None:
            # Distances are measured from Pac-Man's tile, so there is nothing to
            # plan from yet. Counted, because if it never becomes readable before
            # play then priming needs a different trigger, not a different guard.
            self.prime_no_tile += 1
            return
        # The tilemap is only sampled once play has begun - `needs_field` in
        # play.py is gated on `game.in_play` - so `view.dots` is always empty here
        # and the old `if not view.dots: return` meant priming never once fired.
        # Substituting the full maze is exact rather than approximate: before the
        # first life starts, every dot is still on the board. This path runs once
        # per agent, and after a death the goal persists, so it is never reached
        # with a partly eaten board.
        if not view.dots:
            view = dataclasses.replace(
                view,
                dots=frozenset(maze.all_open_tiles()),
                energizers=frozenset(maze.ENERGIZER_TILES),
            )
        goals = self.candidates(view)
        if not goals:
            return
        self.replan_reasons["primed"] += 1
        self.plans += 1
        self.prime_attempts += 1
        chosen = self._choose_or_keep(view, goals)
        if self.log_menu:
            self._menu_notes.append(self._menu(view, goals, "primed", chosen) | {
                "adopted": chosen is not None, "lag_frames": 0})
        if chosen is not None:
            self.goal = chosen
            self._goal_frame = view.frame
            self.primed = True
        elif self.prime_attempts >= PRIME_ATTEMPTS:
            # Stop trying. `primed` means "the opening plan was settled here", and a
            # run of failures settles it as "not from priming" - the failures are
            # already counted in `plan_failures`, and the blocking first decision
            # covers the gap. Without this the hook retried on every one of the
            # ~460 pre-play frames.
            self.primed = True
        # Record the mode even on failure. Leaving it None makes the first playing
        # decision see a change from nothing and burn a second plan request.
        self._last_mode = self._mode(view)

    def _adopt_pending(self, view: GameView) -> None:
        """Swap in a plan that arrived while the executor was working.

        Discarded if it is older than :data:`PLAN_MAX_AGE_FRAMES`, or if the
        frightened mode has changed since it was requested - a plan to hunt is not
        useful once the window has closed.
        """
        with self._lock:
            pending = self._pending
            self._pending = None
        if pending is None:
            return
        goal, frame, mode = pending
        lag = view.frame - frame
        stale = lag > PLAN_MAX_AGE_FRAMES or mode != self._mode(view)
        if self.log_menu and self._pending_menu is not None:
            self._menu_notes.append(
                self._pending_menu | {"adopted": not stale, "lag_frames": lag})
            self._pending_menu = None
        if stale:
            self.plans_discarded += 1
            return
        self.goal = goal
        self._goal_frame = view.frame
        self.plans_adopted += 1
        self.plan_lag.append(lag)

    def _request(self, view: GameView, reason: str, wait: bool = False) -> None:
        """Fire a plan request, by default without waiting for it.

        Only ever one in flight: a second would race the first and, during a burst
        of triggers, pile up requests for boards that no longer exist.
        """
        goals = self.candidates(view)
        if not goals:
            return
        with self._lock:
            if self._inflight:
                return
            self._inflight = True
        self.replan_reasons[reason] += 1
        self.plans += 1
        # The clock is reset at request time, not on arrival, so a slow reply does
        # not immediately re-trigger `stale` and queue another request.
        self._goal_frame = view.frame
        frame, mode = view.frame, self._mode(view)

        if wait or self.blocking:
            self._work(view, goals, frame, mode, reason)
            self._adopt_pending(view)
            return
        threading.Thread(
            target=self._work, args=(view, goals, frame, mode, reason), daemon=True
        ).start()

    def _work(self, view: GameView, goals: list[Goal], frame: int,
              mode: tuple[bool, bool], reason: str = "") -> None:
        """Runs off the executor's thread. Must never raise into it."""
        try:
            if self.plan_delay_s:
                time.sleep(self.plan_delay_s)
            chosen = self._choose(view, goals)
        except Exception:
            self.errors += 1
            self.plan_failures += 1
            chosen = None
        finally:
            with self._lock:
                self._inflight = False
        if chosen is not None:
            menu = self._menu(view, goals, reason, chosen) if self.log_menu else None
            with self._lock:
                self._pending = (chosen, frame, mode)
                self._pending_menu = menu

    def _choose_or_keep(self, view: GameView, goals: list[Goal]) -> Goal | None:
        """Ask for a plan, or return None meaning "carry on with the current one".

        A failed request must not end the game. It used to re-raise, which the runner
        turned into a substituted HOLD, and with no goal yet it retried and failed on
        every subsequent decision until the consecutive-failure limit aborted the
        run. One lost packet should cost one plan, not the game.

        Used by the priming path, which is synchronous on purpose: it runs before
        play begins, so there is nothing to stall.
        """
        try:
            return self._choose(view, goals)
        except Exception:
            self.errors += 1
            self.plan_failures += 1
            return None

    def note(self) -> dict | None:
        """The plan this decision was executing, for the decision record.

        Called once per decision by the play loop, after `decide` has returned, so
        it describes the goal that actually produced the move. Without it a record
        holds the move and the outcome but nothing about the intent, and a death
        cannot be attributed to the plan that caused it - the opening fault in this
        agent had to be found by replaying `candidates()` offline against a fresh
        board.

        `held_frames` is the interesting column: a goal abandoned after four frames
        and a goal carried for two hundred are different failures.
        """
        if self.goal is None:
            return None
        return {
            "goal": self.goal.name,
            "kind": self.goal.kind,
            "held_frames": max(0, self._last_frame - self._goal_frame),
            "facts": self.goal.facts,
            "plan_in_flight": self._inflight,
            # Ghost positions, gaps and which are closing. Without these, whether a
            # death happened under pursuit or into a ghost that was not even
            # hunting could not be told apart after the fact - which is exactly the
            # question the ten-game run could not answer.
            "ghosts": [
                {"name": name, "gap": gap,
                 "threatening": name in self._threatening,
                 "closing": name in self._closing,
                 "tile": self._ghost_tiles.get(name)}
                for name, gap in sorted(self._gaps.items())
            ],
            "window_age_frames": self._window_opened,
            # What the router actually saw this decision, as opposed to the frozen
            # facts above. `nearest` is the live breadth-first distance from
            # Pac-Man's tile to the closest remaining target *through the cost field
            # the router used*, so a life that eats nothing can be diagnosed from the
            # record rather than guessed at.
            "route": self._last_route,
            # Where the ghosts were, in the units the occupancy prior is built in, so
            # this agent's own games can rebuild that prior under its own policy
            # (Design A, MEMORY.md §5). The records had gaps, never positions.
            "occupancy": self._last_sample,
            # Which prior-derived facts on the current goal were self-measured.
            "prior_sources": self.goal.sources or None,
            # The whole menu of every plan that took effect since the last record,
            # each written once, oldest first.
            **({"menus": self._take_menus()} if self.log_menu and self._menu_notes else {}),
        }

    def _take_menus(self) -> list[dict]:
        menus, self._menu_notes = self._menu_notes, []
        return menus

    def _menu(self, view: GameView, goals: list[Goal], reason: str,
              chosen: Goal | None) -> dict:
        """One plan's whole menu, for AGENT-LADDER 9.11.

        Menu-agnostic on purpose: a list of whatever goals were offered, so a new
        goal kind needs no change here. `value` is the chooser's own score for the
        goal - the ranking's `_value`, or None for a model - and `p_chosen` the
        probability the chosen goal had, so off-policy estimates can be unbiased.
        """
        return {
            "frame": view.frame,
            "reason": reason,
            "chooser": self.chooser,
            "chosen": chosen.name if chosen is not None else None,
            "p_chosen": self._last_choice_p,
            "explored": self._last_explored,
            "confidence": self.confidence[-1] if self.confidence else None,
            "state": self.plan_state(view),
            "goals": [
                {"name": g.name, "kind": g.kind, "facts": g.facts,
                 "value": self._last_values.get(g.name),
                 **({"risk": self._last_risks[g.name]} if g.name in self._last_risks else {})}
                for g in goals
            ],
        }

    def plan_state(self, view: GameView) -> dict:
        """The state a plan is chosen in: logged with every menu, and what the death
        model reads at play time - one definition, so training and play match."""
        return {
            "lives": view.lives, "level": view.level,
            "dots_left": len(view.dots or ()),
            "energizers_left": len(view.energizers or ()),
            "frightened": view.frightened,
            "elapsed": self._elapsed(view),
            "scatter_left": self.scatter_left(view),
            "threatening": sorted(self._threatening),
            "gaps": dict(sorted(self._gaps.items())),
        }

    def stats(self) -> dict:
        """What the runner cannot see: how the planning loop actually behaved.

        `plan_lag` is the figure this architecture is judged on. It is the staleness
        the executor absorbed instead of waiting for - the cost of a slow model,
        paid in plan freshness rather than in frames of lost control.
        """
        lag = sorted(self.plan_lag)
        return {
            "decisions": self.decisions,
            "plans_requested": self.plans,
            "plans_adopted": self.plans_adopted,
            "plans_discarded": self.plans_discarded,
            "plan_failures": self.plan_failures,
            "errors": self.errors,
            "primed": self.primed,
            "prime_no_tile_frames": self.prime_no_tile,
            "prime_attempts": self.prime_attempts,
            "blocking": self.blocking,
            "replan_reasons": dict(self.replan_reasons),
            "goal_kinds": dict(self.goal_kinds),
            "threatening_seen": self.threatening_seen,
            "plan_lag_frames": {
                "n": len(lag),
                "p50": lag[len(lag) // 2] if lag else None,
                "max": lag[-1] if lag else None,
            },
            "confidence_mean": (
                sum(self.confidence) / len(self.confidence) if self.confidence else None
            ),
            "cost_usd": round(self.cost, 6),
        }

    @staticmethod
    def _housed(view: GameView) -> list:
        """Ghosts inside the house: a known tile that the maze grid calls wall.

        They cannot be eaten and cannot be fled, so an energizer eaten while they
        are in there wastes that much of the window.
        """
        return [g for g in view.ghosts
                if g.tile is not None and not g.on_playfield]

    @staticmethod
    def dense_core(targets: frozenset[Tile]) -> Tile | None:
        """The centre of the busiest quadrant of what is left.

        `region_core` alone is wrong for a board-wide target set: the centroid of
        dots scattered round the edges lands in the middle of the maze, near the
        ghost house, and the nearest dot to it is in no particular cluster. Picking
        the fullest quadrant first makes the pull point at food.
        """
        if not targets:
            return None
        by_region: dict[str, set[Tile]] = {}
        for tile in targets:
            by_region.setdefault(region_of(tile), set()).add(tile)
        fullest = max(sorted(by_region), key=lambda r: len(by_region[r]))
        return JevPlannerAgent.region_core(frozenset(by_region[fullest]))

    @staticmethod
    def region_core(targets: frozenset[Tile]) -> Tile | None:
        """The remaining target nearest the centre of mass of all of them.

        A real tile rather than the bare centroid, which can land in a wall or
        outside the region entirely. This is what gives a `clear_region` goal a
        slope once Pac-Man is already inside it - see :data:`REGION_PULL`.
        """
        if not targets:
            return None
        count = len(targets)
        mean_col = sum(t[0] for t in targets) / count
        mean_row = sum(t[1] for t in targets) / count
        return min(
            targets,
            key=lambda t: ((t[0] - mean_col) ** 2 + (t[1] - mean_row) ** 2, t),
        )

    def _route(self, view: GameView, moves: list[Direction], goal: Goal):
        """`ghost-aware`'s scoring, aimed at the goal rather than the nearest dot.

        Two deliberate departures from `ghost-aware`, both because the cost
        landscape here is different:

        * a `clear_region` goal adds a pull towards its remaining dots' centre of
          mass, because distance-to-nearest-target is flat inside the region and
          left the choice to `legal_moves` order (:data:`REGION_PULL`);
        * the danger ramp reaches eight steps rather than four, at the same peak,
          because with a nearly flat goal term danger was the only discriminator
          (:data:`PLAN_DANGER_RADIUS`);
        * a dot-clearing route pays a toll to cross an uneaten energizer, because
          two of them sit on Pac-Man's starting row and were being eaten as
          collateral rather than chosen (:data:`ENERGIZER_TOLL`).

        `DANGER_OCCUPIED` is still imported, so what standing on a killer costs has
        one definition.
        """
        dots = view.dots or frozenset()
        targets = goal.targets
        if goal.kind in ("clear_region", "clear_half", "finish_level"):
            # Falling back to the *original* targets aimed at tiles that had
            # already been eaten, so a cleared region sent Pac-Man to bare floor.
            # Any remaining dot is a better answer than a remembered one.
            targets = frozenset(targets & dots) or dots or targets
        elif goal.kind == "hunt":
            live = frozenset(g.tile for g in view.prey if g.on_playfield)
            targets = live or targets
        elif goal.kind == "energizer_sweep":
            # The pellet first, then the dots around it.
            pellet = targets & (view.energizers or frozenset())
            targets = pellet or frozenset((targets - maze.ENERGIZER_TILES) & dots) or targets

        if self.wide_threats:
            killers = self._killer_tiles(view)
        else:
            killers = frozenset(g.tile for g in view.threats if g.on_playfield)
        threat = pathing.distance_field(killers) if killers else {}
        # A closing killer earns a heavier penalty at the same distance: the gap to
        # one is shutting, and to a receding ghost it is not.
        chasing = frozenset(
            g.tile for g in view.threats
            if g.on_playfield and g.name in self._threatening
        )
        pursuit = pathing.distance_field(chasing) if chasing else {}
        # How hard to pull towards the tunnel: 0 unless a closing, threatening killer
        # is within PURSUIT_RADIUS and the tunnel is within reach; more the closer it is.
        tunnel_pull = 0.0
        if self.tunnel_escape and chasing and not view.frightened and view.tile is not None:
            closing = [self._gaps.get(g.name) for g in view.threats
                       if g.on_playfield and g.name in self._threatening
                       and g.name in self._closing]
            gap = min((c for c in closing if c is not None), default=None)
            reach = pathing.directed_cost(_tunnel_field(), view.tile, view.heading)
            if (gap is not None and gap <= PURSUIT_RADIUS
                    and reach != pathing.UNREACHABLE and reach <= self.tunnel_reach):
                tunnel_pull = TUNNEL_WEIGHT * (PURSUIT_RADIUS + 1 - gap) / PURSUIT_RADIUS
        tunnel_field = _tunnel_field()
        if self.tunnel_race and self.tunnel_escape:
            tunnel_pull, tunnel_field = self._tunnel_escape_race(view, threat, tunnel_pull)

        # Dot-clearing routes pay to cross an uneaten energizer; the goals that
        # exist to *use* one do not. `escape` is exempt as well - eating a pellet
        # while running is the opposite of wasting it.
        toll = None
        if goal.kind in ("clear_region", "clear_half"):
            # Not `finish_level`: energizers are not dots, so they are never its
            # targets, and tolling them would leave four pellets uneaten and the
            # level permanently unfinished - the opposite of the point.
            saving = (view.energizers or frozenset()) - targets
            if saving:
                toll = {tile: ENERGIZER_TOLL for tile in saving}

        # Directed, because Pac-Man cannot reverse. The undirected field reports
        # distances he is unable to achieve: a dot one tile *behind* him reads as one
        # step away, draws the router towards it, and no legal move reaches it. In
        # live play that cost whole lives - `nearest` hit 1 three times in a single
        # life while the remaining-target count moved 17 to 16, Pac-Man orbiting the
        # same circuit a tile away from the same dots. Measured at that exact tile,
        # the undirected distance is 1 and the real cost is 21.
        field = pathing.directed_field(targets, toll)

        # Only `clear_region` needs the pull. The other three goals have a handful
        # of targets, or one, so distance-to-nearest already varies by direction.
        if goal.kind in ("clear_region", "clear_half"):
            core = self.region_core(targets)
        elif goal.kind == "finish_level":
            # Without this it had the exact flat-gradient fault `clear_region` had:
            # its targets span the board, so distance-to-nearest is ~0 everywhere.
            # Measured at 0.26 dots per decision, four times worse than any other
            # goal - it found the board and not the dots.
            core = self.dense_core(targets)
        else:
            core = None
        pull = pathing.directed_field({core}, toll) if core is not None else {}

        if (self.predict or self.predict_lookahead) and view.tile is not None:
            # Worst case only for killers already close; the model handles the rest.
            near_tiles = frozenset(
                tile for tile in killers
                if pathing.distance_to_nearest(pathing.distance_field({view.tile}), tile)
                <= NEAR_RANGE)
            near = pathing.distance_field(near_tiles) if near_tiles else {}
            mode = ghost_model.mode_at(view.level or 1, self._elapsed(view))
            speed = GHOST_SPEED[1 if (view.level or 1) <= 1 else 2]
        scored: list[tuple[float, Direction]] = []
        races: dict[str, list[float]] = {}
        traps: list[str] = []
        slacks: dict[str, float] = {}
        for move in moves:
            destination = maze.step(view.tile, move)
            if destination is None:
                continue
            # The state this move produces is (destination, move): arriving there
            # having moved `move`, from which `move.opposite` is then barred.
            cost: float = pathing.directed_cost(field, destination, move)
            if cost == pathing.UNREACHABLE:
                continue
            if toll:
                # Tolling the route is not enough on its own: a corridor is entered
                # as a whole, so a pellet at its far end is eaten before any
                # decision is taken on it. Charge for everything this move commits
                # to crossing.
                crossed = forced_run(view.tile, destination)
                if any(tile in toll for tile in crossed):
                    cost += ENERGIZER_TOLL
            if tunnel_pull:
                towards = pathing.directed_cost(tunnel_field, destination, move)
                if towards != pathing.UNREACHABLE:
                    cost += tunnel_pull * towards
            if pull:
                towards = pathing.directed_cost(pull, destination, move)
                if towards != pathing.UNREACHABLE:
                    cost += REGION_PULL * towards
            if threat:
                # Scored over the whole stretch this move commits to, not just the
                # tile it lands on. At gap 3 in a corridor every option carries the
                # same penalty and the choice is already irrelevant: the decision
                # that killed Pac-Man was entering the corridor, several decisions
                # earlier, when he still had somewhere else to go.
                committed = forced_run(view.tile, destination)
                danger = min(
                    (pathing.distance_to_nearest(threat, tile) for tile in committed
                     if pathing.distance_to_nearest(threat, tile)
                     != pathing.UNREACHABLE),
                    default=pathing.UNREACHABLE,
                )
                if danger == 0:
                    cost += DANGER_OCCUPIED
                else:
                    cost += max(self._ramp(threat, tile) for tile in committed)
                    if pursuit:
                        # Charged on top, so a ghost that is both near and chasing
                        # is worse than either alone, and a distant idle one is
                        # unchanged.
                        cost += (PLAN_DANGER_CLOSING - 1.0) * max(
                            self._ramp(pursuit, tile) for tile in committed
                        )
                    # And charge for the commitment itself. A long one-way corridor
                    # entered with a ghost behind cannot be aborted, however clear
                    # the corridor looks right now.
                    nearest = pathing.distance_to_nearest(threat, destination)
                    if nearest != pathing.UNREACHABLE and nearest <= COMMIT_GAP:
                        cost += COMMIT_WEIGHT * max(
                            0, len(committed) - COMMIT_FREE
                        )
                if self.race_check and self.predict_lookahead:
                    run = forced_run(view.tile, destination)
                    lost = self._race(threat, run, dots)
                    if lost is not None:
                        cost += RACE_PENALTY
                        races[move.name] = lost
                    else:
                        state = self._ghost_state(view)
                        state, hit = self._advance(state, view.tile, run, dots, mode, speed)
                        if hit or not self._clear_ahead(state, run, view.tile, dots, mode,
                                                        speed, PREDICT_DEPTH):
                            cost += TRAP_PENALTY
                            traps.append(move.name)
                elif self.race_check and self.predict:
                    run = forced_run(view.tile, destination)
                    lost = self._race(near, run, dots) if near else None
                    if lost is None:
                        state = self._ghost_state(view)
                        state, hit = self._advance(state, view.tile, run, dots, mode, speed)
                        if hit:
                            lost = ["predicted"]
                        elif not self._clear_ahead(state, run, view.tile, dots, mode,
                                                   speed, PREDICT_DEPTH):
                            cost += TRAP_PENALTY
                            traps.append(move.name)
                    if lost is not None:
                        cost += RACE_PENALTY
                        races[move.name] = lost
                elif self.race_check and self.graded:
                    run = forced_run(view.tile, destination)
                    arrive = _run_time(run, dots)
                    slack = min(
                        _slack(threat, run[-1], arrive),
                        self._best_slack(threat, run[-1], _heading_into(view.tile, run),
                                         arrive, dots, self.lookahead),
                    )
                    if slack < SLACK_SAFE:
                        cost += SLACK_WEIGHT * (SLACK_SAFE - slack)
                    if slack != float("inf"):
                        slacks[move.name] = round(slack, 2)
                elif self.race_check:
                    run = forced_run(view.tile, destination)
                    lost = self._race(threat, run, dots)
                    if lost is not None:
                        cost += RACE_PENALTY
                        races[move.name] = lost
                    elif self.lookahead and not self._escapes(
                            threat, run[-1], _heading_into(view.tile, run),
                            _run_time(run, dots), dots, self.lookahead):
                        cost += TRAP_PENALTY
                        traps.append(move.name)
            scored.append((cost, move))

        if self.escape_tunnel_abort and goal.kind == "escape":
            for name in races:
                destination = maze.step(view.tile, Direction[name])
                if destination is not None and any(
                        _in_tunnel(tile) for tile in forced_run(view.tile, destination)):
                    self._escape_blocked_until = view.frame + ESCAPE_BLOCK_FRAMES
                    break

        if not scored:
            self._last_route = {"targets": len(targets), "live_targets": 0,
                                "nearest": None, "cost": None, "stranded": True}
            return Instruction.of(moves[0])
        best = min(cost for cost, _ in scored)
        chosen = next(m for c, m in scored if c == best)
        # Live routing diagnostics for the decision record. The facts on a `Goal` are
        # frozen when the plan is made, so a record showing `distance: 4` for twenty
        # decisions is a snapshot repeated, not a measurement - which is exactly how
        # two wrong diagnoses of a scoreless life were reached. These are measured
        # now, at no extra cost, because `_route` has already computed them.
        self._last_route = {
            "live_targets": len(targets),
            # Directed, so this is a distance Pac-Man can actually travel. The
            # undirected version read 1 while the dot was unreachable behind him.
            "nearest": pathing.directed_cost(field, view.tile, view.heading),
            "cost": round(best, 1),
            "chosen": chosen.value,
            "tolled": bool(toll),
            "options": {m.value: round(c, 1) for c, m in scored},
            # Moves charged for losing the corridor race: [Pac-Man's time to the
            # far end, the nearest killer's], in tiles. Absent when the check is off.
            **({"race": races} if self.race_check and not self.graded else {}),
            # Moves whose own race is won but whose far end has no escapable onward
            # corridor within `lookahead`. Absent when the lookahead is off.
            **({"trap": traps} if (self.lookahead and not self.graded)
               or self.predict or self.predict_lookahead else {}),
            **({"mode": mode} if self.predict or self.predict_lookahead else {}),
            # Per-tile pull towards the tunnel this decision; 0 when not chased.
            **({"tunnel_pull": round(tunnel_pull, 2)} if self.tunnel_escape else {}),
            # The side being escaped to, when `tunnel_race` has committed to one.
            **({"tunnel_side": self._tunnel_side} if self.tunnel_race else {}),
            # Each move's slack in tiles (killers' time minus Pac-Man's, less the
            # margin), maximin over `lookahead` corridors. Absent when not graded.
            **({"slack": slacks} if self.graded else {}),
        }
        return Instruction.of(chosen)

    def only_trailing(self, view: GameView, radius: int) -> bool:
        """Whether every threatening killer within ``radius`` is merely trailing.

        Trailing means outside `HOLDING_GAP`, no closer than at any of its last
        `TREND_WINDOW` decisions, and nearer the tile behind Pac-Man than Pac-Man
        himself - following, not converging. In the bottom-left trap Blinky held a
        gap of 6-7 for nine decisions before the escape began; "closing" was set
        only on the ticks from 7 back to 6. False when nothing qualifies, so the
        caller's other escape conditions still decide.
        """
        if view.tile is None or view.heading is Direction.NONE:
            return False
        behind = maze.step(view.tile, view.heading.opposite)
        if behind is None:
            return False
        from_behind = pathing.distance_field({behind})
        relevant = [g for g in view.threats if g.on_playfield and g.tile is not None
                    and g.name in self._threatening
                    and self._gaps.get(g.name, pathing.UNREACHABLE) <= radius]
        if not relevant:
            return False
        for g in relevant:
            gap = self._gaps[g.name]
            earlier = list(self._history.get(g.name, ()))[:-1]
            if gap <= HOLDING_GAP or not earlier or gap < min(earlier):
                return False
            if pathing.distance_to_nearest(from_behind, g.tile) >= gap:
                return False
        return True

    def _tunnel_escape_race(self, view: GameView, threat: dict,
                            fresh: float) -> tuple[float, dict]:
        """The pull and the field it is measured on, under `tunnel_race`.

        ``fresh`` is this decision's ordinary pull: non-zero only while a closing,
        threatening killer is within `PURSUIT_RADIUS` and the tunnel within reach.
        A fresh pull starts an escape only towards a side whose entrance Pac-Man
        reaches before every killer (`_lost`, the race check's own test); an escape
        already under way keeps its side and at least its starting pull, so a pull
        is not dropped halfway because the pursuer's gap briefly opened. It ends when
        Pac-Man is in the tunnel, the side is out of reach, the race to its entrance
        is lost, or a frightened window opens.
        """
        if view.frightened or view.tile is None:
            self._tunnel_side = None
            return 0.0, _tunnel_field()
        reach = {side: pathing.directed_cost(_side_field(side), view.tile, view.heading)
                 for side in TUNNEL_SIDES}

        def open_(side: str) -> bool:
            # Only the side reached first: the tunnel wraps, so the way to the far
            # side can run through the near one - past whatever is guarding it.
            r = reach[side]
            return (r != pathing.UNREACHABLE and 0 < r <= self.tunnel_reach
                    and r <= min(reach.values())
                    and _lost(threat, TUNNEL_SIDES[side][1], r) is None)

        side = self._tunnel_side
        if side is not None and not open_(side):
            side = None
        if side is None and fresh > 0:
            winnable = [s for s in TUNNEL_SIDES if open_(s)]
            if winnable:
                side = min(winnable, key=lambda s: (reach[s], s))
                self._tunnel_hold = fresh
        self._tunnel_side = side
        if side is None:
            return 0.0, _tunnel_field()
        self._tunnel_hold = max(self._tunnel_hold, fresh)
        return self._tunnel_hold, _side_field(side)

    @staticmethod
    def _race(threat: dict, run: list[Tile], dots: frozenset) -> list[float] | None:
        """Whether a killer reaches the far end of ``run`` no later than Pac-Man.

        ``run`` is the corridor a move commits to, ending at the next decision point
        (`forced_run`). Pac-Man's time is its length plus a drag for every dot he
        has to eat on the way; the killer's is its breadth-first distance to that
        end, undirected on purpose - as with the threat field, assuming a ghost
        cannot turn round would make it look further away than is safe. Returns
        [pac, ghost] when the race is lost, else None.
        """
        if not run or not threat:
            return None
        return _lost(threat, run[-1], _run_time(run, dots))

    # -- the threat set ---------------------------------------------------------

    def _watch_window(self, view: GameView) -> None:
        """Which ghosts were eaten this frightened window: seen on the board, then in
        the house. An eaten ghost comes back out normal while the flag is still set."""
        if not view.frightened:
            self._window_seen.clear()
            self._window_eaten.clear()
            return
        for g in view.ghosts:
            if g.on_playfield:
                self._window_seen.add(g.name)
            elif g.tile is not None and g.name in self._window_seen:
                self._window_eaten.add(g.name)

    def _killer_tiles(self, view: GameView) -> frozenset[Tile]:
        """Tiles a lethal ghost is on, or will come out at.

        Outside a frightened window: every ghost on the board, plus `DOOR_TILES` while
        any is in the house. Inside one: only ghosts already eaten and back out (or the
        door, while they are still in) - unless the window is flashing, when it ends
        within seconds and every ghost counts again.
        """
        flashing = self._mode(view)[1]
        if not view.frightened or flashing:
            lethal = [g for g in view.ghosts if g.tile is not None]
        else:
            lethal = [g for g in view.ghosts
                      if g.tile is not None and g.name in self._window_eaten]
        tiles = {g.tile for g in lethal if g.on_playfield}
        if any(not g.on_playfield for g in lethal):
            tiles |= DOOR_TILES
        return frozenset(tiles)

    # -- the predicted-ghost race ---------------------------------------------

    def _track(self, view: GameView) -> None:
        """Ghost headings and time into the life, updated every decision."""
        key = (view.lives, view.level)
        if key != self._life_key:
            self._life_key, self._life_start, self._fright_frames = key, view.frame, 0
            self._ghost_track = {}
        if view.frightened and self._seen_frame is not None:
            self._fright_frames += max(0, view.frame - self._seen_frame)
        self._seen_frame = view.frame
        for g in view.ghosts:
            if not g.on_playfield:
                self._ghost_track.pop(g.name, None)
                continue
            prev = self._ghost_track.get(g.name)
            heading = prev[1] if prev else None
            if prev and prev[0] != g.tile:
                path = pathing.path_to_nearest(prev[0], {g.tile})
                if len(path) >= 2:
                    heading = _heading_into(path[-2], [path[-1]])
            self._ghost_track[g.name] = (g.tile, heading)

    def _elapsed(self, view: GameView) -> int:
        return max(0, view.frame - self._life_start - self._fright_frames)

    def scatter_left(self, view: GameView) -> int:
        """Frames (ours) left in the current scatter phase; 0 in chase or a window.

        The clock is `_elapsed` - from the life's first decision, frightened time
        excluded, as the arcade pauses the schedule - against `ghost_model.SCHEDULE`,
        which fits recorded ghost turns 94% of the time.
        """
        if view.frightened:
            return 0
        elapsed = self._elapsed(view)
        t = 0
        for i, length in enumerate(ghost_model.SCHEDULE[1 if (view.level or 1) <= 1 else 2]):
            t += length
            if elapsed < t:
                return t - elapsed if i % 2 == 0 else 0
        return 0

    def _ghost_state(self, view: GameView) -> dict:
        """Each live killer as [tile, heading, progress] for a rollout."""
        state = {}
        for g in view.threats:
            if g.on_playfield and g.name in ghost_model.CORNER:
                tile, heading = self._ghost_track.get(g.name, (g.tile, None))
                state[g.name] = [g.tile, heading if tile == g.tile else None, 0.0]
        return state

    @staticmethod
    def _advance(state: dict, origin: Tile, run: list[Tile], dots: frozenset,
                 mode: str, speed: float) -> tuple[dict, bool]:
        """Walk Pac-Man along ``run`` and the ghosts alongside him; True if one meets
        him - same tile, adjacent, or swapping tiles through each other."""
        state = {name: list(v) for name, v in state.items()}
        prev = origin
        for tile in run:
            heading = _heading_into(prev, [tile])
            dt = 1.0 + (DOT_DRAG if tile in dots else 0.0)
            positions = {name: v[0] for name, v in state.items()}
            for name, ghost in state.items():
                factor = TUNNEL_FACTOR if _in_tunnel(ghost[0]) else 1.0
                ghost[2] += speed * factor * dt
                while ghost[2] >= 1.0:
                    ghost[2] -= 1.0
                    goal = ghost_model.target(name, mode, positions, tile, heading)
                    d = ghost_model.choose(ghost[0], ghost[1], goal)
                    if d is None:
                        break
                    was = ghost[0]
                    ghost[0], ghost[1] = maze.step(was, d), d
                    positions[name] = ghost[0]
                    if ghost[0] == prev and was == tile:
                        return state, True                 # passed through each other
                if abs(ghost[0][0] - tile[0]) + abs(ghost[0][1] - tile[1]) <= 1:
                    return state, True
            prev = tile
        return state, False

    @classmethod
    def _clear_ahead(cls, state: dict, run: list[Tile], origin: Tile, dots: frozenset,
                     mode: str, speed: float, depth: int) -> bool:
        """Whether some continuation of ``depth`` onward corridors from the end of
        ``run`` avoids every predicted ghost."""
        if depth <= 0 or not state:
            return True
        end, heading = run[-1], _heading_into(origin, run)
        for move in maze.legal_moves(end, heading):
            nxt = maze.step(end, move)
            if nxt is None:
                continue
            onward = forced_run(end, nxt)
            after, hit = cls._advance(state, end, onward, dots, mode, speed)
            if not hit and cls._clear_ahead(after, onward, end, dots, mode, speed, depth - 1):
                return True
        return False

    @classmethod
    def _best_slack(cls, threat: dict, tile: Tile, heading: Direction, elapsed: float,
                    dots: frozenset, depth: int) -> float:
        """The best worst-case slack from ``tile`` over ``depth`` onward corridors:
        over the routes out, maximise the smallest slack met along each. Infinite at
        depth 0 (no further constraint); minus infinity if there is no way on."""
        if depth <= 0 or not threat:
            return float("inf")
        best = float("-inf")
        for move in maze.legal_moves(tile, heading):
            nxt = maze.step(tile, move)
            if nxt is None:
                continue
            run = forced_run(tile, nxt)
            arrive = elapsed + _run_time(run, dots)
            here = _slack(threat, run[-1], arrive)
            if here <= best:
                continue                                 # cannot beat the best route
            onward = cls._best_slack(threat, run[-1], _heading_into(tile, run),
                                     arrive, dots, depth - 1)
            best = max(best, min(here, onward))
        return best

    @classmethod
    def _escapes(cls, threat: dict, tile: Tile, heading: Direction, elapsed: float,
                 dots: frozenset, depth: int) -> bool:
        """Whether Pac-Man, arriving at ``tile`` after ``elapsed`` tiles of travel,
        has an onward corridor that wins its race and is itself escapable, down to
        ``depth`` corridors.

        The ghosts' distance field is held fixed while Pac-Man's time accumulates,
        which is the same conservative approximation the one-step race makes: a
        killer's breadth-first distance is the soonest it could be anywhere.
        """
        if depth <= 0:
            return True
        for move in maze.legal_moves(tile, heading):
            nxt = maze.step(tile, move)
            if nxt is None:
                continue
            run = forced_run(tile, nxt)
            arrive = elapsed + _run_time(run, dots)
            if _lost(threat, run[-1], arrive) is None and cls._escapes(
                    threat, run[-1], _heading_into(tile, run), arrive, dots, depth - 1):
                return True
        return False
