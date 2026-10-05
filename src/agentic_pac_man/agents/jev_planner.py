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
import threading
from dataclasses import dataclass
from pathlib import Path

from .. import config as _config  # noqa: F401  (side effect: loads .env)
from ..game import maze, pathing
from ..game.memory_map import GameMode
from ..game.state import GameView
from ..mame.protocol import Direction
from .base import Instruction
from .ghost_aware import DANGER_OCCUPIED, DANGER_RADIUS, DANGER_WEIGHT
from .jev import JevClient, jev_state

Tile = tuple[int, int]

PLANNER_FILE = Path(__file__).resolve().parents[3] / "prompts" / "jev-planner.json"
OCCUPANCY_FILE = (
    Path(__file__).resolve().parents[3] / "samples" / "ghost-occupancy.json"
)

#: Quadrants in **raw** maze coordinates, matching how the occupancy data was
#: measured. Not the screen-flipped frame the text models are shown.
REGIONS = ("top-l", "top-r", "bot-l", "bot-r")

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

#: Attempts allowed at the opening plan. The play loop calls `prime` on every
#: pre-play frame and there are ~460 of them, so a request that fails would
#: otherwise retry hundreds of times during one coin-up. Pre-play is free time, so a
#: couple of retries is worth having; unbounded is not. After this the blocking
#: first decision covers it.
PRIME_ATTEMPTS = 3


def region_of(tile: Tile) -> str:
    col, row = tile
    return ("top" if row < 16 else "bot") + "-" + ("l" if col < 14 else "r")


def phase_of(dots_left: int | None) -> str:
    if dots_left is None:
        return "early"
    return "early" if dots_left > 180 else "mid" if dots_left > 90 else "late"


def load_planner(path: Path = PLANNER_FILE) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    for field in ("instructions", "criteria_templates"):
        if not doc.get(field):
            raise ValueError(f"{path} is missing {field}")
    for kind in ("clear_region", "energizer", "hunt", "escape"):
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

    def achieved(self, view: GameView, flashing: bool | None = None) -> bool:
        """Whether this goal has stopped being a thing to pursue.

        ``flashing`` is passed in latched rather than read from the view, so a
        hunting goal is not abandoned and resumed on every flicker.
        """
        if self.kind == "clear_region":
            dots = view.dots or frozenset()
            return len(self.targets & dots) < REGION_FLOOR
        if self.kind == "energizer":
            return not (self.targets & (view.energizers or frozenset()))
        if self.kind == "hunt":
            flash = view.frightened_flashing if flashing is None else flashing
            return not view.frightened or flash
        return False  # escape is never "achieved"; it times out or is replaced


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
    ) -> None:
        self.name = name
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

        by_region: dict[str, set[Tile]] = {r: set() for r in REGIONS}
        for tile in dots:
            by_region[region_of(tile)].add(tile)

        for region, tiles in by_region.items():
            if len(tiles) < REGION_FLOOR:
                continue
            distance = self._distance(view, tiles)
            goals.append(Goal(
                name=f"clear_{region}", kind="clear_region",
                targets=frozenset(tiles),
                facts={
                    "region": region, "dots": len(tiles), "distance": distance,
                    "ghosts_now": self._occupancy_now(phase, region),
                    "ghosts_if_committed": self._occupancy_committed(phase, region),
                    "deaths": self.deaths.get(region, 0),
                },
            ))

        killers = frozenset(g.tile for g in view.threats if g.on_playfield)
        nearest_killer = self._distance(view, killers) if killers else -1

        for tile in sorted(energizers):
            goals.append(Goal(
                name=f"energizer_{tile[0]}_{tile[1]}", kind="energizer",
                targets=frozenset({tile}),
                facts={"tile": list(tile), "distance": self._distance(view, {tile}),
                       "ghost_distance": nearest_killer},
            ))

        prey = frozenset(g.tile for g in view.prey if g.on_playfield)
        if view.frightened and not flashing and prey:
            goals.append(Goal(
                name="hunt", kind="hunt", targets=prey,
                facts={"distance": self._distance(view, prey)},
            ))

        if killers:
            # Open ground plus the tunnel row, which ghosts traverse slowly.
            tunnel = frozenset(
                t for t in maze.all_open_tiles() if t[1] == maze.TUNNEL_ROW
            )
            goals.append(Goal(
                name="escape", kind="escape", targets=tunnel,
                facts={"ghost_distance": nearest_killer},
            ))
        return goals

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

    def _replan_reason(self, view: GameView) -> str | None:
        mode = self._mode(view)
        if self.goal is None:
            return "no_goal"
        if mode != self._last_mode:
            return "mode_changed"
        if self.goal.achieved(view, flashing=mode[1]):
            return "achieved"
        if view.frame - self._goal_frame > MAX_GOAL_FRAMES:
            return "stale"
        return None

    def _choose(self, view: GameView, goals: list[Goal]) -> Goal:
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
            self.prime(view)
            return Instruction.HOLD

        moves = view.legal_moves
        if not moves:
            return Instruction.HOLD

        self.decisions += 1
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
        if lag > PLAN_MAX_AGE_FRAMES or mode != self._mode(view):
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
            self._work(view, goals, frame, mode)
            self._adopt_pending(view)
            return
        threading.Thread(
            target=self._work, args=(view, goals, frame, mode), daemon=True
        ).start()

    def _work(self, view: GameView, goals: list[Goal], frame: int,
              mode: tuple[bool, bool]) -> None:
        """Runs off the executor's thread. Must never raise into it."""
        try:
            chosen = self._choose(view, goals)
        except Exception:
            self.errors += 1
            self.plan_failures += 1
            chosen = None
        finally:
            with self._lock:
                self._inflight = False
        if chosen is not None:
            with self._lock:
                self._pending = (chosen, frame, mode)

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

    def _route(self, view: GameView, moves: list[Direction], goal: Goal):
        """`ghost-aware`'s scoring, aimed at the goal rather than the nearest dot.

        The danger constants are imported rather than restated so there is one
        definition of what proximity to a killer costs.
        """
        targets = goal.targets
        if goal.kind == "clear_region":
            targets = frozenset(targets & (view.dots or frozenset())) or targets
        elif goal.kind == "hunt":
            live = frozenset(g.tile for g in view.prey if g.on_playfield)
            targets = live or targets

        field = pathing.distance_field(targets)
        killers = frozenset(g.tile for g in view.threats if g.on_playfield)
        threat = pathing.distance_field(killers) if killers else {}

        scored: list[tuple[int, Direction]] = []
        for move in moves:
            destination = maze.step(view.tile, move)
            if destination is None:
                continue
            cost = pathing.distance_to_nearest(field, destination)
            if cost == pathing.UNREACHABLE:
                continue
            if threat:
                danger = pathing.distance_to_nearest(threat, destination)
                if danger == 0:
                    cost += DANGER_OCCUPIED
                elif danger != pathing.UNREACHABLE and danger < DANGER_RADIUS:
                    cost += DANGER_WEIGHT * (DANGER_RADIUS - danger)
            scored.append((cost, move))

        if not scored:
            return Instruction.of(moves[0])
        best = min(cost for cost, _ in scored)
        return Instruction.of(next(m for c, m in scored if c == best))
