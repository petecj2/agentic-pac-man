"""`code-planner`: the control for `jev-planner`.

`jev-planner` scored 3,810 on its first game, roughly double the best previous
LLM-driven run. But its routing and danger penalty are `ghost-aware`'s, so some
unknown share of that is `ghost-aware` being good at Pac-Man rather than Jev being
good at choosing plans. Without a control, 3,810 is unattributable - and this project
has twice nearly let a hybrid blur exactly that, with the examples prompt quietly
carrying `ghost-aware`'s moves and the composite weights encoding its ordering.

So this agent is `jev-planner` **with the model removed and nothing else changed.**
It subclasses it, inherits the candidate construction, the exact facts, the replan
triggers, the latched flash and the routing, and overrides only the one method that
chooses between goals. The two differ by a single function by construction, which is
the only way to make the comparison mean anything.

The rule
--------
A deliberate attempt at a *good* fixed rule rather than a strawman - a control that
loses because it is stupid proves nothing. It uses the same facts Jev is shown and
follows the priority order the planner's own question describes:

1. **Hunt** whenever edible ghosts are catchable. 200-1600 points against a dot's 10.
2. **Escape** when a killer is close and nothing else is urgent.
3. **Energizer** in proportion to how close the nearest killer is - the judgement
   `ghost-aware` explicitly declines to make, filed under "deliberately left out".
4. **Clear a region**, by dots per step, penalised by the measured occupancy that
   region reaches once committed.

What a result would mean
------------------------
If `jev-planner` beats this, the model's goal choices are worth something. If they
tie, the gain was planning and commitment, not the model - which would still be a
real finding, just a different one. If this *wins*, Jev's choices are actively worse
than arithmetic, which the confidence figures (0.28 on the plan call) would not make
surprising.
"""

from __future__ import annotations

from ..game.state import GameView
from .jev_planner import CANDIDATE_KINDS, FINISH_DOTS, Goal, JevPlannerAgent

#: Steps within which a killer makes escaping worth considering. Matches
#: `ghost-aware`'s DANGER_RADIUS in spirit but applies to whole plans, not tiles,
#: so it is looser - a plan commits for seconds, not for one move.
ESCAPE_RADIUS = 6

#: Weights for the region rule. Dots per step is the base; the committed-occupancy
#: penalty is what makes this rule use the measured priors rather than ignore them.
#: Untuned - chosen to express the ordering, not fitted to any score.
OCCUPANCY_PENALTY = 2.0
ENERGIZER_URGENCY = 8.0

#: What each ghost still in the house costs an energizer's value, as a fraction.
#:
#: The control has to use the same facts as the treatment or it stops being a
#: control. At level 1 inky leaves after 30 dots and clyde after 60, so a pellet
#: taken early turns one ghost edible instead of four - observed at 40-55 dots
#: across four games, buying exactly one ghost each time. At 0.25 a pellet with two
#: ghosts housed is worth half of one with none.
HOUSED_GHOST_DISCOUNT = 0.25

#: How much of a goal's value survives a route that runs close to a live ghost.
#:
#: Eight of thirty deaths over ten games happened in transit, mostly to a far
#: energizer across a busy half of the board. The control has to weigh the journey
#: for the same reason the treatment does.
ROUTE_RISK_RADIUS = 6

#: Weight on `share_of_remaining_dots` when ranking regions, against the occupancy
#: discount. The treatment is given the fact and asked to judge; the control needs
#: an explicit coefficient, and this one is deliberately large enough to stop it
#: refusing a busy quadrant that holds most of what is left.
SHARE_WEIGHT = 3.0

#: Value of clearing the board, which restarts it full. Above every region's
#: density so that `finish_level`, when offered at all, wins.
FINISH_VALUE = 400.0

#: With `endgame_energizers`: once `finish_level` is offered, an energizer within
#: `ENDGAME_ENERGIZER_REACH` steps is worth this less its distance - just above
#: `FINISH_VALUE`, below `escape` and `hunt` - provided no window is open and at most
#: `ENDGAME_MAX_HOUSED` ghosts are in the house. Over 100 `code-planner-tactics` games the endgame began with 1-4
#: energizers still on the board every time (0 never), 46 of 62 `finish_level`
#: deaths came with one still there, and 41 of 67 endgame deaths had at most one
#: decision's warning - too late to fetch one in reaction, so they are spent while the
#: board is calm. Untuned, chosen to express the ordering.
ENDGAME_ENERGIZER_VALUE = 450.0
ENDGAME_ENERGIZER_REACH = 15
#: At most this many ghosts in the house, so a window still frightens two. In the
#: endgame all four were on the board for only 30 of 138 `finish_level` decisions -
#: usually ghosts eaten in an earlier window, on their way back out - and requiring
#: none housed left the rule firing about as often as the control's accidents.
ENDGAME_MAX_HOUSED = 2

#: With `scatter_timing`: the screen quadrant whose clearing is timed to scatter, the
#: factor on its value while a scatter phase has at least `SCATTER_MIN_FRAMES` (ours)
#: left. Over 200 ranking games with ghost tiles, outside frightened windows, Pac-Man
#: died 0.86 times per 100 decisions in the top-right during scatter against 1.41
#: during chase, yet spent 81% of his top-right decisions in chase. The top-left is
#: excluded: it holds two ghosts' scatter corners and read 1.75 against 2.12. Untuned.
#: With `threat_energizer`: under a threat (`threatened_now`), an energizer within this
#: many steps is worth `THREAT_ENERGIZER_VALUE` less its distance - above `escape`
#: (500 less the pressure). In 200 exploration games, a random energizer picked under
#: threat on the board returned +226 net over 300 frames [-16, +424] with 1 death in
#: 20, against -237 and 29% for the ranking's choices there. Untuned.
THREAT_ENERGIZER_VALUE = 520.0
THREAT_ENERGIZER_REACH = 12

SCATTER_REGION = "top-right"
SCATTER_BONUS = 2.0
SCATTER_MIN_FRAMES = 150


def _route_factor(facts: dict) -> float:
    """How much of a goal's value survives the trip to it.

    `route_danger` is the closest the shortest path comes to a live ghost, and -1
    means no killer is on the playfield at all - which is the safest case, not the
    most dangerous, so it must not be read as "zero steps away".
    """
    risk = facts.get("route_danger", -1)
    if risk is None or risk < 0 or risk >= ROUTE_RISK_RADIUS:
        return 1.0
    return max(0.1, risk / ROUTE_RISK_RADIUS)


def _percent(value: str) -> float:
    """Parse the "34%" facts back to a fraction; unknown priors count as neutral."""
    if not isinstance(value, str) or not value.endswith("%"):
        return 0.5
    try:
        return float(value[:-1]) / 100.0
    except ValueError:
        return 0.5


class CodePlannerAgent(JevPlannerAgent):
    """`jev-planner` with the goal choice made by a rule instead of a model."""

    def __init__(self, seed: int = 1337, name: str = "code-planner", **kwargs) -> None:
        # A null client, so construction needs no API key and a stray call would
        # fail loudly rather than quietly reaching the network.
        class _NoClient:
            model = "none"

            def ask(self, state, questions):  # pragma: no cover - must never run
                raise AssertionError("code-planner must not call a model")

        kwargs.setdefault("client", _NoClient())
        # Blocking on purpose. `jev-planner` runs its plan requests on a thread
        # because a ~200 ms round trip would otherwise stall the executor; this
        # one's "request" is local arithmetic in microseconds. Threading it would
        # add a one-decision adoption lag to the control and nothing else, which
        # is noise in the comparison rather than a fairer version of it.
        kwargs.setdefault("blocking", True)
        super().__init__(seed=seed, name=name, **kwargs)
        # A label for the menu record, set here so the class overrides nothing but
        # the choice (see test_only_the_choice_is_overridden).
        self.chooser = "ranking"

    def _choose(self, view: GameView, goals: list[Goal]) -> Goal:
        """Rank by the priority the planner's question describes.

        With `explore_rate`, a plan is instead drawn at random with that probability:
        a goal kind uniformly from those on the menu, then a goal of that kind - so
        the four energizers do not crowd out everything else - and the chosen goal's
        probability under the whole policy is logged for off-policy estimates.
        Candidate goals (`CANDIDATE_KINDS`) are on the menu only for that draw.
        """
        best: tuple[float, Goal] | None = None
        self._last_values = {}
        self._last_choice_p = 1.0
        self._last_explored = False
        eligible = [g for g in goals if g.kind not in CANDIDATE_KINDS] or goals
        for goal in eligible:
            value = self._value(view, goal)
            self._last_values[goal.name] = round(value, 3)
            if best is None or value > best[0]:
                best = (value, goal)
        chosen = best[1] if best else goals[0]
        self._last_risks = {}
        if self.death_model is not None:
            # Keep the ranking's pick unless another option on the menu - candidates
            # included - is predicted at least `safety_margin` less likely to end in
            # death within the model's horizon (AGENT-LADDER 9.11, step 4).
            state = self.plan_state(view)
            self._last_risks = {g.name: round(self.death_model.risk(g.kind, g.facts, state), 4)
                                for g in goals}
            safest = min(goals, key=lambda g: (self._last_risks[g.name], g.name))
            if self._last_risks[chosen.name] - self._last_risks[safest.name] >= self.safety_margin:
                chosen = safest
        if self.explore_rate:
            by_kind: dict[str, list[Goal]] = {}
            for goal in goals:
                by_kind.setdefault(goal.kind, []).append(goal)
            kinds = sorted(by_kind)
            if self._explore_rng.random() < self.explore_rate:
                kind = self._explore_rng.choice(kinds)
                chosen = self._explore_rng.choice(by_kind[kind])
                self._last_explored = True
            drawn = self.explore_rate / (len(kinds) * len(by_kind[chosen.kind]))
            ranked = (1.0 - self.explore_rate) if chosen is best[1] else 0.0
            self._last_choice_p = round(ranked + drawn, 6)
        self.goal_kinds[chosen.kind] += 1
        # No confidence to record, but keeping the list aligned with `plans` means
        # the two agents' records stay comparable.
        self.confidence.append(1.0)
        return chosen

    def _value(self, view: GameView, goal: Goal) -> float:
        facts = goal.facts
        if goal.kind == "hunt":
            distance = facts.get("distance", -1)
            # Always worth it while reachable; nearer is better.
            return 1000.0 - max(distance, 0) if distance >= 0 else -1.0

        if goal.kind == "escape":
            pressure = facts.get("ghost_distance", -1)
            if self.escape_same_ghost:
                gaps = [self._gaps[name] for name in facts.get("ghosts_threatening") or ()
                        if name in self._gaps]
                pressure = min(gaps) if gaps else -1
            if pressure < 0 or pressure > ESCAPE_RADIUS:
                return -1.0
            # Only worth it if something is actually near or gaining. Escape used
            # to be a sink: 215 decisions over ten games, five deaths, and two games
            # that ended in it with dots still on the board.
            if not facts.get("ghosts_threatening"):
                return -1.0
            if self.escape_tunnel_abort and view.frame < self._escape_blocked_until:
                return -1.0
            if self.escape_ignores_trailing and self.only_trailing(view, ESCAPE_RADIUS):
                return -1.0
            return 500.0 - pressure

        if goal.kind == "finish_level":
            # A cleared board restarts full, so finishing outranks any single
            # quadrant on it. Offered only when it is plausibly in reach.
            return FINISH_VALUE - max(facts.get("distance", 0), 0)

        if goal.kind == "energizer":
            distance = facts.get("distance", -1)
            ghost = facts.get("ghost_distance", -1)
            if distance < 0:
                return -1.0
            if (self.threat_energizer and not view.frightened and self.threatened_now()
                    and distance <= THREAT_ENERGIZER_REACH):
                return (THREAT_ENERGIZER_VALUE - distance) * _route_factor(facts)
            if (self.endgame_energizers and not view.frightened
                    and 0 < len(view.dots or ()) <= FINISH_DOTS
                    and int(facts.get("ghosts_housed", 0)) <= ENDGAME_MAX_HOUSED
                    and distance <= ENDGAME_ENERGIZER_REACH):
                return (ENDGAME_ENERGIZER_VALUE - distance) * _route_factor(facts)
            # Valuable in proportion to how close trouble is, and discounted by how
            # far the energizer is. A pellet eaten while safe is 50 points wasted.
            urgency = 0.0 if ghost < 0 else max(0.0, ESCAPE_RADIUS * 2 - ghost)
            # ...and by how much of the window is still locked in the house. A
            # housed ghost cannot be eaten or chased, so it is a share of the
            # window thrown away.
            housed = int(facts.get("ghosts_housed", 0))
            share = max(0.0, 1.0 - HOUSED_GHOST_DISCOUNT * housed)
            value = ENERGIZER_URGENCY * urgency * share - distance
            return value * _route_factor(facts)

        # clear_region: dots per step, penalised by what the region becomes once
        # committed to. The occupancy prior is a floor, not a forecast - see
        # jev_planner's _occupancy_committed - so this is a mild discount, not a
        # veto, and it is now weighed against how much of the board is in there.
        dots = float(facts.get("dots", 0))
        distance = float(facts.get("distance", 0))
        committed = _percent(facts.get("ghosts_if_committed", "50%"))
        share = _percent(facts.get("share_of_remaining_dots", "25%"))
        density = dots / (distance + 1.0)
        occupancy = 1.0 - OCCUPANCY_PENALTY * committed * 0.5
        # A quadrant holding most of what is left has to be entered eventually, and
        # the prior alone made the two top ones the plan 1.7% of the time while they
        # held 110 of 239 dots.
        value = density * occupancy * (1.0 + SHARE_WEIGHT * share)
        if (self.scatter_timing and facts.get("region") == SCATTER_REGION
                and self.scatter_left(view) >= SCATTER_MIN_FRAMES):
            value *= SCATTER_BONUS
        return value * _route_factor(facts)
