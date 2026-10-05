"""`code-planner`, the control for `jev-planner`.

The control is only worth anything if it differs from the treatment by exactly one
function. These tests pin that, and check the rule is a fair opponent rather than a
strawman.
"""

from __future__ import annotations

import pytest

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.base import Instruction
from agentic_pac_man.agents.code_planner import (
    ESCAPE_RADIUS,
    CodePlannerAgent,
    _percent,
)
from agentic_pac_man.agents.jev_planner import Goal, JevPlannerAgent
from agentic_pac_man.game import maze
from agentic_pac_man.game.ghosts import Ghost
from agentic_pac_man.game.maze import Direction
from agentic_pac_man.game.memory_map import GameMode
from agentic_pac_man.game.state import GameView

ALL_DOTS = frozenset(maze.all_open_tiles())


def make_view(tile=(9, 24), frightened=False, flashing=False,
              ghosts=(("blinky", (14, 12)),), mode=GameMode.PLAYING, frame=1000):
    return GameView(
        frame=frame, heading=Direction.RIGHT, pixel=(136, 196), tile=tile, score=0,
        lives=3, level=1, mode=mode,
        ghosts=tuple(Ghost(name=n, tile=t, pixel=(0, 0)) for n, t in ghosts),
        frightened=frightened, frightened_flashing=flashing,
        dots=ALL_DOTS, energizers=frozenset(maze.ENERGIZER_TILES), raw={},
    )


def agent():
    return CodePlannerAgent(occupancy={}, deaths={})


def goal(kind, **facts):
    return Goal(name=f"{kind}_x", kind=kind, targets=frozenset({(1, 4)}), facts=facts)


# -- it must differ from the treatment by exactly one function ---------------


def test_it_subclasses_the_treatment():
    assert issubclass(CodePlannerAgent, JevPlannerAgent)


def test_only_the_choice_is_overridden():
    """Candidates, facts, triggers, latch and routing must be inherited, or the two
    agents differ in more than the thing under test."""
    overridden = {
        name for name in vars(CodePlannerAgent)
        if not name.startswith("__")
    }
    assert overridden <= {"_choose", "_value", "__init__"}, (
        f"control diverges from the treatment in {overridden}"
    )


def test_it_never_reaches_the_network():
    a = agent()
    with pytest.raises(AssertionError, match="must not call a model"):
        a.client.ask({}, {})


def test_it_builds_without_an_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert CodePlannerAgent(occupancy={}, deaths={}).model == "none"


# -- the rule follows the priority the question describes --------------------


def test_hunting_outranks_everything_while_reachable():
    a = agent()
    chosen = a._choose(make_view(frightened=True), [
        goal("clear_region", dots=70, distance=2, ghosts_if_committed="10%"),
        goal("energizer", distance=3, ghost_distance=2),
        goal("hunt", distance=5),
    ])
    assert chosen.kind == "hunt", "200-1600 points against a dot's 10"


def test_escape_is_only_chosen_when_a_killer_is_close():
    a = agent()
    far = a._choose(make_view(), [
        goal("clear_region", dots=40, distance=3, ghosts_if_committed="20%"),
        goal("escape", ghost_distance=ESCAPE_RADIUS + 5),
    ])
    assert far.kind == "clear_region", "running from nothing wins nothing"


def test_an_energizer_beats_dots_when_trouble_is_close():
    """The judgement ghost-aware explicitly declines to make."""
    a = agent()
    chosen = a._choose(make_view(), [
        goal("clear_region", dots=70, distance=1, ghosts_if_committed="10%"),
        goal("energizer", distance=4, ghost_distance=2),
    ])
    assert chosen.kind == "energizer"


def test_an_energizer_loses_to_dots_when_nothing_is_near():
    """A pellet eaten while safe is 50 points and a wasted window."""
    a = agent()
    chosen = a._choose(make_view(), [
        goal("clear_region", dots=70, distance=1, ghosts_if_committed="10%"),
        goal("energizer", distance=4, ghost_distance=25),
    ])
    assert chosen.kind == "clear_region"


def test_regions_are_ranked_by_dots_per_step():
    a = agent()
    chosen = a._choose(make_view(), [
        goal("clear_region", dots=70, distance=20, ghosts_if_committed="20%"),
        goal("clear_region", dots=50, distance=1, ghosts_if_committed="20%"),
    ])
    assert chosen.facts["dots"] == 50, "nearer and nearly as full wins"


def test_the_committed_occupancy_prior_is_actually_used():
    """Otherwise the control ignores information the treatment is given, which
    would make it an unfair comparison."""
    a = agent()
    chosen = a._choose(make_view(), [
        goal("clear_region", dots=50, distance=2, ghosts_if_committed="80%"),
        goal("clear_region", dots=45, distance=2, ghosts_if_committed="10%"),
    ])
    assert chosen.facts["dots"] == 45, "the busier region should be discounted"


def test_an_unknown_prior_is_treated_as_neutral():
    assert _percent("unknown") == 0.5
    assert _percent("34%") == pytest.approx(0.34)
    assert _percent(None) == 0.5


# -- it still plays ----------------------------------------------------------


def test_it_commits_like_the_treatment():
    a = agent()
    view = make_view()
    for _ in range(5):
        a.decide(view)
    assert a.plans == 1, "one plan, five junctions - inherited behaviour"


def test_it_picks_a_legal_move():
    a = agent()
    view = make_view()
    assert a.decide(view).direction in view.legal_moves


def test_it_primes_before_play_like_the_treatment():
    a = agent()
    a.decide(make_view(mode=GameMode.ATTRACT))
    assert a.primed is True and a.goal is not None


def test_registered_and_runnable():
    spec = registry.get("code-planner")
    assert spec.runnable
    assert spec.tier == registry.get("jev-planner").tier, "same rung, as a control"


def test_the_control_plans_synchronously():
    """`jev-planner` threads its plan requests to hide a ~200 ms round trip. This
    one's request is local arithmetic, so threading it would only add a one-decision
    adoption lag to the control - noise in the comparison, not fairness."""
    assert agent().blocking is True


# -- the control sees the house too ------------------------------------------


def test_a_pellet_is_worth_less_while_ghosts_are_caged():
    """The control has to use the same facts as the treatment or it stops being a
    control. A ghost in the house cannot be eaten or chased, so it is a share of the
    window thrown away."""
    a = agent()
    view = make_view()
    caged = goal("energizer", distance=4, ghost_distance=5, ghosts_housed=2)
    loose = goal("energizer", distance=4, ghost_distance=5, ghosts_housed=0)
    assert a._value(view, caged) < a._value(view, loose)


def test_the_discount_scales_with_how_many_are_caged():
    a = agent()
    view = make_view()
    values = [a._value(view, goal("energizer", distance=4, ghost_distance=5,
                                 ghosts_housed=n)) for n in (0, 1, 2, 3)]
    assert values == sorted(values, reverse=True)


def test_a_missing_housed_fact_does_not_crash_the_control():
    """Facts come from the shared `candidates`, but a hand-built goal in a test or a
    future goal kind should not take the control down."""
    a = agent()
    a._value(make_view(), goal("energizer", distance=4, ghost_distance=5))


def test_the_discount_cannot_make_a_pellet_worth_negative_urgency():
    """Four ghosts housed is a dead window, not a reason to run towards it."""
    a = agent()
    view = make_view()
    assert a._value(view, goal("energizer", distance=4, ghost_distance=5,
                               ghosts_housed=4)) <= a._value(
        view, goal("energizer", distance=4, ghost_distance=5, ghosts_housed=0))
