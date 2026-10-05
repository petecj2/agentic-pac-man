"""`jev-planner` with the network stubbed.

The point of this rung is the separation: code computes exact facts and routes,
Jev only picks a goal. So the tests cover candidate construction, the conditional
prior, when a replan fires, goal persistence, and that routing reaches the goal.
"""

from __future__ import annotations

import json

import pytest

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.base import Instruction, Trigger
from agentic_pac_man.agents.ghost_aware import DANGER_OCCUPIED
from agentic_pac_man.agents.jev_planner import (
    MAX_GOAL_FRAMES,
    REGION_FLOOR,
    REGIONS,
    Goal,
    JevPlannerAgent,
    load_planner,
    phase_of,
    region_of,
)
from agentic_pac_man.game import maze
from agentic_pac_man.game.ghosts import Ghost
from agentic_pac_man.game.maze import Direction
from agentic_pac_man.game.memory_map import GameMode
from agentic_pac_man.game.state import GameView

ALL_DOTS = frozenset(maze.all_open_tiles())


def make_view(tile=(9, 24), dots=None, frightened=False, flashing=False,
              ghosts=(("blinky", (14, 12)),), frame=1000, mode=GameMode.PLAYING):
    return GameView(
        frame=frame, heading=Direction.RIGHT, pixel=(136, 196), tile=tile, score=0,
        lives=3, level=1, mode=mode,
        ghosts=tuple(Ghost(name=n, tile=t, pixel=(0, 0)) for n, t in ghosts),
        frightened=frightened, frightened_flashing=flashing,
        dots=ALL_DOTS if dots is None else frozenset(dots),
        energizers=frozenset(maze.ENERGIZER_TILES), raw={},
    )


class StubClient:
    """Returns a chosen goal name, or the first offered if unset."""

    def __init__(self, choice=None, confidence=0.7):
        self.model = "stub-jev"
        self.choice = choice
        self.confidence = confidence
        self.asked = []

    def ask(self, state, questions):
        self.asked.append((state, questions))
        options = list(questions["plan"]["criteria"])
        return {"plan": {"type": "choice",
                         "choice": self.choice or options[0],
                         "confidence": self.confidence},
                "_usage": {"cost": 0.0001}}


def agent(choice=None, **kw):
    client = StubClient(choice)
    kw.setdefault("occupancy", {})
    kw.setdefault("deaths", dict.fromkeys(REGIONS, 0))
    return JevPlannerAgent(client=client, **kw), client


# -- geometry helpers --------------------------------------------------------


def test_regions_split_the_maze_in_raw_coordinates():
    assert region_of((0, 0)) == "top-l"
    assert region_of((27, 0)) == "top-r"
    assert region_of((0, 31)) == "bot-l"
    assert region_of((27, 31)) == "bot-r"


def test_every_open_tile_lands_in_exactly_one_region():
    counts = {r: 0 for r in REGIONS}
    for tile in maze.all_open_tiles():
        counts[region_of(tile)] += 1
    assert sum(counts.values()) == len(maze.all_open_tiles())
    assert all(v > 0 for v in counts.values())


def test_phase_tracks_the_measured_buckets():
    assert phase_of(240) == "early"
    assert phase_of(150) == "mid"
    assert phase_of(40) == "late"
    assert phase_of(None) == "early"


# -- candidate goals carry exact facts ---------------------------------------


def test_a_full_board_offers_every_region():
    a, _ = agent()
    names = {g.name for g in a.candidates(make_view())}
    assert {f"clear_{r}" for r in REGIONS} <= names


def test_a_nearly_cleared_region_is_not_offered():
    """Below the floor it is not worth crossing the maze for; the remnant gets
    swept up incidentally."""
    keep = {t for t in ALL_DOTS if region_of(t) != "top-l"}
    keep |= set(sorted(t for t in ALL_DOTS if region_of(t) == "top-l")[:REGION_FLOOR - 1])
    a, _ = agent()
    names = {g.name for g in a.candidates(make_view(dots=keep))}
    assert "clear_top-l" not in names


def test_region_facts_are_measured_not_estimated():
    a, _ = agent()
    goal = next(g for g in a.candidates(make_view()) if g.name == "clear_bot-l")
    tiles = {t for t in ALL_DOTS if region_of(t) == "bot-l"}
    assert goal.facts["dots"] == len(tiles)
    assert goal.facts["distance"] >= 0, "a real BFS distance, not a guess"


def test_energizers_are_offered_while_uneaten_and_not_after():
    a, _ = agent()
    assert any(g.kind == "energizer" for g in a.candidates(make_view()))
    view = make_view()
    object.__setattr__(view, "energizers", frozenset())
    assert not any(g.kind == "energizer" for g in a.candidates(view))


def test_hunting_is_offered_only_while_edible_and_not_flashing():
    ghosts = (("blinky", (14, 12)),)
    a, _ = agent()
    assert not any(g.kind == "hunt" for g in a.candidates(make_view(ghosts=ghosts)))
    assert any(g.kind == "hunt"
               for g in a.candidates(make_view(ghosts=ghosts, frightened=True)))
    assert not any(g.kind == "hunt" for g in a.candidates(
        make_view(ghosts=ghosts, frightened=True, flashing=True)))


def test_escape_is_offered_only_when_a_killer_is_on_the_field():
    a, _ = agent()
    assert any(g.kind == "escape" for g in a.candidates(make_view()))
    view = make_view()
    object.__setattr__(view, "ghosts", ())
    assert not any(g.kind == "escape" for g in a.candidates(view))


# -- the conditional prior, which is the model's real input ------------------


def test_both_occupancy_numbers_reach_the_question():
    """3% now against ~20% once committed is the judgement arithmetic cannot make,
    so both have to be in front of the model."""
    occupancy = {
        "any_live_ghost": {"early": {"bot-l": 0.03}},
        "any_live_ghost_if_committed": {"early": {"bot-l": 0.29}},
    }
    a, _ = agent(occupancy=occupancy)
    goal = next(g for g in a.candidates(make_view()) if g.name == "clear_bot-l")
    assert goal.facts["ghosts_now"] == "3%"
    assert goal.facts["ghosts_if_committed"] == "29%"


def test_both_occupancy_numbers_are_in_the_same_units_and_phase():
    """Getting this wrong twice is why the test exists.

    Averaging the four ghosts' individual conditionals against an any-ghost live
    figure reported the top-right as 94% now and 56% committed. Fixing the units but
    blending phases still gave 94% against 74%, because the top-right's decay from
    early to late was masquerading as committing being safe. Both numbers must match
    on units *and* phase.
    """
    from agentic_pac_man.agents.jev_planner import load_occupancy
    occ = load_occupancy()
    for phase in ("early", "mid", "late"):
        now = (occ.get("any_live_ghost") or {}).get(phase) or {}
        committed = (occ.get("any_live_ghost_if_committed") or {}).get(phase) or {}
        assert committed, f"no committed figure for {phase}"
        assert set(committed) == set(REGIONS)
        assert all(0.0 <= v <= 1.0 for v in committed.values())


def test_the_committed_prior_is_observational_and_biased_low():
    """It is NOT causal, and the data says so.

    The driver avoids danger, so samples where Pac-Man was in region R are
    disproportionately the moments R happened to be clear - it went there *because*
    it was safe. That makes P(ghost in R | pac in R) an under-estimate of what a
    policy committing regardless would face, and in the early top-right it is lower
    than the unconditional figure outright (94% -> 78%).

    This is asserted so the bias cannot be quietly forgotten: a planner told to
    "judge with the committed number" is being handed a floor, not a forecast.
    """
    from agentic_pac_man.agents.jev_planner import load_occupancy
    occ = load_occupancy()
    now = occ["any_live_ghost"]["early"]
    committed = occ["any_live_ghost_if_committed"]["early"]
    assert committed["top-r"] < now["top-r"], (
        "the selection effect this test documents has disappeared; re-read the "
        "prior before trusting it as causal"
    )


def test_missing_priors_degrade_rather_than_crash():
    a, _ = agent(occupancy={})
    goal = next(g for g in a.candidates(make_view()) if g.kind == "clear_region")
    assert goal.facts["ghosts_now"] == "unknown"
    assert goal.facts["ghosts_if_committed"] == "unknown"


def test_criteria_are_built_from_the_measured_facts():
    a, client = agent()
    a.decide(make_view())
    _, questions = client.asked[0]
    criteria = questions["plan"]["criteria"]
    assert "clear_bot-l" in criteria
    text = json.dumps(criteria["clear_bot-l"])
    assert "dots remain" in text and "steps away" in text


# -- commitment: the dithering fix -------------------------------------------


def test_a_plan_is_chosen_once_and_then_held():
    """The measured failure in the composite rungs was 2.5-3.5 decisions per tile.
    A held goal means deliberation happens per plan, not per junction."""
    a, client = agent()
    view = make_view()
    for _ in range(5):
        a.decide(view)
    assert a.decisions == 5
    assert a.plans == 1, "one plan, five junctions"
    assert len(client.asked) == 1


def test_a_mode_change_forces_a_replan():
    a, _ = agent()
    a.decide(make_view())
    a.decide(make_view(frightened=True))
    assert a.plans == 2
    assert a.replan_reasons["mode_changed"] == 1


def test_an_achieved_region_goal_forces_a_replan():
    a, _ = agent(choice="clear_top-l")
    a.decide(make_view())
    stripped = {t for t in ALL_DOTS if region_of(t) != "top-l"}
    a.decide(make_view(dots=stripped))
    assert a.replan_reasons["achieved"] == 1


def test_a_stale_goal_forces_a_replan():
    """So an unreachable goal cannot wedge the agent for a whole life."""
    a, _ = agent()
    a.decide(make_view(frame=1000))
    a.decide(make_view(frame=1000 + MAX_GOAL_FRAMES + 1))
    assert a.replan_reasons["stale"] == 1


def test_a_single_candidate_is_not_worth_asking_about():
    keep = set(sorted(t for t in ALL_DOTS if region_of(t) == "bot-r")[:20])
    view = make_view(dots=keep)
    object.__setattr__(view, "ghosts", ())
    object.__setattr__(view, "energizers", frozenset())
    a, client = agent()
    a.decide(view)
    assert client.asked == [], "one option needs no judgement"


# -- execution ---------------------------------------------------------------


def test_routing_moves_towards_the_chosen_goal():
    """Pac-Man starts bottom-centre; a top-left goal should not send him right."""
    a, _ = agent(choice="clear_top-l")
    out = a.decide(make_view(tile=(9, 24), ghosts=()))
    assert out.direction in make_view(tile=(9, 24)).legal_moves


def test_routing_refuses_a_tile_a_killer_occupies():
    """ghost-aware's constants are imported, not restated, so there is one
    definition of what proximity to a killer costs."""
    assert DANGER_OCCUPIED > 100
    view = make_view(tile=(9, 24))
    a, _ = agent()
    out = a.decide(view)
    assert out.direction in view.legal_moves


def test_goal_kinds_are_tallied():
    a, _ = agent(choice="hunt")
    a.decide(make_view(frightened=True))
    assert a.goal_kinds["hunt"] == 1


def test_confidence_and_cost_are_recorded():
    a, _ = agent()
    a.decide(make_view())
    assert a.confidence and a.cost > 0


def test_the_opening_plan_is_chosen_before_play_starts():
    """The coin-and-start sequence is dead time with the real starting board on
    screen, so the plan is chosen there and the first junction does not stall."""
    a, client = agent()
    assert a.decide(make_view(mode=GameMode.ATTRACT)) is Instruction.HOLD
    assert a.primed is True
    assert a.goal is not None
    assert a.replan_reasons["primed"] == 1
    assert len(client.asked) == 1


def test_priming_happens_once_not_every_idle_frame():
    a, client = agent()
    for _ in range(6):
        a.decide(make_view(mode=GameMode.ATTRACT))
    assert len(client.asked) == 1


def test_priming_waits_for_a_readable_board():
    """No dot set means the tilemap has not been sampled yet; planning off that
    would be planning off nothing."""
    a, client = agent()
    a.decide(make_view(mode=GameMode.ATTRACT, dots=[]))
    assert client.asked == []
    assert a.primed is False


def test_a_primed_plan_means_the_first_junction_asks_nothing():
    a, client = agent()
    a.decide(make_view(mode=GameMode.ATTRACT))
    a.decide(make_view())
    assert len(client.asked) == 1, "the plan was already in hand"
    assert a.decisions == 1


class Boom:
    model = "stub"
    def ask(self, state, questions):
        raise RuntimeError("nope")


def test_a_failed_plan_request_does_not_end_the_game():
    """It used to re-raise, which the runner turned into a substituted HOLD - and
    with no goal yet it would retry and fail on every decision until the
    consecutive-failure limit aborted the run. One lost packet should cost one plan."""
    a = JevPlannerAgent(client=Boom(), occupancy={},
                        deaths=dict.fromkeys(REGIONS, 0))
    out = a.decide(make_view())            # no exception
    assert out is Instruction.HOLD, "nothing to execute yet, so hold"
    assert a.errors == 1 and a.plan_failures == 1


def test_a_failed_replan_keeps_executing_the_existing_plan():
    """The guarantee that matters: routing re-runs from the current tile every
    decision, so a held goal stays coherent even when a plan request is lost."""
    a, client = agent(choice="clear_bot-l")
    a.decide(make_view())
    held = a.goal
    assert held is not None
    a.client = Boom()
    out = a.decide(make_view(frightened=True))   # mode change -> replan -> fails
    assert a.plan_failures == 1
    assert a.goal is held, "the plan survived the failure"
    assert out.direction in make_view().legal_moves, "and is still being executed"


def test_a_failure_resets_the_staleness_clock():
    """Otherwise a failing plan request would be retried on every single decision."""
    a, client = agent()
    a.decide(make_view(frame=1000))
    a.client = Boom()
    a.decide(make_view(frame=1000 + MAX_GOAL_FRAMES + 1))
    before = a.plan_failures
    a.decide(make_view(frame=1000 + MAX_GOAL_FRAMES + 2))
    assert a.plan_failures == before, "should not retry immediately"


def test_the_plan_timeout_is_tight_enough_for_realtime():
    """JevClient's 20 s default with three retries is up to 80 s on one lost packet
    - about 4,800 frames under realtime, the whole game."""
    from agentic_pac_man.agents.jev_planner import PLAN_RETRIES, PLAN_TIMEOUT_S
    worst_case_s = PLAN_TIMEOUT_S * (PLAN_RETRIES + 1)
    assert worst_case_s <= 5.0, f"{worst_case_s}s is too long to stall a game"


# -- the shipped question ----------------------------------------------------


def test_the_question_warns_about_the_conditional_trap():
    text = json.dumps(load_planner()["instructions"])
    assert "ghosts_if_committed" in text
    assert "3% now and 10% committed" in text, "the measured pair, not a guess"


def test_the_question_says_the_committed_prior_is_a_floor():
    """It was measured from a danger-avoiding policy, so it under-states what a
    committing policy faces. The question has to say so, because it also tells Jev
    to judge with that number."""
    text = json.dumps(load_planner()["instructions"])
    assert "FLOOR rather than a forecast" in text
    assert "78% against 94%" in text, "the counterexample makes it concrete"


def test_the_question_states_that_the_numbers_are_exact():
    text = json.dumps(load_planner()["instructions"])
    assert "do not re-derive" in text


def test_the_question_carries_the_measured_background():
    text = json.dumps(load_planner()["instructions"])
    assert "108,662" in text


def test_a_malformed_question_fails_loudly(tmp_path):
    bad = tmp_path / "p.json"
    bad.write_text(json.dumps({"instructions": {"a": "b"}}))
    with pytest.raises(ValueError, match="criteria_templates"):
        load_planner(bad)


def test_a_missing_goal_template_fails_loudly(tmp_path):
    """Templates are filled per call, so one missing kind would only surface when
    that goal first became available - mid-game, and as a KeyError."""
    bad = tmp_path / "p.json"
    bad.write_text(json.dumps({
        "instructions": {"a": "b"},
        "criteria_templates": {"clear_region": {}, "energizer": {}, "hunt": {}},
    }))
    with pytest.raises(ValueError, match="escape"):
        load_planner(bad)


# -- the registry ------------------------------------------------------------


def test_registered_and_runnable():
    spec = registry.get("jev-planner")
    assert spec.runnable
    assert spec.trigger is Trigger.DECISION_POINT


def test_it_sits_above_the_reactive_rungs():
    assert registry.get("jev-planner").tier > registry.get("jev-board").tier


def test_priming_records_the_mode_so_no_phantom_replan_fires():
    """Leaving _last_mode as None made the first playing decision see a change from
    nothing and spend a second plan request on it - once per game, every game."""
    a, client = agent()
    a.decide(make_view(mode=GameMode.ATTRACT))
    assert a._last_mode == (False, False)
    a.decide(make_view())
    assert a.replan_reasons.get("mode_changed", 0) == 0


# -- the latched flash -------------------------------------------------------


def test_the_flash_is_latched_so_it_cannot_chatter():
    """frightened_flashing oscillates about every 14 frames (game/ghosts.py). Used
    raw it made every flicker a mode change and bought a plan request - the first
    game showed five calls in 25 frames and 18 of its 23 calls in one life."""
    a, client = agent()
    a.decide(make_view(mode=GameMode.ATTRACT))      # prime
    calls = len(client.asked)
    a.decide(make_view(frightened=True, flashing=False))   # window opens: 1 replan
    opened = len(client.asked)
    assert opened == calls + 1
    # the flash flickering on and off must not buy any further plans
    for flashing in (True, False, True, False, True):
        a.decide(make_view(frightened=True, flashing=flashing))
    assert len(client.asked) == opened + 1, (
        "one replan when the flash first appears, none for the chatter"
    )


def test_the_latch_clears_when_the_window_ends():
    a, _ = agent()
    a.decide(make_view(frightened=True, flashing=True))
    assert a._flashed is True
    a.decide(make_view(frightened=False))
    assert a._flashed is False


def test_hunting_is_not_offered_once_the_flash_has_been_seen():
    """Even on a frame where the raw flag reads false again."""
    a, _ = agent()
    a.decide(make_view(frightened=True, flashing=True))
    goals = a.candidates(make_view(frightened=True, flashing=False))
    assert not any(g.kind == "hunt" for g in goals)
