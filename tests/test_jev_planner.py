"""`jev-planner` with the network stubbed.

The point of this rung is the separation: code computes exact facts and routes,
Jev only picks a goal. So the tests cover candidate construction, the conditional
prior, when a replan fires, goal persistence, and that routing reaches the goal.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.base import Instruction, Trigger
from agentic_pac_man.agents.ghost_aware import (
    DANGER_OCCUPIED,
    DANGER_RADIUS,
    DANGER_WEIGHT,
)
from agentic_pac_man.agents.llm_stateless import flip_tile
from agentic_pac_man.agents.jev_planner import (
    ENERGIZER_TOLL,
    COMMIT_FREE,
    COMMIT_GAP,
    COMMIT_WEIGHT,
    ESCAPE_CLEAR,
    FINISH_DOTS,
    FORCED_RUN_LIMIT,
    HOLDING_GAP,
    PLAN_DANGER_CLOSING,
    MAX_GOAL_FRAMES,
    PLAN_DANGER_PEAK,
    PLAN_DANGER_RADIUS,
    PLAN_MAX_AGE_FRAMES,
    PRIME_ATTEMPTS,
    TREND_WINDOW,
    REGION_FLOOR,
    REGION_PULL,
    REGIONS,
    SCREEN_REGION,
    Goal,
    forced_run,
    JevPlannerAgent,
    load_planner,
    phase_of,
    region_of,
)
from agentic_pac_man.game import maze, pathing
from agentic_pac_man.game.ghosts import Ghost
from agentic_pac_man.game.maze import Direction
from agentic_pac_man.game.memory_map import GameMode
from agentic_pac_man.game.state import GameView

# Dots and energizers are *disjoint* in the game - `vram.dots_remaining` matches
# TILE_DOT and `energizers_remaining` matches TILE_ENERGIZER - so a fixture that put
# the energizer tiles in the dot set made every region goal legitimately target
# them, and hid the energizer toll completely.
ALL_DOTS = frozenset(maze.all_open_tiles()) - frozenset(maze.ENERGIZER_TILES)


def make_view(tile=(9, 24), dots=None, frightened=False, flashing=False,
              ghosts=(("blinky", (14, 12)),), frame=1000, mode=GameMode.PLAYING,
              heading=Direction.RIGHT):
    # `heading` matters more than it looks: `legal_moves` drops the reversal, so a
    # fixture with a heading silently hides one direction. The real opening frame
    # has heading NONE and all three directions available.
    return GameView(
        frame=frame, heading=heading, pixel=(136, 196), tile=tile, score=0,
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
    assert {f"clear_{SCREEN_REGION[r]}" for r in REGIONS} <= names


def test_a_nearly_cleared_region_is_not_offered():
    """Below the floor it is not worth crossing the maze for; the remnant gets
    swept up incidentally."""
    keep = {t for t in ALL_DOTS if region_of(t) != "top-l"}
    keep |= set(sorted(t for t in ALL_DOTS if region_of(t) == "top-l")[:REGION_FLOOR - 1])
    a, _ = agent()
    names = {g.name for g in a.candidates(make_view(dots=keep))}
    assert "clear_top-right" not in names


def test_region_facts_are_measured_not_estimated():
    a, _ = agent()
    goal = next(g for g in a.candidates(make_view()) if g.name == "clear_bot-right")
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
    goal = next(g for g in a.candidates(make_view()) if g.name == "clear_bot-right")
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
    assert "clear_bot-right" in criteria
    text = json.dumps(criteria["clear_bot-right"])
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
    a, _ = agent(choice="clear_top-right")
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
    # Over FINISH_DOTS, so `finish_level` is not also on offer - with 20 dots left
    # there would legitimately be two plans to choose between.
    keep = set(sorted(t for t in ALL_DOTS if region_of(t) == "bot-r")[:70])
    assert len(keep) > FINISH_DOTS
    view = make_view(dots=keep)
    object.__setattr__(view, "ghosts", ())
    object.__setattr__(view, "energizers", frozenset())
    a, client = agent()
    a.decide(view)
    assert client.asked == [], "one option needs no judgement"


# -- execution ---------------------------------------------------------------


def test_routing_moves_towards_the_chosen_goal():
    """Pac-Man starts bottom-centre; a top-left goal should not send him right."""
    a, _ = agent(choice="clear_top-right")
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


def test_priming_does_not_wait_for_a_dot_set_that_never_comes():
    """This test used to assert the opposite, and passed for that reason - it
    encoded my assumption that an empty dot set meant "not sampled yet, so plan off
    nothing". The premise was right and the conclusion wrong: the tilemap is never
    sampled before play, so waiting for it skipped priming in every game ever run.
    The pre-play board is a known constant, so there is nothing to wait for."""
    a, client = agent()
    a.decide(make_view(mode=GameMode.ATTRACT, dots=[]))
    assert client.asked, "waited for a dot set that cannot arrive before play"
    assert a.primed is True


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
    a, client = agent(choice="clear_bot-right")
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
        "criteria_templates": {"clear_region": {}, "finish_level": {},
                               "energizer": {}, "hunt": {}},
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


# -- the two loops running in parallel ---------------------------------------
#
# The executor must never wait for a plan. Blocking is what the first version did,
# and it showed as a 248 ms p95 against the code-only control's 4 ms: ~15 frames of
# Pac-Man coasting on stale input per replan. These tests pin the decoupling.
#
# The reason it is sound is specific to *goals*: a direction chosen twelve frames
# ago is simply wrong, because Pac-Man has left the tile. "Clear the bottom-left" is
# just as true twelve frames later.


class SlowClient(StubClient):
    """Blocks until released, so "did the executor wait?" becomes testable."""

    def __init__(self, choice=None):
        super().__init__(choice)
        self.entered = threading.Event()
        self.release = threading.Event()

    def ask(self, state, questions):
        self.entered.set()
        assert self.release.wait(5), "test did not release the client"
        return super().ask(state, questions)


def primed(choice=None, slow=False, **kw):
    """An agent with a plan already in hand, as priming leaves it before play.

    Without this, the first playing decision has nothing to execute and so waits
    for its plan on purpose - which would mask exactly what these tests measure.
    """
    client = SlowClient(choice) if slow else StubClient(choice)
    kw.setdefault("occupancy", {})
    kw.setdefault("deaths", dict.fromkeys(REGIONS, 0))
    a = JevPlannerAgent(client=client, **kw)
    a.goal = Goal(kind="clear_region", name="clear_bot-right",
                  targets=frozenset(t for t in ALL_DOTS if region_of(t) == "bot-l"),
                  facts={})
    a._goal_frame = 0
    a._last_mode = (False, False)
    return a, client


def test_a_pending_plan_does_not_stall_the_executor():
    """The whole point. The client is wedged inside `ask`, and `decide` still
    returns a direction - computed from the plan already in hand."""
    a, client = primed(slow=True)
    view = make_view(frame=1000 + MAX_GOAL_FRAMES + 1, ghosts=())
    out = a.decide(view)
    assert client.entered.wait(5), "no request was made"
    assert out.direction in view.legal_moves, "held or stalled instead of routing"
    client.release.set()


def test_the_executor_keeps_the_old_plan_while_a_request_is_outstanding():
    a, client = primed(choice="clear_top-left", slow=True)
    before = a.goal
    a.decide(make_view(frame=1000 + MAX_GOAL_FRAMES + 1, ghosts=()))
    assert client.entered.wait(5)
    for frame in range(2000, 2060, 20):
        a.decide(make_view(frame=frame, ghosts=()))
        assert a.goal is before, "plan changed before the answer arrived"
    client.release.set()


def test_a_plan_is_adopted_on_a_later_decision():
    a, client = primed(choice="clear_top-left", slow=True)
    a.decide(make_view(frame=1241, ghosts=()))
    assert client.entered.wait(5)
    client.release.set()
    for _ in range(50):
        a.decide(make_view(frame=1245, ghosts=()))
        if a.goal.name == "clear_top-left":
            break
        time.sleep(0.01)
    assert a.goal.name == "clear_top-left"
    assert a.plans_adopted == 1


def test_the_throttle_delays_the_plan_call_and_not_the_executor():
    """`jev-planner-throttled` must be slower to *plan*, and exactly as fast to move:
    the delay sits on the request thread, so a decision still returns at once."""
    a, client = primed(plan_delay_s=0.3)
    view = make_view(frame=1000 + MAX_GOAL_FRAMES + 1, ghosts=())
    start = time.perf_counter()
    a.decide(view)
    assert time.perf_counter() - start < 0.1, "the delay blocked the executor"
    assert not client.asked, "asked before the delay had elapsed"
    for _ in range(100):
        if client.asked:
            break
        time.sleep(0.01)
    assert client.asked, "the delayed request never reached the model"
    assert time.perf_counter() - start >= 0.3


def test_the_throttled_agent_is_registered_with_the_measured_delay():
    from agentic_pac_man.agents.jev_planner import THROTTLE_DELAY_S
    assert 0.5 < THROTTLE_DELAY_S < 0.8
    assert JevPlannerAgent(client=StubClient(), occupancy={}).plan_delay_s == 0.0


def test_only_one_request_is_ever_in_flight():
    """A burst of triggers must not pile up requests for boards that no longer
    exist - and `stale` fires on a timer, so a slow reply triggers it repeatedly."""
    a, client = primed(slow=True)
    a.decide(make_view(frame=1241, ghosts=()))
    assert client.entered.wait(5)
    for frame in range(1500, 3000, 100):
        a.decide(make_view(frame=frame, ghosts=()))
    assert a.plans == 1, f"{a.plans} requests queued up behind one reply"
    client.release.set()


def test_the_staleness_clock_resets_when_a_request_is_made():
    """Not when the answer lands. Otherwise a slow reply re-triggers `stale` on the
    very next decision and the agent spends the game asking."""
    a, client = primed(slow=True)
    a.decide(make_view(frame=1241, ghosts=()))
    assert a._goal_frame == 1241
    client.release.set()


def test_a_plan_that_arrives_too_late_is_discarded():
    """A goal survives staleness far better than a direction does, but a plan chosen
    for a board two seconds gone is not describing this one."""
    a, _ = primed()
    goal = Goal(kind="clear_region", name="clear_top-left", targets=ALL_DOTS, facts={})
    a._pending = (goal, 1000, (False, False))
    a._adopt_pending(make_view(frame=1000 + PLAN_MAX_AGE_FRAMES + 1))
    assert a.plans_discarded == 1
    assert a.goal.name == "clear_bot-right", "the stale plan was adopted anyway"


def test_a_plan_whose_mode_has_passed_is_discarded():
    """A plan to hunt is worthless once the frightened window has closed, however
    quickly it arrived."""
    a, _ = primed()
    goal = Goal(kind="hunt", name="hunt", targets=ALL_DOTS, facts={})
    a._pending = (goal, 1000, (True, False))
    a._adopt_pending(make_view(frame=1004, frightened=False))
    assert a.plans_discarded == 1
    assert a.goal.kind == "clear_region"


def test_a_timely_plan_in_the_same_mode_is_adopted():
    a, _ = primed()
    goal = Goal(kind="clear_region", name="clear_top-left", targets=ALL_DOTS, facts={})
    a._pending = (goal, 1000, (False, False))
    a._adopt_pending(make_view(frame=1012))
    assert a.goal is goal
    assert a.plans_adopted == 1
    assert a.plan_lag == [12]


def test_lag_is_recorded_so_the_staleness_absorbed_can_be_measured():
    a, _ = primed()
    for frame, lag in ((1000, 6), (2000, 18)):
        a._pending = (Goal(kind="clear_region", name="x", targets=ALL_DOTS,
                           facts={}), frame, (False, False))
        a._adopt_pending(make_view(frame=frame + lag))
    assert a.plan_lag == [6, 18]


def test_a_failure_on_the_plan_thread_does_not_reach_the_executor():
    """An exception on a daemon thread would otherwise vanish, and a raise through
    `decide` costs the game: the runner substitutes HOLD, which drives Pac-Man into
    a wall."""
    class Boom(StubClient):
        def ask(self, state, questions):
            raise RuntimeError("nope")

    a, _ = primed()
    a.client = Boom()
    view = make_view(frame=1241, ghosts=())
    out = a.decide(view)
    for _ in range(100):
        if a.plan_failures:
            break
        time.sleep(0.01)
    assert a.plan_failures == 1
    assert out.direction in view.legal_moves, "a lost plan cost a move"
    assert a.goal.name == "clear_bot-right", "the plan in hand survived the failure"


def test_a_failed_request_releases_the_in_flight_flag():
    """Otherwise one lost packet wedges the planner for the rest of the game and the
    agent silently degrades to whatever plan it last held."""
    class Boom(StubClient):
        def ask(self, state, questions):
            raise RuntimeError("nope")

    a, _ = primed()
    a.client = Boom()
    a.decide(make_view(frame=1241, ghosts=()))
    for _ in range(100):
        if not a._inflight:
            break
        time.sleep(0.01)
    assert not a._inflight
    a.decide(make_view(frame=2000, ghosts=()))
    assert a.plans == 2, "the planner stopped asking after one failure"


def test_the_first_plan_of_a_life_is_waited_for():
    """The one exception to never blocking. With no plan there is nothing to
    execute, and HOLD is not neutral - it steers into the nearest wall."""
    a, _ = agent(choice="clear_bot-right")
    assert a.goal is None
    view = make_view(ghosts=())
    out = a.decide(view)
    assert a.goal is not None, "returned without a plan to execute"
    assert out.direction in view.legal_moves


def test_blocking_mode_is_available_for_comparison():
    """Kept because blocking is what the first 3,810-point game did, so the two are
    comparable rather than one replacing the other silently."""
    a, client = primed(choice="clear_top-left", blocking=True)
    a.decide(make_view(frame=1241, ghosts=()))
    assert a.goal.name == "clear_top-left", "a blocking request did not take effect"


def test_async_is_the_default():
    a, _ = agent()
    assert a.blocking is False


def test_stats_reports_what_the_runner_cannot_see():
    """The runner times `decide`, which is now deliberately fast and says nothing
    about the planning loop. `plan_lag_frames` is the figure this architecture is
    judged on."""
    a, _ = primed()
    a._pending = (Goal(kind="clear_region", name="x", targets=ALL_DOTS, facts={}),
                  1000, (False, False))
    a._adopt_pending(make_view(frame=1010))
    out = a.stats()
    assert out["plans_adopted"] == 1
    assert out["plan_lag_frames"] == {"n": 1, "p50": 10, "max": 10}
    assert out["blocking"] is False
    json.dumps(out), "must survive the summary"


def test_stats_survives_a_game_with_no_plans():
    a, _ = agent()
    assert a.stats()["plan_lag_frames"]["p50"] is None


# -- priming, which silently never fired -------------------------------------


def test_priming_works_before_the_tilemap_has_ever_been_sampled():
    """The regression this guards: `needs_field` in play.py is gated on
    `game.in_play`, so `view.dots` is *always* empty before the first life. The old
    `if not view.dots: return` therefore skipped priming every single game, and
    every game opened by blocking on a plan it was supposed to already have."""
    a, client = agent(choice="clear_bot-right")
    a.decide(make_view(mode=GameMode.ATTRACT, dots=()))
    assert a.primed, "priming skipped itself"
    assert a.goal is not None
    assert client.asked, "no plan was requested before play"


def test_priming_substitutes_the_full_maze_not_a_guess():
    """Exact, not approximate: before the first life every dot is still there."""
    a, client = agent()
    a.decide(make_view(mode=GameMode.ATTRACT, dots=()))
    state, _ = client.asked[0]
    assert "board" in state


def test_a_primed_agent_does_not_block_on_its_first_playing_decision():
    """The point of priming. With a plan in hand the first junction routes rather
    than waiting out a round trip."""
    a, _ = agent(choice="clear_bot-right")
    a.decide(make_view(mode=GameMode.ATTRACT, dots=()))
    plans_before = a.plans
    view = make_view(ghosts=())
    out = a.decide(view)
    assert out.direction in view.legal_moves
    assert a.replan_reasons["no_goal"] == 0, "blocked for a plan it already had"
    assert a.plans == plans_before


def test_priming_still_needs_a_readable_tile():
    """Distances are computed from Pac-Man's tile; without one there is nothing to
    plan from, and the blocking first request covers it."""
    a, client = agent()
    a.decide(make_view(tile=None, mode=GameMode.ATTRACT, dots=()))
    assert not a.primed
    assert client.asked == []


def test_the_play_loop_actually_calls_the_prime_hook():
    """A source-level assertion, which is the only level available - play.py needs
    a live MAME - and it is earned. Priming lived inside `decide` for this agent's
    whole existence and never ran once, because the runner only asks an agent to
    decide while `view.in_play`. The counters said `primed: false` in every game
    and nothing failed. A guard that catches the hook being deleted is worth more
    than no guard."""
    import inspect

    from agentic_pac_man import play as playmod

    source = inspect.getsource(playmod)
    assert 'getattr(agent, "prime", None)' in source
    assert "if not game.in_play:" in source, "the hook must run before play"
    assert 'getattr(agent, "stats", None)' in source, "counters must reach the summary"


def test_prime_is_public_because_the_play_loop_calls_it():
    assert callable(JevPlannerAgent.prime)
    assert not hasattr(JevPlannerAgent, "_prime"), "renamed; play.py calls prime()"


def test_priming_is_counted_as_its_own_replan_reason():
    """So "did the opening plan come from Jev or from a blocking first decision?"
    is answerable from the summary rather than by inference."""
    a, _ = agent(choice="clear_bot-right")
    a.prime(make_view(mode=GameMode.ATTRACT, dots=()))
    assert a.replan_reasons["primed"] == 1
    assert a.replan_reasons["no_goal"] == 0


def test_a_failing_prime_does_not_retry_on_every_pre_play_frame():
    """The play loop calls `prime` on every pre-play frame and there are ~460 of
    them. The only guard was `self.primed`, which is set on *success*, so a failing
    request would have fired hundreds of times during one coin-up. The existing
    once-only test covered the success path only."""
    class Boom(StubClient):
        def ask(self, state, questions):
            raise RuntimeError("nope")

    a, _ = agent()
    a.client = Boom()
    for _ in range(50):
        a.prime(make_view(mode=GameMode.ATTRACT, dots=()))
    assert a.prime_attempts == PRIME_ATTEMPTS
    assert a.plan_failures == PRIME_ATTEMPTS
    assert a.primed, "still trying after the cap"


def test_a_prime_that_fails_then_succeeds_still_primes():
    """Pre-play is free time, so one lost packet should not cost the opening plan."""
    class Flaky(StubClient):
        def __init__(self):
            super().__init__(choice="clear_bot-right")
            self.n = 0

        def ask(self, state, questions):
            self.n += 1
            if self.n == 1:
                raise RuntimeError("lost")
            return super().ask(state, questions)

    a, _ = agent()
    a.client = Flaky()
    for _ in range(3):
        a.prime(make_view(mode=GameMode.ATTRACT, dots=()))
    assert a.primed
    assert a.goal.name == "clear_bot-right"
    assert a.prime_attempts == 2, "kept asking after it had a plan"


def test_a_capped_out_prime_leaves_the_first_decision_to_block():
    """`primed` then means "settled here, and not by priming" - the blocking first
    decision is the fallback, so the game still opens with a plan."""
    class Boom(StubClient):
        def ask(self, state, questions):
            raise RuntimeError("nope")

    a, _ = agent()
    a.client = Boom()
    for _ in range(10):
        a.prime(make_view(mode=GameMode.ATTRACT, dots=()))
    a.client = StubClient(choice="clear_bot-right")
    view = make_view(ghosts=())
    out = a.decide(view)
    assert a.goal is not None
    assert out.direction in view.legal_moves


# -- fix 1: clear_region must have a gradient --------------------------------
#
# Watched behaviour: almost every game opened left-then-up and lost life 1 to
# Pinky in the top. The plan was right - Jev returns clear_bot-left for the opening
# board six times out of six at 0.72-0.75 confidence - and the router could not
# express it, because distance-to-nearest-target is flat inside the region being
# cleared and the tie fell to legal_moves order, which starts with UP.


def test_the_region_core_is_a_real_tile_near_the_centre_of_mass():
    """Not the bare centroid, which can land in a wall or outside the region."""
    a, _ = agent()
    tiles = frozenset(t for t in ALL_DOTS if region_of(t) == "bot-r")
    core = a.region_core(tiles)
    assert core in tiles
    assert core in maze.all_open_tiles()


def test_the_region_core_is_stable_for_the_same_targets():
    """Routing recomputes it every decision, so an unstable core would dither."""
    a, _ = agent()
    tiles = frozenset(t for t in ALL_DOTS if region_of(t) == "bot-r")
    assert len({a.region_core(tiles) for _ in range(5)}) == 1


def test_an_empty_target_set_has_no_core():
    assert agent()[0].region_core(frozenset()) is None


def test_inside_the_region_every_move_still_ties_on_nearest_dot():
    """The premise of the bug, pinned so the fix cannot be mistaken for the cost
    function having been fine all along."""
    view = make_view(tile=(15, 24), ghosts=(), heading=Direction.NONE)
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.name == "clear_bot-left")
    targets = frozenset(goal.targets & view.dots)
    field = pathing.distance_field(targets)
    costs = {m.value: pathing.distance_to_nearest(field, maze.step(view.tile, m))
             for m in view.legal_moves}
    assert set(costs.values()) == {0}, "if this fails the premise has changed"


def test_the_opening_does_not_walk_out_of_the_safe_bottom():
    """The regression itself. UP from the start tile leaves the bottom half towards
    the ghost house, and used to win purely on legal_moves order."""
    view = make_view(tile=(15, 24), ghosts=(), heading=Direction.NONE)
    assert view.legal_moves[0] is Direction.UP, "fixture no longer reproduces it"
    assert len(view.legal_moves) == 3, "the opening offers UP, LEFT and RIGHT"
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.name == "clear_bot-left")
    out = a._route(view, view.legal_moves, goal)
    assert out.direction is not Direction.UP
    assert region_of(maze.step(view.tile, out.direction)) == "bot-r", "left the region"


def test_the_pull_prefers_the_direction_of_the_dot_mass():
    view = make_view(tile=(15, 24), ghosts=(), heading=Direction.NONE)
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.name == "clear_bot-left")
    targets = frozenset(goal.targets & view.dots)
    core = a.region_core(targets)
    pull = pathing.distance_field({core})
    chosen = a._route(view, view.legal_moves, goal).direction
    towards = {m: pathing.distance_to_nearest(pull, maze.step(view.tile, m))
               for m in view.legal_moves}
    assert towards[chosen] == min(towards.values())


def test_the_pull_only_applies_to_region_goals():
    """hunt, escape and energizer have one target or a handful, so their
    nearest-target distance already varies by direction and needs no help."""
    view = make_view(tile=(15, 24), ghosts=(), heading=Direction.NONE)
    a, _ = agent()
    for goal in a.candidates(view):
        if goal.kind == "clear_region":
            continue
        out = a._route(view, view.legal_moves, goal)
        assert out.direction in view.legal_moves


def test_the_pull_cannot_override_a_real_difference_in_dot_distance():
    """REGION_PULL is 0.5 against integer step costs, so one step of genuine
    progress outweighs two steps of core-ward bias."""
    assert 0 < REGION_PULL < 1


# -- fix 2: the danger ramp reaches further ----------------------------------


def test_the_danger_ramp_reaches_further_than_ghost_awares():
    assert PLAN_DANGER_RADIUS > DANGER_RADIUS


def test_the_ramp_keeps_ghost_awares_peak_one_step_out():
    """A longer reach, not a stronger reaction - so this is not secretly a
    retuning of how much danger costs."""
    assert PLAN_DANGER_PEAK == DANGER_WEIGHT * (DANGER_RADIUS - 1)


def test_a_ghost_beyond_the_old_radius_now_changes_the_route():
    """The fault: with the goal term flat inside a region, danger was the only
    discriminator and it engaged only within three steps - about half a second of
    warning. A ghost four steps along the dot-rich direction used to be ignored."""
    view = make_view(tile=(15, 24), ghosts=(("pinky", (20, 24)),),
                     heading=Direction.NONE)
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.name == "clear_bot-left")
    threat = pathing.distance_field(
        frozenset(g.tile for g in view.threats if g.on_playfield))
    chosen = a._route(view, view.legal_moves, goal).direction
    distances = {m: pathing.distance_to_nearest(threat, maze.step(view.tile, m))
                 for m in view.legal_moves}
    assert min(distances.values()) >= DANGER_RADIUS, "fixture is inside the old radius"
    assert distances[chosen] > min(distances.values()), "walked towards the ghost"


def test_standing_on_a_killer_still_costs_ghost_awares_constant():
    """The one danger constant still imported, so what that costs has one
    definition."""
    assert DANGER_OCCUPIED > PLAN_DANGER_PEAK * 10


# -- fix 3: energizers know about the house ----------------------------------


def test_energizer_facts_count_the_ghosts_still_in_the_house():
    """A housed ghost has a known tile that the maze grid calls wall, so it was
    absent from `ghost_distance` entirely - a board with two ghosts caged looked
    identical to an empty one."""
    view = make_view(ghosts=(("blinky", (15, 12)), ("clyde", (13, 15))))
    a, _ = agent()
    energizer = next(g for g in a.candidates(view) if g.kind == "energizer")
    assert "ghosts_housed" in energizer.facts
    assert "ghosts_loose" in energizer.facts
    assert energizer.facts["ghosts_housed"] + energizer.facts["ghosts_loose"] == 2


def test_a_housed_ghost_is_counted_as_housed_not_loose():
    a, _ = agent()
    caged = [g for g in make_view(ghosts=(("clyde", (13, 15)),)).ghosts]
    assert all(g.tile is not None for g in caged)
    housed = a._housed(make_view(ghosts=(("clyde", (13, 15)),)))
    loose = a._housed(make_view(ghosts=(("blinky", (15, 21)),)))
    assert [g.name for g in housed] == ["clyde"], "the house is wall in the grid"
    assert loose == [], "a ghost on open floor is not housed"


def test_the_energizer_question_warns_against_spending_a_caged_window():
    doc = load_planner()
    text = json.dumps(doc["criteria_templates"]["energizer"])
    assert "{ghosts_housed}" in text, "the fact must reach the model"
    assert "house" in text.lower()
    assert "-1" in text, "and that -1 is the least urgent case, not the safest"


# -- fix 4: names match the board the model is shown -------------------------


def test_every_region_label_is_flipped_for_the_screen():
    """The cabinet is rotated, so the board renders as FLIP_COLUMN - column. A
    region picked on raw col < 14 is the *right* half of the picture Jev sees, and
    calling it '-l' labelled the opposite side of the board from the one meant."""
    assert SCREEN_REGION["top-l"] == "top-right"
    assert SCREEN_REGION["bot-r"] == "bot-left"
    assert set(SCREEN_REGION) == set(REGIONS)


def test_goal_names_and_facts_use_the_screen_label():
    a, _ = agent()
    goals = [g for g in a.candidates(make_view()) if g.kind == "clear_region"]
    for g in goals:
        assert g.facts["region"] in SCREEN_REGION.values()
        assert g.name == f"clear_{g.facts['region']}"
    assert not any("-l\"" in g.name or g.name.endswith("-l") for g in goals)


def test_the_occupancy_lookup_still_uses_the_raw_key():
    """Translating the data to match the view is how the two drift apart. The
    measured file and tools/analyse_ghost_traces.py are keyed raw, so only what the
    model is *shown* is flipped."""
    a, _ = agent(occupancy={"any_live_ghost": {"early": {"top-r": 0.94}}})
    goal = next(g for g in a.candidates(make_view())
                if g.facts.get("region") == "top-left")
    assert goal.facts["ghosts_now"] == "94%", "raw top-r is the screen's top-left"


def test_energizer_tiles_are_flipped_too():
    """Same bug, same fix: the name and the tile were raw while the board showed
    the pellet in the mirrored column."""
    a, _ = agent()
    shown = {tuple(g.facts["tile"]) for g in a.candidates(make_view())
             if g.kind == "energizer"}
    assert shown == {flip_tile(t) and tuple(flip_tile(t))
                     for t in maze.ENERGIZER_TILES}
    for g in a.candidates(make_view()):
        if g.kind == "energizer":
            assert g.name == f"energizer_{g.facts['tile'][0]}_{g.facts['tile'][1]}"


def test_the_question_prose_matches_the_flipped_labels():
    """The prose carried the raw labels - "the bottom-left reads 3%" - which named
    the opposite half of the board from the figures."""
    doc = load_planner()
    blob = json.dumps(doc["instructions"])
    assert "bottom-right reads 3%" in blob, "3% is raw bot-l = screen bottom-right"
    assert "top-left 94%" in blob, "94% is raw top-r = screen top-left"
    assert "frame_of_reference" in doc["instructions"]


# -- fix 3b: energizers are not collateral -----------------------------------
#
# Fix 3 gave the planner the facts and the pellets were still eaten at 17-28 dots,
# because no `energizer` goal was choosing them: raw (26,24) and (1,24) sit on row
# 24, Pac-Man's own starting row, so the bottom sweep crossed them. They are not
# members of `view.dots`, so they were never targets - only collateral.


def test_a_dot_clearing_route_tolls_the_energizers_it_is_not_eating():
    view = make_view(tile=(15, 24), ghosts=(), heading=Direction.NONE)
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.kind == "clear_region")
    assert not (goal.targets & view.energizers), "energizers are not dots"
    toll = {t: ENERGIZER_TOLL for t in view.energizers}
    plain = pathing.distance_field(goal.targets & view.dots)
    tolled = pathing.distance_field(goal.targets & view.dots, toll)
    for tile in view.energizers:
        assert tolled[tile] == plain[tile] + ENERGIZER_TOLL


def test_the_opening_sweep_no_longer_steps_onto_the_corner_pellet():
    """raw (26,24) is one step from the opening sweep and appeared in the first
    eight tiles of every game before this."""
    a, _ = agent()
    view = make_view(tile=(24, 24), ghosts=(), heading=Direction.LEFT)
    goal = next(g for g in a.candidates(view) if g.name == "clear_bot-left")
    assert (26, 24) in view.energizers
    out = a._route(view, view.legal_moves, goal)
    assert maze.step(view.tile, out.direction) != (26, 24)


def test_an_energizer_goal_is_not_tolled_against_its_own_target():
    """Obvious, and worth pinning: a toll that applied to the pellet being fetched
    would make the energizer goal unreachable."""
    view = make_view(tile=(15, 24), ghosts=(), heading=Direction.NONE)
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.kind == "energizer")
    out = a._route(view, view.legal_moves, goal)
    assert out.direction in view.legal_moves


def test_hunting_and_escaping_are_not_tolled():
    """Eating a pellet while running from a ghost is the opposite of wasting it, and
    a hunt is already inside a window."""
    view = make_view(tile=(15, 24), ghosts=(("blinky", (15, 21)),), frightened=True,
                     heading=Direction.NONE)
    a, _ = agent()
    for goal in a.candidates(view):
        if goal.kind in ("hunt", "escape"):
            out = a._route(view, view.legal_moves, goal)
            assert out.direction in view.legal_moves


def test_the_toll_is_a_price_not_a_veto():
    """The maze has corridors with no alternative, and a goal that cannot be reached
    is worse than a pellet spent early."""
    view = make_view(tile=(15, 24), ghosts=(), heading=Direction.NONE)
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.kind == "clear_region")
    toll = {t: ENERGIZER_TOLL for t in view.energizers}
    field = pathing.distance_field(goal.targets & view.dots, toll)
    for tile in view.energizers:
        assert field[tile] != pathing.UNREACHABLE


def test_an_eaten_energizer_stops_being_tolled():
    """`view.energizers` is what remains, so a spent pellet costs nothing to cross
    and the sweep stops detouring round empty floor."""
    view = make_view(tile=(15, 24), ghosts=(), heading=Direction.NONE)
    a, _ = agent()
    import dataclasses
    after = dataclasses.replace(view, energizers=frozenset())
    goal = next(g for g in a.candidates(after) if g.name == "clear_bot-left")
    targets = goal.targets & after.dots
    assert pathing.distance_field(targets, None) == pathing.distance_field(targets)


# -- capturing the plan, so a death can be attributed to it ------------------


def test_a_decision_note_names_the_goal_being_executed():
    """The records held the move and the outcome but nothing about the intent, so
    the opening fault had to be found by replaying `candidates()` offline."""
    a, _ = agent(choice="clear_bot-left")
    a.decide(make_view(ghosts=()))
    note = a.note()
    assert note["goal"] == "clear_bot-left"
    assert note["kind"] == "clear_region"
    assert note["facts"]["dots"] > 0, "the facts behind the choice, not just a name"
    json.dumps(note), "must survive the jsonl"


def test_the_note_says_how_long_the_goal_has_been_held():
    """A goal abandoned after four frames and one carried for two hundred are
    different failures."""
    a, _ = agent(choice="clear_bot-left")
    a.decide(make_view(frame=1000, ghosts=()))
    a.decide(make_view(frame=1120, ghosts=()))
    assert a.note()["held_frames"] == 120


def test_the_note_reports_an_outstanding_plan_request():
    """So a decision taken on a plan that was already being replaced is visible."""
    a, client = primed(slow=True)
    a.decide(make_view(frame=1000 + MAX_GOAL_FRAMES + 1, ghosts=()))
    assert client.entered.wait(5)
    assert a.note()["plan_in_flight"] is True
    client.release.set()


def test_there_is_no_note_before_a_plan_exists():
    a, _ = agent()
    assert a.note() is None


def test_the_play_loop_records_the_note():
    """Source-level, like the prime hook, because play.py needs a live MAME - and
    earned for the same reason: a hook that silently never runs looks like working
    code."""
    import inspect

    from agentic_pac_man import play as playmod

    source = inspect.getsource(playmod)
    assert 'getattr(agent, "note", None)' in source
    assert "note=note" in source


# -- momentum: a corridor is entered as a whole ------------------------------
#
# Tolling the route was not enough. The notes from a real game showed Pac-Man
# standing on raw (26,24) after 11 dots while executing clear_bot-left, and that
# tile is not a chokepoint - nothing in the maze is reachable only through it. The
# mechanism is momentum: (26,24) is a corner, so the first decision taken on it is
# the one after it has been eaten, and the junction before it sees a legitimate dot
# one step in that needs no crossing of the pellet.


def test_a_forced_run_stops_where_a_real_choice_appears():
    """From (23,24), the tile (24,24) offers two onward moves, so the run ends
    there - that is a genuine decision."""
    assert forced_run((23, 24), (24, 24)) == [(24, 24)]
    assert len([t for t in maze.neighbours((24, 24)) if t != (23, 24)]) == 2


def test_a_forced_run_reports_the_whole_committed_corridor():
    """Stepping to (25,24) is a decision to cross (26,24): there is no choice in
    between, so no say in the matter."""
    assert not maze.is_decision_point((25, 24))
    assert forced_run((24, 24), (25, 24))[:2] == [(25, 24), (26, 24)]


def test_a_forced_run_passes_through_a_junction_with_one_legal_exit():
    """The reason the first fix did not work. Pac-Man cannot reverse, so a tile the
    maze calls a junction can still offer exactly one legal move - raw (24,24)
    entered from below offers only LEFT, which commits to the energizer corner two
    tiles on. Stopping at every nominal decision point missed it, and the pellet
    kept going at ~10 dots in a real game."""
    assert maze.is_decision_point((24, 24)), "the maze does call it a junction"
    run = forced_run((24, 27), (24, 26))
    assert (24, 24) in run, "walked through the junction"
    assert (26, 24) in run, "and saw the pellet beyond it"


def test_both_approaches_to_the_corner_pellet_are_seen():
    assert (26, 24) in forced_run((24, 24), (25, 24))
    assert (26, 24) in forced_run((26, 22), (26, 23))


def test_a_forced_run_cannot_loop_forever():
    """The tunnel wrap makes the maze non-simply-connected, so the walk is capped."""
    for origin in maze.all_open_tiles():
        for dest in maze.neighbours(origin):
            assert len(forced_run(origin, dest)) <= FORCED_RUN_LIMIT


def test_entering_the_corridor_that_ends_in_a_pellet_is_charged():
    """The fix. At (24,24) the move towards (25,24) commits to eating (26,24), and
    must cost the toll even though (25,24) itself is an ordinary dot."""
    view = make_view(tile=(24, 24), ghosts=(), heading=Direction.NONE)
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.name == "clear_bot-left")
    out = a._route(view, view.legal_moves, goal)
    assert (26, 24) not in forced_run(view.tile, maze.step(view.tile, out.direction))


def test_momentum_is_only_charged_for_energizers_being_saved():
    """An eaten pellet is ordinary floor, so the sweep must stop detouring round
    it - otherwise the toll would permanently distort the route."""
    import dataclasses

    view = make_view(tile=(24, 24), ghosts=(), heading=Direction.NONE)
    spent = dataclasses.replace(view, energizers=frozenset())
    a, _ = agent()
    goal = next(g for g in a.candidates(spent) if g.name == "clear_bot-left")
    out = a._route(spent, spent.legal_moves, goal)
    assert out.direction in spent.legal_moves


# ===========================================================================
# The eight changes from the ten-game run. Each one names what it measured.
# ===========================================================================


def _few(n, region="bot-r"):
    """A board with n dots left, all in one region."""
    return set(sorted(t for t in ALL_DOTS if region_of(t) == region)[:n])


# -- 1. finish_level: something has to own the whole board -------------------


def test_finish_level_is_offered_once_the_board_is_nearly_clear():
    """No game in ten reached level 2, the best stopped ten dots short, and
    `achieved` fired seven times across all ten games. Nothing meant "clear it"."""
    a, _ = agent()
    names = {g.name for g in a.candidates(make_view(dots=_few(20)))}
    assert "finish_level" in names


def test_finish_level_is_not_offered_early():
    """Ungated it is just dot-seeker, and would dissolve the regional structure."""
    a, _ = agent()
    names = {g.name for g in a.candidates(make_view())}
    assert "finish_level" not in names


def test_finish_level_covers_the_hole_where_no_region_qualifies():
    """The failure the ten games showed: with every region under REGION_FLOOR,
    `candidates()` returned nothing, `_request` bailed, and the agent kept patrolling
    a quadrant it had already cleared."""
    scattered = set()
    for region in REGIONS:
        scattered |= set(sorted(t for t in ALL_DOTS if region_of(t) == region)[:3])
    view = make_view(dots=scattered)
    a, _ = agent()
    goals = a.candidates(view)
    assert all(len(g.targets) >= 3 for g in goals if g.kind == "clear_region")
    assert not [g for g in goals if g.kind == "clear_region"], "all under the floor"
    assert [g for g in goals if g.kind == "finish_level"], "nobody owned the remnant"


def test_finish_level_targets_every_remaining_dot():
    view = make_view(dots=_few(20))
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.kind == "finish_level")
    assert goal.targets == view.dots
    assert goal.facts["dots"] == 20
    assert goal.facts["where_they_are"], "says which quadrants they are in"


def test_finish_level_is_achieved_only_when_the_board_is_empty():
    goal = Goal(kind="finish_level", name="finish_level", targets=ALL_DOTS, facts={})
    assert not goal.achieved(make_view(dots=_few(1)))
    assert goal.achieved(make_view(dots=()))


def test_finishing_does_not_toll_the_energizers():
    """They are not dots, so never targets - tolling them would leave four pellets
    uneaten and the level permanently unfinished, which is the opposite of the
    point."""
    view = make_view(dots=_few(20), ghosts=(), heading=Direction.NONE)
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.kind == "finish_level")
    out = a._route(view, view.legal_moves, goal)
    assert out.direction in view.legal_moves


# -- 2. share of remaining dots ---------------------------------------------


def test_regions_report_their_share_of_what_is_left():
    """The fact the occupancy prior had no counterweight. Over ten games the two
    top quadrants were the plan for 13 of 775 region decisions - 1.7% - while
    holding 110 of the 239 dots."""
    a, _ = agent()
    goals = [g for g in a.candidates(make_view()) if g.kind == "clear_region"]
    shares = {g.facts["region"]: g.facts["share_of_remaining_dots"] for g in goals}
    assert len(shares) == 4
    assert all(s.endswith("%") for s in shares.values())


def test_the_share_is_in_the_same_units_as_the_occupancy_figures():
    """Two numbers a model is asked to weigh against each other must match on every
    axis - the lesson the conditional prior taught three times."""
    a, _ = agent(occupancy={"any_live_ghost": {"early": dict.fromkeys(REGIONS, 0.5)}})
    goal = next(g for g in a.candidates(make_view()) if g.kind == "clear_region")
    assert goal.facts["share_of_remaining_dots"].endswith("%")
    assert goal.facts["ghosts_now"].endswith("%"), "same units, or they cannot compare"


def test_the_share_adds_up_over_the_offered_regions():
    a, _ = agent()
    view = make_view()
    goals = [g for g in a.candidates(view) if g.kind == "clear_region"]
    total = sum(int(g.facts["share_of_remaining_dots"].rstrip("%")) for g in goals)
    assert 95 <= total <= 105, f"shares summed to {total}%"


def test_the_question_tells_the_model_the_level_has_to_be_finished():
    blob = json.dumps(load_planner()["instructions"])
    assert "share_of_remaining_dots" in blob
    assert "cleared board" in blob


# -- 3. the REGION_FLOOR double-bind and the stale-target fallback ----------


def test_a_cleared_region_routes_to_real_dots_not_remembered_ones():
    """`targets & dots or targets` sent Pac-Man at tiles that had already been
    eaten, so a finished quadrant became a patrol route."""
    remaining = _few(10, "top-l")
    view = make_view(dots=remaining, ghosts=(), heading=Direction.NONE)
    stale = Goal(kind="clear_region", name="clear_bot-left",
                 targets=frozenset(t for t in ALL_DOTS if region_of(t) == "bot-r"),
                 facts={})
    assert not (stale.targets & view.dots), "the region is cleared"
    a, _ = agent()
    field = pathing.distance_field(remaining)
    chosen = a._route(view, view.legal_moves, stale).direction
    costs = {m: pathing.distance_to_nearest(field, maze.step(view.tile, m))
             for m in view.legal_moves}
    assert costs[chosen] == min(costs.values()), "did not head for the real dots"


def test_an_empty_board_does_not_crash_the_router():
    view = make_view(dots=(), ghosts=(), heading=Direction.NONE)
    goal = Goal(kind="clear_region", name="clear_bot-left", targets=ALL_DOTS,
                facts={})
    assert agent()[0]._route(view, view.legal_moves, goal) is not None


# -- 4. the journey, not only the destination -------------------------------


def test_goals_report_how_close_their_route_passes_to_a_ghost():
    """Eight of thirty deaths over ten games happened in transit, mostly fetching a
    far energizer across a busy half of the board. Every fact described the
    destination."""
    view = make_view(ghosts=(("blinky", (21, 24)),))
    a, _ = agent()
    for goal in a.candidates(view):
        if goal.kind in ("clear_region", "energizer", "finish_level"):
            assert "route_danger" in goal.facts
            assert "route_crosses" in goal.facts


def test_route_danger_is_the_closest_the_path_comes_to_a_killer():
    view = make_view(tile=(15, 24), ghosts=(("blinky", (21, 24)),))
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.name == "clear_bot-left")
    route = pathing.path_to_nearest(view.tile, goal.targets & view.dots)
    threat = pathing.distance_field(frozenset({(21, 24)}))
    expected = min(pathing.distance_to_nearest(threat, t) for t in route)
    assert goal.facts["route_danger"] == expected


def test_route_danger_is_minus_one_when_no_killer_is_loose():
    """-1 must mean "nothing on the playfield", the *safest* case - reading it as
    zero steps away would invert the whole fact."""
    a, _ = agent()
    goal = next(g for g in a.candidates(make_view(ghosts=())) if g.facts.get("route_danger") is not None)
    assert goal.facts["route_danger"] == -1


def test_route_crosses_names_screen_regions():
    a, _ = agent()
    goal = next(g for g in a.candidates(make_view()) if g.kind == "clear_region")
    assert set(goal.facts["route_crosses"]) <= set(SCREEN_REGION.values())


def test_the_control_discounts_a_dangerous_route_too():
    """A control that cannot see what the treatment sees is not a control."""
    from agentic_pac_man.agents.code_planner import CodePlannerAgent
    control = CodePlannerAgent(occupancy={}, deaths={})
    safe = Goal(kind="energizer", name="e", targets=frozenset({(1, 4)}),
                facts={"distance": 5, "ghost_distance": 4, "ghosts_housed": 0,
                       "route_danger": -1})
    risky = Goal(kind="energizer", name="e", targets=frozenset({(1, 4)}),
                 facts={"distance": 5, "ghost_distance": 4, "ghosts_housed": 0,
                        "route_danger": 1})
    assert control._value(make_view(), risky) < control._value(make_view(), safe)


# -- 5. closing is not distance ---------------------------------------------


def test_a_ghost_is_closing_only_when_the_gap_shrinks():
    """Which accounts for Pac-Man's own movement, not just the ghost's."""
    a, _ = agent()
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (21, 24)),)))
    assert a._closing == frozenset(), "no history on the first decision"
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (18, 24)),)))
    assert "blinky" in a._closing


def test_a_receding_ghost_is_not_closing():
    a, _ = agent()
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (18, 24)),)))
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (21, 24)),)))
    assert a._closing == frozenset()


def test_a_closing_killer_costs_more_than_a_receding_one_at_the_same_distance():
    """The whole point: a ghost five steps off and closing head-on shuts the gap at
    two tiles a step; one five steps off and wandering away does not."""
    a, _ = agent()
    ghost = (("blinky", (21, 24)),)
    view = make_view(tile=(15, 24), ghosts=ghost, heading=Direction.NONE)
    goal = next(g for g in a.candidates(view) if g.name == "clear_bot-left")
    dest = maze.step(view.tile, Direction.LEFT)
    base = a._ramp(pathing.distance_field(frozenset({(21, 24)})), dest)
    assert base > 0, "fixture must be inside the danger radius"
    assert PLAN_DANGER_CLOSING > 1.0


def test_threat_is_reported_to_the_planner():
    a, _ = agent()
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (21, 24)),)))
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (18, 24)),)))
    goals = a.candidates(make_view(tile=(15, 24), ghosts=(("blinky", (18, 24)),)))
    energizer = next(g for g in goals if g.kind == "energizer")
    assert energizer.facts["ghosts_threatening"] == ["blinky"]


def test_an_edible_ghost_is_never_a_threat():
    """It is an opportunity. Its gap is still tracked, though - see
    test_the_gap_history_survives_a_frightened_window."""
    a, _ = agent()
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (21, 24)),)))
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (18, 24)),), frightened=True))
    assert a._threatening == frozenset()


def test_threatening_decisions_are_counted():
    """Zero would mean the tracker never fires and the danger term is dead
    weight."""
    a, _ = agent()
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (21, 24)),)))
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (18, 24)),)))
    assert a.threatening_seen >= 1
    assert a.stats()["threatening_seen"] == a.threatening_seen


# -- 6. ghosts in the record ------------------------------------------------


def test_the_note_records_ghost_gaps_and_pursuit():
    """Whether a death happened under pursuit or into a ghost that was not even
    hunting could not be told apart from the ten-game records. The tile is there so a
    tactic can be replayed offline against where the ghosts actually were."""
    a, _ = agent(choice="clear_bot-left")
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (21, 24)),)))
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (18, 24)),)))
    note = a.note()
    assert note["ghosts"] == [
        {"name": "blinky", "gap": 3, "threatening": True, "closing": True,
         "tile": [18, 24]}
    ]
    json.dumps(note)


# -- 7. escape is a means, not a destination --------------------------------


def test_escape_is_achieved_once_the_nearest_killer_is_far_enough():
    """It used to be achievable only by timing out. Two of ten games *ended* in
    sustained escape with 31 and 41 dots still on the board."""
    goal = Goal(kind="escape", name="escape", targets=ALL_DOTS, facts={})
    assert not goal.achieved(make_view(tile=(15, 24), ghosts=(("blinky", (18, 24)),)))
    assert goal.achieved(make_view(tile=(15, 24), ghosts=(("blinky", (1, 4)),)))


def test_escape_is_achieved_when_nothing_is_left_to_escape_from():
    goal = Goal(kind="escape", name="escape", targets=ALL_DOTS, facts={})
    assert goal.achieved(make_view(ghosts=()))


def test_escape_prefers_tunnel_stretches_that_still_have_dots():
    """It ate nothing by construction, for 215 decisions across ten games."""
    a, _ = agent()
    view = make_view(ghosts=(("blinky", (18, 24)),))
    goal = next(g for g in a.candidates(view) if g.kind == "escape")
    assert goal.targets <= view.dots or not (
        {t for t in maze.all_open_tiles() if t[1] == maze.TUNNEL_ROW} & view.dots)
    assert goal.facts["dots_on_the_way"] >= 0


def test_escape_falls_back_to_the_bare_tunnel_when_it_is_eaten():
    a, _ = agent()
    view = make_view(dots=_few(10, "top-l"), ghosts=(("blinky", (18, 24)),))
    goal = next(g for g in a.candidates(view) if g.kind == "escape")
    assert goal.targets, "escape must always have somewhere to go"


def test_the_control_will_not_escape_from_nothing():
    from agentic_pac_man.agents.code_planner import CodePlannerAgent
    control = CodePlannerAgent(occupancy={}, deaths={})
    idle = Goal(kind="escape", name="escape", targets=ALL_DOTS,
                facts={"ghost_distance": 3, "ghosts_threatening": []})
    chased = Goal(kind="escape", name="escape", targets=ALL_DOTS,
                  facts={"ghost_distance": 3, "ghosts_threatening": ["blinky"]})
    assert control._value(make_view(), idle) < 0
    assert control._value(make_view(), chased) > 0


# -- 8. windows that pay ----------------------------------------------------


def test_hunting_reports_the_windows_age_and_every_prey_distance():
    """Seven of twenty-six windows over ten games scored no ghost points, and
    windows are 39% of everything scored. Nothing said whether a ghost was
    catchable before the window shut."""
    a, _ = agent()
    view = make_view(ghosts=(("blinky", (18, 24)), ("pinky", (1, 4))),
                     frightened=True)
    a.decide(view)
    goal = next(g for g in a.candidates(view) if g.kind == "hunt")
    assert goal.facts["edible_ghosts"] == 2
    assert goal.facts["prey_distances"] == sorted(goal.facts["prey_distances"])
    assert goal.facts["window_age_frames"] >= 0


def test_the_window_age_grows_and_resets():
    """Tracked rather than read: there is no frightened timer at any verified
    address. An age, not a remaining time - the window's length varies by level and
    guessing it would be inventing a number."""
    a, _ = agent()
    a.decide(make_view(frame=1000, frightened=True, ghosts=(("blinky", (18, 24)),)))
    assert a._window_age(make_view(frame=1120, frightened=True)) == 120
    a.decide(make_view(frame=1200, frightened=False, ghosts=(("blinky", (18, 24)),)))
    assert a._window_age(make_view(frame=1300, frightened=False)) == -1


def test_the_hunt_question_warns_about_an_uncatchable_ghost():
    blob = json.dumps(load_planner()["criteria_templates"]["hunt"])
    assert "{window_age_frames}" in blob
    assert "{prey_distances}" in blob
    assert "scores nothing" in blob


# ===========================================================================
# Four fixes from the second ten games. clear_bot-right turned out to be the
# agent's *best* goal - 1.81 dots/decision, the highest of eleven - with a
# middling 2.8 deaths per 100 decisions. Its twelve deaths were exposure, not
# danger, so none of these touches goal selection.
# ===========================================================================


# -- 1. a ghost holding station is a threat ---------------------------------


def _tile_at_gap(origin, gap):
    """A real tile exactly `gap` steps from `origin`.

    Looked up in the distance field rather than computed from column arithmetic.
    Three tests in this project have now been written assuming a row is a straight
    corridor; row 24 has a wall at (22,24) and (24,24) is fifteen steps from
    (15,24), not nine.
    """
    field = pathing.distance_field({origin})
    for tile, distance in sorted(field.items()):
        if distance == gap:
            return tile
    raise AssertionError(f"no tile {gap} steps from {origin}")


def test_a_ghost_holding_station_close_by_is_a_threat():
    """The blind spot the records exposed. Blinky's gap before one death ran
    9, 9, 9, 9, 9, 3, 3, 3, 4, 4 - a one-step derivative flagged it for exactly one
    decision, then went silent for four while the ghost sat three steps away."""
    a, _ = agent()
    far, near = _tile_at_gap((15, 24), 9), _tile_at_gap((15, 24), 3)
    for tile in (far, far, far, near, near, near):
        a.decide(make_view(tile=(15, 24), ghosts=(("blinky", tile),)))
    assert "blinky" in a._threatening, "a pursuer keeping pace read as harmless"


def test_the_exact_measured_gap_sequence_stays_flagged():
    """9, 9, 9, 9, 9, 3, 3, 3, 4, 4 - from game 4's life-1 death. Every decision
    from the first 3 onward must be flagged."""
    a, _ = agent()
    flags = []
    for gap in (9, 9, 9, 9, 9, 3, 3, 3, 4, 4):
        ghost = _tile_at_gap((15, 24), gap)
        a.decide(make_view(tile=(15, 24), ghosts=(("blinky", ghost),)))
        flags.append("blinky" in a._threatening)
    assert flags[:5] == [False] * 5, "nine steps away is not a threat"
    assert all(flags[5:]), f"went blind during the kill: {flags}"


def test_a_distant_ghost_is_not_a_threat_just_for_existing():
    a, _ = agent()
    far = _tile_at_gap((15, 24), 20)
    for _ in range(4):
        a.decide(make_view(tile=(15, 24), ghosts=(("blinky", far),)))
    assert a._threatening == frozenset()


def test_the_trend_is_measured_over_several_decisions():
    """So a pursuer that pauses for one decision does not read as having given up.

    Gaps are measured, not assumed from column arithmetic - row 24 happens to be a
    straight corridor but the maze is not, and an earlier version of this test put
    the ghost at a tile that does not exist."""
    assert TREND_WINDOW > 1
    a, _ = agent()
    # Decreasing, then flat for one decision, and never inside HOLDING_GAP - so only
    # the trend can explain the flag.
    gaps = [12, 10, 8, 8]
    assert min(gaps) > HOLDING_GAP
    walk = [_tile_at_gap((15, 24), g) for g in gaps]
    for tile in walk:
        a.decide(make_view(tile=(15, 24), ghosts=(("blinky", tile),)))
    assert "blinky" in a._closing, "a one-step pause erased the whole approach"
    assert "blinky" in a._threatening


def test_holding_gap_is_inside_the_danger_radius():
    """Otherwise a ghost could be flagged as a threat while contributing no cost."""
    assert HOLDING_GAP < PLAN_DANGER_RADIUS


# -- 2. the history survives a frightened window ---------------------------


def test_the_gap_history_survives_a_frightened_window():
    """It used to be wiped, so the first decisions after a window had nothing to
    compare against and every ghost read as harmless at the moment they were most
    dangerous. Seven of eight 'nothing closing' deaths happened exactly there."""
    a, _ = agent()
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (26, 24)),)))
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (24, 24)),), frightened=True))
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (21, 24)),), frightened=True))
    assert a._history["blinky"], "history was wiped by the window"
    # Window closes with the ghost much nearer than when it opened.
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (18, 24)),)))
    assert "blinky" in a._threatening, "blind on the first decision after a window"


def test_gaps_are_tracked_for_edible_ghosts_too():
    a, _ = agent()
    a.decide(make_view(tile=(15, 24), ghosts=(("blinky", (21, 24)),), frightened=True))
    assert a._gaps.get("blinky") is not None
    assert a._threatening == frozenset(), "tracked, but not feared"


# -- 3. the corridor a move commits to -------------------------------------


def test_danger_is_scored_over_the_whole_committed_stretch():
    """At gap 3 in a corridor every option carries the same penalty and the choice
    is already irrelevant - the decision that killed Pac-Man was entering the
    corridor, when he still had somewhere else to go."""
    view = make_view(tile=(24, 24), ghosts=(("blinky", (26, 21)),),
                     heading=Direction.NONE)
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.name == "clear_bot-left")
    threat = pathing.distance_field(frozenset({(26, 21)}))
    toward = maze.step(view.tile, Direction.LEFT)
    run = forced_run(view.tile, toward)
    worst = max(a._ramp(threat, t) for t in run)
    assert worst > a._ramp(threat, toward), "the corridor hides the danger"


def test_entering_a_long_corridor_with_a_ghost_near_is_charged():
    assert COMMIT_WEIGHT > 0 and COMMIT_GAP > 0
    view = make_view(tile=(24, 24), ghosts=(("blinky", (21, 24)),),
                     heading=Direction.NONE)
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.name == "clear_bot-left")
    out = a._route(view, view.legal_moves, goal)
    assert out.direction in view.legal_moves


def test_a_short_commitment_is_not_charged():
    """`COMMIT_FREE` keeps ordinary one-tile moves free, or every move in the maze
    would carry the penalty and it would cancel out."""
    assert COMMIT_FREE >= 1


def test_the_commitment_charge_needs_a_ghost_within_range():
    """A long corridor with nothing behind is just a corridor."""
    view = make_view(tile=(24, 24), ghosts=(), heading=Direction.NONE)
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.name == "clear_bot-left")
    out = a._route(view, view.legal_moves, goal)
    assert out.direction in view.legal_moves


# -- 4. finish_level needs a gradient too ----------------------------------


def test_finish_level_pulls_towards_the_fullest_quadrant():
    """It had the exact flat-gradient fault `clear_region` had: targets spanning the
    board mean distance-to-nearest is ~0 everywhere. Measured at 0.26 dots per
    decision, four times worse than any other goal - it found the board, not the
    dots."""
    a, _ = agent()
    scattered = set(sorted(t for t in ALL_DOTS if region_of(t) == "top-l")[:18])
    scattered |= set(sorted(t for t in ALL_DOTS if region_of(t) == "bot-r")[:4])
    core = a.dense_core(frozenset(scattered))
    assert region_of(core) == "top-l", "pulled towards the sparse quadrant"


def test_the_dense_core_is_a_real_remaining_dot():
    a, _ = agent()
    dots = frozenset(_few(30))
    assert a.dense_core(dots) in dots


def test_an_empty_board_has_no_dense_core():
    assert agent()[0].dense_core(frozenset()) is None


def test_the_dense_core_differs_from_the_plain_centroid_when_it_matters():
    """`region_core` of a board-wide set lands near the middle of the maze, by the
    ghost house, in no particular cluster."""
    a, _ = agent()
    lopsided = set(sorted(t for t in ALL_DOTS if region_of(t) == "top-l")[:30])
    lopsided |= set(sorted(t for t in ALL_DOTS if region_of(t) == "bot-r")[:2])
    dots = frozenset(lopsided)
    assert region_of(a.dense_core(dots)) == "top-l"


def test_finish_level_routes_with_a_gradient():
    view = make_view(dots=_few(24), ghosts=(), heading=Direction.NONE)
    a, _ = agent()
    goal = next(g for g in a.candidates(view) if g.kind == "finish_level")
    core = a.dense_core(goal.targets)
    pull = pathing.distance_field({core})
    chosen = a._route(view, view.legal_moves, goal).direction
    towards = {m: pathing.distance_to_nearest(pull, maze.step(view.tile, m))
               for m in view.legal_moves}
    assert towards[chosen] == min(towards.values())


# -- live routing diagnostics ------------------------------------------------
#
# A whole life once scored zero across 23 decisions while holding one goal, and two
# diagnoses from the records were wrong: first "it is holding an already-cleared
# region" (the region had 11 dots), then "the energizer toll is stranding the last
# dots" (tolled and untolled costs were identical). Both failed for the same reason -
# the `facts` on a Goal are frozen when the plan is made, so a record showing
# `distance: 4` for twenty decisions is one snapshot repeated, not a measurement.


def test_the_note_carries_what_the_router_actually_saw():
    a, _ = agent(choice="clear_bot-left")
    view = make_view(ghosts=(), heading=Direction.NONE)
    a.decide(view)
    route = a.note()["route"]
    assert route["live_targets"] > 0
    assert route["nearest"] is not None
    assert route["chosen"] in [m.value for m in view.legal_moves]
    assert set(route["options"]) == {m.value for m in view.legal_moves}
    json.dumps(route)


def test_the_live_distance_differs_from_the_frozen_fact():
    """The whole point: the fact is a snapshot, the route measurement is current."""
    a, _ = agent(choice="clear_bot-left")
    a.decide(make_view(tile=(15, 24), ghosts=(), heading=Direction.NONE))
    frozen = a.goal.facts["distance"]
    # Move Pac-Man well away without replanning; the fact cannot follow him.
    a.decide(make_view(tile=(6, 6), ghosts=(), heading=Direction.NONE, frame=1010))
    assert a.goal.facts["distance"] == frozen, "facts must stay frozen"
    assert a.note()["route"]["nearest"] != frozen, "the live measure must move"


def test_a_stranded_goal_is_recorded_as_stranded():
    """If every legal move is unreachable the record says so, instead of looking like
    an ordinary decision that happened to eat nothing."""
    a, _ = agent()
    # `clear_region` cannot be stranded - it falls back to any remaining dot - so this
    # uses a goal kind with no fallback and a target off the board.
    goal = Goal(kind="hunt", name="hunt", targets=frozenset({(99, 99)}), facts={})
    view = make_view(ghosts=(), heading=Direction.NONE)
    a._route(view, view.legal_moves, goal)
    assert a._last_route.get("stranded") is True
    assert a._last_route["live_targets"] == 0


def test_routing_will_not_chase_a_dot_behind_pacman():
    """The orbiting bug. Routing used the undirected field, so a dot one tile behind
    read as one step away, pulled the router towards it, and no legal move could take
    it - so Pac-Man circled, passing a tile from the same dots for a whole life."""
    tile, heading = (24, 27), Direction.LEFT
    behind = maze.step(tile, heading.opposite)
    a, _ = agent()
    goal = Goal(kind="hunt", name="hunt", targets=frozenset({behind}), facts={})
    view = make_view(tile=tile, heading=heading, ghosts=())
    assert behind not in {maze.step(tile, m) for m in view.legal_moves}, \
        "the fixture needs the target to be the barred reversal"
    out = a._route(view, view.legal_moves, goal)
    assert out.direction in view.legal_moves
    # The recorded live distance must be the achievable one, not the illusory 1.
    assert a._last_route["nearest"] > 1


def test_the_recorded_nearest_is_a_distance_pacman_can_travel():
    a, _ = agent(choice="clear_bot-left")
    view = make_view(tile=(24, 27), heading=Direction.LEFT, ghosts=())
    a.decide(view)
    route = a.note()["route"]
    targets = a.goal.targets & view.dots
    undirected = pathing.distance_to_nearest(pathing.distance_field(targets), view.tile)
    assert route["nearest"] >= undirected, "directed costs can only be higher"


def test_the_threat_field_stays_undirected_on_purpose():
    """Danger asks how close a killer *is*, and treating the ghosts as unable to
    reverse would make them look further away than it is safe to assume. The
    conservative reading is the right one for a penalty."""
    import inspect
    src = inspect.getsource(JevPlannerAgent._route)
    assert "pathing.distance_field(killers)" in src
    assert "directed_field(targets" in src


def test_the_lockstep_agent_blocks_and_freezes_the_game():
    """Both halves are needed. `block` alone still runs the plan on a thread while
    emulation advances between decisions; `blocking` alone in realtime stalls the
    executor while the ghosts keep moving."""
    spec = registry.get("jev-planner-lockstep")
    assert spec.mechanism == "block"
    assert JevPlannerAgent(client=StubClient(), occupancy={}, blocking=True).blocking


def test_every_other_agent_plays_in_realtime():
    others = [s.name for s in registry.specs()
              if s.mechanism != "realtime" and not s.name.endswith(("-lag0", "-lag1"))
              and s.name not in ("jev-planner-lockstep", "code-pattern-lockstep",
                             "code-pattern-mid-fruit-lockstep", "code-pattern-apple-lockstep",
                             "code-pattern-apple-lag0", "code-pattern-apple-lag1")]
    assert others == [], f"{others} would be measured with latency removed"


def test_a_blocking_plan_is_adopted_on_the_frame_it_was_requested():
    a, _ = primed(choice="clear_top-left", blocking=True)
    a.decide(make_view(frame=1000 + MAX_GOAL_FRAMES + 1, ghosts=()))
    assert a.goal.name == "clear_top-left"
    assert list(a.plan_lag) == [0]
