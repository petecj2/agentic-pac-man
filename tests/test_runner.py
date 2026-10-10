"""The agent boundary: triggering, validation, failure handling, timing.

This is where the arrival / off-field / blocked-heading cases live now. They were
three bugs when they lived inside a policy, so they are tested once here and every
agent gets the behaviour for free.
"""

from __future__ import annotations

import time

import pytest

from agentic_pac_man.agents.base import (
    AgentSpec,
    Capability,
    Instruction,
    OnFailure,
    Trigger,
)
from agentic_pac_man.agents.runner import AgentRunner, RunnerStats
from agentic_pac_man.game import maze, vram
from agentic_pac_man.game.state import GameView
from agentic_pac_man.mame.protocol import Direction

JUNCTION = next(t for t in maze.all_decision_points() if len(maze.open_directions(t)) > 2)
CORRIDOR = next(
    t for t in maze.all_open_tiles()
    if not maze.is_decision_point(t) and len(maze.open_directions(t)) == 2
)


def _view(tile, heading=Direction.NONE, frame=1000) -> GameView:
    if tile is None:
        return GameView(frame=frame, heading=heading, pixel=(0, 0), tile=None)
    col, row = tile
    pixel = ((col + vram.PIXEL_COL_OFFSET) * vram.TILE_PX, row * vram.TILE_PX)
    return GameView(frame=frame, heading=heading, pixel=pixel, tile=tile)


class Fixed:
    """A policy that always answers the same thing."""

    def __init__(self, reply, name="fixed"):
        self.name = name
        self.reply = reply
        self.calls = 0

    def decide(self, view):
        self.calls += 1
        return self.reply


class Boom:
    name = "boom"

    def __init__(self, exc=RuntimeError("model timed out")):
        self.exc = exc
        self.calls = 0

    def decide(self, view):
        self.calls += 1
        raise self.exc


def _spec(trigger=Trigger.EVERY_FRAME, **kw) -> AgentSpec:
    return AgentSpec(name="t", tier=0, summary="fixture", trigger=trigger, **kw)


def _strict(agent, **kw) -> AgentRunner:
    return AgentRunner(agent, _spec(strict_moves=True), **kw)


def _runner(agent, trigger=Trigger.EVERY_FRAME, **kw) -> AgentRunner:
    return AgentRunner(agent, _spec(trigger), **kw)


# -- triggering: EVERY_FRAME -----------------------------------------------


def test_every_frame_always_asks():
    agent = Fixed(Instruction.HOLD)
    runner = _runner(agent)
    for frame in range(10):
        assert runner.step(_view(CORRIDOR, frame=frame)).invoked
    assert agent.calls == 10


def test_every_frame_asks_even_off_the_playfield():
    """Tier 0 knows nothing, including whether it is in a game."""
    agent = Fixed(Instruction.HOLD)
    runner = _runner(agent)
    assert runner.step(_view(None)).invoked
    assert agent.calls == 1


# -- triggering: DECISION_POINT --------------------------------------------


def test_decision_point_asks_on_arrival_at_a_junction():
    agent = Fixed(Instruction.UP)
    runner = _runner(agent, Trigger.DECISION_POINT)
    assert runner.step(_view(JUNCTION)).invoked
    assert agent.calls == 1


def test_decision_point_asks_once_while_crossing_the_tile():
    agent = Fixed(Instruction.UP)
    runner = _runner(agent, Trigger.DECISION_POINT)
    runner.step(_view(JUNCTION, frame=1000))
    for frame in range(1001, 1012):
        assert not runner.step(_view(JUNCTION, frame=frame)).invoked, frame
    assert agent.calls == 1


def test_decision_point_asks_again_on_returning_to_the_same_junction():
    """Arrival is compared against the previous frame's tile, not the last decided.

    Comparing against the last decided tile silently suppresses every return
    visit, and Pac-Man revisits junctions constantly - reversing out of a dead end
    brings him straight back to the one he just left.
    """
    agent = Fixed(Instruction.UP)
    runner = _runner(agent, Trigger.DECISION_POINT)
    # The corridor heading must be one that is actually open there, or the
    # blocked-heading trigger fires and this stops testing arrival.
    travelling = maze.open_directions(CORRIDOR)[0]
    runner.step(_view(JUNCTION, frame=1000))
    assert not runner.step(_view(CORRIDOR, heading=travelling, frame=1010)).invoked
    assert runner.step(_view(JUNCTION, frame=1020)).invoked, "return suppressed"
    assert agent.calls == 2


def test_decision_point_stays_quiet_in_a_corridor():
    agent = Fixed(Instruction.UP)
    runner = _runner(agent, Trigger.DECISION_POINT)
    heading = maze.open_directions(CORRIDOR)[0]
    assert not runner.step(_view(CORRIDOR, heading=heading)).invoked
    assert agent.calls == 0


def test_decision_point_never_asks_off_the_playfield():
    """Position reads 0 during boot and death; that is noise, not a decision."""
    agent = Fixed(Instruction.UP)
    runner = _runner(agent, Trigger.DECISION_POINT)
    for frame in range(1000, 1050):
        assert not runner.step(_view(None, frame=frame)).invoked
    assert agent.calls == 0


def test_decision_point_asks_again_after_a_respawn():
    """Leaving the field resets arrival, so respawning on the same tile still asks."""
    agent = Fixed(Instruction.UP)
    runner = _runner(agent, Trigger.DECISION_POINT)
    runner.step(_view(JUNCTION, frame=1000))
    runner.step(_view(None, frame=1001))
    assert runner.step(_view(JUNCTION, frame=1002)).invoked
    assert agent.calls == 2


def test_decision_point_asks_when_the_heading_is_blocked():
    """A heading into a wall stops Pac-Man dead on a corridor tile."""
    blocked = next(
        d for d in (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT)
        if d not in maze.open_directions(CORRIDOR)
    )
    agent = Fixed(Instruction.UP)
    runner = _runner(agent, Trigger.DECISION_POINT)
    runner.step(_view(CORRIDOR, heading=blocked, frame=1000))
    # Same tile, so not an arrival - but still blocked, so still asked.
    assert runner.step(_view(CORRIDOR, heading=blocked, frame=1001)).invoked
    assert agent.calls == 2


def test_decision_point_asks_at_a_corner():
    """The most forced decision left in the maze: one way on. (The first grid's two
    dead ends were the READY banner; the true maze has none.)"""
    corner = next(t for t in maze.all_decision_points()
                  if len(maze.open_directions(t)) == 2)
    agent = Fixed(Instruction.HOLD)
    runner = _runner(agent, Trigger.DECISION_POINT)
    a, b = maze.open_directions(corner)
    assert runner.step(_view(corner, heading=a.opposite)).invoked


# -- the six instructions --------------------------------------------------


def test_hold_sends_nothing():
    step = _runner(Fixed(Instruction.HOLD)).step(_view(CORRIDOR))
    assert step.instruction is Instruction.HOLD
    assert step.direction is None
    assert not step.changes_input


def test_release_maps_to_direction_none():
    """The release path had never been exercised before this existed."""
    step = _runner(Fixed(Instruction.RELEASE)).step(_view(CORRIDOR))
    assert step.instruction is Instruction.RELEASE
    assert step.direction is Direction.NONE
    assert step.changes_input


@pytest.mark.parametrize("name", ["UP", "DOWN", "LEFT", "RIGHT"])
def test_movement_instructions_carry_their_direction(name):
    instruction = Instruction(name)
    assert instruction.is_movement
    assert instruction.direction is Direction(name)


def test_hold_and_release_are_not_movement():
    assert not Instruction.HOLD.is_movement
    assert not Instruction.RELEASE.is_movement


# -- coercion --------------------------------------------------------------


def test_none_is_coerced_to_hold():
    """A Python policy is allowed to be lazy; the protocol is still the enum."""
    step = _runner(Fixed(None)).step(_view(CORRIDOR))
    assert step.instruction is Instruction.HOLD
    assert step.violation is None


def test_a_bare_direction_is_coerced():
    legal = maze.open_directions(CORRIDOR)[0]
    step = _runner(Fixed(legal)).step(_view(CORRIDOR))
    assert step.instruction is Instruction.of(legal)
    assert step.violation is None


def test_direction_none_is_coerced_to_release():
    step = _runner(Fixed(Direction.NONE)).step(_view(CORRIDOR))
    assert step.instruction is Instruction.RELEASE
    assert step.violation is None


def test_a_string_is_accepted():
    """This is the shape a model returns."""
    legal = maze.open_directions(CORRIDOR)[0]
    step = _runner(Fixed(f"  {legal.value.lower()} ")).step(_view(CORRIDOR))
    assert step.instruction is Instruction.of(legal)
    assert step.violation is None


def test_an_unparseable_string_is_a_violation():
    """No fuzzy matching: guessing at near-misses hides a prompt that is broken."""
    step = _runner(Fixed("NORTH")).step(_view(CORRIDOR))
    assert step.violation is not None
    assert "unparseable" in step.violation
    assert step.instruction is Instruction.HOLD
    assert step.substituted


def test_a_wrong_type_is_a_violation():
    step = _runner(Fixed(42)).step(_view(CORRIDOR))
    assert step.violation is not None
    assert "wrong type" in step.violation


# -- illegal moves ---------------------------------------------------------


def _wall_at(tile) -> Direction:
    return next(
        d for d in (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT)
        if d not in maze.open_directions(tile)
    )


def test_a_wall_move_is_allowed_by_default():
    """Holding into a wall is pre-turning: Pac-Man buffers it and takes the corner.

    Refusing it by default silently removed the technique from the tier-0 baseline
    and improved its score, which is the opposite of what a control should do.
    """
    wall = _wall_at(CORRIDOR)
    step = _runner(Fixed(Instruction.of(wall))).step(_view(CORRIDOR))
    assert step.instruction is Instruction.of(wall)
    assert step.violation is None
    assert not step.substituted


def test_a_wall_move_is_counted_even_when_allowed():
    """The rate is a quality signal whether or not it is refused."""
    runner = _runner(Fixed(Instruction.of(_wall_at(CORRIDOR))))
    for frame in range(3):
        runner.step(_view(CORRIDOR, frame=frame))
    assert runner.stats.illegal_moves == 3
    assert runner.stats.total_violations == 0


def test_strict_moves_refuses_a_wall_move():
    """An agent standing at a junction and choosing a wall is making a mistake."""
    wall = _wall_at(CORRIDOR)
    step = _strict(Fixed(Instruction.of(wall))).step(_view(CORRIDOR))
    assert step.violation is not None
    assert "illegal move" in step.violation
    assert step.substituted


def test_strict_wall_moves_do_not_count_toward_the_abort_streak():
    """A misread board is a quality problem, not a broken agent."""
    runner = _strict(Fixed(Instruction.of(_wall_at(CORRIDOR))), max_consecutive_failures=2)
    assert not any(runner.step(_view(CORRIDOR, frame=f)).abort for f in range(6))


def test_a_legal_move_is_passed_through():
    legal = maze.open_directions(JUNCTION)[0]
    step = _runner(Fixed(Instruction.of(legal))).step(_view(JUNCTION))
    assert step.violation is None
    assert step.direction is legal
    assert not step.substituted


def test_legality_is_not_checked_off_the_playfield():
    """There is no tile to be illegal on; it would be a false positive."""
    step = _runner(Fixed(Instruction.UP)).step(_view(None))
    assert step.violation is None


# -- exceptions ------------------------------------------------------------


def test_an_exception_does_not_escape():
    agent = Boom()
    step = _runner(agent).step(_view(CORRIDOR))
    assert step.violation is not None
    assert "RuntimeError" in step.violation
    assert step.instruction is Instruction.HOLD
    assert agent.calls == 1


def test_exceptions_are_counted():
    runner = _runner(Boom())
    for frame in range(3):
        runner.step(_view(CORRIDOR, frame=frame))
    assert runner.stats.exceptions == 3


# -- failure policies ------------------------------------------------------


def test_hold_policy_keeps_the_current_direction():
    step = _runner(Fixed("garbage"), on_failure=OnFailure.HOLD).step(_view(JUNCTION))
    assert step.instruction is Instruction.HOLD


def test_random_legal_policy_substitutes_a_legal_move():
    step = _runner(
        Fixed("garbage"), on_failure=OnFailure.RANDOM_LEGAL
    ).step(_view(JUNCTION, heading=Direction.NONE))
    assert step.instruction.is_movement
    assert step.instruction.direction in maze.legal_moves(JUNCTION, Direction.NONE)
    assert step.substituted


def test_abort_policy_aborts_on_the_first_failure():
    step = _runner(Fixed("garbage"), on_failure=OnFailure.ABORT).step(_view(JUNCTION))
    assert step.abort


def test_consecutive_failures_eventually_abort():
    """A permanently broken agent should end the episode, not emit junk forever."""
    runner = _runner(Fixed("garbage"), max_consecutive_failures=3)
    aborted = [runner.step(_view(JUNCTION, frame=f)).abort for f in range(5)]
    assert aborted == [False, False, True, True, True]


def test_a_success_resets_the_failure_streak():
    class Flaky:
        name = "flaky"

        def __init__(self):
            self.n = 0

        def decide(self, view):
            self.n += 1
            if self.n % 2:
                return "garbage"
            return Instruction.of(maze.open_directions(JUNCTION)[0])

    runner = _runner(Flaky(), max_consecutive_failures=2)
    assert [runner.step(_view(JUNCTION, frame=f)).abort for f in range(8)] == [False] * 8


def test_substituting_does_not_perturb_the_agents_own_rng():
    """The fallback uses a separate RNG, or runs stop being reproducible."""
    a = _runner(Fixed("garbage"), on_failure=OnFailure.RANDOM_LEGAL, seed=5)
    b = _runner(Fixed("garbage"), on_failure=OnFailure.RANDOM_LEGAL, seed=5)
    steps_a = [a.step(_view(JUNCTION, frame=f)).instruction for f in range(6)]
    steps_b = [b.step(_view(JUNCTION, frame=f)).instruction for f in range(6)]
    assert steps_a == steps_b


# -- timing and stats ------------------------------------------------------


def test_latency_is_measured():
    class Slow:
        name = "slow"

        def decide(self, view):
            time.sleep(0.02)
            return Instruction.HOLD

    step = _runner(Slow()).step(_view(CORRIDOR))
    assert step.latency >= 0.02


def test_latency_is_zero_when_not_invoked():
    runner = _runner(Fixed(Instruction.UP), Trigger.DECISION_POINT)
    step = runner.step(_view(None))
    assert not step.invoked
    assert step.latency == 0.0


def test_stats_tally_instructions():
    runner = _runner(Fixed(Instruction.HOLD))
    for frame in range(4):
        runner.step(_view(CORRIDOR, frame=frame))
    assert runner.stats.invocations == 4
    assert runner.stats.instructions["HOLD"] == 4


def test_stats_to_json_is_serialisable():
    import json

    runner = _runner(Fixed(Instruction.HOLD))
    runner.step(_view(CORRIDOR))
    json.dumps(runner.stats.to_json())


def test_percentiles_on_an_empty_history():
    assert RunnerStats().percentile(50) is None


def test_percentiles_are_ordered():
    stats = RunnerStats(latencies=[0.1, 0.2, 0.3, 0.4, 1.0])
    assert stats.percentile(50) <= stats.percentile(95)
    assert stats.percentile(95) <= max(stats.latencies)


def test_violations_are_grouped_by_kind():
    runner = _runner(Fixed("NORTH"))
    for frame in range(3):
        runner.step(_view(CORRIDOR, frame=frame))
    assert runner.stats.total_violations == 3


# -- integration with a real policy ----------------------------------------


def test_a_real_tier_one_agent_never_violates():
    """The policy reads legal_moves, so the runner should never have to correct it."""
    from agentic_pac_man.agents.random_intersection import RandomIntersectionAgent

    runner = AgentRunner(
        RandomIntersectionAgent(seed=3),
        _spec(Trigger.DECISION_POINT, requires=frozenset({Capability.MAZE})),
    )
    for i, tile in enumerate(maze.all_decision_points()):
        step = runner.step(_view(tile, frame=1000 + i))
        assert step.violation is None, (tile, step.violation)
    assert runner.stats.total_violations == 0
    assert runner.stats.substitutions == 0
