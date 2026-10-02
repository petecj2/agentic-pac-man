"""The naive random-walk policy. Pure logic, no emulator."""

from __future__ import annotations

from collections import Counter

from agentic_pac_man.agents.base import Agent
from agentic_pac_man.agents.random_walk import MOVES, RandomWalkAgent
from agentic_pac_man.mame.protocol import Direction, State


def _state(frame: int = 0) -> State:
    """The walk ignores state entirely; this just satisfies the signature."""
    return State(frame=frame, raw={})


def test_satisfies_the_agent_protocol():
    assert isinstance(RandomWalkAgent(), Agent)


def test_same_seed_is_reproducible():
    """Runs have to be replayable, so the seed must fully determine the walk."""
    a = [RandomWalkAgent(seed=99).decide(_state(i)) for i in range(50)]
    b = [RandomWalkAgent(seed=99).decide(_state(i)) for i in range(50)]
    assert a == b


def test_different_seeds_diverge():
    a = [RandomWalkAgent(seed=1).decide(_state(i)) for i in range(50)]
    b = [RandomWalkAgent(seed=2).decide(_state(i)) for i in range(50)]
    assert a != b


def test_never_returns_none():
    agent = RandomWalkAgent(seed=7)
    assert all(agent.decide(_state(i)) in MOVES for i in range(200))


def test_avoids_immediate_reversal_by_default():
    """A reversal undoes the previous decision; the walk would just oscillate."""
    agent = RandomWalkAgent(seed=11, avoid_reversal=True)
    previous = agent.decide(_state(0))
    for i in range(1, 500):
        chosen = agent.decide(_state(i))
        assert chosen is not previous.opposite, f"reversed at step {i}"
        previous = chosen


def test_allow_reversal_does_reverse():
    agent = RandomWalkAgent(seed=11, avoid_reversal=False)
    previous = agent.decide(_state(0))
    reversals = 0
    for i in range(1, 500):
        chosen = agent.decide(_state(i))
        reversals += chosen is previous.opposite
        previous = chosen
    assert reversals > 0


def test_covers_all_four_directions():
    agent = RandomWalkAgent(seed=3)
    seen = Counter(agent.decide(_state(i)) for i in range(400))
    assert set(seen) == set(MOVES)


def test_roughly_uniform():
    """Not a strict statistical test - just catches a badly skewed choice."""
    agent = RandomWalkAgent(seed=5)
    seen = Counter(agent.decide(_state(i)) for i in range(4000))
    for direction in MOVES:
        # Reversal exclusion biases away from exact uniformity, so the bound is
        # deliberately loose; this only catches a direction being starved.
        assert 0.15 < seen[direction] / 4000 < 0.40, seen


def test_tracks_last_direction():
    agent = RandomWalkAgent(seed=42)
    chosen = agent.decide(_state(0))
    assert agent.last is chosen
