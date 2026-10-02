"""Tier 0: the naive random-walk policy. Pure logic, no emulator."""

from __future__ import annotations

from collections import Counter

from agentic_pac_man.agents.base import Agent
from agentic_pac_man.agents.random_walk import MOVES, RandomWalkAgent
from agentic_pac_man.game.state import GameView
from agentic_pac_man.mame.protocol import Direction

#: The walk re-rolls every ``decide_every`` frames, so tests step in those units.
CADENCE = 10


def _view(frame: int) -> GameView:
    """The walk ignores everything about the game except the frame number."""
    return GameView(frame=frame)


def _decisions(agent: RandomWalkAgent, n: int) -> list[Direction]:
    """Collect ``n`` actual decisions, skipping the None frames in between."""
    out = []
    frame = 0
    while len(out) < n:
        frame += 1
        chosen = agent.decide(_view(frame))
        if chosen is not None:
            out.append(chosen)
    return out


def test_satisfies_the_agent_protocol():
    assert isinstance(RandomWalkAgent(), Agent)


def test_returns_none_between_rolls():
    """Returning None is how a policy declines to change the held direction."""
    agent = RandomWalkAgent(seed=1, decide_every=CADENCE)
    for frame in range(1, CADENCE):
        assert agent.decide(_view(frame)) is None, frame
    assert agent.decide(_view(CADENCE)) is not None


def test_decides_on_its_own_cadence():
    agent = RandomWalkAgent(seed=1, decide_every=CADENCE)
    decided = [f for f in range(1, 101) if agent.decide(_view(f)) is not None]
    assert decided == list(range(CADENCE, 101, CADENCE))


def test_same_seed_is_reproducible():
    """Runs have to be replayable, so the seed must fully determine the walk."""
    a = _decisions(RandomWalkAgent(seed=99), 50)
    b = _decisions(RandomWalkAgent(seed=99), 50)
    assert a == b


def test_different_seeds_diverge():
    assert _decisions(RandomWalkAgent(seed=1), 50) != _decisions(RandomWalkAgent(seed=2), 50)


def test_decisions_are_always_real_directions():
    assert all(d in MOVES for d in _decisions(RandomWalkAgent(seed=7), 200))


def test_avoids_immediate_reversal_by_default():
    """A reversal undoes the previous decision; the walk would just oscillate."""
    chosen = _decisions(RandomWalkAgent(seed=11, avoid_reversal=True), 400)
    for i, (prev, nxt) in enumerate(zip(chosen, chosen[1:])):
        assert nxt is not prev.opposite, f"reversed at step {i}"


def test_allow_reversal_does_reverse():
    chosen = _decisions(RandomWalkAgent(seed=11, avoid_reversal=False), 400)
    assert any(nxt is prev.opposite for prev, nxt in zip(chosen, chosen[1:]))


def test_covers_all_four_directions():
    assert set(_decisions(RandomWalkAgent(seed=3), 400)) == set(MOVES)


def test_roughly_uniform():
    """Not a strict statistical test - just catches a direction being starved."""
    seen = Counter(_decisions(RandomWalkAgent(seed=5), 2000))
    for direction in MOVES:
        # Reversal exclusion biases away from exact uniformity, so the bound is
        # deliberately loose.
        assert 0.15 < seen[direction] / 2000 < 0.40, seen


def test_ignores_the_board_entirely():
    """Tier 0 sees nothing: the same frame yields the same choice either way."""
    blind = RandomWalkAgent(seed=42)
    informed = RandomWalkAgent(seed=42)
    rich = GameView(frame=CADENCE, tile=(6, 2), heading=Direction.RIGHT,
                    score=1230, lives=2, dots=frozenset({(1, 2)}))
    assert blind.decide(_view(CADENCE)) == informed.decide(rich)
