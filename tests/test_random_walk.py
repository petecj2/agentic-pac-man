"""Tier 0: the naive random-walk policy. Pure logic, no emulator."""

from __future__ import annotations

from collections import Counter

from agentic_pac_man.agents.base import Agent, Instruction
from agentic_pac_man.agents.random_walk import MOVES, RandomWalkAgent
from agentic_pac_man.game.state import GameView
from agentic_pac_man.mame.protocol import Direction

#: The walk re-rolls every ``decide_every`` frames, so tests step in those units.
CADENCE = 10


def _view(frame: int) -> GameView:
    """The walk ignores everything about the game except the frame number."""
    return GameView(frame=frame)


def _moves(agent: RandomWalkAgent, n: int) -> list[Instruction]:
    """Collect ``n`` movement instructions, skipping the HOLD frames between."""
    out: list[Instruction] = []
    frame = 0
    while len(out) < n:
        frame += 1
        reply = agent.decide(_view(frame))
        if reply is not Instruction.HOLD:
            out.append(reply)
    return out


def test_satisfies_the_agent_protocol():
    assert isinstance(RandomWalkAgent(), Agent)


def test_holds_between_rolls():
    """HOLD is the explicit 'change nothing' reply, not an absent return value."""
    agent = RandomWalkAgent(seed=1, decide_every=CADENCE)
    for frame in range(1, CADENCE):
        assert agent.decide(_view(frame)) is Instruction.HOLD, frame
    assert agent.decide(_view(CADENCE)).is_movement


def test_keeps_its_own_cadence():
    """Tier 0's rhythm is the policy, not a concession to cost, so it is in here."""
    agent = RandomWalkAgent(seed=1, decide_every=CADENCE)
    moved = [f for f in range(1, 101) if agent.decide(_view(f)).is_movement]
    assert moved == list(range(CADENCE, 101, CADENCE))


def test_only_ever_returns_instructions():
    agent = RandomWalkAgent(seed=7)
    for frame in range(1, 200):
        assert isinstance(agent.decide(_view(frame)), Instruction)


def test_same_seed_is_reproducible():
    """Runs have to be replayable, so the seed must fully determine the walk."""
    assert _moves(RandomWalkAgent(seed=99), 50) == _moves(RandomWalkAgent(seed=99), 50)


def test_different_seeds_diverge():
    assert _moves(RandomWalkAgent(seed=1), 50) != _moves(RandomWalkAgent(seed=2), 50)


def test_never_releases_or_holds_as_a_movement():
    moves = _moves(RandomWalkAgent(seed=7), 200)
    assert Instruction.RELEASE not in moves
    assert all(m.is_movement for m in moves)


def test_avoids_immediate_reversal_by_default():
    """A reversal undoes the previous decision; the walk would just oscillate."""
    moves = _moves(RandomWalkAgent(seed=11, avoid_reversal=True), 400)
    for i, (prev, nxt) in enumerate(zip(moves, moves[1:])):
        assert nxt.direction is not prev.direction.opposite, f"reversed at step {i}"


def test_allow_reversal_does_reverse():
    moves = _moves(RandomWalkAgent(seed=11, avoid_reversal=False), 400)
    assert any(
        nxt.direction is prev.direction.opposite for prev, nxt in zip(moves, moves[1:])
    )


def test_covers_all_four_directions():
    seen = {m.direction for m in _moves(RandomWalkAgent(seed=3), 400)}
    assert seen == set(MOVES)


def test_roughly_uniform():
    """Not a strict statistical test - just catches a direction being starved."""
    seen = Counter(m.direction for m in _moves(RandomWalkAgent(seed=5), 2000))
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
