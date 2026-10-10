"""Tier 1: random choice among legal moves. Pure logic, no emulator.

The policy is now only the *choice*. Deciding when to decide belongs to the runner
(``Trigger.DECISION_POINT``) and is covered in test_runner.py, which is where the
arrival, off-field and blocked-heading cases moved.

Tiles are real coordinates from the frozen maze, so these exercise the actual
geometry rather than a fixture.
"""

from __future__ import annotations

from collections import Counter

import pytest

from agentic_pac_man.agents.base import Agent, Instruction
from agentic_pac_man.agents.random_intersection import RandomIntersectionAgent
from agentic_pac_man.game import maze, vram
from agentic_pac_man.game.state import GameView
from agentic_pac_man.mame.protocol import Direction


def _view(tile, heading=Direction.NONE, frame=1000) -> GameView:
    """A view standing on ``tile``, with the pixel position that implies."""
    col, row = tile
    pixel = ((col + vram.PIXEL_COL_OFFSET) * vram.TILE_PX, row * vram.TILE_PX)
    return GameView(frame=frame, heading=heading, pixel=pixel, tile=tile)


JUNCTION = next(t for t in maze.all_decision_points() if len(maze.open_directions(t)) > 2)


def test_satisfies_the_agent_protocol():
    assert isinstance(RandomIntersectionAgent(), Agent)


def test_returns_an_instruction():
    agent = RandomIntersectionAgent(seed=1)
    assert isinstance(agent.decide(_view(JUNCTION)), Instruction)


def test_chooses_a_legal_move_everywhere_in_the_maze():
    """Across every decision point and every approach, never choose a wall."""
    agent = RandomIntersectionAgent(seed=7)
    for tile in maze.all_decision_points():
        for heading in (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT):
            chosen = agent.decide(_view(tile, heading=heading))
            assert chosen.is_movement, (tile, heading)
            assert chosen.direction in maze.legal_moves(tile, heading)
            assert maze.step(tile, chosen.direction) is not None


def test_does_not_reverse_unless_forced():
    agent = RandomIntersectionAgent(seed=3)
    for tile in maze.all_decision_points():
        ways = maze.open_directions(tile)
        if len(ways) < 2:
            continue
        for heading in ways:
            chosen = agent.decide(_view(tile, heading=heading))
            assert chosen.direction is not heading.opposite, (tile, heading)


def test_never_wedged_without_a_legal_move():
    """Refusing reversal where it is the only way on would wedge Pac-Man against a
    wall. The true maze has no dead ends (the two "alcoves" the first grid had were the
    READY banner), so check the general property: from every walkable tile, on every
    heading, some move is legal."""
    for tile in maze.all_open_tiles():
        for heading in maze.open_directions(tile):
            assert maze.legal_moves(tile, heading), (tile, heading)


def test_holds_when_there_is_nothing_legal():
    """Unreachable through the trigger, but holding is the honest fallback."""
    agent = RandomIntersectionAgent(seed=1)
    assert agent.decide(GameView(frame=1, tile=None)) is Instruction.HOLD


def test_counts_its_decisions():
    agent = RandomIntersectionAgent(seed=1)
    for tile in maze.all_decision_points()[:5]:
        agent.decide(_view(tile))
    assert agent.decisions == 5


def test_same_seed_is_reproducible():
    tiles = maze.all_decision_points()[:40]
    a = [RandomIntersectionAgent(seed=5).decide(_view(t)) for t in tiles]
    b = [RandomIntersectionAgent(seed=5).decide(_view(t)) for t in tiles]
    assert a == b


def test_choices_are_spread_across_the_legal_options():
    """At a 4-way junction, all legal moves should come up over many rolls."""
    four_way = [t for t in maze.all_open_tiles() if len(maze.open_directions(t)) == 4]
    if not four_way:
        pytest.skip("this maze has no 4-way junctions")
    tile = four_way[0]
    agent = RandomIntersectionAgent(seed=11)
    seen = Counter(
        agent.decide(_view(tile, heading=Direction.NONE)).direction for _ in range(400)
    )
    assert set(seen) == set(maze.open_directions(tile)), seen
