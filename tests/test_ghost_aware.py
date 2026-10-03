"""Dot seeking with a danger penalty. Pure logic against the real maze."""

from __future__ import annotations

from agentic_pac_man.agents.base import Agent, Instruction
from agentic_pac_man.agents.ghost_aware import (
    DANGER_RADIUS,
    GhostAwareAgent,
)
from agentic_pac_man.game import maze, vram
from agentic_pac_man.game.ghosts import Ghost
from agentic_pac_man.game.memory_map import GameMode
from agentic_pac_man.game.state import GameView
from agentic_pac_man.mame.protocol import Direction

JUNCTION = next(t for t in maze.all_decision_points() if len(maze.open_directions(t)) > 2)


def _ghost(name, tile) -> Ghost:
    if tile is None:
        return Ghost(name=name, tile=None, pixel=None)
    col, row = tile
    return Ghost(name=name, tile=tile,
                 pixel=((col + vram.PIXEL_COL_OFFSET) * vram.TILE_PX, row * vram.TILE_PX))


def _view(tile=JUNCTION, heading=Direction.NONE, dots=None, ghost_tiles=(),
          frightened=False) -> GameView:
    col, row = tile
    return GameView(
        frame=1000, mode=GameMode.PLAYING, heading=heading, tile=tile,
        pixel=((col + vram.PIXEL_COL_OFFSET) * vram.TILE_PX, row * vram.TILE_PX),
        dots=dots, energizers=frozenset(), frightened=frightened,
        ghosts=tuple(_ghost(f"g{i}", t) for i, t in enumerate(ghost_tiles)),
    )


def test_satisfies_the_agent_protocol():
    assert isinstance(GhostAwareAgent(), Agent)


def test_behaves_like_dot_seeker_with_no_ghosts_about():
    agent = GhostAwareAgent(seed=1)
    move = maze.open_directions(JUNCTION)[0]
    target = maze.step(JUNCTION, move)
    assert agent.decide(_view(dots=frozenset({target}))).direction is move


def test_avoids_a_dot_guarded_by_a_ghost():
    """dot-seeker walks into Blinky to reach the dot behind him; this does not."""
    agent = GhostAwareAgent(seed=1)
    moves = maze.open_directions(JUNCTION)
    guarded, safe = moves[0], moves[1]
    guarded_tile = maze.step(JUNCTION, guarded)
    safe_tile = maze.step(JUNCTION, safe)
    # A dot each way, but a ghost sitting on one of them.
    view = _view(dots=frozenset({guarded_tile, safe_tile}),
                 ghost_tiles=(guarded_tile,))
    assert agent.decide(view).direction is safe


def test_a_ghost_on_the_destination_is_the_worst_option():
    agent = GhostAwareAgent(seed=1)
    moves = maze.open_directions(JUNCTION)
    occupied = maze.step(JUNCTION, moves[0])
    view = _view(dots=frozenset({occupied}), ghost_tiles=(occupied,))
    assert agent.decide(view).direction is not moves[0]


def test_still_moves_when_every_option_is_dangerous():
    """Standing still is strictly worse than the least bad move."""
    agent = GhostAwareAgent(seed=1)
    neighbours = maze.neighbours(JUNCTION)
    view = _view(dots=frozenset(maze.INITIAL_DOTS), ghost_tiles=tuple(neighbours))
    chosen = agent.decide(view)
    assert chosen.is_movement
    assert agent.cornered_decisions == 1


def test_chases_instead_of_fleeing_while_frightened():
    """A ghost is worth 200-1600 points against a dot's 10."""
    agent = GhostAwareAgent(seed=1)
    moves = maze.open_directions(JUNCTION)
    prey_dir, away = moves[0], moves[1]
    prey_tile = maze.step(JUNCTION, prey_dir)
    view = _view(dots=frozenset({maze.step(JUNCTION, away)}),
                 ghost_tiles=(prey_tile,), frightened=True)
    assert agent.decide(view).direction is prey_dir
    assert agent.chase_decisions == 1


def test_ignores_a_frightened_ghost_in_the_house():
    """It cannot be reached, so it must not drag the policy towards the wall."""
    agent = GhostAwareAgent(seed=1)
    move = maze.open_directions(JUNCTION)[0]
    target = maze.step(JUNCTION, move)
    view = _view(dots=frozenset({target}), ghost_tiles=((14, 15),), frightened=True)
    assert agent.decide(view).is_movement


def test_every_choice_is_legal_across_the_maze():
    agent = GhostAwareAgent(seed=7)
    for tile in maze.all_decision_points():
        for heading in (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT):
            view = _view(tile=tile, heading=heading, dots=frozenset(maze.INITIAL_DOTS),
                         ghost_tiles=((14, 12), (6, 2)))
            chosen = agent.decide(view)
            assert chosen.is_movement, (tile, heading)
            assert chosen.direction in maze.legal_moves(tile, heading)


def test_does_not_reverse_unless_forced():
    agent = GhostAwareAgent(seed=3)
    for tile in maze.all_decision_points():
        ways = maze.open_directions(tile)
        if len(ways) < 2:
            continue
        for heading in ways:
            chosen = agent.decide(
                _view(tile=tile, heading=heading, dots=frozenset(maze.INITIAL_DOTS))
            )
            assert chosen.direction is not heading.opposite, (tile, heading)


def test_holds_with_nothing_legal():
    agent = GhostAwareAgent(seed=1)
    assert agent.decide(
        GameView(frame=1, mode=GameMode.PLAYING, tile=None)
    ) is Instruction.HOLD


def test_falls_back_without_dot_data():
    agent = GhostAwareAgent(seed=1)
    assert agent.decide(_view(dots=None)).is_movement


def test_same_seed_is_reproducible():
    tiles = maze.all_decision_points()[:30]
    runs = []
    for _ in range(2):
        agent = GhostAwareAgent(seed=5)
        runs.append([
            agent.decide(_view(tile=t, dots=frozenset(maze.INITIAL_DOTS),
                               ghost_tiles=((14, 12),)))
            for t in tiles
        ])
    assert runs[0] == runs[1]


def test_danger_radius_is_smaller_than_the_maze():
    """A penalty that reaches everywhere is the same as no penalty at all."""
    assert 1 < DANGER_RADIUS < maze.COLS
