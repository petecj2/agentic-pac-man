"""Greedy dot seeking. Pure logic against the real maze, no emulator."""

from __future__ import annotations

from agentic_pac_man.agents.base import Agent, Instruction
from agentic_pac_man.agents.dot_seeker import DotSeekerAgent
from agentic_pac_man.game import maze, pathing, vram
from agentic_pac_man.game.state import GameView
from agentic_pac_man.mame.protocol import Direction

JUNCTION = next(t for t in maze.all_decision_points() if len(maze.open_directions(t)) > 2)


def _view(tile=JUNCTION, heading=Direction.NONE, dots=None, energizers=None, frame=1000):
    pixel = None
    if tile is not None:
        col, row = tile
        pixel = ((col + vram.PIXEL_COL_OFFSET) * vram.TILE_PX, row * vram.TILE_PX)
    return GameView(
        frame=frame, heading=heading, pixel=pixel, tile=tile,
        dots=dots, energizers=energizers,
    )


def test_satisfies_the_agent_protocol():
    assert isinstance(DotSeekerAgent(), Agent)


def test_heads_towards_a_single_dot():
    """The decisive test: one dot, and only one legal move reduces the distance."""
    agent = DotSeekerAgent(seed=1)
    for move in maze.open_directions(JUNCTION):
        destination = maze.step(JUNCTION, move)
        # Put the only dot several steps beyond one neighbour.
        route = pathing.path_to_nearest(destination, {destination})
        assert route
        chosen = agent.decide(_view(dots=frozenset({destination})))
        assert chosen.direction is move, (move, chosen)


def test_prefers_the_nearer_of_two_dots():
    agent = DotSeekerAgent(seed=1)
    moves = maze.open_directions(JUNCTION)
    near = maze.step(JUNCTION, moves[0])
    far_dir = moves[1]
    far = maze.step(JUNCTION, far_dir)
    # Walk several tiles away from the junction to place the distant dot.
    for _ in range(4):
        nxt = maze.step(far, far_dir)
        if nxt is None:
            break
        far = nxt
    chosen = agent.decide(_view(dots=frozenset({near, far})))
    assert chosen.direction is moves[0]


def test_every_choice_is_legal_across_the_whole_maze():
    agent = DotSeekerAgent(seed=7)
    for tile in maze.all_decision_points():
        for heading in (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT):
            view = _view(tile=tile, heading=heading, dots=maze.INITIAL_DOTS,
                         energizers=maze.ENERGIZER_TILES)
            chosen = agent.decide(view)
            assert chosen.is_movement, (tile, heading)
            assert chosen.direction in maze.legal_moves(tile, heading)
            assert maze.step(tile, chosen.direction) is not None


def test_does_not_reverse_unless_forced():
    agent = DotSeekerAgent(seed=3)
    for tile in maze.all_decision_points():
        ways = maze.open_directions(tile)
        if len(ways) < 2:
            continue
        for heading in ways:
            chosen = agent.decide(
                _view(tile=tile, heading=heading, dots=maze.INITIAL_DOTS)
            )
            assert chosen.direction is not heading.opposite, (tile, heading)


def test_reverses_out_of_a_dead_end():
    dead_ends = [t for t in maze.all_open_tiles() if len(maze.open_directions(t)) == 1]
    agent = DotSeekerAgent(seed=3)
    for tile in dead_ends:
        only = maze.open_directions(tile)[0]
        chosen = agent.decide(
            _view(tile=tile, heading=only.opposite, dots=maze.INITIAL_DOTS)
        )
        assert chosen.direction is only


def test_energizers_count_as_targets():
    """They are edible and worth more; weighing them needs ghosts, which is next."""
    agent = DotSeekerAgent(seed=1)
    move = maze.open_directions(JUNCTION)[0]
    destination = maze.step(JUNCTION, move)
    chosen = agent.decide(_view(dots=frozenset(), energizers=frozenset({destination})))
    assert chosen.direction is move


# -- fallbacks -------------------------------------------------------------


def test_falls_back_to_a_random_legal_move_without_dot_data():
    """Dots are sampled on a cadence, so the first decisions may have none."""
    agent = DotSeekerAgent(seed=1)
    chosen = agent.decide(_view(dots=None))
    assert chosen.is_movement
    assert chosen.direction in maze.legal_moves(JUNCTION, Direction.NONE)
    assert agent.blind_decisions == 1


def test_falls_back_when_every_dot_is_gone():
    """A level is about to clear; moving beats stalling against a wall."""
    agent = DotSeekerAgent(seed=1)
    chosen = agent.decide(_view(dots=frozenset(), energizers=frozenset()))
    assert chosen.is_movement
    assert agent.blind_decisions == 1


def test_holds_when_there_is_nothing_legal():
    agent = DotSeekerAgent(seed=1)
    assert agent.decide(_view(tile=None, dots=maze.INITIAL_DOTS)) is Instruction.HOLD


def test_blind_decisions_are_counted_separately():
    """A high count means the sampling cadence is too slow, not a bad policy."""
    agent = DotSeekerAgent(seed=1)
    for _ in range(3):
        agent.decide(_view(dots=None))
    for _ in range(2):
        agent.decide(_view(dots=maze.INITIAL_DOTS))
    assert agent.decisions == 5
    assert agent.blind_decisions == 3


# -- determinism and caching ----------------------------------------------


def test_same_seed_is_reproducible():
    tiles = maze.all_decision_points()[:30]
    runs = []
    for _ in range(2):
        agent = DotSeekerAgent(seed=5)
        runs.append([
            agent.decide(_view(tile=t, dots=maze.INITIAL_DOTS)) for t in tiles
        ])
    assert runs[0] == runs[1]


def test_the_distance_field_is_rebuilt_only_when_dots_change():
    """Dots only disappear, so this is a few dozen rebuilds a game, not one per
    decision."""
    agent = DotSeekerAgent(seed=1)
    dots = frozenset(maze.INITIAL_DOTS)
    agent.decide(_view(dots=dots))
    first = agent._field
    agent.decide(_view(dots=dots))
    assert agent._field is first, "unchanged dots should reuse the field"
    agent.decide(_view(dots=frozenset(list(dots)[:-1])))
    assert agent._field is not first, "a dot was eaten; the field must be rebuilt"
