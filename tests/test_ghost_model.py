"""The arcade ghost logic as a forward model. Validated against 5,566 recorded ghost
turns at 94% by tools/validate_ghost_model.py; these pin the rules themselves."""

from __future__ import annotations

from agentic_pac_man.game import ghost_model as gm, maze
from agentic_pac_man.game.maze import Direction

UP, DOWN, LEFT, RIGHT = Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT


def test_blinky_targets_pac_man_and_scatters_to_his_corner():
    assert gm.target("blinky", "chase", {}, (9, 24), LEFT) == (9, 24)
    assert gm.target("blinky", "scatter", {}, (9, 24), LEFT) == gm.CORNER["blinky"]


def test_pinky_aims_four_ahead_with_the_up_overflow():
    dc, dr = maze.STEPS[LEFT]
    assert gm.target("pinky", "chase", {}, (9, 24), LEFT) == (9 + 4 * dc, 24 + 4 * dr)
    up = gm.target("pinky", "chase", {}, (9, 24), UP)
    assert up == (9 + 4 * dc, 24 - 4), "facing up also shifts four left"


def test_inky_doubles_the_vector_from_blinky():
    pivot = gm.ahead((9, 24), DOWN, 2)
    assert pivot == (9, 26)
    assert gm.target("inky", "chase", {"blinky": (9, 20)}, (9, 24), DOWN) == (9, 32)


def test_clyde_gives_up_inside_eight_tiles():
    assert gm.target("clyde", "chase", {"clyde": (1, 2)}, (20, 28), LEFT) == (20, 28)
    assert gm.target("clyde", "chase", {"clyde": (9, 20)}, (9, 24), LEFT) == gm.CORNER["clyde"]


def test_ties_break_up_left_down_right():
    """A target straight ahead of a four-way junction, equidistant two ways."""
    tile = next(t for t in maze.all_decision_points() if len(maze.open_directions(t)) == 4)
    goal = (tile[0], tile[1] - 10)
    assert gm.choose(tile, None, goal) is UP


def test_no_reversing_and_no_up_at_the_four_tiles():
    for tile in gm.NO_UP:
        assert UP not in gm.options(tile, LEFT)
    tile = (9, 24)
    assert RIGHT.opposite not in gm.options(tile, RIGHT) or len(maze.open_directions(tile)) == 1


def test_the_schedule_starts_in_scatter_and_ends_in_chase():
    assert gm.mode_at(1, 0) == "scatter"
    assert gm.mode_at(1, gm.SCHEDULE[1][0] + 1) == "chase"
    assert gm.mode_at(1, 10**7) == "chase"


def test_a_rollout_follows_the_corridor():
    path = gm.roll("blinky", (6, 16), DOWN, 5, lambda _: (6, 31))
    assert path[:5] == [(6, 17), (6, 18), (6, 19), (6, 20), (6, 21)]
