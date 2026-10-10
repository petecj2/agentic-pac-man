"""Pac-Man's maze: the static wall grid, and the geometry a policy needs.

The grid is frozen as a constant because Pac-Man's maze is identical on every
level, so deriving it from video RAM every frame would buy nothing and cost real
complexity. It was not hand-transcribed either: it is generated from a live video
RAM dump (see `vram.py` for the layout and how it was established), and
:func:`verify_against_vram` re-checks the constant against a running game so a
wrong assumption surfaces as an assertion rather than a mysteriously bad policy.

Validation: 300 walkable tiles, 240 dots, 4 energizers at symmetric corners, and every
walkable tile reachable from every other - zero orphans. The tests re-assert all of that.

The first version had 294. It was generated from a dump taken while the "READY!" banner
was on screen, and the banner is six character tiles in the corridor directly under the
ghost house - row 18, columns 11-16 - so those six read as wall. The run-time check
passed against the same banner and never looked again, and for every measured run until
AGENT-LADDER 9.12 found it, every router treated that corridor as solid while the
ghosts used it.

Coordinates are (col, row) in the 28x32 playfield, row 0 at the top.
"""

from __future__ import annotations

from collections.abc import Iterable

from ..mame.protocol import Direction
from . import vram

#: The row where the side tunnels wrap left<->right. Pac-Man exiting the left
#: edge here reappears on the right. Every neighbour lookup honours this, so no
#: policy has to special-case it.
TUNNEL_ROW = 15

WALL = "#"
OPEN = "."

#: Generated from a live video RAM dump; see vram.py. 28 columns x 32 rows,
#: "#" wall, "." walkable. Frozen because Pac-Man's maze never changes.
GRID_ROWS = (
    "############################",
    "############################",
    "#............##............#",
    "#.####.#####.##.#####.####.#",
    "#.####.#####.##.#####.####.#",
    "#.####.#####.##.#####.####.#",
    "#..........................#",
    "#.####.##.########.##.####.#",
    "#.####.##.########.##.####.#",
    "#......##....##....##......#",
    "######.#####.##.#####.######",
    "######.#####.##.#####.######",
    "######.##..........##.######",
    "######.##.########.##.######",
    "######.##.########.##.######",
    "..........########..........",
    "######.##.########.##.######",
    "######.##.########.##.######",
    "######.##..........##.######",
    "######.##.########.##.######",
    "######.##.########.##.######",
    "#............##............#",
    "#.####.#####.##.#####.####.#",
    "#.####.#####.##.#####.####.#",
    "#...##................##...#",
    "###.##.##.########.##.##.###",
    "###.##.##.########.##.##.###",
    "#......##....##....##......#",
    "#.##########.##.##########.#",
    "#.##########.##.##########.#",
    "#..........................#",
    "############################",
)

#: The 240 tiles holding a plain dot at the start of a level.
INITIAL_DOTS = frozenset((
    (1, 2), (1, 3), (1, 5), (1, 6), (1, 7), (1, 8),
    (1, 9), (1, 21), (1, 22), (1, 23), (1, 27), (1, 28),
    (1, 29), (1, 30), (2, 2), (2, 6), (2, 9), (2, 21),
    (2, 24), (2, 27), (2, 30), (3, 2), (3, 6), (3, 9),
    (3, 21), (3, 24), (3, 25), (3, 26), (3, 27), (3, 30),
    (4, 2), (4, 6), (4, 9), (4, 21), (4, 27), (4, 30),
    (5, 2), (5, 6), (5, 9), (5, 21), (5, 27), (5, 30),
    (6, 2), (6, 3), (6, 4), (6, 5), (6, 6), (6, 7),
    (6, 8), (6, 9), (6, 10), (6, 11), (6, 12), (6, 13),
    (6, 14), (6, 15), (6, 16), (6, 17), (6, 18), (6, 19),
    (6, 20), (6, 21), (6, 22), (6, 23), (6, 24), (6, 25),
    (6, 26), (6, 27), (6, 30), (7, 2), (7, 6), (7, 21),
    (7, 24), (7, 30), (8, 2), (8, 6), (8, 21), (8, 24),
    (8, 30), (9, 2), (9, 6), (9, 7), (9, 8), (9, 9),
    (9, 21), (9, 24), (9, 25), (9, 26), (9, 27), (9, 30),
    (10, 2), (10, 6), (10, 9), (10, 21), (10, 24), (10, 27),
    (10, 30), (11, 2), (11, 6), (11, 9), (11, 21), (11, 24),
    (11, 27), (11, 30), (12, 2), (12, 3), (12, 4), (12, 5),
    (12, 6), (12, 9), (12, 21), (12, 22), (12, 23), (12, 24),
    (12, 27), (12, 28), (12, 29), (12, 30), (13, 6), (13, 30),
    (14, 6), (14, 30), (15, 2), (15, 3), (15, 4), (15, 5),
    (15, 6), (15, 9), (15, 21), (15, 22), (15, 23), (15, 24),
    (15, 27), (15, 28), (15, 29), (15, 30), (16, 2), (16, 6),
    (16, 9), (16, 21), (16, 24), (16, 27), (16, 30), (17, 2),
    (17, 6), (17, 9), (17, 21), (17, 24), (17, 27), (17, 30),
    (18, 2), (18, 6), (18, 7), (18, 8), (18, 9), (18, 21),
    (18, 24), (18, 25), (18, 26), (18, 27), (18, 30), (19, 2),
    (19, 6), (19, 21), (19, 24), (19, 30), (20, 2), (20, 6),
    (20, 21), (20, 24), (20, 30), (21, 2), (21, 3), (21, 4),
    (21, 5), (21, 6), (21, 7), (21, 8), (21, 9), (21, 10),
    (21, 11), (21, 12), (21, 13), (21, 14), (21, 15), (21, 16),
    (21, 17), (21, 18), (21, 19), (21, 20), (21, 21), (21, 22),
    (21, 23), (21, 24), (21, 25), (21, 26), (21, 27), (21, 30),
    (22, 2), (22, 6), (22, 9), (22, 21), (22, 27), (22, 30),
    (23, 2), (23, 6), (23, 9), (23, 21), (23, 27), (23, 30),
    (24, 2), (24, 6), (24, 9), (24, 21), (24, 24), (24, 25),
    (24, 26), (24, 27), (24, 30), (25, 2), (25, 6), (25, 9),
    (25, 21), (25, 24), (25, 27), (25, 30), (26, 2), (26, 3),
    (26, 5), (26, 6), (26, 7), (26, 8), (26, 9), (26, 21),
    (26, 22), (26, 23), (26, 27), (26, 28), (26, 29), (26, 30),
))

#: The 4 energizer tiles, constant across levels.
ENERGIZER_TILES = frozenset(((1, 4), (1, 24), (26, 4), (26, 24),))


COLS = vram.FIELD_COLS
ROWS = vram.FIELD_ROWS

#: What pressing each direction does to (col, row). **Measured, not assumed, and
#: the horizontal axis is inverted from what the names suggest.**
#:
#: A Direction here means "the input the agent presses". Pac-Man's monitor is
#: rotated 90 degrees in hardware and MAME's ioport names are hardware labels, so
#: "P1 Left" does not move Pac-Man towards lower video RAM columns - it moves him
#: towards higher ones. Measured through the real path (protocol.action ->
#: bridge.lua -> ioport field), holding each direction for 150 frames:
#:
#:     LEFT   d_col +0.047   d_row  0.000
#:     RIGHT  d_col -0.101   d_row  0.000
#:     UP     d_col  0.000   d_row -0.107
#:
#: Getting this wrong is not a cosmetic mislabelling: `legal_moves` would report
#: LEFT as open when pressing LEFT walks into a wall, and Pac-Man would stall
#: against it until a ghost arrived. That produced 1800-frame gaps between
#: decisions before it was found.
#:
#: The column axis stays aligned with the video RAM column index rather than with
#: the screen, so `vram.address_of` stays a straight index calculation and
#: `verify_against_vram` stays a direct comparison. Policies never need to know
#: which way is visually left; they choose among legal moves.
STEPS: dict[Direction, tuple[int, int]] = {
    Direction.UP: (0, -1),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (1, 0),
    Direction.RIGHT: (-1, 0),
}

Tile = tuple[int, int]


def in_bounds(col: int, row: int) -> bool:
    return 0 <= col < COLS and 0 <= row < ROWS


def is_open(col: int, row: int) -> bool:
    return in_bounds(col, row) and GRID_ROWS[row][col] == OPEN


def step(tile: Tile, direction: Direction) -> Tile | None:
    """The tile one step along ``direction``, or None if that is a wall.

    Horizontal steps on :data:`TUNNEL_ROW` wrap around the maze, which is the
    only place Pac-Man's world is not a plain rectangle.
    """
    delta = STEPS.get(direction)
    if delta is None:
        return None
    col, row = tile
    dcol, drow = delta
    ncol, nrow = col + dcol, row + drow
    if dcol and row == TUNNEL_ROW:
        ncol %= COLS
    return (ncol, nrow) if is_open(ncol, nrow) else None


def open_directions(tile: Tile) -> list[Direction]:
    """Every direction from ``tile`` that is not a wall."""
    return [d for d in STEPS if step(tile, d) is not None]


def neighbours(tile: Tile) -> list[Tile]:
    return [t for t in (step(tile, d) for d in STEPS) if t is not None]


def is_decision_point(tile: Tile) -> bool:
    """Whether a policy should be consulted on this tile.

    True at a junction (more than two ways out), at a corner (exactly two ways out
    that are not opposite each other, so carrying straight on is impossible), and
    in a dead end (one way out). A plain corridor tile is none of those: there is
    nothing to decide.

    A dead end is the most forced decision there is, so it counts. The true maze has
    none: the two "ghost-house alcoves" at (10, 18) and (17, 18) the first grid had
    were the ends of the corridor under the house, cut off by the READY banner (see
    the module docstring). Kept for safety, not for any tile in the maze.

    "Opposite" is compared on *directions*, not coordinates. Across the tunnel
    wrap, LEFT from column 0 lands on column 27, so a coordinate test reads the
    two tunnel mouths as corners and over-counts decision points by two.
    """
    ways = open_directions(tile)
    if len(ways) == 2:
        first, second = ways
        return second is not first.opposite
    return len(ways) != 2


def legal_moves(tile: Tile, heading: Direction = Direction.NONE) -> list[Direction]:
    """Directions worth choosing from ``tile`` when travelling ``heading``.

    Reversing is excluded, because it undoes the previous decision and leaves a
    policy oscillating - unless reversing is the only way out, which happens in
    the dead-end pockets, where refusing it would wedge Pac-Man against a wall.
    """
    ways = open_directions(tile)
    if heading is Direction.NONE or heading not in STEPS:
        return ways
    forward = [d for d in ways if d is not heading.opposite]
    return forward or ways


def all_open_tiles() -> list[Tile]:
    return [(c, r) for r in range(ROWS) for c in range(COLS) if GRID_ROWS[r][c] == OPEN]


def all_decision_points() -> list[Tile]:
    return [t for t in all_open_tiles() if is_decision_point(t)]


def tile_of_pixel(x: int, y: int) -> Tile | None:
    """Pac-Man's pixel position -> tile, or None if it is not on the playfield.

    Returns None rather than a clamped guess: position reads 0 during death and
    level transitions, and a policy acting on tile (-2, 0) would be acting on
    noise.
    """
    col, row = vram.tile_of_pixel(x, y)
    return (col, row) if is_open(col, row) else None


def render(
    marks: dict[Tile, str] | None = None,
    dots: Iterable[Tile] | None = None,
    energizers: Iterable[Tile] | None = None,
) -> str:
    """ASCII view of the maze, for tests and debugging.

    ``marks`` overrides individual tiles (Pac-Man, ghosts). ``dots`` and
    ``energizers`` draw what remains, each defaulting to its full starting set.
    They are separate arguments because they are separate tile codes in video RAM
    and are eaten independently - folding energizers into ``dots`` would make an
    eaten energizer indistinguishable from an eaten dot.
    """
    marks = marks or {}
    remaining_dots = set(INITIAL_DOTS if dots is None else dots)
    remaining_energizers = set(ENERGIZER_TILES if energizers is None else energizers)
    lines = []
    for row in range(ROWS):
        line = []
        for col in range(COLS):
            tile = (col, row)
            if tile in marks:
                line.append(marks[tile])
            elif GRID_ROWS[row][col] == WALL:
                line.append(WALL)
            elif tile in remaining_energizers:
                line.append("O")
            elif tile in remaining_dots:
                line.append(".")
            else:
                line.append(" ")
        lines.append("".join(line))
    return "\n".join(lines)


class MazeMismatch(AssertionError):
    """The frozen grid disagrees with the running game."""


def verify_against_vram(blob: bytes) -> None:
    """Assert the frozen grid matches a live playfield dump.

    Called once per run so that a MAME upgrade, a different romset, or a wrong
    assumption about the tilemap fails loudly here instead of quietly producing a
    policy that walks into walls.

    Only walls are compared. Dots come and go, so a tile being walkable is the
    invariant; whether it currently holds a dot is not.
    """
    live = vram.walkable_tiles(blob)
    frozen = set(all_open_tiles())
    if live == frozen:
        return
    missing = sorted(frozen - live)[:8]
    extra = sorted(live - frozen)[:8]
    raise MazeMismatch(
        f"frozen maze disagrees with video RAM: "
        f"{len(frozen - live)} tiles open in the grid but not the game {missing}, "
        f"{len(live - frozen)} open in the game but not the grid {extra}"
    )
