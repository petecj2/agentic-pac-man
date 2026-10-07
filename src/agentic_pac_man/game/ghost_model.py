"""Where each ghost is going: the arcade targeting logic, as a forward model.

Pac-Man's ghosts are deterministic. At every junction a ghost takes the non-reversing
move whose next tile is nearest its *target*, by straight-line distance, ties broken
up > left > down > right, and may not turn up at four tiles (above the ghost house and
above Pac-Man's start). Targets depend on the mode:

- **chase** - Blinky: Pac-Man's tile. Pinky: four ahead of him (four up *and four
  left* when he faces up, an overflow in the original). Inky: twice the vector from
  Blinky to the tile two ahead of Pac-Man (same quirk). Clyde: Pac-Man while more than
  eight tiles away, his corner otherwise.
- **scatter** - each ghost's own corner, outside the maze.

The mode follows a fixed schedule from the start of each life, paused while ghosts are
frightened. `tools/validate_ghost_model.py` scores this on 5,566 recorded ghost turns:
**94%**, against 72% for "step towards Pac-Man" and 46% for chance - once the schedule
is put in this emulator's frame units (`FRAME_SCALE`).

Coordinates are raw (mirrored columns; direction names are screen-correct). The
published tables' rows are ours plus two.
"""

from __future__ import annotations

from . import maze
from .maze import Direction, Tile

UP, DOWN, LEFT, RIGHT = Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT
#: The arcade's tie-break between equally good moves.
ORDER = (UP, LEFT, DOWN, RIGHT)
#: No upward turn here in chase or scatter (raw; screen (12|15, 12|24)).
NO_UP = frozenset({(15, 12), (12, 12), (15, 24), (12, 24)})
#: Scatter targets, outside the maze (raw).
CORNER = {"blinky": (2, -2), "pinky": (25, -2), "inky": (0, 33), "clyde": (27, 33)}

#: This emulator's frame counter advances ~1.32 times per arcade frame. The pixel
#: speeds came out 1.32x the published figures, and the mode schedule fits recorded
#: ghost turns only when scaled by the inverse (86% unscaled, 94% at 0.76).
FRAME_SCALE = 0.76

#: Scatter/chase phase lengths in arcade frames, alternating from scatter; chase after.
_PHASES = {1: (420, 1200, 420, 1200, 300, 1200, 300),
           2: (420, 1200, 420, 1200, 300, 61980, 1)}
SCHEDULE = {level: tuple(round(p * FRAME_SCALE) for p in phases)
            for level, phases in _PHASES.items()}


def mode_at(level: int, elapsed: int) -> str:
    """"scatter" or "chase", ``elapsed`` frames (ours) into a life, unfrightened."""
    t = 0
    for i, length in enumerate(SCHEDULE[1 if level <= 1 else 2]):
        t += length
        if elapsed < t:
            return "scatter" if i % 2 == 0 else "chase"
    return "chase"


def ahead(tile: Tile, heading: Direction, n: int) -> Tile:
    """``n`` tiles along ``heading``, with the original's up-is-up-and-left overflow."""
    dc, dr = maze.STEPS.get(heading, (0, 0))
    col, row = tile[0] + n * dc, tile[1] + n * dr
    if heading is UP:
        lc, lr = maze.STEPS[LEFT]
        col, row = col + n * lc, row + n * lr
    return col, row


def target(name: str, mode: str, ghosts: dict[str, Tile | None], pac: Tile,
           heading: Direction) -> Tile:
    """The tile ``name`` is steering for."""
    if mode == "scatter":
        return CORNER[name]
    if name == "blinky":
        return pac
    if name == "pinky":
        return ahead(pac, heading, 4)
    if name == "inky":
        pivot = ahead(pac, heading, 2)
        blinky = ghosts.get("blinky") or pivot
        return 2 * pivot[0] - blinky[0], 2 * pivot[1] - blinky[1]
    here = ghosts.get("clyde") or pac
    far = (here[0] - pac[0]) ** 2 + (here[1] - pac[1]) ** 2 > 64
    return pac if far else CORNER["clyde"]


def options(tile: Tile, heading: Direction | None) -> list[Direction]:
    """Moves a ghost may take from ``tile``: never back, never up at `NO_UP`."""
    ways = maze.open_directions(tile)
    if heading is not None and heading is not Direction.NONE:
        forward = [d for d in ways if d is not heading.opposite]
        ways = forward or ways
    if tile in NO_UP:
        ways = [d for d in ways if d is not UP] or ways
    return ways


def choose(tile: Tile, heading: Direction | None, goal: Tile) -> Direction | None:
    """The move a ghost on ``tile``, travelling ``heading``, makes towards ``goal``."""
    ways = options(tile, heading)
    if not ways:
        return None

    def score(d: Direction):
        nxt = maze.step(tile, d)
        return (nxt[0] - goal[0]) ** 2 + (nxt[1] - goal[1]) ** 2, ORDER.index(d)

    return min(ways, key=score)


def roll(name: str, tile: Tile, heading: Direction | None, steps: int, goal_at) -> list[Tile]:
    """``name``'s next ``steps`` tiles. ``goal_at(i)`` gives its target before step
    ``i`` - fixed, or recomputed from where Pac-Man will be."""
    path = []
    for i in range(steps):
        d = choose(tile, heading, goal_at(i))
        if d is None:
            break
        tile, heading = maze.step(tile, d), d
        path.append(tile)
    return path
