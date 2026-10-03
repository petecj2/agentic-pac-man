"""The four ghosts: where they are, and whether they are currently edible.

Addresses
---------
The actor position table runs from 0x4D00, two bytes per actor as (y, x), with
Pac-Man last at 0x4D08/0x4D09 - the pair established in step 4. The four before
him are the ghosts.

Evidence, three independent lines agreeing:

* **Starting positions.** On the first frame of play one pair sits at (14, 12),
  outside and above the ghost house, and the other three sit inside it at
  (14, 15), (16, 15) and (12, 15). Exactly one ghost starts outside in Pac-Man,
  and that is Blinky.
* **Time in the house.** The four spend 10%, 25%, 36% and 57% of in-play frames
  on non-walkable tiles - i.e. inside the house. That ordering is the release
  order, which is why the names below follow it.
* **Deaths.** Every death is preceded by one of these pairs standing on Pac-Man's
  tile, ~160 frames earlier. See :data:`DEATH_ANIMATION_FRAMES`.

A caveat kept deliberately visible: *Blinky* is measured - it is the one that
starts outside. The other three names follow canonical release order rather than
direct measurement, so treat per-ghost attribution of the other three as
indicative. The sprite colour that would settle it is discussed below.

Frightened mode
---------------
Eating an energizer frightens **all** ghosts at once, so this is a single global
flag rather than per-ghost state. It is read from the sprite colour bytes: four
slots move together to 0x11 (blue) and alternate with 0x12 (the white flash as the
timer runs out).

Per-ghost edibility is *not* resolved. A ghost that Pac-Man eats returns to the
house as eyes while the others stay frightened, and the sprite-slot-to-ghost
mapping has an anomaly this project has not explained - one slot reads a colour
that belongs to no ghost for about a third of a game. Since frightened mode is
global in Pac-Man, the flag is enough for a policy to decide between fleeing and
chasing, and claiming more would be claiming more than was measured.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import maze, vram

Tile = tuple[int, int]

#: Frames between a ghost reaching Pac-Man and the lives counter decrementing.
#: The death animation. Measured at 160-161 frames across every death observed,
#: and the reason a killer has to be identified at the collision and remembered:
#: by the time `lives` drops, the ghosts have been reset to the house.
DEATH_ANIMATION_FRAMES = 160

#: Names in release order. Blinky is measured (it starts outside the house); the
#: rest follow canonical order - see the module docstring.
NAMES = ("blinky", "pinky", "inky", "clyde")

#: (y, x) address pairs, in the same order as :data:`NAMES`.
POSITION_ADDRS: tuple[tuple[int, int], ...] = (
    (0x4D00, 0x4D01),
    (0x4D02, 0x4D03),
    (0x4D04, 0x4D05),
    (0x4D06, 0x4D07),
)

#: Sprite colour bytes that move together when the ghosts are frightened.
COLOUR_ADDRS: tuple[int, ...] = (0x4FF5, 0x4FF7, 0x4FF9, 0x4FFB)

#: Frightened blue, and the white it flashes as the timer expires.
FRIGHTENED_COLOURS = frozenset({0x11, 0x12})


@dataclass(frozen=True, slots=True)
class Ghost:
    name: str
    #: Tile, or None when off the playfield - which for a ghost usually means
    #: inside the house, since the maze grid marks that as wall.
    tile: Tile | None
    pixel: tuple[int, int] | None

    @property
    def on_playfield(self) -> bool:
        """Whether this ghost is somewhere a policy can reason about."""
        return self.tile is not None and maze.is_open(*self.tile)


def read_ghosts(raw: dict[str, int]) -> tuple[Ghost, ...]:
    """Decode the four ghosts from a state packet's named bytes."""
    out = []
    for name in NAMES:
        y, x = raw.get(f"{name}_y"), raw.get(f"{name}_x")
        if y is None or x is None:
            out.append(Ghost(name=name, tile=None, pixel=None))
            continue
        col, row = vram.tile_of_pixel(x, y)
        tile = (col, row) if vram.in_field(col, row) else None
        out.append(Ghost(name=name, tile=tile, pixel=(x, y)))
    return tuple(out)


def read_frightened(raw: dict[str, int]) -> bool:
    """Whether the ghosts are currently edible.

    Global by design: an energizer frightens all four together, so any slot
    showing a frightened colour means frightened. See the module docstring for why
    this is not reported per ghost.
    """
    return any(
        raw.get(f"ghost_colour{i}") in FRIGHTENED_COLOURS
        for i in range(len(COLOUR_ADDRS))
    )


def watch_addresses() -> dict[str, int]:
    """Named bytes the bridge should report every frame.

    Positions and colours ride along in the ordinary state packet rather than
    costing a separate round trip, which matters for an agent that declares
    ``every_frame`` and wants to track ghost motion.
    """
    out: dict[str, int] = {}
    for name, (y, x) in zip(NAMES, POSITION_ADDRS):
        out[f"{name}_y"] = y
        out[f"{name}_x"] = x
    for i, addr in enumerate(COLOUR_ADDRS):
        out[f"ghost_colour{i}"] = addr
    return out
