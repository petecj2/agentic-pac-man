"""A decoded view of the game, which is what policies actually reason about.

Agents never see the raw state packet. That packet is named bytes; this is tiles,
headings, legal moves and a score. Decoding lives here so every policy shares one
interpretation, and so the interpretation is unit-testable without an emulator.

``tile`` is None whenever Pac-Man is not on the playfield - during the boot
self-test, death and level transitions, position reads 0. Policies check
:attr:`GameView.in_play` rather than acting on coordinates that mean nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

from ..mame.protocol import Direction, State
from . import maze, memory_map
from .fruit import Fruit, fruit_for_level
from .ghosts import Ghost, read_flashing, read_frightened, read_ghosts
from .memory_map import GameMode

Tile = tuple[int, int]


@dataclass
class GameView:
    """What a policy is given. Built by :func:`view_of` once per frame.

    Deliberately not ``slots=True``: the derived fields below are
    ``cached_property``, which needs a ``__dict__`` to cache into. One view per
    frame is nowhere near hot enough for slots to matter, and caching
    ``legal_moves`` does matter - a policy reads it more than once per decision.
    """

    frame: int
    #: The held direction Pac-Man is currently travelling, as last commanded.
    heading: Direction = Direction.NONE
    pixel: tuple[int, int] | None = None
    tile: Tile | None = None
    score: int | None = None
    lives: int | None = None
    #: One-based level. Drives ghost speed and frightened duration, so policies
    #: that care about danger need it.
    level: int | None = None
    #: What the machine is doing. The episode state machine runs on this; a
    #: policy rarely needs it, because it is only ever asked while playing.
    mode: GameMode = GameMode.UNKNOWN
    #: The four ghosts, in release order. A ghost with ``tile`` None is off the
    #: playfield, which usually means inside the ghost house.
    ghosts: tuple[Ghost, ...] = ()
    #: Whether the ghosts are currently edible. Global, not per ghost - an
    #: energizer frightens all four at once.
    frightened: bool = False
    #: Whether a ghost is showing the white flash *this frame*. The flash
    #: oscillates, so a policy wanting "the window is nearly over" must latch
    #: this rather than read it directly.
    frightened_flashing: bool = False
    #: Remaining dots and energizers, or None when not sampled this frame. Only
    #: sampled for policies that declare the DOTS capability, because it costs a
    #: round trip to read the tilemap.
    dots: frozenset[Tile] | None = None
    energizers: frozenset[Tile] | None = None
    #: The raw packet, as an escape hatch for anything not decoded yet.
    raw: dict[str, int] = field(default_factory=dict)

    @property
    def in_play(self) -> bool:
        """Whether Pac-Man is on the playfield and his position means something."""
        return self.tile is not None

    @cached_property
    def at_decision_point(self) -> bool:
        """Whether this tile is a junction or corner worth a decision."""
        return self.tile is not None and maze.is_decision_point(self.tile)

    @cached_property
    def legal_moves(self) -> list[Direction]:
        """Directions worth choosing here, reversal excluded unless forced."""
        if self.tile is None:
            return []
        return maze.legal_moves(self.tile, self.heading)

    @cached_property
    def open_directions(self) -> list[Direction]:
        """Every non-wall direction, reversal included."""
        return [] if self.tile is None else maze.open_directions(self.tile)

    @property
    def dots_left(self) -> int | None:
        return None if self.dots is None else len(self.dots)

    @property
    def threats(self) -> tuple[Ghost, ...]:
        """Ghosts that can currently kill Pac-Man.

        Requires a known tile but **not** a walkable one. The ghost house is wall
        in the maze grid, so a ghost at its entrance has ``on_playfield`` False -
        and can still kill Pac-Man standing in the corridor above it. Filtering
        those out lost one death in three from attribution.
        """
        if self.frightened:
            return ()
        return tuple(g for g in self.ghosts if g.tile is not None)

    @property
    def prey(self) -> tuple[Ghost, ...]:
        """Ghosts worth chasing while they are edible."""
        if not self.frightened:
            return ()
        return tuple(g for g in self.ghosts if g.tile is not None)

    @property
    def fruit(self) -> Fruit | None:
        """The bonus item for this level, derived rather than read.

        Pac-Man keeps no current-fruit byte; the item is a function of the level.
        """
        return None if self.level is None else fruit_for_level(self.level)

    def to_dict(self, capabilities: "frozenset[str] | None" = None) -> dict:
        """JSON-ready view, for an out-of-process agent.

        Tiles become ``[col, row]`` pairs and tile *sets* become sorted lists, so
        the output is deterministic - an agent diffing two frames should see
        changes only where the game changed, not where a set happened to iterate
        differently.

        ``capabilities`` restricts the payload to what an agent declared it needs.
        Omitting a field it never asked for keeps the declaration honest and keeps
        the payload small: the dot set alone is 240 pairs.
        """
        wants = None if capabilities is None else set(capabilities)

        def include(name: str) -> bool:
            return wants is None or name in wants

        out: dict = {
            # Always present: an agent cannot act without these.
            "frame": self.frame,
            "heading": self.heading.value,
            "in_play": self.in_play,
            "at_decision_point": self.at_decision_point,
            "legal_moves": [d.value for d in self.legal_moves],
            "open_directions": [d.value for d in self.open_directions],
        }
        if include("position"):
            out["tile"] = list(self.tile) if self.tile else None
            out["pixel"] = list(self.pixel) if self.pixel else None
        if include("score"):
            out["score"] = self.score
            out["lives"] = self.lives
            out["level"] = self.level
            out["mode"] = self.mode.value
            fruit = self.fruit
            out["fruit"] = (
                None if fruit is None else {"name": fruit.name, "points": fruit.points}
            )
        if include("ghosts"):
            out["frightened"] = self.frightened
            out["frightened_flashing"] = self.frightened_flashing
            out["ghosts"] = [
                {
                    "name": g.name,
                    "tile": list(g.tile) if g.tile else None,
                    "on_playfield": g.on_playfield,
                }
                for g in self.ghosts
            ]
        if include("dots"):
            out["dots"] = None if self.dots is None else [list(t) for t in sorted(self.dots)]
            out["energizers"] = (
                None if self.energizers is None
                else [list(t) for t in sorted(self.energizers)]
            )
            out["dots_left"] = self.dots_left
        return out


def view_of(
    state: State,
    heading: Direction = Direction.NONE,
    dots: frozenset[Tile] | None = None,
    energizers: frozenset[Tile] | None = None,
) -> GameView:
    """Decode one state packet into a :class:`GameView`."""
    by_addr = _by_address(state.raw)
    pixel = memory_map.position(by_addr)
    mode = memory_map.mode(by_addr)
    # `lives` and `level` are only meaningful while a game is running: outside one
    # these bytes hold whatever was last there, or self-test junk. Gating on the
    # mode is a real guard, where a plausibility range was a guess that would have
    # blanked the level for any agent good enough to pass it.
    playing = mode is GameMode.PLAYING
    return GameView(
        frame=state.frame,
        heading=heading,
        pixel=pixel,
        tile=None if pixel is None else maze.tile_of_pixel(*pixel),
        score=memory_map.score(by_addr),
        lives=memory_map.lives(by_addr) if playing else None,
        level=memory_map.level(by_addr) if playing else None,
        mode=mode,
        ghosts=read_ghosts(state.raw) if playing else (),
        frightened=read_frightened(state.raw) if playing else False,
        frightened_flashing=read_flashing(state.raw) if playing else False,
        dots=dots,
        energizers=energizers,
        raw=dict(state.raw),
    )


def _by_address(raw: dict[str, int]) -> dict[int, int]:
    """Re-key a packet's named bytes by address, for the memory_map decoders.

    bridge.lua reports by name because the names come from memory_map in the first
    place; the decoders take addresses so they also work on probe dumps.
    """
    return {
        addr: raw[name]
        for name, addr in memory_map.watch_addresses().items()
        if name in raw
    }
