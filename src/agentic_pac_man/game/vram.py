"""Pac-Man's video RAM: tile codes, address layout, and reading dot state.

Established empirically (build step 5) on MAME 0.289 / `puckman`, by dumping video
RAM and correlating every dot that vanished with Pac-Man's pixel position at that
moment. 34 of 34 in-play dot-eaten events matched the mapping below with zero
mismatches, and rendering the whole region under it produces Pac-Man's maze with
exactly 240 dots and 4 energizers in the right corners.

Dots live here rather than in a work-RAM counter, which is why step 4's probe
found no dot counter and was right to reject the candidates it did: eating a dot
writes a blank tile over it. Dot state is therefore *read from the tilemap*.

Layout
------
Video RAM is 0x4000-0x43FF (1 KB). The playfield is 28 columns x 36 rows = 1008
tiles, so it does not divide evenly; the hardware splits it:

    0x4000-0x403F   64 bytes   the two bottom screen rows, plus the two top rows
    0x4040-0x43BF  896 bytes   the main field: 28 columns x 32 rows
    0x43C0-0x43FF   64 bytes   score and credit text

The main field is **column-major**: consecutive addresses walk *down* a column,
and stepping one tile horizontally on screen moves the address by 32. That is the
90-degree hardware rotation showing through, and it is why holding LEFT produced
dot-eaten addresses 32 bytes apart.

Only the 28x32 main field matters here; the maze lives entirely inside it.
"""

from __future__ import annotations

#: Video RAM bounds.
VRAM_LO = 0x4000
VRAM_HI = 0x43FF

#: The 28x32 main playfield, the only part holding maze tiles.
FIELD_LO = 0x4040
FIELD_ROWS = 32
FIELD_COLS = 28
FIELD_SIZE = FIELD_COLS * FIELD_ROWS  # 896
FIELD_HI = FIELD_LO + FIELD_SIZE - 1  # 0x43BF

#: Tile codes, identified by census of a fresh maze: the dot appears exactly 240
#: times and the energizer exactly 4, which is how they name themselves. Every
#: other code in the field is a wall glyph (0xD0-0xFD) or text.
TILE_DOT = 0x10
TILE_ENERGIZER = 0x14
TILE_BLANK = 0x40

#: Tiles Pac-Man can occupy. Everything else is wall, including the ghost-house
#: interior - which is correct, because Pac-Man cannot enter it.
WALKABLE_CODES = frozenset({TILE_DOT, TILE_ENERGIZER, TILE_BLANK})

#: Pac-Man's pixel coordinates are offset from the tile grid by two columns: the
#: leftmost playfield column sits at pac_x // 8 == 2. Derived from the dot-eaten
#: correlation, not assumed.
PIXEL_COL_OFFSET = 2

#: Tile size in pixels.
TILE_PX = 8


def tile_of_pixel(x: int, y: int) -> tuple[int, int]:
    """Pac-Man's pixel position -> (col, row) in the 28x32 field.

    The result may fall outside the field during death and level transitions,
    when position reads 0; callers should check with :func:`in_field`.
    """
    return x // TILE_PX - PIXEL_COL_OFFSET, y // TILE_PX


def in_field(col: int, row: int) -> bool:
    return 0 <= col < FIELD_COLS and 0 <= row < FIELD_ROWS


def address_of(col: int, row: int) -> int:
    """(col, row) -> video RAM address. Column-major, 32 rows per column."""
    if not in_field(col, row):
        raise ValueError(f"({col}, {row}) is outside the 28x32 playfield")
    return FIELD_LO + col * FIELD_ROWS + row


def tile_of_address(addr: int) -> tuple[int, int]:
    """Video RAM address -> (col, row). Inverse of :func:`address_of`."""
    if not FIELD_LO <= addr <= FIELD_HI:
        raise ValueError(f"{addr:#06x} is outside the playfield region")
    index = addr - FIELD_LO
    return index // FIELD_ROWS, index % FIELD_ROWS


def parse_field(blob: bytes) -> dict[tuple[int, int], int]:
    """Decode an 896-byte playfield dump into {(col, row): tile code}."""
    if len(blob) != FIELD_SIZE:
        raise ValueError(f"expected {FIELD_SIZE} bytes, got {len(blob)}")
    return {
        (col, row): blob[col * FIELD_ROWS + row]
        for col in range(FIELD_COLS)
        for row in range(FIELD_ROWS)
    }


def playfield_is_blank(blob: bytes) -> bool:
    """Whether this dump shows a *cleared screen* rather than a maze state.

    The playfield is wiped during the death-and-respawn sequence, and a dump taken
    mid-wipe reports every walkable tile blank: measured at 300 blank tiles with
    **zero** dots and zero energizers, between one sample reading 240 dots and the
    next reading 212.

    Taken at face value that says "the level is clear", which is both wrong and
    actively harmful - it corrupted ``dots_eaten`` into large negatives, and it told
    an LLM agent that no dots remained at the exact moment the prompt tells it to
    head for the corners because the level is nearly done.

    Zero dots *and* zero energizers is the signature. Energizers are only four and
    vanish only when eaten, so losing all of them at the same instant as every dot
    does not happen while a level is being played. A genuine last-dot moment reads
    zero dots too, but the level clears immediately after and the caller discards
    the baseline anyway, so distrusting one sample there costs nothing.
    """
    return not dots_remaining(blob) and not energizers_remaining(blob)


def dots_remaining(blob: bytes) -> set[tuple[int, int]]:
    """Tiles that still hold a plain dot."""
    return {
        (col, row)
        for col in range(FIELD_COLS)
        for row in range(FIELD_ROWS)
        if blob[col * FIELD_ROWS + row] == TILE_DOT
    }


def energizers_remaining(blob: bytes) -> set[tuple[int, int]]:
    """Tiles that still hold an energizer."""
    return {
        (col, row)
        for col in range(FIELD_COLS)
        for row in range(FIELD_ROWS)
        if blob[col * FIELD_ROWS + row] == TILE_ENERGIZER
    }


def walkable_tiles(blob: bytes) -> set[tuple[int, int]]:
    """Every tile Pac-Man could stand on, by tile code.

    Used to derive the static maze grid in the first place, and by
    :func:`maze.verify_against_vram` to re-check the frozen grid against a live
    game rather than trusting a constant forever.
    """
    return {
        (col, row)
        for col in range(FIELD_COLS)
        for row in range(FIELD_ROWS)
        if blob[col * FIELD_ROWS + row] in WALKABLE_CODES
    }
