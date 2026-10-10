"""The static maze grid and its geometry. Pure logic, no emulator.

These re-assert the invariants that validated the grid when it was generated, so
a bad edit to the constant fails here rather than in a policy.
"""

from __future__ import annotations

from collections import deque

import pytest

from agentic_pac_man.game import maze, vram
from agentic_pac_man.mame.protocol import Direction


# -- shape and census ------------------------------------------------------


def test_grid_dimensions_match_the_playfield():
    assert len(maze.GRID_ROWS) == vram.FIELD_ROWS == 32
    assert all(len(row) == vram.FIELD_COLS == 28 for row in maze.GRID_ROWS)


def test_grid_uses_only_wall_and_open():
    for row in maze.GRID_ROWS:
        assert set(row) <= {maze.WALL, maze.OPEN}, row


def test_census_matches_the_live_game():
    """300 walkable tiles, 240 dots, 4 energizers - measured from video RAM after the
    "READY!" banner has cleared (the first grid, taken during it, had 294)."""
    assert len(maze.all_open_tiles()) == 300
    assert len(maze.INITIAL_DOTS) == 240
    assert len(maze.ENERGIZER_TILES) == 4


def test_energizers_sit_in_symmetric_corners():
    assert sorted(maze.ENERGIZER_TILES) == [(1, 4), (1, 24), (26, 4), (26, 24)]


def test_dots_and_energizers_are_all_walkable_and_disjoint():
    assert not (maze.INITIAL_DOTS & maze.ENERGIZER_TILES)
    for tile in maze.INITIAL_DOTS | maze.ENERGIZER_TILES:
        assert maze.is_open(*tile), tile


def test_border_rows_are_solid():
    assert set(maze.GRID_ROWS[0]) == {maze.WALL}
    assert set(maze.GRID_ROWS[31]) == {maze.WALL}


# -- connectivity ----------------------------------------------------------


def test_every_walkable_tile_is_reachable():
    """A disconnected maze would strand dots a policy can never collect."""
    tiles = maze.all_open_tiles()
    start = tiles[0]
    seen, queue = {start}, deque([start])
    while queue:
        for nxt in maze.neighbours(queue.popleft()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    assert len(seen) == len(tiles), f"{len(tiles) - len(seen)} tiles unreachable"


def test_neighbours_are_symmetric():
    """If A borders B then B borders A, wrap included."""
    for tile in maze.all_open_tiles():
        for other in maze.neighbours(tile):
            assert tile in maze.neighbours(other), (tile, other)


# -- the tunnel ------------------------------------------------------------


def test_tunnel_wraps_across_column_zero():
    """RIGHT is the input that leaves column 0 - see STEPS, the axis is inverted."""
    assert maze.step((0, maze.TUNNEL_ROW), Direction.RIGHT) == (27, maze.TUNNEL_ROW)


def test_tunnel_wraps_across_the_last_column():
    assert maze.step((27, maze.TUNNEL_ROW), Direction.LEFT) == (0, maze.TUNNEL_ROW)


def test_wrap_applies_only_on_the_tunnel_row():
    """Elsewhere the maze edge is wall, so stepping off it is blocked."""
    for row in range(maze.ROWS):
        if row == maze.TUNNEL_ROW:
            continue
        assert maze.step((0, row), Direction.RIGHT) is None, row
        assert maze.step((27, row), Direction.LEFT) is None, row


def test_vertical_steps_never_wrap():
    for col in range(maze.COLS):
        assert maze.step((col, 0), Direction.UP) is None
        assert maze.step((col, maze.ROWS - 1), Direction.DOWN) is None


def test_tunnel_mouths_are_not_decision_points():
    """They have exactly two ways out, LEFT and RIGHT - nothing to decide.

    A coordinate-based opposite test gets this wrong, because the wrap puts the
    two neighbours on columns 27 and 1 rather than either side of column 0.
    """
    assert not maze.is_decision_point((0, maze.TUNNEL_ROW))
    assert not maze.is_decision_point((27, maze.TUNNEL_ROW))


# -- decision points -------------------------------------------------------


def test_decision_point_count():
    # 66 on the first grid: its two false dead ends, (10, 18) and (17, 18), were
    # decision points. With the corridor under the ghost house open they are plain
    # corridor tiles, and (9, 18) and (18, 18) were junctions already.
    assert len(maze.all_decision_points()) == 64


def test_the_maze_has_no_dead_ends():
    """Pac-Man's maze has none. The first grid had two "ghost-house alcoves" at
    (10, 18) and (17, 18) - the two ends of the corridor under the house, cut off by
    the READY banner's six letters (see `test_the_corridor_under_the_ghost_house_is_open`).
    `is_decision_point` still treats a dead end as one, for safety."""
    dead_ends = [t for t in maze.all_open_tiles() if len(maze.open_directions(t)) == 1]
    assert dead_ends == []


def test_corridor_tiles_are_not_decision_points():
    """A straight stretch has two opposite exits and needs no decision."""
    straight = [
        t for t in maze.all_open_tiles()
        if len(maze.open_directions(t)) == 2 and not maze.is_decision_point(t)
    ]
    assert straight
    for tile in straight:
        ways = maze.open_directions(tile)
        assert ways[1] is ways[0].opposite, (tile, ways)


def test_junctions_are_decision_points():
    for tile in maze.all_open_tiles():
        if len(maze.open_directions(tile)) > 2:
            assert maze.is_decision_point(tile), tile


def test_decision_points_are_all_walkable():
    for tile in maze.all_decision_points():
        assert maze.is_open(*tile)


# -- legal moves -----------------------------------------------------------


def test_legal_moves_exclude_reversal():
    tile = (6, 2)  # a junction on the top row
    ways = maze.open_directions(tile)
    assert Direction.RIGHT in ways
    assert Direction.LEFT not in maze.legal_moves(tile, Direction.RIGHT)


def test_legal_moves_allow_reversal_when_it_is_the_only_way_out():
    """Refusing reversal in a dead end would wedge Pac-Man against a wall."""
    dead_ends = [t for t in maze.all_open_tiles() if len(maze.open_directions(t)) == 1]
    for tile in dead_ends:
        only = maze.open_directions(tile)[0]
        # Arriving means having travelled the opposite of the one way out.
        assert maze.legal_moves(tile, only.opposite) == [only], tile


def test_legal_moves_with_no_heading_returns_everything():
    tile = (6, 2)
    assert set(maze.legal_moves(tile, Direction.NONE)) == set(maze.open_directions(tile))


def test_legal_moves_are_always_walkable():
    for tile in maze.all_decision_points():
        for heading in (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT):
            for move in maze.legal_moves(tile, heading):
                assert maze.step(tile, move) is not None, (tile, heading, move)


def test_every_open_tile_has_at_least_one_way_out():
    for tile in maze.all_open_tiles():
        assert maze.open_directions(tile), tile


# -- the measured direction axes -------------------------------------------


def test_steps_match_the_measured_input_mapping():
    """Pinned deliberately: the horizontal axis is inverted from its names.

    Pac-Man's monitor is rotated 90 degrees and MAME's ioport names are hardware
    labels, so pressing LEFT moves Pac-Man towards *higher* video RAM columns.
    Measured through the real bridge path. "Tidying" this to the intuitive signs
    makes legal_moves report walls as open and stalls Pac-Man against them.
    """
    assert maze.STEPS[Direction.LEFT] == (1, 0)
    assert maze.STEPS[Direction.RIGHT] == (-1, 0)
    assert maze.STEPS[Direction.UP] == (0, -1)
    assert maze.STEPS[Direction.DOWN] == (0, 1)


def test_opposite_directions_are_opposite_steps():
    for direction, (dcol, drow) in maze.STEPS.items():
        assert maze.STEPS[direction.opposite] == (-dcol, -drow), direction


# -- pixel mapping ---------------------------------------------------------


def test_pixel_to_tile_matches_the_measured_mapping():
    """(x=95, y=196) ate the dot at video RAM 0x4178, i.e. tile (9, 24)."""
    assert vram.tile_of_pixel(95, 196) == (9, 24)
    assert vram.address_of(9, 24) == 0x4178


def test_pixel_mapping_round_trips_through_addresses():
    for tile in maze.all_open_tiles():
        assert vram.tile_of_address(vram.address_of(*tile)) == tile


def test_tile_of_pixel_rejects_off_field_positions():
    """Position reads 0 during death; a policy must not act on tile (-2, 0)."""
    assert maze.tile_of_pixel(0, 0) is None


def test_tile_of_pixel_accepts_a_real_in_play_position():
    assert maze.tile_of_pixel(95, 196) == (9, 24)


def test_address_of_rejects_out_of_range():
    with pytest.raises(ValueError):
        vram.address_of(-1, 0)
    with pytest.raises(ValueError):
        vram.address_of(0, 32)


# -- vram decoding ---------------------------------------------------------


def _blob_from_grid() -> bytes:
    """Synthesise a playfield dump matching the frozen grid and starting dots."""
    out = bytearray(vram.FIELD_SIZE)
    for col in range(vram.FIELD_COLS):
        for row in range(vram.FIELD_ROWS):
            tile = (col, row)
            if tile in maze.ENERGIZER_TILES:
                code = vram.TILE_ENERGIZER
            elif tile in maze.INITIAL_DOTS:
                code = vram.TILE_DOT
            elif maze.is_open(col, row):
                code = vram.TILE_BLANK
            else:
                code = 0xDE  # an arbitrary wall glyph
            out[col * vram.FIELD_ROWS + row] = code
    return bytes(out)


def test_dots_remaining_reads_the_starting_set():
    blob = _blob_from_grid()
    assert vram.dots_remaining(blob) == set(maze.INITIAL_DOTS)
    assert vram.energizers_remaining(blob) == set(maze.ENERGIZER_TILES)


def test_eaten_dot_disappears_from_the_set():
    blob = bytearray(_blob_from_grid())
    victim = (9, 24)
    blob[victim[0] * vram.FIELD_ROWS + victim[1]] = vram.TILE_BLANK
    assert victim not in vram.dots_remaining(bytes(blob))
    assert len(vram.dots_remaining(bytes(blob))) == 239


def test_verify_against_vram_accepts_a_matching_field():
    maze.verify_against_vram(_blob_from_grid())


def test_verify_against_vram_rejects_a_mismatch():
    """A MAME upgrade or different romset must fail loudly, not silently."""
    blob = bytearray(_blob_from_grid())
    # Wall off a tile the frozen grid says is walkable.
    blob[9 * vram.FIELD_ROWS + 24] = 0xDE
    with pytest.raises(maze.MazeMismatch):
        maze.verify_against_vram(bytes(blob))


def test_parse_field_rejects_a_wrong_sized_blob():
    with pytest.raises(ValueError):
        vram.parse_field(b"\x00" * 10)


# -- render ----------------------------------------------------------------


def test_render_shows_dots_energizers_and_marks():
    out = maze.render(marks={(14, 23): "P"})
    lines = out.splitlines()
    assert len(lines) == 32
    assert all(len(line) == 28 for line in lines)
    assert out.count("O") == 4
    assert out.count(".") == 240
    assert "P" in out


def test_render_with_everything_eaten_has_no_dots():
    out = maze.render(dots=[], energizers=[])
    assert "." not in out
    assert "O" not in out


# -- the blanked-playfield guard ---------------------------------------------
#
# During death-and-respawn the playfield is wiped, and a dump taken mid-wipe
# reports every walkable tile blank: measured at 300 blank tiles with zero dots
# and zero energizers, between one sample reading 240 dots and the next 212.
# Believed at face value it says "the level is clear", which corrupted dots_eaten
# into large negatives and told an LLM agent no dots remained at the moment the
# prompt tells it the level is nearly done.

_WALL_CODE = 0x00  # any code outside WALKABLE_CODES


def _field(codes: dict[tuple[int, int], int]) -> bytes:
    """A field dump with ``codes`` placed and everything else wall."""
    buf = bytearray([_WALL_CODE] * (vram.FIELD_COLS * vram.FIELD_ROWS))
    for (col, row), code in codes.items():
        buf[col * vram.FIELD_ROWS + row] = code
    return bytes(buf)


def test_wall_code_used_here_really_is_non_walkable():
    assert _WALL_CODE not in vram.WALKABLE_CODES


def test_a_wiped_screen_is_recognised_as_blank():
    blob = _field({t: vram.TILE_BLANK for t in maze.all_open_tiles()})
    assert vram.dots_remaining(blob) == set()
    assert vram.energizers_remaining(blob) == set()
    assert vram.playfield_is_blank(blob) is True


def test_a_full_maze_is_not_blank():
    blob = _field({t: vram.TILE_DOT for t in maze.all_open_tiles()})
    assert vram.playfield_is_blank(blob) is False


def test_energizers_alone_are_not_blank():
    """Late in a level every dot can legitimately be gone while energizers remain.
    That is a real state and must not be discarded as a wipe."""
    blob = _field({t: vram.TILE_ENERGIZER for t in maze.ENERGIZER_TILES})
    assert vram.dots_remaining(blob) == set()
    assert len(vram.energizers_remaining(blob)) == 4
    assert vram.playfield_is_blank(blob) is False


def test_one_remaining_dot_is_not_blank():
    blob = _field({(1, 4): vram.TILE_DOT})
    assert vram.playfield_is_blank(blob) is False


# -- the corridor under the ghost house ------------------------------------------------

READY_TILES = [(c, 18) for c in range(11, 17)]
#: "READY!" as the tile codes the probe read there, in column order (raw columns run
#: right to left on screen): ! Y D A E R.
READY_CODES = [0x5B, 0x59, 0x44, 0x41, 0x45, 0x52]


def test_the_corridor_under_the_ghost_house_is_open():
    assert all(maze.is_open(*t) for t in READY_TILES)
    assert all(maze.is_open(c, 18) for c in range(9, 19))
    # Its ends are now junctions: down the side corridor, or across under the house.
    assert len(maze.open_directions((10, 18))) == 2 and maze.is_open(11, 18)
    assert maze.is_decision_point((9, 18)) and maze.is_decision_point((18, 18))


def test_a_dump_with_the_ready_banner_does_not_pass_the_maze_check():
    """The banner's letters are not walkable codes, so a dump taken during it must
    fail against the true grid - which is why the run-time check waits for it to
    clear rather than accepting the first match."""
    blob = bytearray(_blob_from_grid())
    for (c, r), code in zip(READY_TILES, READY_CODES):
        blob[c * vram.FIELD_ROWS + r] = code
    with pytest.raises(maze.MazeMismatch):
        maze.verify_against_vram(bytes(blob))


def test_the_maze_check_waits_for_the_banner():
    from agentic_pac_man.play import PlayConfig
    assert PlayConfig().verify_after >= 300
