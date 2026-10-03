"""Ghost decoding and the danger/prey views. Pure logic, no emulator."""

from __future__ import annotations

from agentic_pac_man.game import ghosts, maze, vram
from agentic_pac_man.game.ghosts import Ghost, read_frightened, read_ghosts
from agentic_pac_man.game.memory_map import GameMode
from agentic_pac_man.game.state import GameView

#: Measured starting tiles: Blinky outside the house, the others inside.
START_TILES = {"blinky": (14, 12), "pinky": (14, 15), "inky": (16, 15), "clyde": (12, 15)}


def _raw(tiles: dict[str, tuple[int, int]], colours=(0x03, 0x05, 0x07, 0x09)) -> dict:
    raw = {}
    for name, (col, row) in tiles.items():
        raw[f"{name}_x"] = (col + vram.PIXEL_COL_OFFSET) * vram.TILE_PX
        raw[f"{name}_y"] = row * vram.TILE_PX
    for i, colour in enumerate(colours):
        raw[f"ghost_colour{i}"] = colour
    return raw


def test_four_ghosts_in_release_order():
    assert ghosts.NAMES == ("blinky", "pinky", "inky", "clyde")
    assert len(ghosts.POSITION_ADDRS) == 4


def test_addresses_sit_just_below_pac_man():
    """The actor table runs 0x4D00-0x4D09 with Pac-Man last."""
    from agentic_pac_man.game.memory_map import PAC_X, PAC_Y

    flat = [a for pair in ghosts.POSITION_ADDRS for a in pair]
    assert flat == [0x4D00, 0x4D01, 0x4D02, 0x4D03, 0x4D04, 0x4D05, 0x4D06, 0x4D07]
    assert max(flat) < PAC_Y.addr < PAC_X.addr


def test_watch_addresses_cover_positions_and_colours():
    watch = ghosts.watch_addresses()
    for name in ghosts.NAMES:
        assert f"{name}_x" in watch and f"{name}_y" in watch
    assert len([k for k in watch if k.startswith("ghost_colour")]) == 4


def test_decodes_the_measured_starting_positions():
    decoded = read_ghosts(_raw(START_TILES))
    assert {g.name: g.tile for g in decoded} == START_TILES


def test_blinky_alone_starts_on_a_walkable_tile():
    """The evidence that names Blinky: exactly one ghost starts outside."""
    decoded = read_ghosts(_raw(START_TILES))
    outside = [g.name for g in decoded if g.on_playfield]
    assert outside == ["blinky"]


def test_missing_bytes_give_a_ghost_with_no_tile():
    decoded = read_ghosts({})
    assert len(decoded) == 4
    assert all(g.tile is None and not g.on_playfield for g in decoded)


def test_frightened_is_read_from_the_sprite_colours():
    assert not read_frightened(_raw(START_TILES, colours=(0x03, 0x05, 0x07, 0x09)))
    assert read_frightened(_raw(START_TILES, colours=(0x11, 0x11, 0x11, 0x11)))


def test_the_white_flash_still_counts_as_frightened():
    """0x12 is the flash as the timer expires - still edible."""
    assert read_frightened(_raw(START_TILES, colours=(0x12, 0x12, 0x12, 0x12)))


def test_frightened_is_global_not_per_ghost():
    """An energizer frightens all four, so any slot showing it is enough."""
    assert read_frightened(_raw(START_TILES, colours=(0x03, 0x11, 0x07, 0x09)))


def test_the_death_animation_length_is_recorded():
    """Deaths are reported ~160 frames after the collision that caused them."""
    assert ghosts.DEATH_ANIMATION_FRAMES == 160


# -- the view's danger properties -----------------------------------------


def _view(tiles, frightened=False, **kw) -> GameView:
    return GameView(
        frame=1, mode=GameMode.PLAYING, tile=(14, 24),
        ghosts=read_ghosts(_raw(tiles)), frightened=frightened, **kw
    )


def test_threats_are_the_dangerous_ghosts():
    view = _view(START_TILES)
    assert {g.name for g in view.threats} == set(ghosts.NAMES)
    assert view.prey == ()


def test_frightened_turns_threats_into_prey():
    view = _view(START_TILES, frightened=True)
    assert view.threats == ()
    assert {g.name for g in view.prey} == set(ghosts.NAMES)


def test_a_ghost_in_the_house_still_counts_as_a_threat():
    """The house is wall in the maze grid, but a ghost at its mouth can kill.

    Filtering those out lost one death in three from attribution.
    """
    view = _view({"pinky": (14, 15)})   # inside the house
    pinky = next(g for g in view.ghosts if g.name == "pinky")
    assert not pinky.on_playfield
    assert "pinky" in {g.name for g in view.threats}


def test_a_ghost_with_no_tile_is_not_a_threat():
    view = _view({})
    assert view.threats == ()


def test_the_serialised_view_includes_ghosts_when_declared():
    view = _view(START_TILES, frightened=True)
    out = view.to_dict(frozenset({"ghosts"}))
    assert out["frightened"] is True
    assert [g["name"] for g in out["ghosts"]] == list(ghosts.NAMES)


def test_ghosts_are_omitted_when_not_declared():
    out = _view(START_TILES).to_dict(frozenset({"position"}))
    assert "ghosts" not in out and "frightened" not in out
