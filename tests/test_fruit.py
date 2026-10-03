"""The level counter and the level-to-fruit mapping. No emulator."""

from __future__ import annotations

import pytest

from agentic_pac_man.game import fruit as fruit_mod
from agentic_pac_man.game import memory_map as mm
from agentic_pac_man.game.fruit import CHANGE_LEVELS, SEQUENCE, fruit_for_level
from agentic_pac_man.game.state import GameView


# -- the level byte --------------------------------------------------------


def test_level_is_verified_and_in_the_watch_list():
    assert mm.LEVEL.status == "verified"
    assert mm.LEVEL.addr == 0x4E13
    assert mm.watch_addresses()["level"] == 0x4E13


def test_level_is_zero_based_in_ram_and_one_based_in_the_api():
    """A fresh game reads 0 and is level 1."""
    assert mm.level({mm.LEVEL.addr: 0}) == 1
    assert mm.level({mm.LEVEL.addr: 18}) == 19


def test_level_is_not_range_limited():
    """Pac-Man runs to the level-256 kill screen; a ceiling would blank a good
    agent's level. The guard against junk is reading it only while playing."""
    assert mm.level({mm.LEVEL.addr: 200}) == 201
    assert mm.level({mm.LEVEL.addr: 255}) == 256


def test_level_is_none_when_absent():
    assert mm.level({}) is None


def test_the_view_hides_level_and_lives_outside_a_game():
    """Outside a game these bytes hold stale values or self-test junk."""
    from agentic_pac_man.game.memory_map import MODE, LIVES, LEVEL, GameMode
    from agentic_pac_man.game.state import view_of
    from agentic_pac_man.mame.protocol import State

    watch = mm.watch_addresses()
    names = {addr: name for name, addr in watch.items()}

    def packet(mode_value):
        return State(frame=1, raw={
            names[MODE.addr]: mode_value,
            names[LIVES.addr]: 3,
            names[LEVEL.addr]: 7,
        })

    playing = view_of(packet(3))
    assert playing.mode is GameMode.PLAYING
    assert playing.lives == 3 and playing.level == 8

    attract = view_of(packet(1))
    assert attract.mode is GameMode.ATTRACT
    assert attract.lives is None and attract.level is None


# -- the fruit sequence ----------------------------------------------------


def test_sequence_change_points_match_what_vram_showed():
    """The indicator bytes changed only at one-based 3, 5, 7, 9, 11, 13 - plus 2.

    If SEQUENCE is edited, this fails rather than silently disagreeing with the
    measurement that justified it.
    """
    implied = {f.from_level for f in SEQUENCE if f.from_level > 1}
    assert implied == set(CHANGE_LEVELS)


def test_sequence_is_ordered_and_increasing_in_value():
    levels = [f.from_level for f in SEQUENCE]
    assert levels == sorted(levels)
    points = [f.points for f in SEQUENCE]
    assert points == sorted(points)


def test_first_fruit_starts_at_level_one():
    assert SEQUENCE[0].from_level == 1


@pytest.mark.parametrize(
    "level,name",
    [
        (1, "cherry"),
        (2, "strawberry"),
        (3, "orange"),
        (4, "orange"),
        (5, "apple"),
        (6, "apple"),
        (7, "melon"),
        (9, "galaxian"),
        (11, "bell"),
        (13, "key"),
    ],
)
def test_fruit_for_level(level, name):
    assert fruit_for_level(level).name == name


def test_the_last_fruit_covers_every_later_level():
    """Real Pac-Man shows a key from level 13 onward, forever."""
    last = SEQUENCE[-1]
    for level in (13, 20, 100, 255):
        assert fruit_for_level(level) is last


def test_fruit_changes_exactly_at_the_change_levels():
    changes = {
        level
        for level in range(2, 30)
        if fruit_for_level(level) is not fruit_for_level(level - 1)
    }
    assert changes == set(CHANGE_LEVELS)


def test_level_zero_is_rejected():
    """The API is one-based; passing the raw byte through would be an off-by-one."""
    with pytest.raises(ValueError):
        fruit_for_level(0)


def test_points_are_documented_as_unverified():
    """They are published values, not measured here - the docs must say so."""
    assert "not independently verified" in fruit_mod.__doc__ or \
           "not measured here" in fruit_mod.__doc__


# -- the view --------------------------------------------------------------


def test_view_derives_fruit_from_level():
    assert GameView(frame=1, level=5).fruit.name == "apple"


def test_view_fruit_is_none_without_a_level():
    assert GameView(frame=1).fruit is None
