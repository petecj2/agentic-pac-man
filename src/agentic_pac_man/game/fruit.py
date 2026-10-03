"""The level-to-fruit mapping.

Pac-Man has no "current fruit" byte in work RAM. The game derives the bonus item
from the level through a ROM table and draws it directly, so fruit is a *function
of the level* rather than state to be read.

What is verified here, and what is not
--------------------------------------
**The change points are corroborated empirically.** Stepping through 19 levels with
the Rack Test cheat and watching the bottom-row fruit indicator in video RAM, the
indicator bytes change only at one-based levels 3, 5, 7, 9, 11 and 13 - exactly the
boundaries below. Twelve separate VRAM bytes agreed.

**The names and point values are published Pac-Man behaviour, not measured here.**
Verifying a point value means eating the fruit, which no current policy does
deliberately. They are marked accordingly, and `points` should be treated as
indicative until a policy exists that can collect one on purpose.

The bottom-row indicator itself is deliberately not decoded: it accumulates the
fruit reached so far as a shifting row of icons, so reading "the current fruit"
out of it would be far more fragile than computing it from the level.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Fruit:
    name: str
    #: Published award for eating it. Not independently verified - see module docs.
    points: int
    #: First one-based level on which this fruit appears.
    from_level: int


#: In ascending order of the level at which each first appears. The last entry
#: covers every level from 13 upward.
SEQUENCE: tuple[Fruit, ...] = (
    Fruit("cherry", 100, 1),
    Fruit("strawberry", 300, 2),
    Fruit("orange", 500, 3),
    Fruit("apple", 700, 5),
    Fruit("melon", 1000, 7),
    Fruit("galaxian", 2000, 9),
    Fruit("bell", 3000, 11),
    Fruit("key", 5000, 13),
)

#: One-based levels at which the fruit changes. Corroborated against the VRAM
#: indicator; the tests assert SEQUENCE still implies exactly this set.
CHANGE_LEVELS = frozenset({2, 3, 5, 7, 9, 11, 13})


def fruit_for_level(level: int) -> Fruit:
    """The bonus item for a one-based ``level``.

    Levels at or beyond the last entry all share its fruit, which is why real
    Pac-Man shows a key from level 13 onward.
    """
    if level < 1:
        raise ValueError(f"level is one-based; got {level}")
    chosen = SEQUENCE[0]
    for fruit in SEQUENCE:
        if level >= fruit.from_level:
            chosen = fruit
        else:
            break
    return chosen
