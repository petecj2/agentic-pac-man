"""Pac-Man RAM addresses, as established by `pacman-agent probe` (build step 4).

Measured on MAME 0.289 against the `puckman` set, across three independent runs
with different walk seeds. Every entry carries its status and the evidence behind
it, because a plausible-looking wrong address is worse than no address at all.

Status meanings:

``verified``
    Uniquely identified: exactly one address satisfied the test in every run.

``chosen``
    Several addresses satisfied the test in every run and are behaviourally
    indistinguishable in one-player play. One is selected, and the reason is
    recorded alongside the alternatives. These are the entries most worth
    re-checking if something downstream behaves oddly.

``unidentified``
    The probe could not find it, and the reason is documented rather than papered
    over with a guess.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

#: Where the probe sampled. Work RAM only; see DOTS_NOTE for why that matters.
WRAM_LO = 0x4C00
WRAM_HI = 0x4FFF

MAME_VERSION = "0.289"
ROM_SETS = ("puckman", "pacman")


@dataclass(frozen=True, slots=True)
class Addr:
    name: str
    addr: int
    size: int = 1
    encoding: str = "u8"
    status: str = "unidentified"
    evidence: str = ""
    #: Other addresses that passed the same test. Non-empty implies `chosen`.
    alternatives: tuple[int, ...] = field(default=())
    reason: str = ""

    @property
    def trustworthy(self) -> bool:
        return self.status in ("verified", "chosen")


# --------------------------------------------------------------------------
# Verified: uniquely identified in every run
# --------------------------------------------------------------------------

#: The game state machine. **This was misidentified as `lives` for two build
#: steps**, because a mode byte whose playing state happens to read 3 also
#: satisfies "starts at 3 and counts down". See :data:`LIVES` for how it was
#: caught, and MISIDENTIFICATION_NOTE for the methodological lesson.
#:
#: Verified by *driving the game off it*: wait for attract, insert a coin, wait
#: for the credit state, press start, wait for playing. That sequence completes
#: with no fixed frame delays at all, and the full life cycle - coin, start,
#: three deaths, game over - reads exactly as the values below predict. A byte
#: that merely correlated would have hung the sequence instead.
MODE = Addr(
    name="mode",
    addr=0x4E00,
    status="verified",
    evidence=(
        "1 attract / 2 credit inserted / 3 playing; drives coin-up and start with "
        "no frame delays, and returns to 1 at game over"
    ),
)

#: Spare lives plus the one in play. **Not always 3, and not monotone.**
#:
#: The starting count is set by the `:DSW1 Lives` switch (this project leaves the
#: DIPs at their defaults, which gives 3), and Pac-Man awards a bonus life at a
#: score threshold set by `:DSW1 Bonus Life` - so the counter can *increase*
#: mid-game. Nothing downstream may assume it starts at 3 or only counts down.
#:
#: The *only* byte in all of work RAM that steps down repeatedly inside a single
#: playing stretch. Observed 3 -> 2 -> 1 -> 0 across exactly three deaths in a
#: game where Pac-Man stood still and let the ghosts take him.
LIVES = Addr(
    name="lives",
    addr=0x4E14,
    status="verified",
    evidence=(
        "3 -> 2 -> 1 -> 0 across three deaths; sole candidate in 0x4C00-0x4FFF "
        "that decrements inside one playing stretch"
    ),
)

#: Zero-based: the first level reads 0. Use :func:`level` for a one-based value.
#:
#: Verified by stepping through levels with the "Rack Test (Cheat)" input on :IN0,
#: which completes each level instantly. Across 19 advances this byte increased
#: 0 -> 18 strictly monotonically while `lives` stayed at 3 and `score` stayed at
#: 0 - proof the levels really advanced rather than Pac-Man dying and the attract
#: demo restarting, which is what an un-applied cheat looks like.
LEVEL = Addr(
    name="level",
    addr=0x4E13,
    status="verified",
    evidence=(
        "0 -> 18 over 19 Rack Test level advances, strictly monotone, "
        "with lives constant at 3 and score constant at 0"
    ),
)

# --------------------------------------------------------------------------
# Chosen: several addresses agree; one selected with a documented reason
# --------------------------------------------------------------------------

SCORE = Addr(
    name="score",
    addr=0x4E80,
    size=3,
    encoding="bcd-le",
    status="chosen",
    evidence="0 -> 470 over a run, 47 increments, every one exactly 10 (one dot each)",
    alternatives=(0x4E88,),
    reason=(
        "0x4E80 and 0x4E88 are byte-for-byte identical throughout one-player play. "
        "0x4E80 is the player-1 score in published disassemblies, which the probe "
        "independently corroborates. A two-player game would separate them; this "
        "project only ever plays one."
    ),
)

#: Pac-Man's position in pixels. The pair is stored Y then X, adjacent.
#:
#: Note the orientation: Pac-Man's screen is rotated 90 degrees in hardware, so
#: three distinct pixel-coordinate copies exist in work RAM and two of them are
#: sign-inverted relative to the screen. This pair is the one where Y *decreases*
#: as Pac-Man moves up, i.e. ordinary screen coordinates.
PAC_Y = Addr(
    name="pac_y",
    addr=0x4D08,
    status="chosen",
    evidence="UP -2.18/sample, DOWN +1.96, perpendicular +0.11/+0.00; range 0-220",
    alternatives=(0x4C1B, 0x4C3B),
    reason=(
        "Three copies track position identically. 0x4D08/0x4D09 is chosen because "
        "it uses conventional screen orientation (y falls as Pac-Man rises), spans "
        "the widest range, and matches the pair published in disassemblies. The "
        "0x4C1A/0x4C3A copies are sign-inverted working copies. Step 5 validates "
        "the choice properly by asserting every derived tile is an open maze cell."
    ),
)

PAC_X = Addr(
    name="pac_x",
    addr=0x4D09,
    status="chosen",
    evidence="LEFT +1.27/sample, RIGHT -2.66, perpendicular +0.00/+0.00; range 0-184",
    alternatives=(0x4C1A, 0x4C3A),
    reason=PAC_Y.reason,
)

# --------------------------------------------------------------------------
# Unidentified
# --------------------------------------------------------------------------

DOTS_NOTE = """\
No dot counter exists in work RAM, and the probe was right to reject the
candidates it found.

Several bytes in 0x4C00-0x4FFF rise monotonically from zero, but none matched the
dot count the score proves: in a run scoring 470 points entirely in 10-point
awards - 47 dots - the best candidates read 35, 54, 32 and 140. Cross-checking
against the score is what caught this; monotonicity alone had promoted 0x4E02 as
"verified" across three runs.

The reason is structural. Pac-Man's dots are not a counter: they live in video RAM
(0x4000-0x43FF) as tile codes, and eating one writes a blank tile over it. Dot
state therefore has to be read from the tilemap, which is step 5's job and needs
the probe's sampling window widened past work RAM.
"""

MISIDENTIFICATION_NOTE = """\
0x4E00 was recorded as `lives` for two build steps. It is the game mode.

The predicate that found it - "reads exactly 3 at game start, never increases,
stays small" - is satisfied by a mode byte whose playing state happens to be 3,
because the game leaves `playing` for `attract` at the end of every run. Three
independent probe runs agreed on it, which felt like verification and was not:
**cross-run agreement protects against noise, not against a predicate that is
systematically wrong.** The confounder was present in every run.

Two things would have caught it earlier. Watching a *death* specifically: the real
counter steps 3 -> 2 -> 1 -> 0 while 0x4E00 jumps 3 -> 1 as the game ends, skipping
2 entirely. And *using* the value rather than correlating with it - the test that
settled it was driving coin-up and start off the byte with no frame delays, which
a merely-correlated byte could not have done.

The real lives counter is 0x4E14, the one address in work RAM that decrements
repeatedly inside a single playing stretch.
"""


ALL: tuple[Addr, ...] = (MODE, LIVES, LEVEL, SCORE, PAC_X, PAC_Y)

BY_NAME: dict[str, Addr] = {a.name: a for a in ALL}


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------


def decode_bcd(raw: dict[int, int], spec: Addr) -> int | None:
    """Little-endian packed BCD. None if any nibble is not a decimal digit.

    Returning None rather than a wrong number matters: during boot and the
    attract sequence these bytes hold non-BCD junk, and a silently mangled score
    would be indistinguishable from a real one.
    """
    total = 0
    for i in range(spec.size):
        byte = raw.get(spec.addr + i)
        if byte is None:
            return None
        hi, lo = byte >> 4, byte & 0x0F
        if hi > 9 or lo > 9:
            return None
        total += (hi * 10 + lo) * (100**i)
    return total


def score(raw: dict[int, int]) -> int | None:
    return decode_bcd(raw, SCORE)


class GameMode(StrEnum):
    """What the machine is doing, from :data:`MODE`."""

    ATTRACT = "attract"
    #: A coin is in and the game is waiting for start to be pressed.
    CREDIT = "credit"
    PLAYING = "playing"
    #: Boot junk, or a value this project has not characterised.
    UNKNOWN = "unknown"


_MODE_VALUES = {1: GameMode.ATTRACT, 2: GameMode.CREDIT, 3: GameMode.PLAYING}


def mode(raw: dict[int, int]) -> GameMode:
    """Decode the game mode, defaulting to UNKNOWN rather than guessing.

    During the power-on self-test this byte holds a descending junk pattern
    (176, 128, 80, 32, 16) before settling, so an unrecognised value means "not
    yet meaningful" and must not be treated as a state.
    """
    value = raw.get(MODE.addr)
    return _MODE_VALUES.get(value, GameMode.UNKNOWN) if value is not None else GameMode.UNKNOWN


#: Above this, a reading is boot junk rather than a life count. The self-test
#: pattern observed in these bytes starts at 176 and halves (128, 80, 32, 16), so
#: the ceiling only has to exclude 16 while leaving room for a generous starting
#: DIP plus bonus lives.
MAX_PLAUSIBLE_LIVES = 10


def lives(raw: dict[int, int]) -> int | None:
    """Lives remaining, or None if the reading is not plausible.

    Deliberately *not* capped at 3: the starting count is a DIP setting and a
    bonus life can push it higher. Only trust this while the mode is `playing` -
    outside a game the byte holds whatever was last there.
    """
    value = raw.get(LIVES.addr)
    if value is None or value > MAX_PLAUSIBLE_LIVES:
        return None
    return value


def level(raw: dict[int, int]) -> int | None:
    """One-based level number. The stored value is zero-based.

    Deliberately **not** range-limited. An earlier version rejected anything above
    60 as boot junk, which would have silently blanked the level for any agent good
    enough to get there - Pac-Man runs to the level-256 kill screen. The guard
    against junk is to read this only while the mode is `playing`, which is what
    :func:`agentic_pac_man.game.state.view_of` enforces.
    """
    value = raw.get(LEVEL.addr)
    return None if value is None else value + 1


def position(raw: dict[int, int]) -> tuple[int, int] | None:
    """Pac-Man's pixel (x, y), or None if either byte is absent."""
    x, y = raw.get(PAC_X.addr), raw.get(PAC_Y.addr)
    return None if x is None or y is None else (x, y)


def watch_addresses() -> dict[str, int]:
    """The addresses bridge.lua should report every frame, by name.

    Keeps the Lua-side watch list derived from this module rather than duplicated
    in the script, so a corrected address only has to change here. Ghost positions
    and colours are included so they ride along in the ordinary state packet
    instead of costing a round trip per frame.
    """
    from .ghosts import watch_addresses as ghost_watch

    out: dict[str, int] = {}
    for spec in ALL:
        if spec.size == 1:
            out[spec.name] = spec.addr
        else:
            for i in range(spec.size):
                out[f"{spec.name}{i}"] = spec.addr + i
    out.update(ghost_watch())
    return out
