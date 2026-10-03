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

LIVES = Addr(
    name="lives",
    addr=0x4E00,
    status="verified",
    evidence="reads exactly 3 at game start, counts down monotonically (3 -> 2 -> 1)",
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

MODE_NOTE = """\
Game state (attract / ready / playing / dying / level-clear / game-over) is not
decoded. The probe lists byte candidates with few distinct values and a handful of
transitions, but mapping values to states needs a deliberate test per state - die
on purpose, clear a level - which the probe does not perform.

Until then `play` coins up and presses start on a fixed frame schedule and ends an
episode on a frame budget. Step 6 needs this resolved for real episode boundaries.
"""


ALL: tuple[Addr, ...] = (LIVES, LEVEL, SCORE, PAC_X, PAC_Y)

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


def lives(raw: dict[int, int]) -> int | None:
    value = raw.get(LIVES.addr)
    # Above 5 is boot-time junk rather than a life count.
    return value if value is not None and value <= 5 else None


def level(raw: dict[int, int]) -> int | None:
    """One-based level number, or None if the byte is absent or implausible.

    The stored value is zero-based, so this adds one: a fresh game reads 0 and is
    level 1. Pac-Man's own counter wraps well beyond any level a policy will
    reach, so an implausibly large reading is boot junk rather than level 200.
    """
    value = raw.get(LEVEL.addr)
    if value is None or value > 60:
        return None
    return value + 1


def position(raw: dict[int, int]) -> tuple[int, int] | None:
    """Pac-Man's pixel (x, y), or None if either byte is absent."""
    x, y = raw.get(PAC_X.addr), raw.get(PAC_Y.addr)
    return None if x is None or y is None else (x, y)


def watch_addresses() -> dict[str, int]:
    """The addresses bridge.lua should report every frame, by name.

    Keeps the Lua-side watch list derived from this module rather than duplicated
    in the script, so a corrected address only has to change here.
    """
    out: dict[str, int] = {}
    for spec in ALL:
        if spec.size == 1:
            out[spec.name] = spec.addr
        else:
            for i in range(spec.size):
                out[f"{spec.name}{i}"] = spec.addr + i
    return out
