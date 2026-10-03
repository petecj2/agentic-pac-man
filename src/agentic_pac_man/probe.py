"""Build step 4: find Pac-Man's RAM addresses empirically.

The addresses in circulation for Pac-Man come from community disassemblies and
are a reasonable starting point, but MAME region offsets and ROM revisions move
things, and a plausible-looking wrong address is worse than no address at all. So
nothing here is taken on faith: the probe drives the game, samples all of work
RAM, and identifies addresses by how they *behave*.

Two lessons are baked into the design, both learned from the probe getting it
wrong first:

**Report every candidate, never pick one arbitrarily.** Pac-Man keeps more than
one copy of some values (a working variable and a display copy), so several
addresses legitimately match "starts at 3, counts down". An early version
returned whichever had the lowest address and reported it as verified; two runs
then disagreed about `lives` because the tie-break was address order rather than
evidence.

**A loose predicate finds nonsense.** "Monotone non-decreasing valid BCD" matched
a triple that reached 65000, which a random walk cannot score - 240 dots at 10
points each caps it near 2400. Score detection now also requires starting at
zero, every increment being a multiple of 10, and a plausible ceiling.

Verification is therefore cross-run agreement: the probe runs several independent
sessions with different walk seeds, and an address is only `verified` if it is a
candidate in *every* run. Disagreement is reported as `ambiguous` rather than
resolved by guessing.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .mame import protocol
from .mame.bridge import BridgeServer
from .mame.protocol import Direction, State

#: Pac-Man work RAM. 0x4000-0x43FF is video RAM and 0x4400-0x47FF colour RAM;
#: the game's variables live in this top 1 KB.
WRAM_LO = 0x4C00
WRAM_HI = 0x4FFF

#: Total edible items in a Pac-Man maze: 240 dots + 4 energizers.
TOTAL_DOTS = 244

#: Pac-Man awards in multiples of 10 (dot 10, energizer 50, ghost 200+, fruit 100+).
SCORE_GRANULARITY = 10

#: A random walk cannot plausibly beat this in one short run, so a "score" above
#: it is some other monotone counter. 240 dots x 10 caps the dot score near 2400;
#: ghosts and fruit leave room, so this is deliberately generous.
MAX_PLAUSIBLE_SCORE = 20_000

#: Ignore a between-sample delta larger than this when judging movement. The side
#: tunnels teleport Pac-Man across the maze, and a wrap would otherwise swamp the
#: per-direction averages.
MAX_PLAUSIBLE_DELTA = 12


@dataclass(slots=True)
class ProbeConfig:
    coin_at_frame: int = 700
    start_at_frame: int = 800
    #: Frames to let the "ready" banner clear before driving.
    settle_frames: int = 180
    #: Frames to hold each direction before switching.
    segment_frames: int = 120
    #: Times to cycle through all four directions.
    cycles: int = 4
    #: Frames of random walk after the scripted cycles. Holding one direction for
    #: 120 frames parks Pac-Man against a wall and eats almost nothing, so the
    #: scripted phase alone leaves the score and dot counters invisible.
    walk_frames: int = 2400
    walk_decide_every: int = 10
    walk_seed: int = 1337
    #: Sample work RAM every N frames. Pac-Man moves ~0.8 px/frame, so 4 frames is
    #: ~3 px - enough signal per sample without flooding the socket.
    sample_every: int = 4
    step_timeout: float = 30.0

    @property
    def scripted_frames(self) -> int:
        return self.segment_frames * 4 * self.cycles

    @property
    def walk_from(self) -> int:
        return self.start_at_frame + self.settle_frames + self.scripted_frames

    @property
    def max_frames(self) -> int:
        return self.walk_from + self.walk_frames


@dataclass(slots=True)
class Sample:
    frame: int
    held: Direction
    mem: dict[int, int]
    #: True during the scripted phase. Coordinate analysis uses only these,
    #: because it assumes the held direction was steady.
    scripted: bool = True


@dataclass(slots=True)
class Finding:
    """One candidate address, with the evidence behind it."""

    name: str
    addr: int
    size: int = 1
    encoding: str = "u8"
    confidence: str = "candidate"
    evidence: str = ""

    @property
    def span(self) -> str:
        if self.size == 1:
            return f"{self.addr:#06x}"
        return f"{self.addr:#06x}-{self.addr + self.size - 1:#06x}"

    def __str__(self) -> str:
        return (
            f"{self.name:<11} {self.span:<16} {self.encoding:<7} "
            f"{self.confidence:<10} {self.evidence}"
        )


# --------------------------------------------------------------------------
# Collection
# --------------------------------------------------------------------------

DRIVE_ORDER = (Direction.LEFT, Direction.RIGHT, Direction.UP, Direction.DOWN)


def scripted_direction(frame: int, cfg: ProbeConfig) -> Direction:
    """Which direction the script holds at ``frame``."""
    elapsed = frame - (cfg.start_at_frame + cfg.settle_frames)
    segment = max(0, elapsed) // cfg.segment_frames
    return DRIVE_ORDER[segment % len(DRIVE_ORDER)]


def collect(server: BridgeServer, cfg: ProbeConfig) -> tuple[list[Sample], str | None]:
    """Drive two phases, sampling work RAM throughout.

    Phase 1 holds each direction in turn, which is what makes the coordinate
    bytes identifiable. Phase 2 random-walks, which is what makes the score and
    dot counters identifiable.
    """
    from .agents.random_walk import RandomWalkAgent

    samples: list[Sample] = []
    try:
        hello = server.wait_for_hello(timeout=cfg.step_timeout)
    except Exception as exc:
        return samples, f"{type(exc).__name__}: {exc}"
    if hello.missing_inputs:
        return samples, f"unbound inputs: {', '.join(sorted(hello.missing_inputs))}"

    drive_from = cfg.start_at_frame + cfg.settle_frames
    walker = RandomWalkAgent(seed=cfg.walk_seed)
    held = Direction.NONE

    while True:
        try:
            state: State = server.recv_state(timeout=cfg.step_timeout)
        except Exception as exc:
            return samples, f"{type(exc).__name__}: {exc}"

        if state.frame >= cfg.max_frames:
            break

        packet: dict
        if state.frame == cfg.coin_at_frame:
            packet = protocol.coin()
        elif state.frame == cfg.start_at_frame:
            packet = protocol.start()
        elif state.frame < drive_from:
            packet = protocol.noop()
        else:
            scripted = state.frame < cfg.walk_from
            if scripted:
                held = scripted_direction(state.frame, cfg)
            elif state.frame % cfg.walk_decide_every == 0:
                held = walker.decide(state)

            if (state.frame - drive_from) % cfg.sample_every == 0:
                # A READ is answered inline; bridge.lua still owes us an action
                # afterwards, which is the action sent just below.
                try:
                    server.send(protocol.read_range(WRAM_LO, WRAM_HI))
                    peek = server.recv_peek(timeout=cfg.step_timeout)
                except Exception as exc:
                    return samples, f"{type(exc).__name__}: {exc}"
                samples.append(
                    Sample(state.frame, held, peek.values, scripted=scripted)
                )
            packet = protocol.action(held)

        try:
            server.send(packet)
        except Exception as exc:
            return samples, f"{type(exc).__name__}: {exc}"

    try:
        server.send(protocol.quit_())
    except Exception:
        pass
    return samples, None


# --------------------------------------------------------------------------
# Analysis. Every finder returns candidates ranked best-first, never one answer.
# --------------------------------------------------------------------------


def _addresses(samples: list[Sample]) -> list[int]:
    return sorted(samples[0].mem) if samples else []


def _varying(samples: list[Sample], addrs: list[int]) -> list[int]:
    out = []
    for addr in addrs:
        first = samples[0].mem[addr]
        if any(s.mem[addr] != first for s in samples):
            out.append(addr)
    return out


def _mean_deltas(
    samples: list[Sample], addrs: list[int]
) -> dict[int, dict[Direction, float]]:
    """Mean between-sample change per address, bucketed by held direction.

    Only consecutive samples sharing a held direction contribute, so the frame on
    which the script switches direction never pollutes a bucket.
    """
    buckets: dict[int, dict[Direction, list[int]]] = {
        addr: {d: [] for d in DRIVE_ORDER} for addr in addrs
    }
    for prev, cur in zip(samples, samples[1:]):
        if prev.held is not cur.held or cur.held not in buckets[addrs[0]]:
            continue
        for addr in addrs:
            delta = cur.mem[addr] - prev.mem[addr]
            if abs(delta) <= MAX_PLAUSIBLE_DELTA:
                buckets[addr][cur.held].append(delta)
    return {
        addr: {d: (sum(v) / len(v) if v else 0.0) for d, v in per.items()}
        for addr, per in buckets.items()
    }


def find_coordinates(samples: list[Sample], addrs: list[int]) -> dict[str, list[Finding]]:
    """Identify coordinate bytes by which input direction moves them.

    An axis byte must respond *oppositely* to an opposing input pair and move
    markedly less under the perpendicular pair. Labelling by input direction
    rather than screen axis sidesteps Pac-Man's 90-degree hardware rotation: what
    a policy needs is "which direction changes this", not "is this screen x".
    """
    if not addrs:
        return {"pac_x": [], "pac_y": []}
    deltas = _mean_deltas(samples, addrs)

    def score(addr: int, a: Direction, b: Direction, across: tuple[Direction, Direction]) -> float:
        d = deltas[addr]
        if (d[a] >= 0) == (d[b] >= 0):
            return 0.0  # must reverse under the opposing input
        return abs(d[a] - d[b]) - abs(d[across[0]] - d[across[1]])

    out: dict[str, list[Finding]] = {}
    for name, (a, b), across in (
        ("pac_x", (Direction.LEFT, Direction.RIGHT), (Direction.UP, Direction.DOWN)),
        ("pac_y", (Direction.UP, Direction.DOWN), (Direction.LEFT, Direction.RIGHT)),
    ):
        ranked = sorted(addrs, key=lambda x: -score(x, a, b, across))
        findings = []
        for addr in ranked[:4]:
            value = score(addr, a, b, across)
            if value <= 0.25:
                break
            d = deltas[addr]
            series = [s.mem[addr] for s in samples]
            lo, hi = min(series), max(series)
            # Tile-aligned copies sit on multiples of 8; a free pixel coordinate
            # takes every value. This is what separates otherwise identical copies.
            aligned = sum(1 for v in series if v % 8 == 0) / len(series)
            findings.append(
                Finding(
                    name=name,
                    addr=addr,
                    evidence=(
                        f"{a.value} {d[a]:+.2f}, {b.value} {d[b]:+.2f}, "
                        f"perp {d[across[0]]:+.2f}/{d[across[1]]:+.2f} | "
                        f"range {lo}-{hi}, {len(set(series))} distinct, "
                        f"{aligned:.0%} on 8px grid | score {value:.2f}"
                    ),
                )
            )
        out[name] = findings
    return out


def _is_bcd(byte: int) -> bool:
    return (byte & 0x0F) <= 9 and (byte >> 4) <= 9


def _bcd3(mem: dict[int, int], addr: int) -> int | None:
    total = 0
    for i in range(3):
        byte = mem[addr + i]
        if not _is_bcd(byte):
            return None
        total += ((byte >> 4) * 10 + (byte & 0x0F)) * (100**i)
    return total


def find_score(samples: list[Sample], _varying_addrs: list[int]) -> list[Finding]:
    """Three consecutive BCD bytes behaving like Pac-Man's score.

    Searches *all* addresses, not only the ones that varied: the score's high byte
    stays 0 below 10000 points, so restricting to varying bytes excludes the
    triple entirely - which is how an earlier version missed the score outright.

    The predicate is deliberately strict. "Monotone valid BCD" alone matched a
    counter that reached 65000, so a candidate must also start at zero, move only
    in multiples of 10, and stay under a plausible ceiling.
    """
    addr_set = set(_addresses(samples))
    findings: list[tuple[int, Finding]] = []

    for addr in sorted(addr_set):
        if addr + 1 not in addr_set or addr + 2 not in addr_set:
            continue
        totals = []
        for sample in samples:
            total = _bcd3(sample.mem, addr)
            if total is None:
                break
            totals.append(total)
        if len(totals) != len(samples):
            continue
        if totals[0] != 0:
            continue  # a new game starts at zero
        if any(b < a for a, b in zip(totals, totals[1:])):
            continue  # a score never decreases
        increments = [b - a for a, b in zip(totals, totals[1:]) if b != a]
        if not increments:
            continue  # nothing was ever scored
        if any(inc % SCORE_GRANULARITY for inc in increments):
            continue  # Pac-Man awards only in multiples of 10
        if totals[-1] > MAX_PLAUSIBLE_SCORE:
            continue
        awards = Counter(increments)
        findings.append(
            (
                len(increments),
                Finding(
                    name="score",
                    addr=addr,
                    size=3,
                    encoding="bcd-le",
                    evidence=(
                        f"0 -> {totals[-1]}, {len(increments)} increments "
                        f"(awards {dict(sorted(awards.items()))}), "
                        f"all multiples of {SCORE_GRANULARITY}"
                    ),
                ),
            )
        )

    # More increments means more independent evidence, so rank by that.
    findings.sort(key=lambda pair: -pair[0])
    return [finding for _, finding in findings[:4]]


#: A life counter must step down this many separate times to qualify. The whole
#: point: the game *mode* byte also "starts at 3 and counts down", because it
#: leaves `playing` (3) for `attract` (1) at the end of every run - a single
#: decrement event. Requiring several is what separates them.
MIN_LIFE_DECREMENTS = 2


def find_lives(samples: list[Sample], addrs: list[int]) -> list[Finding]:
    """Bytes that step down repeatedly, i.e. once per death.

    This predicate is deliberately not "reads 3 at game start and never
    increases". That version identified the **game mode** as lives and held the
    wrong answer through three agreeing probe runs, because the confounder is
    systematic rather than noisy - see memory_map.MISIDENTIFICATION_NOTE.

    Two corrections. A real counter decrements *several* times, once per death,
    where a mode byte makes one jump as the game ends. And increases are allowed:
    the starting count is a DIP setting and Pac-Man awards a bonus life at a score
    threshold, so lives are genuinely not monotone.
    """
    findings = []
    for addr in addrs:
        series = [s.mem[addr] for s in samples]
        if max(series) > 10:
            continue  # boot junk, not a life count
        decrements = [(a, b) for a, b in zip(series, series[1:]) if b < a]
        if len(decrements) < MIN_LIFE_DECREMENTS:
            continue
        # Each step should be small; a mode byte's 3 -> 1 is a jump, not a death.
        if any(a - b > 1 for a, b in decrements):
            continue
        increments = sum(1 for a, b in zip(series, series[1:]) if b > a)
        detail = f"{len(decrements)} decrements of 1"
        if increments:
            detail += f", {increments} increases (bonus lives)"
        findings.append(Finding(name="lives", addr=addr, evidence=detail))
    return findings[:4]


def find_dots(
    samples: list[Sample], addrs: list[int], expected_dots: int | None = None
) -> list[Finding]:
    """A monotone dot counter: down from 244 (remaining) or up from 0 (eaten).

    ``expected_dots`` is the dot count implied by the score, when every award was
    a 10-pointer. That cross-check is what makes this identification real rather
    than merely plausible: "monotone and increasing" is satisfied by timers and
    frame counters too. An earlier version promoted a byte that reached 35 while
    the score proved 47 dots had been eaten - consistent across runs, and still
    not the dot counter.

    A counter must also travel at least 10, so single-bit flags going 0 -> 1 are
    not mistaken for a dot count.
    """
    exact: list[Finding] = []
    loose: list[Finding] = []

    for addr in addrs:
        series = [s.mem[addr] for s in samples]
        if abs(series[-1] - series[0]) < 10:
            continue

        descending = all(b <= a for a, b in zip(series, series[1:]))
        ascending = all(b >= a for a, b in zip(series, series[1:]))

        if descending and series[0] >= TOTAL_DOTS - 6:
            eaten = series[0] - series[-1]
            name, detail = "dots_left", f"monotone down {series[0]} -> {series[-1]}"
        elif ascending and series[0] <= 2:
            eaten = series[-1]
            name, detail = "dots_eaten", f"monotone up {series[0]} -> {series[-1]}"
        else:
            continue

        if expected_dots is None:
            loose.append(Finding(name=name, addr=addr, evidence=f"{detail} (no score to cross-check)"))
        elif eaten == expected_dots:
            exact.append(
                Finding(
                    name=name,
                    addr=addr,
                    evidence=f"{detail}; matches score-implied {expected_dots} dots",
                )
            )
        else:
            loose.append(
                Finding(
                    name=f"{name}?",
                    addr=addr,
                    evidence=(
                        f"{detail}; REJECTED - score implies {expected_dots} dots, "
                        f"this counted {eaten}"
                    ),
                )
            )

    # An exact match to the score is far stronger evidence than monotonicity, so
    # if any candidate matches, the near-misses are not reported as the dot count.
    return (exact or loose)[:4]


def find_mode(samples: list[Sample], addrs: list[int]) -> list[Finding]:
    """Bytes with few distinct values and a handful of transitions.

    Reported as candidates only. Pinning the encoding needs a deliberate test per
    state - die on purpose, clear a level - which this run does not perform.
    """
    out = []
    for addr in addrs:
        series = [s.mem[addr] for s in samples]
        distinct = sorted(set(series))
        transitions = sum(1 for a, b in zip(series, series[1:]) if a != b)
        if 2 <= len(distinct) <= 5 and 1 <= transitions <= 20 and max(distinct) <= 12:
            out.append(
                Finding(
                    name="mode?",
                    addr=addr,
                    evidence=f"values {distinct}, {transitions} transitions",
                )
            )
    return out[:8]


FIELDS = ("pac_x", "pac_y", "score", "lives", "dots_left", "dots_eaten")


@dataclass(slots=True)
class ProbeReport:
    """Candidates from one probe session."""

    samples: int = 0
    scripted_samples: int = 0
    frames: tuple[int, int] = (0, 0)
    varying: int = 0
    seed: int = 0
    #: Dot count implied by the score (every Pac-Man dot is 10 points).
    expected_dots: int | None = None
    candidates: dict[str, list[Finding]] = field(default_factory=dict)
    mode_candidates: list[Finding] = field(default_factory=list)
    #: Counters that looked like dots but contradicted the score.
    rejected: list[Finding] = field(default_factory=list)
    error: str | None = None


def analyse(samples: list[Sample], seed: int = 0) -> ProbeReport:
    report = ProbeReport(seed=seed)
    if len(samples) < 8:
        report.error = f"only {len(samples)} samples; need at least 8"
        return report

    report.samples = len(samples)
    report.frames = (samples[0].frame, samples[-1].frame)
    addrs = _addresses(samples)
    varying = _varying(samples, addrs)
    report.varying = len(varying)

    scripted = [s for s in samples if s.scripted]
    report.scripted_samples = len(scripted)

    coords = find_coordinates(scripted or samples, varying)

    # Score first: it yields the dot count that validates the dot counter. Every
    # Pac-Man dot is 10 points, so a score made entirely of 10-point awards
    # implies exactly how many dots were eaten.
    scores = find_score(samples, varying)
    expected_dots: int | None = None
    if scores:
        best = scores[0]
        final = _bcd3(samples[-1].mem, best.addr)
        if final is not None and final % SCORE_GRANULARITY == 0:
            expected_dots = final // SCORE_GRANULARITY

    dots = find_dots(samples, varying, expected_dots)
    report.expected_dots = expected_dots
    report.candidates = {
        "pac_x": coords["pac_x"],
        "pac_y": coords["pac_y"],
        "score": scores,
        "lives": find_lives(samples, varying),
        "dots_left": [f for f in dots if f.name == "dots_left"],
        "dots_eaten": [f for f in dots if f.name == "dots_eaten"],
    }
    report.rejected = [f for f in dots if f.name.endswith("?")]
    report.mode_candidates = find_mode(samples, varying)
    return report


# --------------------------------------------------------------------------
# Cross-run verification
# --------------------------------------------------------------------------


@dataclass(slots=True)
class VerifiedMap:
    """The result of combining several independent probe runs."""

    runs: int = 0
    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def by_name(self) -> dict[str, Finding]:
        return {f.name: f for f in self.findings if f.confidence == "verified"}


def combine(reports: list[ProbeReport]) -> VerifiedMap:
    """Keep only what every run agrees on.

    An address is `verified` when it is a candidate in all runs *and* it is the
    only such address. When several survive, the field is `ambiguous` and every
    survivor is listed - resolving that by picking one is exactly the mistake this
    function exists to prevent.
    """
    usable = [r for r in reports if r.error is None and r.candidates]
    result = VerifiedMap(runs=len(usable))
    if not usable:
        result.notes.append("no usable runs")
        return result

    for name in FIELDS:
        per_run = [{f.addr for f in r.candidates.get(name, [])} for r in usable]
        if any(not s for s in per_run):
            missing = sum(1 for s in per_run if not s)
            result.notes.append(
                f"{name}: not identified ({missing} of {len(usable)} runs found no candidate)"
            )
            continue

        common = set.intersection(*per_run)
        if not common:
            seen = Counter(a for s in per_run for a in s)
            listed = ", ".join(f"{a:#06x}x{n}" for a, n in seen.most_common(4))
            result.notes.append(f"{name}: runs disagree entirely ({listed})")
            continue

        # Carry the richest evidence string across for each surviving address.
        exemplars = {
            f.addr: f
            for r in usable
            for f in r.candidates.get(name, [])
            if f.addr in common
        }
        verified = len(common) == 1
        for addr in sorted(common):
            template = exemplars[addr]
            result.findings.append(
                Finding(
                    name=name,
                    addr=addr,
                    size=template.size,
                    encoding=template.encoding,
                    confidence="verified" if verified else "ambiguous",
                    evidence=template.evidence,
                )
            )
        if not verified:
            result.notes.append(
                f"{name}: {len(common)} addresses agree across all runs; "
                f"needs a distinguishing test"
            )
    return result


def format_run(report: ProbeReport) -> str:
    lines = [
        f"  samples {report.samples} "
        f"({report.scripted_samples} scripted, {report.samples - report.scripted_samples} walk)"
        f"  frames {report.frames[0]}-{report.frames[1]}"
        f"  varying {report.varying}/1024",
    ]
    if report.error:
        lines.append(f"  ERROR {report.error}")
        return "\n".join(lines)
    if report.expected_dots is not None:
        lines.append(f"    score implies {report.expected_dots} dots eaten")
    for name in FIELDS:
        found = report.candidates.get(name, [])
        listed = ", ".join(f.span for f in found) if found else "-"
        lines.append(f"    {name:<11} {listed}")
    for finding in report.rejected:
        lines.append(f"    rejected    {finding.span}  {finding.evidence}")
    return "\n".join(lines)


def format_verified(result: VerifiedMap) -> str:
    lines = [
        f"Agreement across {result.runs} independent run(s):",
        "",
        f"{'name':<11} {'address':<16} {'enc':<7} {'confidence':<10} evidence",
        "-" * 100,
    ]
    for finding in result.findings:
        lines.append(str(finding))
    if not result.findings:
        lines.append("(nothing survived)")
    if result.notes:
        lines.append("")
        lines.append("Unresolved:")
        lines.extend(f"  - {note}" for note in result.notes)
    return "\n".join(lines)
