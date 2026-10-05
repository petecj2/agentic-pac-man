"""What the ghost traces say, and whether a planner can use it.

The planner question is not "where do ghosts go on average" but **"at a given
phase of the level, is some region reliably clear?"** An even spread means there is
nothing to plan around.

It also answers the obvious objection. Ghost positions are partly a *response* to
where Pac-Man is, so occupancy measured from one policy's games is conditional on
that policy. The `--chase` table shows how much, by conditioning each ghost's
quadrant on Pac-Man's.

Writes an aggregate to `samples/ghost-occupancy.json` so a policy can load the
priors rather than re-deriving them.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_pac_man.game import maze  # noqa: E402
from agentic_pac_man.game.ghosts import NAMES  # noqa: E402

#: Dots remaining, as a proxy for how far into a level play has got. The exploitable
#: structure is strongest early and decays, so the split matters.
PHASES = (("early", 180), ("mid", 90), ("late", 0))
QUADS = ("top-l", "top-r", "bot-l", "bot-r")


def phase_of(dots_left: int) -> str | None:
    if dots_left < 0:
        return None
    for name, floor in PHASES:
        if dots_left > floor:
            return name
    return "late"


def quadrant_of(col: int, row: int) -> str:
    """Raw maze coordinates, 28x32. Not the screen-flipped frame models see."""
    return ("top" if row < 16 else "bot") + "-" + ("l" if col < 14 else "r")


def load(path: Path):
    return [json.loads(line) for line in path.open()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", default="runs/ghost-traces/traces.jsonl")
    ap.add_argument("--games", default="runs/ghost-traces/games.jsonl")
    ap.add_argument("--out", default="samples/ghost-occupancy.json")
    ap.add_argument("--chase", action="store_true",
                    help="also show each ghost's quadrant conditioned on Pac-Man's")
    args = ap.parse_args()

    rows = load(Path(args.traces))
    games = load(Path(args.games))
    ok = [g for g in games if not g.get("error")]
    scores = [g["score"] for g in ok if g.get("score") is not None]
    print(f"{len(rows):,} samples from {len(ok)} games "
          f"({len(games) - len(ok)} failed)")
    if scores:
        print(f"driver scores: mean {st.mean(scores):.0f}, "
              f"min {min(scores)}, max {max(scores)}")

    per_ghost = defaultdict(Counter)   # (ghost, phase) -> quadrant
    any_ghost = defaultdict(Counter)   # phase -> quadrant (at least one live ghost)
    pacman = defaultdict(Counter)      # phase -> quadrant
    chase = defaultdict(Counter)       # (ghost, pac quadrant) -> ghost quadrant
    # P(at least one live ghost in R | Pac-Man in R). Must be in the SAME units as
    # any_live_ghost, or a planner comparing "3% now" with a per-ghost mean is
    # comparing different things - and can read "committing makes it safer".
    # Keyed by (phase, region) because the "now" figure is phase-specific. Blending
    # phases here made the top-right read 94% now against 74% committed - the decay
    # from early to late masquerading as committing being safe.
    committed_hit = Counter()
    committed_n = Counter()
    housed = Counter()
    seen = Counter()
    samples = Counter()

    for row in rows:
        _, _, dots, _fright, pac_c, pac_r = row[:6]
        phase = phase_of(dots)
        if phase is None:
            continue
        samples[phase] += 1
        pac_quad = quadrant_of(pac_c, pac_r)
        pacman[phase][pac_quad] += 1
        live = set()
        for index, name in enumerate(NAMES):
            col, row_ = row[6 + 2 * index], row[7 + 2 * index]
            seen[name] += 1
            # Off-field reads as -1; inside the ghost house reads as wall, because
            # the frozen maze marks the house non-walkable.
            if col < 0 or not maze.is_open(col, row_):
                housed[name] += 1
                continue
            quad = quadrant_of(col, row_)
            per_ghost[(name, phase)][quad] += 1
            chase[(name, pac_quad)][quad] += 1
            live.add(quad)
        for quad in live:
            any_ghost[phase][quad] += 1
        committed_n[(phase, pac_quad)] += 1
        if pac_quad in live:
            committed_hit[(phase, pac_quad)] += 1

    print(f"\nat least one live ghost in each quadrant:")
    print(f"{'phase':8}" + "".join(f"{q:>8}" for q in QUADS))
    for phase, _ in PHASES:
        total = samples[phase] or 1
        print(f"{phase:8}" + "".join(
            f"{any_ghost[phase][q] / total:>7.0%} " for q in QUADS))

    print(f"\nper ghost, with spread = max share - min share:")
    print(f"{'ghost':8}{'phase':7}" + "".join(f"{q:>8}" for q in QUADS) + "  spread")
    for name in NAMES:
        for phase, _ in PHASES:
            counts = per_ghost[(name, phase)]
            total = sum(counts.values())
            if not total:
                continue
            shares = [counts[q] / total for q in QUADS]
            print(f"{name:8}{phase:7}" + "".join(f"{s:>7.0%} " for s in shares)
                  + f"  {max(shares) - min(shares):>5.0%}")

    print(f"\nwhere the driver put Pac-Man:")
    print(f"{'phase':8}" + "".join(f"{q:>8}" for q in QUADS))
    for phase, _ in PHASES:
        total = sum(pacman[phase].values()) or 1
        print(f"{phase:8}" + "".join(
            f"{pacman[phase][q] / total:>7.0%} " for q in QUADS))

    print(f"\nP(a live ghost in R | Pac-Man in R) - the committed figure, per phase"
          f"\nso it is comparable with the table above:")
    print(f"{'phase':8}" + "".join(f"{q:>8}" for q in QUADS))
    for phase, _ in PHASES:
        print(f"{phase:8}" + "".join(
            f"{committed_hit[(phase, q)] / (committed_n[(phase, q)] or 1):>7.0%} "
            for q in QUADS))

    print(f"\nin the house or off-field:")
    for name in NAMES:
        print(f"  {name:8} {housed[name] / (seen[name] or 1):>5.0%}")

    if args.chase:
        print(f"\nghost quadrant conditioned on Pac-Man's - how much is chasing:")
        for name in NAMES:
            print(f"\n  {name}")
            print(f"  {'pac in':10}" + "".join(f"{q:>8}" for q in QUADS)
                  + "   samples")
            for pac_quad in QUADS:
                counts = chase[(name, pac_quad)]
                total = sum(counts.values())
                if not total:
                    continue
                print(f"  {pac_quad:10}" + "".join(
                    f"{counts[q] / total:>7.0%} " for q in QUADS)
                    + f"  {total:>7}")

    out = {
        "_comment": (
            "Measured ghost occupancy by quadrant and level phase, from "
            "tools/capture_ghost_traces.py. Raw maze coordinates (28x32), not the "
            "screen-flipped frame the models see. CONDITIONAL on the driver policy: "
            "ghosts partly respond to where Pac-Man is, so these are priors for a "
            "policy that plays like the driver, not properties of the game."
        ),
        "samples": len(rows),
        "games": len(ok),
        "driver": "ghost-aware",
        "quadrants": list(QUADS),
        "any_live_ghost": {
            phase: {q: round(any_ghost[phase][q] / (samples[phase] or 1), 4)
                    for q in QUADS}
            for phase, _ in PHASES},
        "per_ghost": {
            name: {phase: {q: round(per_ghost[(name, phase)][q]
                                    / (sum(per_ghost[(name, phase)].values()) or 1), 4)
                           for q in QUADS}
                   for phase, _ in PHASES}
            for name in NAMES},
        "pacman": {
            phase: {q: round(pacman[phase][q] / (sum(pacman[phase].values()) or 1), 4)
                    for q in QUADS}
            for phase, _ in PHASES},
        "housed_fraction": {
            name: round(housed[name] / (seen[name] or 1), 4) for name in NAMES},
        "any_live_ghost_if_committed": {
            phase: {q: round(committed_hit[(phase, q)]
                             / (committed_n[(phase, q)] or 1), 4)
                    for q in QUADS}
            for phase, _ in PHASES},
        "chase_conditional": {
            name: {pac_quad: {q: round(chase[(name, pac_quad)][q]
                                       / (sum(chase[(name, pac_quad)].values()) or 1), 4)
                              for q in QUADS}
                   for pac_quad in QUADS}
            for name in NAMES},
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
