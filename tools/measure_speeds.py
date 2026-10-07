#!/usr/bin/env python3
"""How fast Pac-Man and the ghosts actually move, measured from the ghost traces.

The router scores moves in tiles, but the game is decided in frames: whether Pac-Man
gets out of a corridor before a ghost reaches its far end is a race. The published
arcade figures (the Pac-Man Dossier, level 1, as % of top speed) are:

    Pac-Man 80% clear, ~71% eating dots; ghosts 75%, 40% in the tunnel;
    frightened ghosts 50%; Blinky 80% at <=20 dots left and 85% at <=10 ("Elroy").

100% is ~75.76 px/s, i.e. 0.158 tiles/frame. This checks those against our own
emulator before any of them becomes a constant in the router.

From `runs/ghost-traces/traces.jsonl` - 100 `ghost-aware` games in lockstep, one row
every 4 frames: [frame, life, dots_left, frightened, pac_c, pac_r, then c, r for
blinky, pinky, inky, clyde]. Rows from all games are concatenated; a new game is a
frame number that goes backwards.

Pitfalls handled:

- **Tile quantisation.** A 4-frame step moves ~0.5 tiles, so each step reads 0 or 1.
  The mean over many steps is still the speed.
- **The eating trap.** Dots only disappear when Pac-Man enters a new tile, so calling
  a 4-frame step "eating" because the dot count fell guarantees it moved, and biases
  eating speed upward. Pac-Man is instead measured over 32-frame windows, classed by
  dots eaten per tile travelled.
- **Frozen frames.** The READY pause and the death animation would read as zero
  speed, so a step where nothing at all moves is skipped.
- **Eyes.** An eaten ghost returns home as fast-moving eyes; steps longer than two
  tiles are dropped, and frightened-mode figures are flagged as contaminated by them.

Usage:  uv run python tools/measure_speeds.py
"""

from __future__ import annotations

import collections
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_pac_man.game import maze  # noqa: E402
from agentic_pac_man.game.ghosts import NAMES  # noqa: E402

TRACES = Path("runs/ghost-traces/traces.jsonl")
STEP = 4
WINDOW = 8                # samples, i.e. 32 frames, for Pac-Man
FULL = 0.1578             # tiles per frame at 100%
DOSSIER = {
    "pacman clear": 0.80, "pacman eating": 0.71,
    "ghost normal": 0.75, "ghost tunnel": 0.40, "ghost frightened": 0.50,
    "blinky >20 dots": 0.75, "blinky 11-20 dots (Elroy 1)": 0.80,
    "blinky <=10 dots (Elroy 2)": 0.85,
}


def in_tunnel(tile) -> bool:
    col, row = tile
    return row == maze.TUNNEL_ROW and (col <= 5 or col >= 22)


def step_len(a, b) -> int | None:
    """Tiles between two samples, allowing for the tunnel wrap."""
    if a is None or b is None:
        return None
    dc = abs(a[0] - b[0])
    if a[1] == b[1] == maze.TUNNEL_ROW:
        dc = min(dc, maze.COLS - dc)
    return dc + abs(a[1] - b[1])


def games(rows):
    game, last = [], None
    for row in rows:
        if last is not None and row[0] < last:
            yield game
            game = []
        game.append(row)
        last = row[0]
    if game:
        yield game


def tile(row, i):
    c, r = row[6 + 2 * i], row[7 + 2 * i]
    return (c, r) if c >= 0 and maze.is_open(c, r) else None


def main() -> int:
    rows = [json.loads(line) for line in TRACES.open()]
    ghost = collections.defaultdict(list)      # bucket -> per-step tiles
    pac = collections.defaultdict(list)        # bucket -> tiles/frame per window
    level_of_game = []
    for g in games(rows):
        level, prev_dots = 1, None
        levels = []
        for row in g:
            if prev_dots is not None and prev_dots >= 0 and row[2] > prev_dots + 50:
                level += 1
            levels.append(level)
            prev_dots = row[2] if row[2] >= 0 else prev_dots
        level_of_game.append(max(levels))

        for k in range(1, len(g)):
            a, b = g[k - 1], g[k]
            if b[0] - a[0] != STEP or levels[k] != 1 or b[2] < 0:
                continue
            pac_step = step_len((a[4], a[5]), (b[4], b[5]))
            moves = [step_len(tile(a, i), tile(b, i)) for i in range(4)]
            if not pac_step and not any(moves):
                continue                                   # frozen frame
            for i, name in enumerate(NAMES):
                d = moves[i]
                if d is None or d > 2:
                    continue
                ta, tb = tile(a, i), tile(b, i)
                if b[3]:
                    bucket = "ghost frightened"
                elif in_tunnel(ta) and in_tunnel(tb):
                    bucket = "ghost tunnel"
                elif name == "blinky":
                    bucket = ("blinky <=10 dots (Elroy 2)" if b[2] <= 10 else
                              "blinky 11-20 dots (Elroy 1)" if b[2] <= 20 else
                              "blinky >20 dots")
                else:
                    bucket = "ghost normal"
                ghost[bucket].append(d)
                if not b[3] and not (in_tunnel(ta) or in_tunnel(tb)):
                    ghost[f"  {name}"].append(d)

        # Pac-Man over 32-frame windows, classed by dot density.
        for k in range(0, len(g) - WINDOW, WINDOW):
            win = g[k:k + WINDOW + 1]
            if any(win[j + 1][0] - win[j][0] != STEP for j in range(WINDOW)):
                continue
            if levels[k] != 1 or any(r[3] for r in win) or win[0][2] < 0:
                continue
            travelled = sum(step_len((win[j][4], win[j][5]),
                                     (win[j + 1][4], win[j + 1][5])) or 0
                            for j in range(WINDOW))
            if travelled == 0 or travelled > WINDOW * 2:
                continue                       # stopped, or a respawn jump
            eaten = win[0][2] - win[-1][2]
            density = eaten / travelled
            bucket = ("pacman eating" if density >= 0.8 else
                      "pacman clear" if eaten == 0 else None)
            if bucket:
                pac[bucket].append(travelled / (WINDOW * STEP))

    print(f"{len(rows):,} samples, {len(level_of_game)} games; level 1 only. "
          f"100% = {FULL} tiles/frame\n")
    print(f"{'':32}{'tiles/frame':>12}{'% of max':>10}{'dossier':>9}{'n':>9}")
    for bucket in ("pacman clear", "pacman eating"):
        v = pac[bucket]
        print(f"{bucket:32}{st.mean(v):>12.4f}{st.mean(v) / FULL:>10.0%}"
              f"{DOSSIER[bucket]:>9.0%}{len(v):>9,}")
    for bucket in ("ghost normal", "ghost tunnel", "ghost frightened", "blinky >20 dots",
                   "blinky 11-20 dots (Elroy 1)", "blinky <=10 dots (Elroy 2)"):
        v = ghost[bucket]
        if not v:
            print(f"{bucket:32}{'-':>12}")
            continue
        speed = st.mean(v) / STEP
        print(f"{bucket:32}{speed:>12.4f}{speed / FULL:>10.0%}"
              f"{DOSSIER[bucket]:>9.0%}{len(v):>9,}")
    print("\nper ghost, normal mode, outside the tunnel:")
    for name in NAMES:
        v = ghost[f"  {name}"]
        speed = st.mean(v) / STEP
        print(f"  {name:30}{speed:>12.4f}{speed / FULL:>10.0%}{'':>9}{len(v):>9,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
