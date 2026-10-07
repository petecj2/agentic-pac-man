#!/usr/bin/env python3
"""Pac-Man and ghost speeds from per-frame pixel traces, by level.

Reads `runs/pixel-traces/traces.jsonl.gz` from `tools/capture_pixel_traces.py`: one
row per frame, [seed, frame, level, dots_left, frightened, flashing, pac_x, pac_y,
then x, y for blinky, pinky, inky, clyde].

Speed is pixels moved per frame. The arcade implements speed partly by skipping
frames, so a zero-movement frame is part of the speed and is **kept**; only frames in
which *nothing* moves - the READY pause, the death animation, level transitions - are
dropped. Single-frame jumps over three pixels (the tunnel wrap, a respawn, eyes) are
dropped per entity.

- **Pac-Man** is measured over 16-frame windows, classed *clear* (no dot eaten) or
  *eating* (at least one dot per eight pixels travelled), and only while moving.
- **Ghosts** are measured only on walkable tiles - inside the house they bob slowly
  while waiting for release, which dragged the first measurement of Inky and Clyde
  down - and split into normal, tunnel (row 15, columns <=5 or >=22), and
  frightened - the frightened flag is global, so that bucket also holds ghosts that
  were never frightened or are eyes, and is reported as contaminated - and Blinky by
  dots left, for his late-level speed-up.

100% speed is taken as 75.76 px/s at 60.606 frames/s, i.e. 1.25 px/frame - but the
measured figures exceed it, so the emulator's frame counter is not that clock. **Read
the ratios**, which do not depend on it.

Usage:  uv run python tools/measure_pixel_speeds.py [traces.jsonl.gz]
"""

from __future__ import annotations

import collections
import gzip
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_pac_man.game import maze, vram  # noqa: E402
from agentic_pac_man.game.ghosts import NAMES  # noqa: E402

FULL = 1.25
WINDOW = 16


def moved(a, b):
    """Pixels between two positions, or None if absent or a jump."""
    if a[0] < 0 or b[0] < 0:
        return None
    d = abs(a[0] - b[0]) + abs(a[1] - b[1])
    return d if d <= 3 else None


def in_tunnel(x, y) -> bool:
    col, row = vram.tile_of_pixel(x, y)
    return row == maze.TUNNEL_ROW and (col <= 5 or col >= 22)


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/pixel-traces/traces.jsonl.gz")
    by_game = collections.defaultdict(list)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            row = json.loads(line)
            by_game[row[0]].append(row[1:])

    ghost = collections.defaultdict(lambda: [0, 0])      # bucket -> [pixels, frames]
    pac = collections.defaultdict(list)                  # bucket -> px/frame per window
    for rows in by_game.values():
        rows.sort()
        live = []                                        # (row, pac_d, ghost_ds) per kept frame
        for prev, row in zip(rows, rows[1:]):
            if row[0] - prev[0] != 1 or row[1] != prev[1] or row[1] < 1:
                live.append(None)
                continue
            pac_d = moved(prev[5:7], row[5:7])
            ghost_d = [moved(prev[7 + 2 * i:9 + 2 * i], row[7 + 2 * i:9 + 2 * i])
                       for i in range(4)]
            if not pac_d and not any(ghost_d):
                live.append(None)                        # frozen: nothing moved
                continue
            live.append((row, pac_d, ghost_d))
            level = min(row[1], 3)
            for i, name in enumerate(NAMES):
                d = ghost_d[i]
                if d is None:
                    continue
                x, y = row[7 + 2 * i], row[8 + 2 * i]
                if not maze.is_open(*vram.tile_of_pixel(x, y)):
                    continue                             # in the house: bobbing, not chasing
                if row[3]:
                    bucket = "frightened (contaminated)"
                elif in_tunnel(x, y):
                    bucket = "tunnel"
                elif name == "blinky":
                    dots = row[2]
                    bucket = ("blinky <=10 dots" if 0 <= dots <= 10 else
                              "blinky 11-20 dots" if 0 <= dots <= 20 else "blinky >20 dots")
                else:
                    bucket = "pinky/inky/clyde"
                cell = ghost[(level, bucket)]
                cell[0] += d
                cell[1] += 1

        for k in range(0, len(live) - WINDOW, WINDOW):
            win = live[k:k + WINDOW]
            if any(w is None or w[1] is None for w in win) or any(w[0][3] for w in win):
                continue
            travelled = sum(w[1] for w in win)
            if travelled == 0:
                continue
            eaten = win[0][0][2] - win[-1][0][2]
            level = min(win[0][0][1], 3)
            if eaten == 0:
                pac[(level, "pacman clear")].append(travelled / WINDOW)
            elif eaten >= travelled / 8:
                pac[(level, "pacman eating")].append(travelled / WINDOW)

    print(f"{len(by_game)} games; px/frame, and % of 1.25 px/frame\n")
    print(f"{'level':>5}  {'':28}{'px/frame':>9}{'%':>6}{'frames':>10}")
    for level in (1, 2, 3):
        for bucket in ("pacman clear", "pacman eating"):
            v = pac.get((level, bucket))
            if v:
                print(f"{level:>5}  {bucket:28}{st.mean(v):>9.3f}{st.mean(v) / FULL:>6.0%}"
                      f"{len(v) * WINDOW:>10,}")
        for bucket in ("pinky/inky/clyde", "blinky >20 dots", "blinky 11-20 dots",
                       "blinky <=10 dots", "tunnel", "frightened (contaminated)"):
            px, n = ghost.get((level, bucket), (0, 0))
            if n:
                print(f"{level:>5}  {bucket:28}{px / n:>9.3f}{px / n / FULL:>6.0%}{n:>10,}")
        clear = pac.get((level, "pacman clear"))
        px, n = ghost.get((level, "pinky/inky/clyde"), (0, 0))
        if clear and n:
            print(f"{level:>5}  {'-> ghost / pacman clear':28}{(px / n) / st.mean(clear):>9.3f}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
