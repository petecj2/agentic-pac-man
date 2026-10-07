#!/usr/bin/env python3
"""How far ahead can the ghost model see? Multi-step rollouts against recorded ghosts.

`validate_ghost_model.py` scores single turns (94%). A tactic needs where each ghost
will be several corridors on, so this rolls each ghost forward k tiles from a recorded
moment with `ghost_model.roll` and checks the tile it actually reached k tiles later
(exact, and within one tile). Two variants bound what a router could achieve:

- **frozen** - the target fixed at the moment of prediction, all a router knows now;
- **oracle** - the target recomputed from where Pac-Man really went, the best case,
  close to a router that rolls ghosts along each candidate route of its own.

Against the assumption the lookahead race made - a ghost can be anywhere within k
tiles of where it is - reported as the number of tiles that assumption allows.

Usage:  uv run python tools/validate_ghost_rollout.py [traces.jsonl.gz]
"""

from __future__ import annotations

import collections
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_pac_man.game import ghost_model as gm, maze, pathing, vram  # noqa: E402
from agentic_pac_man.game.ghosts import NAMES  # noqa: E402

HORIZONS = (4, 8, 12, 16, 24)
FREEZE = 60


def tile_of(x, y):
    if x < 0:
        return None
    t = vram.tile_of_pixel(x, y)
    return t if maze.is_open(*t) else None


def direction(a, b):
    for d in gm.ORDER:
        if maze.step(a, d) == b:
            return d
    return None


def tracks(rows):
    """Per game: for each ghost, the sequence of distinct tiles with the state at each."""
    rows.sort()
    seq = {n: [] for n in NAMES}
    pac_seq = []
    pac_heading = pac_tile = None
    still = elapsed = 0
    prev = None
    for row in rows:
        level, fright = row[1], row[3]
        moving = prev is not None and row[5:15] != prev[5:15]
        still = 0 if moving else still + 1
        if still >= FREEZE:
            elapsed = 0
            for n in NAMES:
                seq[n].append(None)                       # break: a new life
        elif moving and not fright:
            elapsed += 1
        prev = row
        pac = tile_of(row[5], row[6])
        if pac and pac_tile and pac != pac_tile:
            pac_heading = direction(pac_tile, pac) or pac_heading
            pac_seq.append((pac, pac_heading))
        pac_tile = pac or pac_tile
        ghosts = {n: tile_of(row[7 + 2 * i], row[8 + 2 * i]) for i, n in enumerate(NAMES)}
        for n in NAMES:
            t = ghosts[n]
            if t is None or fright:
                if seq[n] and seq[n][-1] is not None:
                    seq[n].append(None)
                continue
            if seq[n] and seq[n][-1] is not None and seq[n][-1]["tile"] == t:
                continue
            seq[n].append({"tile": t, "ghosts": dict(ghosts), "pac": pac_tile,
                           "pac_heading": pac_heading, "level": level,
                           "elapsed": elapsed, "pac_index": len(pac_seq)})
    return seq, pac_seq


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/pixel-traces/traces.jsonl.gz")
    by_game = collections.defaultdict(list)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            row = json.loads(line)
            by_game[row[0]].append(row[1:])

    stats = collections.defaultdict(lambda: collections.Counter())
    for rows in by_game.values():
        seq, pac_seq = tracks(rows)
        for name, items in seq.items():
            for i in range(1, len(items)):
                cur, prev = items[i], items[i - 1]
                if cur is None or prev is None or not cur["pac"] or not cur["pac_heading"]:
                    continue
                heading = direction(prev["tile"], cur["tile"])
                if heading is None:
                    continue
                for k in HORIZONS:
                    if i + k >= len(items) or any(x is None for x in items[i:i + k + 1]):
                        continue
                    actual = items[i + k]["tile"]
                    mode = gm.mode_at(cur["level"], cur["elapsed"])
                    frozen_goal = gm.target(name, mode, cur["ghosts"], cur["pac"], cur["pac_heading"])
                    frozen = gm.roll(name, cur["tile"], heading, k, lambda _: frozen_goal)

                    def oracle_goal(step, cur=cur, items=items, i=i, name=name):
                        st = items[i + step] if items[i + step] else cur
                        m = gm.mode_at(st["level"], st["elapsed"])
                        return gm.target(name, m, st["ghosts"], st["pac"] or cur["pac"],
                                         st["pac_heading"] or cur["pac_heading"])
                    oracle = gm.roll(name, cur["tile"], heading, k, oracle_goal)
                    reach = pathing.distance_field({cur["tile"]})
                    s = stats[k]
                    s["n"] += 1
                    for label, pred in (("frozen", frozen), ("oracle", oracle)):
                        if len(pred) == k:
                            d = pathing.distance_field({pred[-1]}).get(actual, 99)
                            s[f"{label} exact"] += d == 0
                            s[f"{label} within 1"] += d <= 1
                            s[f"{label} within 2"] += d <= 2
                    s["anywhere tiles"] += sum(1 for v in reach.values() if v <= k)
    print(f"{len(by_game)} games; a ghost rolled forward k tiles, scored on the tile it reached\n")
    print(f"{'k':>3}{'n':>8}{'frozen exact':>14}{'within 1':>10}{'within 2':>10}"
          f"{'oracle exact':>14}{'within 1':>10}{'within 2':>10}{'anywhere-in-k allows':>22}")
    for k in HORIZONS:
        s = stats[k]
        n = s["n"] or 1
        print(f"{k:>3}{s['n']:>8}{s['frozen exact'] / n:>14.0%}{s['frozen within 1'] / n:>10.0%}"
              f"{s['frozen within 2'] / n:>10.0%}{s['oracle exact'] / n:>14.0%}"
              f"{s['oracle within 1'] / n:>10.0%}{s['oracle within 2'] / n:>10.0%}"
              f"{s['anywhere tiles'] / n:>17.0f} tiles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
