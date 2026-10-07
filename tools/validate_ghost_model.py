#!/usr/bin/env python3
"""Does the arcade ghost logic predict where our ghosts actually turn?

The lookahead race failed because it assumed every ghost reaches every junction by
its shortest path (AGENT-LADDER §9.10). Pac-Man's ghosts are deterministic: at each
junction a ghost takes the non-reversing move whose next tile is nearest its target,
by straight-line distance, ties broken up > left > down > right; it may not turn up at
the four tiles above the ghost house and above Pac-Man's start. Targets:

- chase - Blinky: Pac-Man's tile. Pinky: four tiles ahead of him (four up *and four
  left* when he faces up - an overflow in the original code). Inky: twice the vector
  from Blinky to the tile two ahead of Pac-Man (same quirk). Clyde: Pac-Man while more
  than eight tiles from him, his own corner otherwise;
- scatter - each ghost's corner, outside the maze;
- the schedule, level 1: scatter 7 s, chase 20, scatter 7, chase 20, scatter 5, chase
  20, scatter 5, then chase for good; levels 2-4 the third chase is ~17 minutes. The
  timer starts when a life's play begins and pauses while ghosts are frightened.

Scored on every ghost *decision* in `runs/pixel-traces/traces.jsonl.gz` (one row per
frame; see `capture_pixel_traces.py`): a ghost leaving a junction where it had at least
two non-reversing options, not frightened and not in the house. The answer is the
direction it took. Each hypothesis is scored separately - chase only, scatter only, the
schedule - against a naive "step towards Pac-Man by shortest path" baseline, per ghost,
so a wrong coordinate or rule shows up in one column rather than averaging away.

Coordinates are raw (mirrored columns; direction names are already screen-correct), and
the published tables' rows are ours plus two.

Usage:  uv run python tools/validate_ghost_model.py [traces.jsonl.gz]
"""

from __future__ import annotations

import collections
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_pac_man.game import maze, pathing, vram  # noqa: E402
from agentic_pac_man.game.ghosts import NAMES  # noqa: E402
from agentic_pac_man.mame.protocol import Direction  # noqa: E402

UP, DOWN, LEFT, RIGHT = Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT
ORDER = (UP, LEFT, DOWN, RIGHT)                    # the arcade's tie-break
NO_UP = {(15, 12), (12, 12), (15, 24), (12, 24)}   # raw; screen (12|15, 12|24)
CORNER = {"blinky": (2, -2), "pinky": (25, -2), "inky": (0, 33), "clyde": (27, 33)}
FREEZE = 60                                        # frames still before a life starts
#: Published durations are in arcade frames (60.6 Hz). This emulator's frame counter
#: advances ~1.32 times per arcade frame: the pixel speeds came out 1.32x the published
#: figures (Pac-Man 1.318 px/frame against 1.0 at 80%), and scaling the schedule by the
#: inverse is what makes it fit - 86% of ghost turns unscaled, 94% at 0.76. Two
#: independent measurements, one clock.
FRAME_SCALE = 0.76
SCHEDULE = {level: [round(p * FRAME_SCALE) for p in phases] for level, phases in {
    1: [420, 1200, 420, 1200, 300, 1200, 300],
    2: [420, 1200, 420, 1200, 300, 61980, 1]}.items()}


def ahead(tile, heading, n):
    """n tiles in ``heading``, with the original's up-means-up-and-left overflow."""
    dc, dr = maze.STEPS.get(heading, (0, 0))
    col, row = tile[0] + n * dc, tile[1] + n * dr
    if heading is UP:
        lc, lr = maze.STEPS[LEFT]
        col, row = col + n * lc, row + n * lr
    return col, row


def target(name, mode, ghosts, pac, heading):
    if mode == "scatter":
        return CORNER[name]
    if name == "blinky":
        return pac
    if name == "pinky":
        return ahead(pac, heading, 4)
    if name == "inky":
        pivot = ahead(pac, heading, 2)
        blinky = ghosts.get("blinky") or pivot
        return 2 * pivot[0] - blinky[0], 2 * pivot[1] - blinky[1]
    here = ghosts["clyde"]
    far = (here[0] - pac[0]) ** 2 + (here[1] - pac[1]) ** 2 > 64
    return pac if far else CORNER["clyde"]


def choose(tile, options, tgt):
    def score(d):
        nxt = maze.step(tile, d)
        return ((nxt[0] - tgt[0]) ** 2 + (nxt[1] - tgt[1]) ** 2, ORDER.index(d))
    return min(options, key=score)


def mode_at(level, elapsed):
    phases = SCHEDULE[1 if level == 1 else 2]
    t = 0
    for i, length in enumerate(phases):
        t += length
        if elapsed < t:
            return "scatter" if i % 2 == 0 else "chase"
    return "chase"


def direction(a, b):
    for d in ORDER:
        if maze.step(a, d) == b:
            return d
    return None


def tile_of(x, y):
    if x < 0:
        return None
    t = vram.tile_of_pixel(x, y)
    return t if maze.is_open(*t) else None


def decisions(rows):
    """Yield one record per ghost decision, with the state when it reached the tile."""
    rows.sort()
    state = {n: {"tile": None, "heading": None, "entered": None} for n in NAMES}
    pac_heading, pac_tile, still, elapsed, prev = None, None, 0, 0, None
    for row in rows:
        frame, level, _dots, fright = row[0], row[1], row[2], row[3]
        pac = tile_of(row[5], row[6])
        ghosts = {n: tile_of(row[7 + 2 * i], row[8 + 2 * i]) for i, n in enumerate(NAMES)}
        moving = prev is not None and (row[5:15] != prev[5:15])
        still = 0 if moving else still + 1
        if still >= FREEZE:
            elapsed = 0                                   # a life (or level) is starting
        elif moving and not fright:
            elapsed += 1
        prev = row
        if pac and pac_tile and pac != pac_tile:
            pac_heading = direction(pac_tile, pac) or pac_heading
        pac_tile = pac or pac_tile
        for name in NAMES:
            st, tile = state[name], ghosts[name]
            if tile is None:
                state[name] = {"tile": None, "heading": None, "entered": None}
                continue
            if st["tile"] is None:
                st.update(tile=tile, entered=None)
                continue
            if tile == st["tile"]:
                continue
            d = direction(st["tile"], tile)
            entered = st["entered"]
            if d and st["heading"] and entered and not entered["fright"] and level >= 1:
                options = [o for o in maze.open_directions(st["tile"])
                           if o is not st["heading"].opposite]
                if st["tile"] in NO_UP:
                    options = [o for o in options if o is not UP] or options
                if len(options) >= 2:
                    yield {"name": name, "tile": st["tile"], "took": d, "options": options,
                           "reversed": d is st["heading"].opposite, **entered}
            st.update(tile=tile, heading=d, entered={
                "pac": pac_tile, "pac_heading": pac_heading, "ghosts": dict(ghosts),
                "level": level, "elapsed": elapsed, "fright": bool(fright)})


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/pixel-traces/traces.jsonl.gz")
    by_game = collections.defaultdict(list)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            row = json.loads(line)
            by_game[row[0]].append(row[1:])

    hits = collections.defaultdict(lambda: collections.Counter())
    n = collections.Counter()
    reversals = 0
    for rows in by_game.values():
        for dec in decisions(rows):
            if dec["reversed"]:
                reversals += 1
                continue
            if not dec["pac"] or not dec["pac_heading"]:
                continue
            name, tile, took, options = dec["name"], dec["tile"], dec["took"], dec["options"]
            n[name] += 1
            sched = mode_at(dec["level"], dec["elapsed"])
            for label, mode in (("chase", "chase"), ("scatter", "scatter"), ("schedule", sched)):
                tgt = target(name, mode, dec["ghosts"], dec["pac"], dec["pac_heading"])
                hits[name][label] += choose(tile, options, tgt) is took
            field = pathing.distance_field({dec["pac"]})
            naive = min(options, key=lambda d: (field.get(maze.step(tile, d), 999), ORDER.index(d)))
            hits[name]["towards pac"] += naive is took
            hits[name]["random"] += 1 / len(options)
            hits[name][f"in {sched}"] += 1

    print(f"{len(by_game)} games, {sum(n.values()):,} ghost decisions "
          f"({reversals} reversals excluded)\n")
    cols = ("chase", "scatter", "schedule", "towards pac", "random")
    print(f"{'ghost':8}{'n':>7}" + "".join(f"{c:>13}" for c in cols) + "   share in scatter")
    total = collections.Counter()
    for name in NAMES:
        if not n[name]:
            continue
        cells = "".join(f"{hits[name][c] / n[name]:>13.0%}" for c in cols)
        print(f"{name:8}{n[name]:>7}{cells}   {hits[name]['in scatter'] / n[name]:.0%}")
        for c in cols:
            total[c] += hits[name][c]
    N = sum(n.values())
    print(f"{'all':8}{N:>7}" + "".join(f"{total[c] / N:>13.0%}" for c in cols))
    return 0


if __name__ == "__main__":
    sys.exit(main())
