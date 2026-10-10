#!/usr/bin/env python3
"""Turn one run of `extract_pattern.py` output into the route `code-pattern` follows.

The extracted path is a tile per change of tile, in raw coordinates, with the video frame
of each. Two kinds of tracking noise are cleaned here, and nothing else is changed:

- the start: Pac-Man begins straddling two tiles, so the path opens A-B-A-B; the flicker
  is dropped down to the last A-B before he moves on;
- gaps: where the tracker skipped a tile (a corner cut in one video frame), the shortest
  open path between the two tiles is filled in.

Reversals in mid-corridor and the pauses while an eaten ghost's score shows are real play
and are kept. Where the tracker lost Pac-Man, edits checked against the video put the
path right:

- ``--cut N`` keeps the extracted path's first N tiles (a jump to a ghost at the end),
  ``--start N`` drops its first N (an energizer's blink taken for Pac-Man at the start);
- ``--detour I:C,R`` inserts a there-and-back to tile (C, R) after path tile I - a short
  reversal the tracker missed, found from the frame the dot there went dark;
- dots still uneaten at the end - the last one or two, eaten as the level-clear freeze
  hides Pac-Man - are reached nearest first and reported.

Output: ``{"tiles": [[c, r], ...], "frames": [...], ...}``.

    uv run python tools/build_pattern_route.py EXTRACT.json RUN OUT.json [--cut N] [--detour I:C,R]
"""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentic_pac_man.game import maze  # noqa: E402
from agentic_pac_man.mame.protocol import Direction  # noqa: E402

MOVES = (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT)


def adjacent(a, b) -> bool:
    return any(maze.step(a, d) == b for d in MOVES)


def bridge(a, b) -> list:
    """Open tiles strictly between ``a`` and ``b`` on a shortest path."""
    prev, queue = {a: None}, deque([a])
    while queue:
        here = queue.popleft()
        if here == b:
            break
        for d in MOVES:
            nxt = maze.step(here, d)
            if nxt is not None and nxt not in prev:
                prev[nxt] = here
                queue.append(nxt)
    if b not in prev:
        raise ValueError(f"no open path from {a} to {b}")
    out, here = [], prev[b]
    while here != a:
        out.append(here)
        here = prev[here]
    return out[::-1]


def clean(tiles: list, frames: list) -> tuple[list, list, int]:
    while len(tiles) >= 3 and tiles[0] == tiles[2]:
        tiles, frames = tiles[2:], frames[2:]
    out_t, out_f, filled = [tiles[0]], [frames[0]], 0
    for t, f in zip(tiles[1:], frames[1:]):
        if not adjacent(out_t[-1], t):
            gap = bridge(out_t[-1], t)
            filled += len(gap)
            out_t += gap
            out_f += [f] * len(gap)
        out_t.append(t)
        out_f.append(f)
    return out_t, out_f, filled


def finish(tiles: list, frames: list) -> list:
    """Walk to any dot the route leaves uneaten, nearest first; the tiles added."""
    added = []
    left = set(maze.INITIAL_DOTS) | set(maze.ENERGIZER_TILES)
    left -= set(tiles)
    while left:
        target = min(left, key=lambda d: len(bridge(tiles[-1], d)))
        for t in bridge(tiles[-1], target) + [target]:
            tiles.append(t)
            frames.append(frames[-1])
            added.append(t)
            left.discard(t)
    return added


def main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("extract"); ap.add_argument("run", type=int); ap.add_argument("out")
    ap.add_argument("--cut", type=int)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--source", default="https://www.youtube.com/watch?v=9nDj1tgiGhM")
    ap.add_argument("--detour", action="append", default=[])
    args = ap.parse_args(argv)
    extract, run, out = json.loads(Path(args.extract).read_text()), args.run, Path(args.out)
    path = extract["runs"][run - 1]["path"][:args.cut]
    raw = [tuple(p["tile"]) for p in path]
    raw_frames = [p["frame"] for p in path]
    for spec in sorted(args.detour, key=lambda s: -int(s.split(":")[0])):
        at, tile = spec.split(":")
        at, tile = int(at), tuple(int(v) for v in tile.split(","))
        assert adjacent(raw[at], tile), f"{tile} is not next to path tile {at} {raw[at]}"
        raw[at + 1:at + 1] = [tile, raw[at]]
        raw_frames[at + 1:at + 1] = [raw_frames[at], raw_frames[at]]
    # Detours are given in the extracted path's own indices, so --start applies after.
    raw, raw_frames = raw[args.start:], raw_frames[args.start:]
    tiles, frames, filled = clean(raw, raw_frames)
    added = finish(tiles, frames)
    assert all(maze.is_open(*t) for t in tiles)
    assert all(adjacent(a, b) for a, b in zip(tiles, tiles[1:]))
    out.write_text(json.dumps({
        "source": args.source,
        "run": run, "level": args.level, "fps": extract.get("fps", 30),
        "note": "raw tile coordinates (screen columns mirrored); frames are video frames",
        "filled_tiles": filled, "cut": args.cut, "start": args.start, "detours": args.detour,
        "added_at_end": [list(a) for a in added],
        "tiles": [list(t) for t in tiles], "frames": frames,
    }, separators=(",", ":")) + "\n")
    print(f"run {run}: {len(tiles)} tiles ({filled} filled, {len(added)} added at the end), "
          f"{sum(maze.is_decision_point(t) for t in tiles)} decision-tile visits -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
