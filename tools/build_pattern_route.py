#!/usr/bin/env python3
"""Turn one run of `extract_pattern.py` output into the route `code-pattern` follows.

The extracted path is a tile per change of tile, in raw coordinates, with the video frame
of each. Two kinds of tracking noise are cleaned here, and nothing else is changed:

- the start: Pac-Man begins straddling two tiles, so the path opens A-B-A-B; the flicker
  is dropped down to the last A-B before he moves on;
- gaps: where the tracker skipped a tile (a corner cut in one video frame), the shortest
  open path between the two tiles is filled in.

Reversals in mid-corridor and the pauses while an eaten ghost's score shows are real play
and are kept. Output: ``{"tiles": [[c, r], ...], "frames": [...], ...}``.

    uv run python tools/build_pattern_route.py EXTRACT.json RUN OUT.json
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


def main(argv: list[str]) -> int:
    extract, run, out = json.loads(Path(argv[0]).read_text()), int(argv[1]), Path(argv[2])
    path = extract["runs"][run - 1]["path"]
    tiles, frames, filled = clean([tuple(p["tile"]) for p in path], [p["frame"] for p in path])
    assert all(maze.is_open(*t) for t in tiles)
    assert all(adjacent(a, b) for a, b in zip(tiles, tiles[1:]))
    out.write_text(json.dumps({
        "source": "https://www.youtube.com/watch?v=9nDj1tgiGhM",
        "run": run, "level": 1, "fps": extract.get("fps", 30),
        "note": "raw tile coordinates (screen columns mirrored); frames are video frames",
        "filled_tiles": filled,
        "tiles": [list(t) for t in tiles], "frames": frames,
    }, separators=(",", ":")) + "\n")
    print(f"run {run}: {len(tiles)} tiles ({filled} filled), "
          f"{sum(maze.is_decision_point(t) for t in tiles)} decision-tile visits -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
