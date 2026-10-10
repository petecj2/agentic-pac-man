#!/usr/bin/env python3
"""Extract Pac-Man's path and turns from a gameplay video (AGENT-LADDER 9.12, step A).

Reads the video through ffmpeg - nothing from it is written to the repo - and, per frame:
finds whether the maze is on screen (its blue walls), locates Pac-Man by his yellow
inside the playfield, and converts his centroid to maze tile coordinates. Contiguous
stretches with the maze up and Pac-Man moving are the runs. For each run it reports the
tile path, every turn (the tile, the direction before and after, the video frame) and
any stops, in *raw* coordinates - the screen's columns mirrored, as `SCREEN_REGION`
defines - so they can be compared with `maze.py` and fed to an agent.

The pixel-to-tile mapping is fitted on the full board, from the dot lattice: the row
peaks at maze rows 2, 6, 9, 12, 21, 24, 27 and 30 and the long dot columns 6 and 21 fix
scale and offset. For the capture this was written against (640x480, 30 fps):
x = 11.37 * column + 169.9, y = 12.59 * row + 46.7.

    uv run --with numpy --with scipy python tools/extract_pattern.py VIDEO OUT.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentic_pac_man.game import maze  # noqa: E402

W, H = 640, 480
#: Pixel-to-tile mapping for the capture (screen columns, maze rows).
AX, BX, AY, BY = 11.37, 169.9, 12.59, 46.7
#: The playfield, inside the side art.
X0, X1, Y0, Y1 = 163, 484, 40, 446
#: Video frames of the maze before it counts as up, and of no Pac-Man before a run ends.
MIN_RUN = 300
#: Furthest Pac-Man may be from his last seen position, in tiles, to be the same blob;
#: beyond it the frame is "not seen" rather than a jump to a ghost by the house. After
#: `REACQUIRE` unseen frames the largest blob is taken again.
GATE = 1.5
REACQUIRE = 15
#: Re-acquiring after `REACQUIRE` unseen frames, look this far from where he was last
#: seen: Pac-Man is hidden while an eaten ghost's score shows, and the game is frozen
#: then, so he reappears where he vanished - taking the largest blob instead found the
#: ghost waiting by the house.
REACQUIRE_GATE = 4.0
#: And after this many unseen frames, give up on the last position and take the largest
#: blob: with only the 4-tile window, a stale position made the tracker lose him for
#: good and split runs in mid-level.
GIVE_UP = 30
#: Median window, in frames, smoothing the centroid before it is rounded to a tile, and
#: the shortest stay on a tile that counts (shorter A-B-A flips are rounding noise).
SMOOTH = 5
MIN_STAY = 4
DIRS = {(1, 0): "RIGHT", (-1, 0): "LEFT", (0, 1): "DOWN", (0, -1): "UP"}


def frames(video: str):
    cmd = ["ffmpeg", "-v", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = W * H * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)


def locate(frame: np.ndarray, near: tuple[float, float] | None = None, gate: float = GATE
           ) -> tuple[int, tuple[float, float] | None]:
    """(maze on screen, Pac-Man's centroid in screen tile units or None).

    ``near`` is the previous frame's position: of the round yellow blobs on open maze
    tiles, the closest to it is taken. Clyde's orange washes out close enough to
    Pac-Man's yellow, at the same size, and the nearest-on-an-open-tile rule is what
    keeps the tracker off him in the ghost house.
    """
    f = frame[Y0:Y1, X0:X1].astype(np.int16)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    walls = int(((b > 170) & (r < 110) & (g < 170)).sum())
    # The capture washes Pac-Man to a pale yellow - his middle reads almost white - so
    # the test is "bright, somewhat yellow, green not well below red": the dots are pale
    # pink (green below red) and small, Clyde is orange (green far below red).
    yellow = (r > 150) & (g > 150) & ((r + g) // 2 - b > 15) & (g > r - 25)
    yellow = ndimage.binary_closing(yellow, iterations=2)
    lab, n = ndimage.label(yellow)
    if n == 0:
        return walls, None
    sizes = ndimage.sum(yellow, lab, range(1, n + 1))
    # Pac-Man is roughly round; the yellow "READY!" text under the ghost house at the
    # start of each life is a wide blob, and was being tracked as Pac-Man.
    candidates = []
    for k, box in enumerate(ndimage.find_objects(lab)):
        h, w = box[0].stop - box[0].start, box[1].stop - box[1].start
        if not (80 <= sizes[k] <= 450 and 0.5 <= w / h <= 2.0):
            continue
        cy, cx = ndimage.center_of_mass(yellow, lab, k + 1)
        col, row = (cx + X0 - BX) / AX, (cy + Y0 - BY) / AY
        if maze.is_open(*to_raw(col, row)):
            candidates.append((col, row, sizes[k]))
    if not candidates:
        return walls, None
    if near is not None:
        def dist(c):
            dc = abs(c[0] - near[0])
            dc = min(dc, maze.COLS - dc)          # the tunnel wraps
            return (dc ** 2 + (c[1] - near[1]) ** 2) ** 0.5
        col, row, _ = min(candidates, key=dist)
        if dist((col, row, 0)) > gate:
            return walls, None
    else:
        col, row, _ = max(candidates, key=lambda c: c[2])
    return walls, (col, row)


def to_raw(col: float, row: float) -> tuple[int, int]:
    """Screen tile -> raw tile: the screen's columns are the raw ones mirrored."""
    return (maze.COLS - 1 - int(round(col)), int(round(row)))


def segment(track: list) -> list[tuple[int, int]]:
    """Runs: stretches with the maze up and Pac-Man seen, at least `MIN_RUN` frames.

    A run ends at the level-clear flash too: the walls turn white, so the blue count
    drops below a third of its usual value - in the first version run 2 carried on into
    level 2."""
    usual = float(np.median([w for w, _ in track if w > 5000] or [0]))
    runs, start, missing = [], None, 0
    for i, (walls, pos) in enumerate(track):
        up = walls > max(5000, usual / 3)
        ok = up and pos is not None
        if ok and start is None:
            start, missing = i, 0
        elif start is not None:
            missing = 0 if ok else missing + 1
            if missing > 45 or not up:
                end = i - missing
                if end - start >= MIN_RUN:
                    runs.append((start, end))
                start = None
    if start is not None and len(track) - start >= MIN_RUN:
        runs.append((start, len(track)))
    return runs


def smooth(pos: list) -> list:
    """Median of each coordinate over `SMOOTH` seen frames (wrap-safe enough: the
    tunnel crossing is a handful of frames and is re-joined by the path step)."""
    out = []
    for k, (i, _) in enumerate(pos):
        window = pos[max(0, k - SMOOTH // 2): k + SMOOTH // 2 + 1]
        cols = sorted(p[0] for _, p in window); rows = sorted(p[1] for _, p in window)
        if max(cols) - min(cols) > maze.COLS / 2:   # straddles the wrap: take this frame
            out.append((i, pos[k][1]))
        else:
            out.append((i, (cols[len(cols) // 2], rows[len(rows) // 2])))
    return out


def analyse(track: list, start: int, end: int) -> dict:
    """Tile path, turns and stops for one run, in raw coordinates."""
    pos = smooth([(i, track[i][1]) for i in range(start, end) if track[i][1] is not None])
    visits = []
    for i, (c, r) in pos:
        t = to_raw(c, r)
        if visits and visits[-1][1] == t:
            visits[-1][2] = i
        else:
            visits.append([i, t, i])
    # Drop A-B-A flips that stay on B for under MIN_STAY frames: rounding noise.
    changed = True
    while changed:
        changed = False
        for k in range(1, len(visits) - 1):
            a, b, c = visits[k - 1], visits[k], visits[k + 1]
            if a[1] == c[1] and b[2] - b[0] + 1 < MIN_STAY:
                a[2] = c[2]
                del visits[k:k + 2]
                changed = True
                break
    path = [{"frame": f, "tile": list(t), "open": maze.is_open(*t)} for f, t, _ in visits]
    # direction of travel between consecutive distinct tiles
    moves = []
    for a, b in zip(path, path[1:]):
        dc, dr = b["tile"][0] - a["tile"][0], b["tile"][1] - a["tile"][1]
        if abs(dc) > 1:  # tunnel wrap
            dc = -int(np.sign(dc))
        moves.append((a, DIRS.get((int(np.sign(dc)), int(np.sign(dr))) if (dc == 0) != (dr == 0) else None)))
    turns = []
    for (a, d1), (b, d2) in zip(moves, moves[1:]):
        if d1 and d2 and d1 != d2:
            turns.append({"frame": b["frame"], "tile": b["tile"], "from": d1, "to": d2,
                          "decision_point": maze.is_decision_point(tuple(b["tile"]))})
    stops, still = [], 0
    for (i, p), (j, q) in zip(pos, pos[1:]):
        if abs(p[0] - q[0]) < 0.05 and abs(p[1] - q[1]) < 0.05:
            still += 1
        else:
            if still >= 6:
                stops.append({"frame": i - still, "frames": still, "tile": list(to_raw(*p))})
            still = 0
    return {"start_frame": start, "end_frame": end, "seen_frames": len(pos),
            "tiles": len(path), "off_maze_tiles": sum(not p["open"] for p in path),
            "turns": turns, "stops": stops, "path": path}


def main(argv: list[str]) -> int:
    video, out = argv[0], Path(argv[1])
    track, last, unseen = [], None, 0
    for f in frames(video):
        near = last if unseen < GIVE_UP else None
        walls, pos = locate(f, near, GATE if unseen < REACQUIRE else REACQUIRE_GATE)
        track.append((walls, pos))
        if pos is not None:
            last, unseen = pos, 0
        else:
            unseen += 1
            if walls <= 5000:
                last = None
    runs = segment(track)
    result = {"video_frames": len(track), "fps": 30,
              "mapping": {"x": [AX, BX], "y": [AY, BY], "columns": "raw = 27 - screen"},
              "runs": [analyse(track, s, e) for s, e in runs]}
    out.write_text(json.dumps(result, indent=1))
    for k, run in enumerate(result["runs"], 1):
        print(f"run {k}: video frames {run['start_frame']}-{run['end_frame']} "
              f"({run['start_frame'] / 30:.1f}-{run['end_frame'] / 30:.1f} s), "
              f"{run['tiles']} tiles ({run['off_maze_tiles']} off the maze), "
              f"{len(run['turns'])} turns, {len(run['stops'])} stops")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
