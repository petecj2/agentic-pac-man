#!/usr/bin/env python3
"""Capture Pac-Man's and every ghost's *pixel* position on every frame.

`tools/measure_speeds.py` could not settle absolute speeds from the ghost traces:
those keep tiles every fourth frame, and two reasonable methods disagreed by ~10
points. The corridor race compares Pac-Man's time with a ghost's, and level 2+ now
holds 43% of the tactics agent's deaths, so the speeds - per level - have to be
measured properly before they become router constants.

Driven by `code-planner-tactics` in **realtime**, at human speed: it reaches level 2
in three games of four, and realtime makes every game its own trajectory (lockstep
collapses seeds for an agent that does not use them - AGENT-LADDER §9.8.1). Hooks
`view_of`, which play.py calls once per frame, as `capture_ghost_traces.py` does.

One row per frame, positional:
  [frame, level, dots_left, frightened, flashing, pac_x, pac_y,
   blinky_x, blinky_y, pinky_x, pinky_y, inky_x, inky_y, clyde_x, clyde_y]
Pixels as the state packet reports them; -1 when absent. Written gzipped.

Usage:  uv run python tools/capture_pixel_traces.py [--games 20] [--workers 5] [--agent NAME]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

AGENT = "code-planner-tactics"


def one_game(seed: int, out_root: str, agent_name: str = AGENT) -> dict:
    from agentic_pac_man.agents import registry
    from agentic_pac_man.agents.base import OnFailure
    from agentic_pac_man.config import BridgeConfig
    from agentic_pac_man.mame.bridge import BridgeServer
    from agentic_pac_man.mame.launcher import MameProcess
    import agentic_pac_man.play as playmod
    from agentic_pac_man.play import PlayConfig, play_game

    rows = []
    real_view_of = playmod.view_of

    def spy(state, **kw):
        view = real_view_of(state, **kw)
        if view.pixel is not None:
            row = [view.frame, view.level if view.level is not None else -1,
                   view.dots_left if view.dots_left is not None else -1,
                   int(bool(view.frightened)), int(bool(view.frightened_flashing)),
                   *view.pixel]
            for ghost in view.ghosts:
                row += list(ghost.pixel) if ghost.pixel else [-1, -1]
            row += [-1, -1] * (4 - len(view.ghosts))
            rows.append(row)
        return view

    playmod.view_of = spy
    spec = registry.get(agent_name)
    agent = registry.create(agent_name, seed=seed)
    cfg = BridgeConfig(port=0, window=False, sound=False, speed=1.0)
    run = Path(out_root) / f"g{seed}"
    run.mkdir(parents=True, exist_ok=True)
    try:
        with BridgeServer(cfg.host, 0) as server:
            cfg.port = server.port
            with MameProcess(cfg, run):
                server.accept(timeout=cfg.connect_timeout)
                result = play_game(
                    server, agent, PlayConfig(step_timeout=cfg.step_timeout), seed,
                    Path(os.devnull), spec=spec, wants_dots=True,
                    verify_maze=False, on_failure=OnFailure.HOLD)
        summary = result.to_json()
    except Exception as exc:
        return {"seed": seed, "error": f"{type(exc).__name__}: {exc}", "rows": []}
    finally:
        playmod.view_of = real_view_of
    game = summary.get("result") or summary.get("game") or summary
    return {"seed": seed, "score": game.get("score"), "level": game.get("level"),
            "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=50000)
    ap.add_argument("--out", default="runs/pixel-traces")
    ap.add_argument("--agent", default=AGENT,
                    help="registered agent to drive the games (default %(default)s)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started, done = time.time(), 0
    with gzip.open(out / "traces.jsonl.gz", "wt") as sink, \
            (out / "games.jsonl").open("w") as meta, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one_game, args.seed + i, str(out), args.agent)
                   for i in range(args.games)]
        for future in as_completed(futures):
            res = future.result()
            rows = res.pop("rows")
            res["frames"] = len(rows)
            meta.write(json.dumps(res) + "\n")
            meta.flush()
            for row in rows:
                sink.write(json.dumps([res["seed"], *row]) + "\n")
            done += 1
            print(f"{done}/{args.games} games ({res.get('error') or res.get('score')}), "
                  f"{time.time() - started:.0f}s", flush=True)
    print(f"done -> {out}/traces.jsonl.gz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
