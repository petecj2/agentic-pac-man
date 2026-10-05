"""Capture ghost traversal: where each ghost actually goes, measured.

Ghost positions arrive in every 60 Hz state packet and have never been written
down - the decision records carry Pac-Man's tile and nothing about the ghosts. So
across 101 recorded games there are zero ghost tracks, while the thing a forward-
looking planner most needs is exactly where ghosts tend to be.

Driven by `ghost-aware` because it is free and it plays well enough to reach the
mid and late board: unthrottled in lockstep a game takes about 5 seconds, so a
hundred games costs minutes of CPU and no API spend.

Hooks `view_of`, which play.py calls once per frame, rather than the agent - the
agent is only asked at decision points, which would miss most of the movement.
Samples every SAMPLE_EVERY frames; ghosts move ~0.1 tiles per frame so anything
under ~8 is plenty.

One row per sample, compact and positional to keep 100k rows small:
  [frame, life, dots_left, frightened, pac_c, pac_r, g0c,g0r, g1c,g1r, g2c,g2r, g3c,g3r]
Tiles are RAW maze coordinates, not the screen-flipped frame the models see.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse

SAMPLE_EVERY = 4


def one_game(seed: int, out_root: str = "runs/ghost-traces") -> dict:
    from agentic_pac_man.agents import registry
    from agentic_pac_man.agents.base import Capability, OnFailure
    from agentic_pac_man.config import BridgeConfig
    from agentic_pac_man.mame.bridge import BridgeServer
    from agentic_pac_man.mame.launcher import MameProcess
    import agentic_pac_man.play as playmod
    from agentic_pac_man.play import PlayConfig, play_game
    from agentic_pac_man.game.ghosts import NAMES

    rows = []
    real_view_of = playmod.view_of

    def spy(state, **kw):
        view = real_view_of(state, **kw)
        if view.frame % SAMPLE_EVERY == 0 and view.tile is not None:
            row = [view.frame, 0, view.dots_left if view.dots_left is not None else -1,
                   1 if view.frightened else 0, view.tile[0], view.tile[1]]
            for ghost in view.ghosts:
                if ghost.tile is None:
                    row += [-1, -1]
                else:
                    row += [ghost.tile[0], ghost.tile[1]]
            while len(row) < 6 + 2 * len(NAMES):
                row += [-1, -1]
            rows.append(row)
        return view

    playmod.view_of = spy
    spec = registry.get("ghost-aware")
    agent = registry.create("ghost-aware", seed=seed)
    cfg = BridgeConfig(port=0, window=False, sound=False, speed=0.0,
                       mechanism="block")
    run = Path(out_root) / f"g{seed}"
    run.mkdir(parents=True, exist_ok=True)
    try:
        with BridgeServer(cfg.host, 0) as server:
            cfg.port = server.port
            with MameProcess(cfg, run) as mame:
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
    game = summary.get("result") or summary.get("game") or {}
    return {"seed": seed, "score": game.get("score"), "deaths": game.get("deaths"),
            "deaths_by_ghost": game.get("deaths_by_ghost"),
            "death_tiles": game.get("death_tiles"), "rows": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel MAME processes; 4 does 100 games in ~90s")
    ap.add_argument("--out", default="runs/ghost-traces",
                    help="directory for traces.jsonl and games.jsonl")
    ap.add_argument("--seed", type=int, default=30000)
    args = ap.parse_args()
    GAMES, WORKERS = args.games, args.workers
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    done = 0
    sink = (OUT / "traces.jsonl").open("w")
    meta = (OUT / "games.jsonl").open("w")
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(one_game, args.seed + i, str(OUT)): i
                   for i in range(GAMES)}
        for future in as_completed(futures):
            res = future.result()
            done += 1
            rows = res.pop("rows")
            meta.write(json.dumps(res) + "\n"); meta.flush()
            for row in rows:
                sink.write(json.dumps(row) + "\n")
            sink.flush()
            if done % 10 == 0 or done == GAMES:
                print(f"{done}/{GAMES} games, {time.time()-started:.0f}s elapsed",
                      flush=True)
    sink.close(); meta.close()
    print(f"done in {time.time()-started:.0f}s -> {OUT}/traces.jsonl")
