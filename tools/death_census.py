#!/usr/bin/env python3
"""Where and how the planners die: a census, by corridor commitment, as rates.

Decisions happen only at junctions and corners, so every move commits Pac-Man to a
corridor he cannot leave until the next decision point. A death is therefore charged
to the **commitment that led into it**: the last decision's (tile, direction) - the
directed key Design D proposed, and the one routing now uses. Exposure is how often
that same commitment was made across the same games, so the ranking is by **excess
deaths over the base rate**, not raw counts. Design A was just undone by mistaking
where things happen for how dangerous they are.

Each death is also tagged with its signature, from the decision record and the game
result:

- **transit** - no dots eaten in the final segment;
- the **goal** held, and the **killer's** gap, trend and threat flags at the last
  decision (the killer comes from the game result's `per_life`);
- **elroy** - 20 or fewer dots left, when Blinky speeds up (dots from a board replay,
  `size_plan_memo.walk`);
- **tunnel** - died on the tunnel row's slow section;
- **frightened** - a frightened window was open (killed by a ghost already respawned).

Default data: the realtime planner runs on directed routing (lockstep excluded, its
seeds collapsed). Maps are drawn as the **screen** shows the board - the cabinet is
rotated, so raw columns are mirrored.

Usage:  uv run python tools/death_census.py [run-dir ...]
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from agentic_pac_man.agents.jev_planner import SCREEN_REGION, forced_run, region_of  # noqa: E402
from agentic_pac_man.game import maze  # noqa: E402
from agentic_pac_man.game.state import Direction  # noqa: E402
from size_plan_memo import walk  # noqa: E402

RUNS = [ROOT / "runs" / name for name in (
    "2026-10-06T18-20-02-eval",   # haiku-planner
    "2026-10-06T18-55-54-eval",   # jev-planner, code-planner
    "2026-10-06T21-07-52-eval",   # jev-planner-throttled
    "2026-10-07T10-26-41-eval",   # jev-planner (instrumented)
    "2026-10-07T11-18-14-eval",   # jev-planner-live
    "2026-10-07T12-33-06-eval",   # code-planner (instrumented)
    "2026-10-07T13-09-25-eval",   # code-planner-live
)]
#: Direction names already match the screen; only raw column *numbers* are mirrored.
SCREEN_DIR = {"UP": "up", "DOWN": "down", "LEFT": "left", "RIGHT": "right"}
MIN_DEATHS = 8
LETTERS = "ABCDEFGHJK"


def screen(tile) -> tuple[int, int]:
    return (maze.COLS - 1 - tile[0], tile[1])


def in_tunnel(tile) -> bool:
    col, row = tile
    return row == maze.TUNNEL_ROW and (col <= 5 or col >= 22)


def segment(tile, chosen) -> list:
    start = tuple(tile)
    nxt = maze.step(start, Direction[chosen])
    return forced_run(start, nxt) if nxt else []


def census(runs):
    exposure, deaths = collections.Counter(), []
    games = 0
    for run in runs:
        for line in open(run / "results.jsonl"):
            row = json.loads(line)
            if row.get("error") or not row.get("result"):
                continue
            path = run / f"{row['agent']}-{row['seed']}" / "decisions.jsonl"
            if not path.exists():
                continue
            games += 1
            killers = [life for life in row["result"]["per_life"] if life.get("ended_by") == "death"]
            records = [json.loads(x) for x in open(path)]
            decisions = [r for r in records if r.get("record") == "decision"]
            board = set(maze.INITIAL_DOTS) | set(maze.ENERGIZER_TILES)
            level, died = None, 0
            for i, r in enumerate(decisions):
                if level is not None and r["level"] != level:
                    board = set(maze.INITIAL_DOTS) | set(maze.ENERGIZER_TILES)
                level = r["level"]
                key = (tuple(r["tile"]), r["chosen"])
                exposure[key] += 1
                outcome = r.get("outcome") or {}
                if outcome.get("died"):
                    life = killers[died] if died < len(killers) else {}
                    died += 1
                    killer = life.get("killed_by")
                    death_tile = tuple(life.get("death_tile") or r["tile"])
                    # Charge the last commitment made *before* reaching the death
                    # tile. A decision taken on the death tile is too late to matter:
                    # the opening trap was charged to (21,21) when the commitment that
                    # killed was the corridor entered at (21,15), one decision earlier.
                    j = i
                    while (j > 0 and tuple(decisions[j]["tile"]) == death_tile
                           and decisions[j - 1]["life"] == r["life"]):
                        j -= 1
                    charged = decisions[j]
                    key = (tuple(charged["tile"]), charged["chosen"])
                    note = charged.get("agent") or {}
                    ghost = next((g for g in note.get("ghosts") or [] if g["name"] == killer), {})
                    route = note.get("route") or {}
                    deaths.append({
                        "key": key, "agent": row["agent"], "level": level,
                        "race_fired": bool(route.get("race")),
                        "race_on_chosen": charged["chosen"] in (route.get("race") or {}),
                        "transit": not outcome.get("dots_eaten"),
                        "kind": note.get("kind") or "none",
                        "killer": killer, "gap": ghost.get("gap"),
                        "threatening": ghost.get("threatening"), "closing": ghost.get("closing"),
                        "elroy": len(board - maze.ENERGIZER_TILES) <= 20,
                        "tunnel": in_tunnel(death_tile),
                        "frightened": note.get("window_age_frames") is not None,
                        "death_tile": death_tile,
                    })
                target = decisions[i + 1]["tile"] if i + 1 < len(decisions) else None
                walk(board, r["tile"], r["chosen"], target, outcome.get("tiles_traveled") or 0)
    return games, exposure, deaths


def pct(n, d):
    return f"{n / d:.0%}" if d else "-"


def main() -> int:
    runs = [Path(a) for a in sys.argv[1:]] or RUNS
    print("runs: " + ", ".join(r.name for r in runs))
    games, exposure, deaths = census(runs)
    n = len(deaths)
    base = n / sum(exposure.values())
    print(f"{games} games, {n} deaths, {sum(exposure.values()):,} commitments; "
          f"base rate {100 * base:.2f} deaths per 100 commitments\n")

    print("signatures, all deaths")
    rows = [
        ("transit (no dots in the final segment)", sum(d["transit"] for d in deaths)),
        ("killer flagged threatening at the last decision", sum(bool(d["threatening"]) for d in deaths)),
        ("killer closing at the last decision", sum(bool(d["closing"]) for d in deaths)),
        ("killer within 4 at the last decision", sum(d["gap"] is not None and d["gap"] <= 4 for d in deaths)),
        ("killer 10+ away at the last decision", sum(d["gap"] is not None and d["gap"] >= 10 for d in deaths)),
        ("<=20 dots left (Blinky's Elroy speed-up)", sum(d["elroy"] for d in deaths)),
        ("died in the tunnel's slow section", sum(d["tunnel"] for d in deaths)),
        ("during a frightened window", sum(d["frightened"] for d in deaths)),
        ("race check fired at the charged decision", sum(d["race_fired"] for d in deaths)),
        ("...and charged the move actually taken", sum(d["race_on_chosen"] for d in deaths)),
        ("on level 2+", sum(d["level"] >= 2 for d in deaths)),
    ]
    for label, k in rows:
        print(f"  {label:52}{k:>6}  {pct(k, n):>4}")
    print("  by goal:   " + "  ".join(f"{k} {v} ({pct(v, n)})" for k, v in
                                       collections.Counter(d["kind"] for d in deaths).most_common()))
    print("  by killer: " + "  ".join(f"{k} {v} ({pct(v, n)})" for k, v in
                                       collections.Counter(d["killer"] for d in deaths).most_common()))
    elroy_blinky = sum(d["elroy"] and d["killer"] == "blinky" for d in deaths)
    print(f"  of the <=20-dot deaths, Blinky killed {elroy_blinky} of {rows[5][1]} "
          f"({pct(elroy_blinky, rows[5][1])})")

    by_key = collections.defaultdict(list)
    for d in deaths:
        by_key[d["key"]].append(d)
    ranked = sorted(
        ((len(ds) - base * exposure[k], k, ds) for k, ds in by_key.items() if len(ds) >= MIN_DEATHS),
        reverse=True)[:len(LETTERS)]

    print(f"\ncommitments that kill most beyond the base rate (>= {MIN_DEATHS} deaths), screen view")
    print(f"  {'':3}{'from':>9} {'dir':>6} {'len':>4}{'deaths':>8}{'taken':>8}{'per 100':>9}"
          f"{'excess':>8}{'transit':>9}{'gap<=4':>8}  top killer, goal")
    marks = {}
    for letter, (excess, key, ds) in zip(LETTERS, ranked):
        tiles = segment(*key)
        for t in tiles:
            marks.setdefault(t, letter.lower())
        marks[key[0]] = letter
        k = len(ds)
        killer = collections.Counter(d["killer"] for d in ds).most_common(1)[0]
        goal = collections.Counter(d["kind"] for d in ds).most_common(1)[0]
        print(f"  {letter:3}{str(screen(key[0])):>9} {SCREEN_DIR[key[1]]:>6} {len(tiles):>4}{k:>8}"
              f"{exposure[key]:>8}{100 * k / exposure[key]:>9.1f}{excess:>8.1f}"
              f"{pct(sum(d['transit'] for d in ds), k):>9}"
              f"{pct(sum(d['gap'] is not None and d['gap'] <= 4 for d in ds), k):>8}"
              f"  {killer[0]} {killer[1]}, {goal[0]} {goal[1]}  ({SCREEN_REGION[region_of(key[0])]})")

    print("\nupper case = the decision tile; lower case = the corridor it commits to")
    for line in maze.render(marks=marks, dots=(), energizers=()).splitlines():
        print("  " + line[::-1])

    heat = collections.Counter(d["death_tile"] for d in deaths)
    shade = " .:-=+*#%@"
    top = max(heat.values())
    hmarks = {t: shade[min(9, 1 + int(8 * c / top))] for t, c in heat.items()}
    print(f"\ndeath tiles (screen view; darker = more, max {top} on one tile)")
    for line in maze.render(marks={**{t: " " for t in maze.all_open_tiles()}, **hmarks},
                            dots=(), energizers=()).splitlines():
        print("  " + line[::-1].replace("#", "░"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
