#!/usr/bin/env python3
"""Size Design B's plan memo offline, from decision records already on disk.

MEMORY.md §6: a memo keyed by a *coarsened* situation returns the plan chosen last
time that situation arose, and skips the model call. The whole design question is the
coarsening - too fine and it never hits, too coarse and it reuses a plan that no longer
applies - and this answers it without playing a game.

**The board has to be rebuilt.** A decision record carries the facts of the *chosen*
goal only, not dots per quadrant. But it does carry the start tile, the direction
taken and `tiles_traveled` for every segment, so walking those segments through the
maze from a full board reconstructs which dots were left at every decision. The walk
is checked against each segment's recorded `dots_eaten`, and the agreement rate is
reported, because a key built on a wrong board would size the wrong memo.

**A plan event** is a decision where the goal changed, or where `held_frames` went
backwards (the same goal re-chosen). The situation is read at that decision, which is
when the plan was *adopted*; it was requested `plan_lag` frames earlier (p50 ~20 for
Jev, ~56 for Haiku), so the key is slightly late. That biases agreement upward a little.

**Scored online, in seed order**, the way a live memo would fill: each plan event is
looked up before it is added. "Agreement" is whether the memo's modal goal for the cell
equals the goal the agent actually chose. The baseline to beat is **"keep the current
goal"** - how often a replan re-chose what was already running - because a memo that
does no better than that is buying nothing a cheaper rule would not.

Usage:  uv run python tools/size_plan_memo.py
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

from agentic_pac_man.agents.jev_planner import REGIONS, SCREEN_REGION, phase_of, region_of
from agentic_pac_man.game import maze
from agentic_pac_man.game.state import Direction

RUNS = Path(__file__).resolve().parent.parent / "runs"
#: The directed-routing runs: the canonical table in AGENT-LADDER §9.8.1.
ARMS = {
    "jev-planner": RUNS / "2026-10-06T18-55-54-eval",
    "code-planner": RUNS / "2026-10-06T18-55-54-eval",
    "haiku-planner": RUNS / "2026-10-06T18-20-02-eval",
}


def walk(board: set, tile, chosen: str, target, limit: int) -> tuple[int, bool]:
    """Eat along one segment, from ``tile`` in direction ``chosen`` until ``target``.

    The segment is walked to the *next decision's tile* rather than for the recorded
    `tiles_traveled`, which under-counts (a three-tile hop is often recorded as 2). If
    the target is not reached - a death, so the next tile is the respawn - only
    ``limit`` tiles are eaten. Returns (dots eaten, whether the target was reached).
    """
    heading = Direction[chosen]
    current, path = tuple(tile), []
    target = tuple(target) if target is not None else None
    for _ in range(60):
        nxt = maze.step(current, heading)
        if nxt is None:
            onward = [d for d in maze.open_directions(current) if d is not heading.opposite]
            if len(onward) != 1:
                break
            heading = onward[0]
            nxt = maze.step(current, heading)
        current = nxt
        path.append(current)
        if current == target:
            break
    reached = bool(path) and path[-1] == target
    if not reached:
        path = path[:limit]
    eaten = sum(1 for t in path if t in board)
    board.difference_update(path)
    return eaten, reached


def bucket(value: int | None, edges: tuple[int, ...]) -> int:
    if value is None:
        return -1
    return sum(value > e for e in edges)


def situation(r: dict, board: set, level: int, previous: str | None) -> dict:
    note = r.get("agent") or {}
    per_region = dict.fromkeys(REGIONS, 0)
    # Plain dots only: a goal's `dots` fact excludes the quadrant's one energizer.
    for t in board - maze.ENERGIZER_TILES:
        per_region[region_of(t)] += 1
    threats = [g["gap"] for g in note.get("ghosts") or [] if g.get("threatening")]
    return {
        "previous": previous, "life": r["life"],
        "level": min(level, 3), "phase": phase_of(len(board)),
        "frightened": note.get("window_age_frames") is not None,
        "threatening": len(threats), "nearest": min(threats) if threats else None,
        "dots": {SCREEN_REGION[k]: v for k, v in per_region.items()},
        "pacman": SCREEN_REGION[region_of(tuple(r["tile"]))],
    }


def events(game_dir: Path, check: collections.Counter) -> list[dict]:
    """Replay one game; return (situation at request, goal adopted) per plan.

    `held_frames` resets twice per plan - when the request is fired and again when
    the answer is adopted - so resets alone double-count. `plan_in_flight` pairs
    them: False -> True is a request, True -> False with a reset is an adoption,
    and True -> False without one is a discarded plan. `code-planner` answers
    synchronously, so for it a reset with nothing in flight is both at once.
    """
    records = [json.loads(line) for line in open(game_dir / "decisions.jsonl")]
    decisions = [r for r in records if r.get("record") == "decision"]
    board = set(maze.INITIAL_DOTS) | set(maze.ENERGIZER_TILES)
    level, prev_held, prev_frame, prev_goal = None, None, None, None
    prev_flight, pending, out = False, None, []
    for i, r in enumerate(decisions):
        if level is not None and r["level"] != level:
            check["levels"] += 1
            check["left_at_clear"] += len(board)
            board = set(maze.INITIAL_DOTS) | set(maze.ENERGIZER_TILES)
        level = r["level"]
        note = r.get("agent") or {}
        goal, held, flight = note.get("goal"), note.get("held_frames"), bool(note.get("plan_in_flight"))
        # Held stopped accumulating. Not `held < prev_held`: Jev's answer usually
        # lands by the next decision, so a request and its adoption both read 0.
        reset = held is not None and (prev_held is None
                                      or held + 3 < prev_held + r["frame_start"] - prev_frame)
        if goal:
            if flight and not prev_flight:
                pending = situation(r, board, level, goal)    # request fired
            elif prev_flight and not flight:
                if reset and pending:                         # adopted
                    out.append({**pending, "goal": goal})
                else:
                    check["discarded"] += 1
                pending = None
            elif reset and not flight and not prev_flight:    # synchronous plan
                out.append({**situation(r, board, level, prev_goal), "goal": goal})
        prev_held, prev_frame, prev_flight, prev_goal = held, r["frame_start"], flight, goal
        outcome = r.get("outcome") or {}
        target = decisions[i + 1]["tile"] if i + 1 < len(decisions) else None
        eaten, reached = walk(board, r["tile"], r["chosen"], target,
                              outcome.get("tiles_traveled") or 0)
        check["segments"] += 1
        check["reached"] += reached
        check["mine"] += eaten
        check["recorded"] += outcome.get("dots_eaten") or 0
    return out


def quads(e: dict, edges: tuple[int, ...]) -> tuple:
    return tuple(bucket(e["dots"][q], edges) for q in sorted(e["dots"]))


def fullest(e: dict) -> str:
    return max(sorted(e["dots"]), key=lambda q: e["dots"][q])


#: Finest first. Each drops or coarsens something from the one above.
KEYS = {
    "fine":     lambda e: (e["level"], e["phase"], e["frightened"], e["threatening"],
                           quads(e, (0, 3, 10, 20, 35, 50)), bucket(e["nearest"], (4, 8, 12, 20)),
                           e["pacman"]),
    "design":   lambda e: (e["level"], e["phase"], e["frightened"], e["threatening"],
                           quads(e, (0, 3, 15, 35)), bucket(e["nearest"], (4, 8, 15))),
    "coarse":   lambda e: (e["level"], e["phase"], e["frightened"], min(e["threatening"], 2),
                           quads(e, (3, 20)), bucket(e["nearest"], (6,))),
    "coarsest": lambda e: (e["phase"], e["frightened"], e["threatening"] > 0, fullest(e)),
}


def online(evs: list[dict], key, min_n: int = 1) -> dict:
    memo: dict = collections.defaultdict(collections.Counter)
    hits = agree = 0
    for e in evs:
        cell = memo.get(key(e))
        if cell and sum(cell.values()) >= min_n:
            hits += 1
            agree += cell.most_common(1)[0][0] == e["goal"]
        memo[key(e)][e["goal"]] += 1
    n = len(evs)
    return {"n": n, "cells": len(memo), "hit": hits / n, "agree": agree / hits if hits else 0.0,
            "served": agree / n}


def offline(train: list[dict], test: list[dict], key) -> dict:
    memo: dict = collections.defaultdict(collections.Counter)
    for e in train:
        memo[key(e)][e["goal"]] += 1
    hits = agree = 0
    for e in test:
        cell = memo.get(key(e))
        if cell:
            hits += 1
            agree += cell.most_common(1)[0][0] == e["goal"]
    return {"hit": hits / len(test), "agree": agree / hits if hits else 0.0, "served": agree / len(test)}


def main() -> int:
    data, check = {}, collections.Counter()
    for agent, run in ARMS.items():
        games = sorted(run.glob(f"{agent}-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
        data[agent] = [events(g, check) for g in games if (g / "decisions.jsonl").exists()]

    print(f"board replay: {check['segments']:,} segments, {check['reached'] / check['segments']:.1%} "
          f"reach the next decision tile; {check['mine']:,} dots eaten against {check['recorded']:,} "
          f"recorded ({check['mine'] / check['recorded']:.2%}); {check['levels']} level clears leave "
          f"{check['left_at_clear'] / max(1, check['levels']):.1f} dots on the rebuilt board\n")

    for agent, games in data.items():
        evs = [e for g in games for e in g]
        replans = [e for e in evs if e["previous"]]
        keep = sum(e["goal"] == e["previous"] for e in replans) / len(replans)
        print(f"{agent}: {len(games)} games, {len(evs):,} plan events, {len(evs) / len(games):.1f} a game; "
              f"'keep the current goal' baseline {keep:.1%}")
        print(f"  {'key':9}{'cells':>7}{'hit':>8}{'agree':>8}{'served':>8}   hit/agree with n>=3")
        for name, key in KEYS.items():
            r, r3 = online(evs, key), online(evs, key, min_n=3)
            print(f"  {name:9}{r['cells']:>7}{r['hit']:>8.1%}{r['agree']:>8.1%}{r['served']:>8.1%}"
                  f"   {r3['hit']:.1%} / {r3['agree']:.1%}")
        # Agreement on replans only, against the keep-the-goal baseline on the same events.
        for name in ("design", "coarse"):
            key = KEYS[name]
            memo: dict = collections.defaultdict(collections.Counter)
            hits = agree = keep_on_hits = 0
            for e in evs:
                cell = memo.get(key(e))
                if cell and e["previous"]:
                    hits += 1
                    agree += cell.most_common(1)[0][0] == e["goal"]
                    keep_on_hits += e["goal"] == e["previous"]
                memo[key(e)][e["goal"]] += 1
            if hits:
                print(f"  {name} on replan hits: memo {agree / hits:.1%} vs keep-goal {keep_on_hits / hits:.1%}"
                      f" (n={hits:,})")
        print()

    jev = [e for g in data["jev-planner"] for e in g]
    haiku = [e for g in data["haiku-planner"] for e in g]
    half = len(data["jev-planner"]) // 2
    jev_train = [e for g in data["jev-planner"][:half] for e in g]
    jev_test = [e for g in data["jev-planner"][half:] for e in g]
    print("cross-policy: a memo filled from one agent, read by another")
    print(f"  {'key':9}{'jev->jev(held out)':>22}{'jev->haiku':>22}")
    for name, key in KEYS.items():
        a, b = offline(jev_train, jev_test, key), offline(jev, haiku, key)
        print(f"  {name:9}{a['hit']:>10.1%} / {a['agree']:>6.1%}    {b['hit']:>10.1%} / {b['agree']:>6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
