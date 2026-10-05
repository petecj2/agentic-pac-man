#!/usr/bin/env python3
"""What the planner actually did, from the `agent` notes in a run's decisions.

Decision records used to hold the move and its outcome but nothing about the
*intent*, so a death could not be attributed to the plan that caused it and the
agent's opening fault had to be found by replaying `candidates()` offline against a
fresh board. `JevPlannerAgent.note()` now writes the active goal into every record,
and this reads it back.

Two things it answers that nothing else could:

**Was a frightened window chosen or stumbled into?** A `hunt` goal can only exist
while `frightened` is set, which means a pellet was eaten a moment earlier. If an
`energizer` goal was running in the decisions just before, the pellet was *chosen*;
if a `clear_region` goal was running, it was collateral - swallowed by a sweep that
happened to cross it. That distinction is the whole point of the energizer toll, and
counting decisions taken standing on a pellet tile cannot measure it: momentum
carries Pac-Man across a tile without any decision being taken on it.

**Which plans get Pac-Man killed**, and how long they had been held when it
happened - a goal abandoned after four frames and one carried for two hundred are
different failures.

Usage:  uv run python tools/analyse_plans.py runs/<run-dir> [more runs...]
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

#: Decisions before a `hunt` to look back through for the plan that bought it. A
#: window opens the instant the pellet is eaten, and the next decision is usually
#: within ~15 frames, so a short lookback is enough and a long one would credit an
#: energizer goal that had already been abandoned.
LOOKBACK = 3


def decisions(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in rows if r.get("record") == "decision"]


def windows(rows: list[dict]) -> list[tuple[int, str, str]]:
    """One entry per frightened window: (frame, how it was bought, by which goal)."""
    out: list[tuple[int, str, str]] = []
    previous_kind = None
    for index, row in enumerate(rows):
        kind = (row.get("agent") or {}).get("kind")
        if kind == "hunt" and previous_kind != "hunt":
            bought_by, how = "unknown", "incidental"
            for back in rows[max(0, index - LOOKBACK):index][::-1]:
                note = back.get("agent") or {}
                if note.get("kind") == "energizer":
                    bought_by, how = note.get("goal", "?"), "chosen"
                    break
                if note.get("kind"):
                    bought_by, how = note.get("goal", "?"), "incidental"
                    break
            out.append((row["frame_start"], how, bought_by))
        previous_kind = kind
    return out


def report(run: Path) -> None:
    files = sorted(run.glob("game_*.jsonl"))
    if not files:
        print(f"{run}: no game records"); return
    per_goal: collections.Counter = collections.Counter()
    per_kind: collections.Counter = collections.Counter()
    deaths: list[tuple[str, int]] = []
    held: collections.defaultdict = collections.defaultdict(list)
    bought: collections.Counter = collections.Counter()
    noted = total = 0
    scores = []

    for path in files:
        rows = decisions(path)
        total += len(rows)
        for row in rows:
            note = row.get("agent")
            if not note:
                continue
            noted += 1
            per_goal[note.get("goal")] += 1
            per_kind[note.get("kind")] += 1
            if row["outcome"]["died"]:
                deaths.append((note.get("goal", "?"), note.get("held_frames", -1)))
            held[note.get("kind")].append(note.get("held_frames", 0))
        for _frame, how, _goal in windows(rows):
            bought[how] += 1
        if rows:
            scores.append(rows[-1]["score_total"])

    print(f"\n=== {run.name} ({len(files)} game(s)) ===")
    print(f"  decisions with a plan recorded: {noted}/{total}")
    if scores:
        print(f"  scores: {scores}")
    print("  decisions per goal kind:")
    for kind, count in per_kind.most_common():
        runs = held[kind]
        middle = sorted(runs)[len(runs) // 2] if runs else 0
        print(f"    {str(kind):14} {count:>4} decisions, median held {middle:>4} frames")
    print("  decisions per goal:")
    for goal, count in per_goal.most_common():
        print(f"    {str(goal):22} {count}")
    print("  frightened windows:")
    if not noted:
        # Runs recorded before `note()` existed carry no plans at all. Saying "no
        # pellet was eaten" for those would be a measurement reported as a result.
        print("    unknown - this run predates plan notes")
    elif not bought:
        print("    none - no pellet was eaten at all")
    for how, count in bought.most_common():
        print(f"    {how:12} {count}")
    print("  deaths, and the plan that was running:")
    for goal, frames in deaths:
        print(f"    {goal:22} held {frames} frames")


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    for name in argv:
        report(Path(name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
