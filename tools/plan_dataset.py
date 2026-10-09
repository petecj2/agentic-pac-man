#!/usr/bin/env python3
"""One row per plan, with what it returned: the dataset for AGENT-LADDER 9.11, step 3.

A plan is the unit the planner chooses, so it is the unit the outcome is charged to.
Runs recorded with `log_menu` give every plan exactly - its whole menu, the chooser's
value for each goal, the choice and the probability it had. Older runs logged only the
goal being pursued; for those a plan starts wherever the goal name changes, and the
row has the chosen goal alone (`menu` is None).

Outcomes, all from the plan's first decision and within the same life:

- `pts_h`, `died_h` - points scored and whether Pac-Man died within `HORIZON` frames;
- `pts_long`, `died_long` - the same within `LONG_HORIZON`, past a frightened window;
- `ret_life` - points scored from here until the life ended. A death ends a life, so
  this prices risk in points with no exchange rate to choose, and a goal that leaves
  dots behind is charged for them by whatever the rest of the life could not reach;
- `pts_plan`, `frames_plan`, `died_plan` - over the plan itself, until the next one.

Points are decision-record sums (`outcome.score_delta`), which undercount the final
score slightly; compare rows with each other, not with game scores.

Usage:  uv run python tools/plan_dataset.py OUT.jsonl run-dir[:agent] [...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

#: Frames for the short-horizon outcome: ~5 seconds of our frames, about one plan.
HORIZON = 300
#: And a long one, past a frightened window (~360 frames): over 300 frames a pellet looks
#: safe because the ghosts cannot kill while it lasts, and the cost of spending it comes
#: after. The 300-frame death model rated energizers the safest choice for that reason.
LONG_HORIZON = 1200
#: A threatening ghost this close (steps) makes the moment "threatened".
THREAT_GAP = 6


def _threatened(agent: dict) -> bool:
    gaps = [g["gap"] for g in agent.get("ghosts") or ()
            if g.get("threatening") and g.get("gap") is not None]
    return bool(gaps) and min(gaps) <= THREAT_GAP


def _min_gap(agent: dict) -> int | None:
    gaps = [g["gap"] for g in agent.get("ghosts") or () if g.get("gap") is not None]
    return min(gaps) if gaps else None


def plans(path: Path, agent: str, seed: int) -> list[dict]:
    """Every plan in one game's decision record."""
    decisions = [d for d in map(json.loads, path.open()) if d.get("record") == "decision"]
    starts: list[tuple[int, dict | None]] = []
    previous = None
    for i, d in enumerate(decisions):
        note = d.get("agent") or {}
        menus = note.get("menus") or []
        if menus:
            # The last menu is the plan in force from this decision; earlier ones in
            # the same record (a priming plan replaced at once) never steered a move.
            starts.append((i, menus[-1]))
        elif note.get("goal") and note.get("goal") != previous and not any(
                (x.get("agent") or {}).get("menus") for x in decisions):
            starts.append((i, None))
        previous = note.get("goal")

    rows = []
    for n, (i, menu) in enumerate(starts):
        d = decisions[i]
        note = d.get("agent") or {}
        life = d["life"]
        f0 = d["frame_start"]
        end = starts[n + 1][0] if n + 1 < len(starts) else len(decisions)
        same_life = [x for x in decisions[i:] if x["life"] == life]
        horizon = [x for x in same_life if x["frame_start"] < f0 + HORIZON]
        long_horizon = [x for x in same_life if x["frame_start"] < f0 + LONG_HORIZON]
        plan = [x for x in decisions[i:end] if x["life"] == life]
        out = lambda x: x.get("outcome") or {}  # noqa: E731
        chosen = menu["chosen"] if menu else note.get("goal")
        kind = note.get("kind")
        if menu:
            kind = next((g["kind"] for g in menu["goals"] if g["name"] == chosen), kind)
        rows.append({
            "agent": agent, "seed": seed, "life": life, "level": d["level"],
            "frame": f0, "lives_remaining": d.get("lives_remaining"),
            "chosen": chosen, "kind": kind,
            "facts": (next((g["facts"] for g in menu["goals"] if g["name"] == chosen), None)
                      if menu else note.get("facts")),
            "threatened": _threatened(note), "min_gap": _min_gap(note),
            "frightened": note.get("window_age_frames") is not None,
            "menu": menu,
            "pts_h": sum(out(x).get("score_delta") or 0 for x in horizon),
            "died_h": any(out(x).get("died") for x in horizon),
            "pts_long": sum(out(x).get("score_delta") or 0 for x in long_horizon),
            "died_long": any(out(x).get("died") for x in long_horizon),
            "ret_life": sum(out(x).get("score_delta") or 0 for x in same_life),
            "pts_plan": sum(out(x).get("score_delta") or 0 for x in plan),
            "frames_plan": sum(out(x).get("frames") or 0 for x in plan),
            "died_plan": any(out(x).get("died") for x in plan),
        })
    return rows


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    out_path, specs = Path(argv[0]), argv[1:]
    count = 0
    with out_path.open("w") as out:
        for spec in specs:
            run, _, only = spec.partition(":")
            for path in sorted(Path(run).glob("*/decisions.jsonl")):
                name, _, seed = path.parent.name.rpartition("-")
                if only and name != only:
                    continue
                for row in plans(path, name, int(seed)):
                    out.write(json.dumps(row) + "\n")
                    count += 1
    print(f"{count} plans -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
