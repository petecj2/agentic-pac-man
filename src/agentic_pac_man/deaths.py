"""Where Pac-Man dies, and which ghost does it.

Aggregates the death records from one or more runs into a per-ghost tally and a
heatmap drawn on the maze. Useful for the question that motivated recording them:
is one ghost actually more dangerous than the others, and are there places in the
maze that kill agents repeatedly?

Attribution carries a certainty, and this reports both kinds separately rather
than pooling them. "threat" means a ghost that could kill was beside Pac-Man;
"uncertain" means only a nominally-edible one was, which happens because
frightened mode is read globally - a ghost Pac-Man has eaten respawns dangerous
while the flag still says otherwise.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .game import maze

Tile = tuple[int, int]


@dataclass(slots=True)
class DeathReport:
    games: int = 0
    deaths: int = 0
    unattributed: int = 0
    by_ghost: Counter = field(default_factory=Counter)
    by_certainty: Counter = field(default_factory=Counter)
    by_tile: Counter = field(default_factory=Counter)
    by_agent: Counter = field(default_factory=Counter)
    scores: list[int] = field(default_factory=list)


def collect(paths: list[Path]) -> DeathReport:
    """Read every summary.json under the given run directories."""
    report = DeathReport()
    for path in paths:
        summaries = (
            [path] if path.name == "summary.json" else sorted(path.glob("**/summary.json"))
        )
        for summary in summaries:
            try:
                data = json.loads(summary.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            for game in data.get("games", []):
                result = game.get("result") or {}
                if not result:
                    continue
                report.games += 1
                report.deaths += result.get("deaths", 0)
                report.unattributed += result.get("unattributed_deaths", 0)
                report.by_agent[game.get("agent", "?")] += 1
                report.scores.append(result.get("score", 0))
                for life in result.get("per_life", []):
                    if life.get("killed_by"):
                        report.by_ghost[life["killed_by"]] += 1
                        report.by_certainty[life.get("attribution") or "?"] += 1
                    if life.get("death_tile"):
                        report.by_tile[tuple(life["death_tile"])] += 1
    return report


def heatmap(by_tile: Counter) -> str:
    """The maze with death counts drawn on it.

    Digits 1-9 then '+' for ten or more, so a glance shows both where deaths
    cluster and how badly, without a colour scale.
    """
    hottest = max(by_tile.values(), default=0)
    lines = []
    for row in range(maze.ROWS):
        out = []
        for col in range(maze.COLS):
            count = by_tile.get((col, row), 0)
            if count:
                out.append("+" if count > 9 else str(count))
            elif maze.GRID_ROWS[row][col] == maze.WALL:
                out.append("#")
            else:
                out.append(".")
        lines.append("".join(out))
    return "\n".join(lines) + f"\n\nhottest tile: {hottest} death(s)"


def format_report(report: DeathReport) -> str:
    if not report.games:
        return "no games with death records found"

    lines = [
        f"{report.games} games, {report.deaths} deaths"
        + (f", {report.unattributed} unattributed" if report.unattributed else ""),
        "  agents: " + ", ".join(f"{a} x{n}" for a, n in report.by_agent.most_common()),
    ]
    if report.scores:
        lines.append(
            f"  scores: mean {sum(report.scores) / len(report.scores):.0f}, "
            f"best {max(report.scores)}"
        )

    lines.append("")
    lines.append("deaths by ghost:")
    total = sum(report.by_ghost.values()) or 1
    for name, count in report.by_ghost.most_common():
        bar = "#" * round(24 * count / total)
        lines.append(f"  {name:<8} {count:>4}  {100*count/total:>3.0f}%  {bar}")
    if report.by_certainty:
        detail = ", ".join(f"{k} {v}" for k, v in sorted(report.by_certainty.items()))
        lines.append(f"  attribution: {detail}")

    if report.by_tile:
        lines.append("")
        lines.append("where Pac-Man died:")
        lines.append(heatmap(report.by_tile))
    return "\n".join(lines)
