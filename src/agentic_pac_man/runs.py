"""Run directories: naming, discovery, and pruning.

Every command writes its artifacts to ``runs/<timestamp>-<tag>/`` - MAME's own
log, decision records, probe findings. They accumulate quickly (a day's work left
28 directories), are gitignored, and nothing ever reads them back automatically,
so they need a way to be pruned.

Naming lives here rather than in the CLI because pruning has to recognise what it
created. :func:`new_run_dir` and :data:`RUN_NAME` are the same convention written
once, which is what makes deletion safe to automate.
"""

from __future__ import annotations

import datetime as dt
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from .config import RUNS_DIR

#: Directories this project created, and only those. Deletion matches against it
#: so a stray directory someone put in runs/ is never touched.
RUN_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-[a-z][a-z-]*$")

#: A run containing this file is never pruned. The way to keep a reference
#: baseline without committing it or remembering not to clean it.
KEEP_MARKER = ".keep"

TIMESTAMP_FORMAT = "%Y-%m-%dT%H-%M-%S"


def new_run_dir(tag: str, runs_dir: Path = RUNS_DIR) -> Path:
    """Create and return a fresh run directory for ``tag``."""
    stamp = dt.datetime.now().strftime(TIMESTAMP_FORMAT)
    path = runs_dir / f"{stamp}-{tag}"
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(slots=True)
class RunDir:
    path: Path
    name: str
    tag: str
    when: dt.datetime
    size: int
    kept: bool

    @property
    def age_days(self) -> float:
        return (dt.datetime.now() - self.when).total_seconds() / 86400


def _directory_size(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        # Not follow_symlinks: a symlink's target may live outside the run and
        # must not be counted as space this directory owns.
        if item.is_file() and not item.is_symlink():
            total += item.stat().st_size
    return total


def discover(runs_dir: Path = RUNS_DIR) -> list[RunDir]:
    """Every run directory, newest first. Unrecognised entries are ignored."""
    if not runs_dir.is_dir():
        return []

    found: list[RunDir] = []
    for child in runs_dir.iterdir():
        if child.is_symlink() or not child.is_dir():
            continue
        if not RUN_NAME.match(child.name):
            continue
        stamp, _, tag = child.name.rpartition("-")
        try:
            when = dt.datetime.strptime(stamp, TIMESTAMP_FORMAT)
        except ValueError:
            continue
        found.append(
            RunDir(
                path=child,
                name=child.name,
                tag=tag,
                when=when,
                size=_directory_size(child),
                kept=(child / KEEP_MARKER).exists(),
            )
        )
    found.sort(key=lambda r: r.when, reverse=True)
    return found


def select(
    runs: list[RunDir],
    keep: int | None = None,
    older_than_days: float | None = None,
    everything: bool = False,
) -> list[RunDir]:
    """Which runs to delete, given the user's filters.

    Runs marked with a :data:`KEEP_MARKER` are excluded unconditionally - even by
    ``everything``, because "delete all the scratch runs" should not silently take
    the baseline someone deliberately pinned.

    ``keep`` and ``older_than_days`` compose as an intersection: a run must be both
    outside the newest ``keep`` *and* older than the cutoff to go. That is the
    cautious reading, and it means adding a second filter can only ever delete
    less.
    """
    candidates = [r for r in runs if not r.kept]

    if everything:
        return candidates

    doomed = candidates
    if keep is not None:
        # `runs` is newest-first, so the survivors are the head of the list.
        survivors = {r.name for r in runs[:keep]}
        doomed = [r for r in doomed if r.name not in survivors]
    if older_than_days is not None:
        doomed = [r for r in doomed if r.age_days > older_than_days]
    return doomed


def delete(runs: list[RunDir], runs_dir: Path = RUNS_DIR) -> tuple[int, int]:
    """Remove the given runs. Returns (count, bytes freed).

    Each path is re-checked against ``runs_dir`` and the naming pattern
    immediately before removal. The checks are redundant given how callers build
    the list, which is the point: this is the function that does irreversible
    work, so it does not rely on its caller having been careful.
    """
    root = runs_dir.resolve()
    removed = 0
    freed = 0
    for run in runs:
        path = run.path.resolve()
        if path.parent != root:
            raise ValueError(f"refusing to delete outside {root}: {path}")
        if not RUN_NAME.match(path.name):
            raise ValueError(f"refusing to delete a non-run directory: {path}")
        if run.path.is_symlink():
            raise ValueError(f"refusing to follow a symlink: {run.path}")
        shutil.rmtree(path)
        removed += 1
        freed += run.size
    return removed, freed


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f}{unit}" if unit == "B" else f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}GB"


def format_table(runs: list[RunDir], doomed: set[str]) -> str:
    """List runs, marking which would be removed."""
    if not runs:
        return "no run directories"
    width = max(len(r.name) for r in runs)
    lines = [f"{'':<2} {'run'.ljust(width)}  {'size':>8}  {'age':>9}"]
    for run in runs:
        if run.kept:
            mark = "*"
        elif run.name in doomed:
            mark = "-"
        else:
            mark = " "
        age = f"{run.age_days:.1f}d" if run.age_days >= 1 else f"{run.age_days * 24:.1f}h"
        lines.append(
            f"{mark:<2} {run.name.ljust(width)}  {human_size(run.size):>8}  {age:>9}"
        )
    lines.append("")
    lines.append("  -  would be removed      *  pinned by a .keep file")
    return "\n".join(lines)
