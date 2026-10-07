"""Design A: the occupancy priors, measured under the agent's own policy.

`ghost-occupancy.json` was measured from 100 games driven by `ghost-aware`, a policy
that avoided danger, so the moments it spent in a quadrant are disproportionately
the moments that quadrant was clear - a selection bias that cannot be removed from
that dataset (AGENT-LADDER §9.8). An agent recording its own games answers the
causally different question: when *I* commit to a quadrant, what happens?

Two tables, in exactly the units of the frozen file so `_occupancy_now` and
`_occupancy_committed` keep their signatures and only change their source:

- ``any_live_ghost[phase][q]`` - fraction of samples with a live ghost in q;
- ``any_live_ghost_if_committed[phase][q]`` - P(live ghost in q | Pac-Man in q).

Built by aggregation in MongoDB between runs, then written to a snapshot file that
an agent loads once at construction. **A snapshot is frozen for the duration of any
measured arm**, so an eval is never chasing a moving target. Below ``min_n`` samples a
cell falls back to the frozen value, and every cell records which it used.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

from ..agents.jev_planner import OCCUPANCY_FILE, REGIONS, load_occupancy

PHASES = ("early", "mid", "late")
TABLES = ("any_live_ghost", "any_live_ghost_if_committed")
SNAPSHOT_DIR = OCCUPANCY_FILE.parent / "priors"

#: Samples a cell needs before its self-measured value replaces the frozen one.
#: 100 games give ~24,000 decision samples, so a committed cell - one phase, one
#: quadrant Pac-Man is in - typically holds 1,000-3,000; 200 keeps a thin cell
#: (the late phase of a quadrant rarely visited) on the frozen value.
MIN_N = 200


def occupancy_pipelines(agents: list[str]) -> dict[str, list[dict]]:
    """The two aggregations, over decisions carrying an occupancy sample.

    Pooled across levels on purpose: the agent's lookups are by phase and region,
    and level-specific priors are a separate design (MEMORY.md §1(c)).
    """
    match = {"$match": {"agent": {"$in": agents}, "occupancy": {"$type": "object"}}}
    any_live = [
        match,
        {"$group": {
            "_id": "$occupancy.phase",
            "n": {"$sum": 1},
            **{q: {"$sum": {"$cond": [{"$in": [q, "$occupancy.live"]}, 1, 0]}}
               for q in REGIONS},
        }},
    ]
    committed = [
        match,
        {"$group": {
            "_id": {"phase": "$occupancy.phase", "region": "$occupancy.pacman"},
            "n": {"$sum": 1},
            "hit": {"$sum": {"$cond": [
                {"$in": ["$occupancy.pacman", "$occupancy.live"]}, 1, 0]}},
        }},
    ]
    return {"any_live_ghost": any_live, "any_live_ghost_if_committed": committed}


def measure(db, agents: list[str]) -> list[dict]:
    """Run the aggregations and return one cell per (table, phase, region)."""
    pipes = occupancy_pipelines(agents)
    cells = []
    for row in db.decisions.aggregate(pipes["any_live_ghost"]):
        for q in REGIONS:
            cells.append({"table": "any_live_ghost", "phase": row["_id"], "region": q,
                          "n": row["n"], "value": row[q] / row["n"]})
    for row in db.decisions.aggregate(pipes["any_live_ghost_if_committed"]):
        cells.append({"table": "any_live_ghost_if_committed",
                      "phase": row["_id"]["phase"], "region": row["_id"]["region"],
                      "n": row["n"], "value": row["hit"] / row["n"]})
    return cells


def store_cells(db, agents: list[str], cells: list[dict]) -> None:
    """Replace this agent set's cells in `priors`."""
    key = sorted(agents)
    db.priors.delete_many({"agents": key})
    if cells:
        built = _dt.datetime.now(_dt.timezone.utc)
        db.priors.insert_many([{**c, "agents": key, "built_at": built} for c in cells])


def build_snapshot(cells: list[dict], frozen: dict, agents: list[str],
                   games: int, min_n: int = MIN_N) -> dict:
    """A prior file in the frozen file's shape, plus `sources` and `n` per cell.

    Pure, so the fallback rule is testable without a database. A cell with fewer
    than ``min_n`` samples, or none at all, keeps the frozen value and says so.
    """
    measured = {(c["table"], c["phase"], c["region"]): c for c in cells}
    out: dict = {
        "_comment": (
            "Occupancy priors measured under the agents named in `agents`, by "
            "agentic_pac_man.memory.priors. Same units as ghost-occupancy.json, but "
            "sampled at decisions rather than every fourth frame. A cell with fewer "
            f"than {min_n} samples keeps the frozen ghost-aware value; `sources` says "
            "which each cell used. Frozen for the duration of any measured arm."
        ),
        "agents": sorted(agents), "games": games, "min_n": min_n,
        "built_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "quadrants": list(REGIONS),
    }
    for table in TABLES:
        values, sources, counts = {}, {}, {}
        for phase in PHASES:
            values[phase], sources[phase], counts[phase] = {}, {}, {}
            for q in REGIONS:
                cell = measured.get((table, phase, q))
                n = cell["n"] if cell else 0
                counts[phase][q] = n
                if cell and n >= min_n:
                    values[phase][q] = round(cell["value"], 4)
                    sources[phase][q] = "live"
                else:
                    values[phase][q] = ((frozen.get(table) or {}).get(phase) or {}).get(q)
                    sources[phase][q] = "frozen"
        out[table] = values
        out.setdefault("sources", {})[table] = sources
        out.setdefault("n", {})[table] = counts
    return out


def snapshot_path(name: str) -> Path:
    return SNAPSHOT_DIR / f"{name}.json"


def write_snapshot(snapshot: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")


def load_snapshot(name: str) -> dict:
    """The snapshot an agent plays with. Missing is an error, not a silent
    fallback: an arm labelled "live priors" that quietly ran on the frozen file
    would measure nothing and report something."""
    path = snapshot_path(name)
    if not path.exists():
        raise FileNotFoundError(
            f"no prior snapshot at {path}; build one with "
            f"`pacman-agent memory priors --agents <agents> --name {name}`")
    return json.loads(path.read_text(encoding="utf-8"))


def build(db, agents: list[str], name: str, min_n: int = MIN_N) -> tuple[dict, Path]:
    """Measure, store the cells, and write the snapshot file. Returns both."""
    cells = measure(db, agents)
    store_cells(db, agents, cells)
    games = len(db.decisions.distinct(
        "game_id", {"agent": {"$in": agents}, "occupancy": {"$type": "object"}}))
    snapshot = build_snapshot(cells, load_occupancy(), agents, games, min_n)
    path = snapshot_path(name)
    write_snapshot(snapshot, path)
    return snapshot, path
