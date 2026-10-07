"""MongoDB storage for played games: `games`, `decisions`, `priors`.

Decisions are **referenced, not embedded** in the game document: there are ~200 a
game, they are queried independently, and as an array they would grow without bound.
`priors` holds precomputed aggregate cells, because the aggregation is read by every
plan and must never run in the hot path.

Ingest is from a run directory as the eval leaves it - `results.jsonl` plus one
`<agent>-<seed>/decisions.jsonl` per game when `--records` was set - so the store is
a backfill of what is on disk, re-runnable without duplicating anything.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .. import config as _config  # noqa: F401  (side effect: loads .env)

DEFAULT_URI = "mongodb://localhost:27017"
DEFAULT_DB = "agentic_pac_man"

#: Decision-record fields worth keeping. The header and summary records are
#: game-level and live on the game document instead.
DECISION_FIELDS = (
    "decision", "life", "frame_start", "frame_end", "tile", "heading_in", "chosen",
    "latency_s", "outcome", "score_total", "lives_remaining", "level",
)


def connect(uri: str | None = None, db: str | None = None, timeout_ms: int = 2000):
    """The database, failing fast if nothing is listening.

    ``PACMAN_MONGO_URI`` and ``PACMAN_MONGO_DB`` override the local defaults.
    """
    from pymongo import MongoClient

    client = MongoClient(uri or os.environ.get("PACMAN_MONGO_URI", DEFAULT_URI),
                         serverSelectionTimeoutMS=timeout_ms)
    client.admin.command("ping")
    return client[db or os.environ.get("PACMAN_MONGO_DB", DEFAULT_DB)]


def ensure_indexes(db) -> None:
    """The three access paths MEMORY.md §4 names, plus the ingest key."""
    db.games.create_index([("agent", 1), ("seed", 1)])
    db.decisions.create_index([("game_id", 1), ("life", 1), ("frame_start", 1)])
    db.decisions.create_index([("agent", 1), ("agent_note.goal", 1), ("outcome.died", 1)])
    db.decisions.create_index([("agent", 1), ("level", 1), ("occupancy.phase", 1)])
    db.priors.create_index([("agents", 1), ("table", 1), ("phase", 1), ("region", 1)])


@dataclass
class IngestReport:
    games: int = 0
    decisions: int = 0
    with_occupancy: int = 0
    skipped: int = 0


def game_id(run_dir: Path, agent: str, seed: int) -> str:
    return f"{run_dir.name}/{agent}-{seed}"


def ingest_run(db, run_dir: Path) -> IngestReport:
    """Load one eval run into the store. Idempotent: a game already present is
    replaced, decisions and all, so re-ingesting a run is safe."""
    run_dir = Path(run_dir)
    report = IngestReport()
    results = run_dir / "results.jsonl"
    if not results.exists():
        raise FileNotFoundError(f"{results} not found - is this an eval run directory?")
    for line in results.open():
        row = json.loads(line)
        if row.get("error") or not row.get("result"):
            report.skipped += 1
            continue
        agent, seed = row["agent"], row["seed"]
        gid = game_id(run_dir, agent, seed)
        records = _decisions(run_dir / f"{agent}-{seed}" / "decisions.jsonl")
        header = next((r for r in records if r.get("record") == "header"), {})
        game = {
            "_id": gid, "run": run_dir.name, "agent": agent, "seed": seed,
            "mechanism": header.get("mechanism"),
            "score": row["result"]["score"], "level": row["result"]["level"],
            "deaths": row["result"]["deaths"], "extra_lives": row["result"]["extra_lives"],
            "death_tiles": row["result"].get("death_tiles") or [],
            "frames": row["result"].get("frames"),
            "agent_stats": row.get("agent_stats") or {},
            "has_records": bool(records),
        }
        docs = []
        for r in records:
            if r.get("record") != "decision":
                continue
            doc = {k: r[k] for k in DECISION_FIELDS if k in r}
            doc.update(game_id=gid, agent=agent, seed=seed)
            note = r.get("agent") or {}
            if note:
                # The occupancy sample is lifted to the top level so the prior
                # aggregation can index it; the rest of the note stays together.
                doc["occupancy"] = note.pop("occupancy", None)
                doc["agent_note"] = note
            report.with_occupancy += doc.get("occupancy") is not None
            docs.append(doc)
        db.games.replace_one({"_id": gid}, game, upsert=True)
        db.decisions.delete_many({"game_id": gid})
        if docs:
            db.decisions.insert_many(docs, ordered=False)
        report.games += 1
        report.decisions += len(docs)
    return report


def _decisions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open()]
