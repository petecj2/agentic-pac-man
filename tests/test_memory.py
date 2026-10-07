"""Design A: self-measured occupancy priors.

The pure parts - the sample, provenance, the fallback rule, the agent wiring - are
tested directly. The aggregation runs in MongoDB, so those tests need a server and
skip without one: `PACMAN_MONGO_URI` points them at it, and each uses a throwaway
database.
"""

from __future__ import annotations

import json
import uuid

import pytest

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.jev_planner import (
    REGIONS,
    JevPlannerAgent,
    occupancy_sample,
)
from agentic_pac_man.memory import priors, store

from test_jev_planner import ALL_DOTS, StubClient, make_view


def ghost(name, tile):
    """`make_view` takes ghosts as (name, tile) pairs."""
    return (name, tile)


# -- the sample ----------------------------------------------------------------

def test_a_sample_names_the_quadrants_holding_a_live_ghost():
    view = make_view(tile=(9, 24), ghosts=(
        ghost("blinky", (1, 4)),      # top-l, open
        ghost("pinky", (26, 4)),      # top-r, open
        ghost("inky", (26, 1)),       # top-r again: a quadrant counts once
    ))
    sample = occupancy_sample(view)
    assert sample == {"phase": "early", "pacman": "bot-l", "live": ["top-l", "top-r"]}


def test_a_ghost_in_the_house_is_not_live():
    """The frozen prior excluded housed ghosts (the house reads as wall), so the
    live one must, or the two tables measure different things."""
    view = make_view(tile=(9, 24), ghosts=(ghost("clyde", (13, 14)), ghost("inky", None)))
    assert occupancy_sample(view)["live"] == []


def test_the_phase_follows_dots_left():
    few = frozenset(sorted(ALL_DOTS)[:50])
    assert occupancy_sample(make_view(tile=(9, 24), dots=few))["phase"] == "late"


def test_no_sample_without_a_tile():
    assert occupancy_sample(make_view(tile=None)) is None


# -- provenance ---------------------------------------------------------------

def frozen_agent(**kw):
    kw.setdefault("deaths", dict.fromkeys(REGIONS, 0))
    return JevPlannerAgent(client=StubClient(), **kw)


def snapshot(value=0.5, source="live"):
    table = {p: {q: value for q in REGIONS} for p in priors.PHASES}
    srcs = {p: {q: source for q in REGIONS} for p in priors.PHASES}
    return {"any_live_ghost": table, "any_live_ghost_if_committed": table,
            "sources": {"any_live_ghost": srcs, "any_live_ghost_if_committed": srcs}}


def test_the_frozen_file_reads_as_frozen():
    a = frozen_agent(occupancy=priors.load_occupancy())
    goal = next(g for g in a.candidates(make_view(tile=(9, 24))) if g.kind == "clear_region")
    assert goal.sources == {"ghosts_now": "frozen", "ghosts_if_committed": "frozen"}


def test_a_snapshot_changes_the_values_and_says_so():
    a = frozen_agent(occupancy=snapshot(0.37))
    goal = next(g for g in a.candidates(make_view(tile=(9, 24))) if g.kind == "clear_region")
    assert goal.facts["ghosts_now"] == "37%"
    assert goal.facts["ghosts_if_committed"] == "37%"
    assert goal.sources == {"ghosts_now": "live", "ghosts_if_committed": "live"}


def test_provenance_never_reaches_the_prompt():
    """Facts are shown to the model. Recording where a prior came from must not
    change what the model is asked, or the live arm differs from its control in
    two ways at once."""
    a = frozen_agent(occupancy=snapshot())
    goal = next(g for g in a.candidates(make_view(tile=(9, 24))) if g.kind == "clear_region")
    assert "sources" not in goal.facts and "live" not in json.dumps(goal.facts)


def test_the_record_carries_the_sample_and_the_sources():
    a = frozen_agent(occupancy=snapshot())
    a.decide(make_view(tile=(9, 24), frame=1000, ghosts=(ghost("blinky", (1, 4)),)))
    note = a.note()
    assert note["occupancy"] == {"phase": "early", "pacman": "bot-l", "live": ["top-l"]}
    if a.goal.kind == "clear_region":
        assert note["prior_sources"] == {"ghosts_now": "live", "ghosts_if_committed": "live"}


# -- the fallback rule --------------------------------------------------------

FROZEN = {"any_live_ghost": {"early": {"top-l": 0.34}},
          "any_live_ghost_if_committed": {"early": {"top-l": 0.82}}}


def test_a_thin_cell_keeps_the_frozen_value():
    cells = [{"table": "any_live_ghost", "phase": "early", "region": "top-l",
              "n": 199, "value": 0.9}]
    snap = priors.build_snapshot(cells, FROZEN, ["jev-planner"], games=1, min_n=200)
    assert snap["any_live_ghost"]["early"]["top-l"] == 0.34
    assert snap["sources"]["any_live_ghost"]["early"]["top-l"] == "frozen"
    assert snap["n"]["any_live_ghost"]["early"]["top-l"] == 199


def test_a_well_sampled_cell_replaces_it():
    cells = [{"table": "any_live_ghost_if_committed", "phase": "early",
              "region": "top-l", "n": 200, "value": 0.61234}]
    snap = priors.build_snapshot(cells, FROZEN, ["jev-planner"], games=1, min_n=200)
    assert snap["any_live_ghost_if_committed"]["early"]["top-l"] == 0.6123
    assert snap["sources"]["any_live_ghost_if_committed"]["early"]["top-l"] == "live"


def test_a_missing_cell_is_frozen_with_n_zero():
    snap = priors.build_snapshot([], FROZEN, ["jev-planner"], games=0)
    assert snap["sources"]["any_live_ghost"]["mid"]["bot-r"] == "frozen"
    assert snap["n"]["any_live_ghost"]["mid"]["bot-r"] == 0


def test_a_snapshot_has_every_cell_of_both_tables():
    snap = priors.build_snapshot([], priors.load_occupancy(), ["x"], games=0)
    for table in priors.TABLES:
        assert set(snap[table]) == set(priors.PHASES)
        assert all(set(snap[table][p]) == set(REGIONS) for p in priors.PHASES)


# -- agent wiring -------------------------------------------------------------

@pytest.mark.parametrize("name", ["jev-planner-live", "code-planner-live"])
def test_a_live_agent_refuses_to_run_without_its_snapshot(name, tmp_path, monkeypatch):
    """Silently falling back to the frozen file would run the control and label it
    the treatment."""
    monkeypatch.setattr(priors, "SNAPSHOT_DIR", tmp_path)
    with pytest.raises(registry.AgentUnavailable, match="no prior snapshot"):
        registry.create(name, seed=1)


def test_a_live_agent_plays_on_its_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(priors, "SNAPSHOT_DIR", tmp_path)
    priors.write_snapshot(snapshot(0.11), tmp_path / "code-planner-live.json")
    agent = registry.create("code-planner-live", seed=1)
    assert agent.name == "code-planner-live"
    assert agent.occupancy["any_live_ghost"]["early"]["top-l"] == 0.11


# -- MongoDB ------------------------------------------------------------------

@pytest.fixture
def db():
    try:
        database = store.connect(db=f"test_{uuid.uuid4().hex[:8]}", timeout_ms=500)
    except Exception:
        pytest.skip("no MongoDB reachable (set PACMAN_MONGO_URI)")
    store.ensure_indexes(database)
    yield database
    database.client.drop_database(database.name)


def write_run(root, agent="jev-planner", samples=()):
    """A minimal eval run directory: one game, one decision per sample."""
    run = root / "2026-01-01T00-00-00-eval"
    game = run / f"{agent}-1337"
    game.mkdir(parents=True)
    result = {"phase": "over", "score": 1230, "level": 1, "deaths": 3, "extra_lives": 0,
              "death_tiles": [[1, 4]], "frames": 4000}
    (run / "results.jsonl").write_text(json.dumps(
        {"agent": agent, "seed": 1337, "result": result, "agent_stats": {"plans_requested": 2}}) + "\n")
    lines = [{"record": "header", "agent": agent, "seed": 1337, "mechanism": "realtime"}]
    for i, (phase, pac, live) in enumerate(samples):
        lines.append({"record": "decision", "decision": i, "life": 1, "frame_start": 600 + i,
                      "tile": [9, 24], "chosen": "LEFT", "level": 1,
                      "outcome": {"died": False, "dots_eaten": 1},
                      "agent": {"goal": "clear_bot-right", "kind": "clear_region",
                                "occupancy": {"phase": phase, "pacman": pac, "live": live}}})
    lines.append({"record": "summary"})
    (game / "decisions.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return run


def test_ingest_is_idempotent(db, tmp_path):
    run = write_run(tmp_path, samples=[("early", "bot-l", ["top-r"])] * 3)
    first = store.ingest_run(db, run)
    store.ingest_run(db, run)
    assert (first.games, first.decisions, first.with_occupancy) == (1, 3, 3)
    assert db.games.count_documents({}) == 1
    assert db.decisions.count_documents({}) == 3
    doc = db.decisions.find_one()
    assert doc["occupancy"]["pacman"] == "bot-l"
    assert "occupancy" not in doc["agent_note"]


def test_the_aggregation_measures_both_tables(db, tmp_path):
    samples = (
        [("early", "top-l", ["top-l", "top-r"])] * 3   # committed to top-l, ghost there
        + [("early", "top-l", ["top-r"])] * 1          # committed to top-l, clear
        + [("early", "bot-r", [])] * 4                 # elsewhere, nothing live
    )
    store.ingest_run(db, write_run(tmp_path, samples=samples))
    cells = {(c["table"], c["phase"], c["region"]): c for c in priors.measure(db, ["jev-planner"])}

    now = cells[("any_live_ghost", "early", "top-r")]
    assert (now["n"], now["value"]) == (8, 4 / 8)
    assert cells[("any_live_ghost", "early", "top-l")]["value"] == 3 / 8
    assert cells[("any_live_ghost", "early", "bot-l")]["value"] == 0

    committed = cells[("any_live_ghost_if_committed", "early", "top-l")]
    assert (committed["n"], committed["value"]) == (4, 3 / 4)
    assert cells[("any_live_ghost_if_committed", "early", "bot-r")]["value"] == 0


def test_only_the_named_agents_are_measured(db, tmp_path):
    store.ingest_run(db, write_run(tmp_path, agent="haiku-planner",
                                   samples=[("early", "top-l", ["top-l"])]))
    assert priors.measure(db, ["jev-planner"]) == []


def test_build_writes_a_snapshot_and_stores_the_cells(db, tmp_path, monkeypatch):
    monkeypatch.setattr(priors, "SNAPSHOT_DIR", tmp_path / "priors")
    store.ingest_run(db, write_run(tmp_path, samples=[("early", "top-l", ["top-l"])] * 5))
    snap, path = priors.build(db, ["jev-planner"], "jev-planner-live", min_n=5)
    assert path.exists() and json.loads(path.read_text())["games"] == 1
    assert snap["sources"]["any_live_ghost_if_committed"]["early"]["top-l"] == "live"
    assert snap["sources"]["any_live_ghost_if_committed"]["late"]["top-l"] == "frozen"
    assert db.priors.count_documents({"agents": ["jev-planner"]}) > 0
