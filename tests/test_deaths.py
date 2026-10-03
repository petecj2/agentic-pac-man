"""Aggregating death records into a tally and a heatmap. No emulator."""

from __future__ import annotations

import json

from agentic_pac_man.deaths import collect, format_report, heatmap
from agentic_pac_man.game import maze


def _summary(path, games):
    path.write_text(json.dumps({"games": games}))


def _game(n, agent="dot-seeker", score=1000, deaths=2, per_life=None, unattributed=0):
    return {
        "game": n,
        "agent": agent,
        "result": {
            "score": score,
            "deaths": deaths,
            "unattributed_deaths": unattributed,
            "per_life": per_life or [],
        },
    }


def _life(n, killed_by=None, tile=None, attribution=None):
    return {"life": n, "killed_by": killed_by, "death_tile": tile,
            "attribution": attribution}


def test_no_records_is_reported_not_crashed(tmp_path):
    assert "no games" in format_report(collect([tmp_path]))


def test_collects_across_runs(tmp_path):
    for i in (1, 2):
        run = tmp_path / f"run{i}"
        run.mkdir()
        _summary(run / "summary.json", [_game(1), _game(2)])
    report = collect([tmp_path])
    assert report.games == 4


def test_tallies_deaths_by_ghost(tmp_path):
    _summary(tmp_path / "summary.json", [_game(1, per_life=[
        _life(1, "blinky", [6, 2], "threat"),
        _life(2, "blinky", [6, 2], "threat"),
        _life(3, "clyde", [1, 2], "uncertain"),
    ])])
    report = collect([tmp_path])
    assert report.by_ghost["blinky"] == 2
    assert report.by_ghost["clyde"] == 1


def test_keeps_certainty_separate(tmp_path):
    """Pooling a confident attribution with a guess would overstate the data."""
    _summary(tmp_path / "summary.json", [_game(1, per_life=[
        _life(1, "blinky", [6, 2], "threat"),
        _life(2, "pinky", [1, 2], "uncertain"),
    ])])
    report = collect([tmp_path])
    assert report.by_certainty == {"threat": 1, "uncertain": 1}


def test_counts_unattributed_deaths(tmp_path):
    """Surfaced rather than hidden: it means the attribution is incomplete."""
    _summary(tmp_path / "summary.json", [_game(1, deaths=3, unattributed=1)])
    assert collect([tmp_path]).unattributed == 1


def test_tallies_tiles_for_the_heatmap(tmp_path):
    _summary(tmp_path / "summary.json", [_game(1, per_life=[
        _life(1, "blinky", [6, 2]),
        _life(2, "pinky", [6, 2]),
        _life(3, "inky", [1, 2]),
    ])])
    report = collect([tmp_path])
    assert report.by_tile[(6, 2)] == 2
    assert report.by_tile[(1, 2)] == 1


def test_accepts_a_summary_file_directly(tmp_path):
    path = tmp_path / "summary.json"
    _summary(path, [_game(1)])
    assert collect([path]).games == 1


def test_malformed_summaries_are_skipped(tmp_path):
    (tmp_path / "summary.json").write_text("not json")
    assert collect([tmp_path]).games == 0


# -- the heatmap -----------------------------------------------------------


def test_heatmap_has_the_maze_shape():
    lines = heatmap({(6, 2): 1}).splitlines()[: maze.ROWS]
    assert len(lines) == maze.ROWS
    assert all(len(line) == maze.COLS for line in lines)


def test_heatmap_marks_counts_on_the_maze():
    out = heatmap({(6, 2): 3})
    assert out.splitlines()[2][6] == "3"


def test_heatmap_caps_double_digits_with_a_plus():
    """A glance should show where deaths cluster without needing a legend."""
    assert heatmap({(6, 2): 17}).splitlines()[2][6] == "+"


def test_heatmap_keeps_walls_distinguishable():
    out = heatmap({}).splitlines()
    assert set(out[0]) == {"#"}


def test_report_includes_the_tally_and_the_map(tmp_path):
    _summary(tmp_path / "summary.json", [_game(1, per_life=[
        _life(1, "blinky", [6, 2], "threat"),
    ])])
    text = format_report(collect([tmp_path]))
    assert "blinky" in text
    assert "where Pac-Man died" in text
