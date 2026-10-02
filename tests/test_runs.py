"""Run-directory discovery and pruning. No emulator.

`delete` does irreversible work, so the safety checks get as much attention as the
selection logic.
"""

from __future__ import annotations

import datetime as dt

import pytest

from agentic_pac_man import runs
from agentic_pac_man.runs import KEEP_MARKER, RUN_NAME


def _make(root, tag: str, age_days: float = 0.0, size: int = 100, kept: bool = False):
    """Create a run directory with a timestamp ``age_days`` in the past."""
    when = dt.datetime.now() - dt.timedelta(days=age_days)
    name = f"{when.strftime(runs.TIMESTAMP_FORMAT)}-{tag}"
    path = root / name
    path.mkdir(parents=True)
    (path / "mame.log").write_bytes(b"x" * size)
    if kept:
        (path / KEEP_MARKER).touch()
    return path


# -- naming ----------------------------------------------------------------


def test_new_run_dir_name_matches_the_prune_pattern():
    """The convention has to be written once, or pruning stops recognising runs."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = runs.new_run_dir("handshake", Path(tmp))
        assert path.is_dir()
        assert RUN_NAME.match(path.name), path.name


@pytest.mark.parametrize("name", [
    "2026-10-02T17-55-29-play",
    "2026-10-02T17-55-29-mock-handshake",
    "2026-01-01T00-00-00-probe",
])
def test_pattern_accepts_real_run_names(name):
    assert RUN_NAME.match(name)


@pytest.mark.parametrize("name", [
    "runs", "baseline", "2026-10-02-play", "notes.txt",
    "2026-10-02T17-55-29-", "2026-10-02T17-55-29-Play",
    "../escape", ".hidden",
])
def test_pattern_rejects_anything_else(name):
    assert not RUN_NAME.match(name)


# -- discovery -------------------------------------------------------------


def test_discover_returns_newest_first(tmp_path):
    _make(tmp_path, "play", age_days=3)
    _make(tmp_path, "probe", age_days=1)
    _make(tmp_path, "handshake", age_days=2)
    found = runs.discover(tmp_path)
    assert [r.tag for r in found] == ["probe", "handshake", "play"]


def test_discover_ignores_unrecognised_entries(tmp_path):
    """A directory someone put in runs/ by hand must never be a deletion target."""
    _make(tmp_path, "play")
    (tmp_path / "baseline").mkdir()
    (tmp_path / "notes.txt").write_text("hi")
    found = runs.discover(tmp_path)
    assert [r.tag for r in found] == ["play"]


def test_discover_on_a_missing_directory_is_empty(tmp_path):
    assert runs.discover(tmp_path / "nope") == []


def test_discover_measures_size_and_age(tmp_path):
    _make(tmp_path, "play", age_days=2, size=4096)
    found = runs.discover(tmp_path)[0]
    assert found.size >= 4096
    assert 1.9 < found.age_days < 2.1


def test_discover_notices_the_keep_marker(tmp_path):
    _make(tmp_path, "play", kept=True)
    assert runs.discover(tmp_path)[0].kept


def test_discover_counts_nested_files(tmp_path):
    """MAME artifacts live in per-episode subdirectories."""
    path = _make(tmp_path, "play", size=10)
    nested = path / "episode_001"
    nested.mkdir()
    (nested / "mame.log").write_bytes(b"y" * 500)
    assert runs.discover(tmp_path)[0].size >= 510


# -- selection -------------------------------------------------------------


def test_keep_retains_the_newest(tmp_path):
    for i in range(5):
        _make(tmp_path, "play", age_days=i)
    found = runs.discover(tmp_path)
    doomed = runs.select(found, keep=2)
    assert len(doomed) == 3
    assert all(r.age_days > 1.5 for r in doomed)


def test_keep_larger_than_the_count_deletes_nothing(tmp_path):
    _make(tmp_path, "play")
    assert runs.select(runs.discover(tmp_path), keep=10) == []


def test_older_than_filters_by_age(tmp_path):
    _make(tmp_path, "play", age_days=10)
    _make(tmp_path, "probe", age_days=1)
    doomed = runs.select(runs.discover(tmp_path), older_than_days=5)
    assert [r.tag for r in doomed] == ["play"]


def test_keep_and_older_than_intersect(tmp_path):
    """Both must hold, so adding a filter can only ever delete less."""
    for i in range(6):
        _make(tmp_path, "play", age_days=i)
    found = runs.discover(tmp_path)
    keep_only = runs.select(found, keep=2)
    both = runs.select(found, keep=2, older_than_days=3)
    assert len(both) < len(keep_only)
    assert all(r.age_days > 3 for r in both)


def test_all_selects_everything_unpinned(tmp_path):
    for i in range(4):
        _make(tmp_path, "play", age_days=i)
    assert len(runs.select(runs.discover(tmp_path), everything=True)) == 4


def test_pinned_runs_survive_every_filter(tmp_path):
    """Including --all: pinning is a deliberate act and should not be overridden."""
    _make(tmp_path, "play", age_days=99, kept=True)
    _make(tmp_path, "probe", age_days=99)
    found = runs.discover(tmp_path)
    for kwargs in ({"keep": 0}, {"older_than_days": 1}, {"everything": True}):
        doomed = runs.select(found, **kwargs)
        assert [r.tag for r in doomed] == ["probe"], kwargs


def test_no_filters_selects_everything_unpinned(tmp_path):
    """select() with no filters is 'all'; the CLI supplies a --keep default."""
    _make(tmp_path, "play")
    assert len(runs.select(runs.discover(tmp_path))) == 1


# -- deletion --------------------------------------------------------------


def test_delete_removes_and_reports(tmp_path):
    _make(tmp_path, "play", age_days=5, size=2048)
    _make(tmp_path, "probe", age_days=0)
    doomed = runs.select(runs.discover(tmp_path), keep=1)
    removed, freed = runs.delete(doomed, tmp_path)
    assert removed == 1
    assert freed >= 2048
    assert [r.tag for r in runs.discover(tmp_path)] == ["probe"]


def test_delete_nothing_is_a_no_op(tmp_path):
    _make(tmp_path, "play")
    assert runs.delete([], tmp_path) == (0, 0)
    assert len(runs.discover(tmp_path)) == 1


def test_delete_refuses_a_path_outside_the_runs_directory(tmp_path):
    """The check is redundant given how callers build the list. That is the point."""
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    victim = _make(outside, "play")
    run = runs.discover(outside)[0]
    with pytest.raises(ValueError, match="outside"):
        runs.delete([run], tmp_path)
    assert victim.is_dir(), "refused deletion must not have happened"


def test_delete_refuses_a_non_run_directory(tmp_path):
    stray = tmp_path / "baseline"
    stray.mkdir()
    run = runs.RunDir(
        path=stray, name="baseline", tag="baseline",
        when=dt.datetime.now(), size=0, kept=False,
    )
    with pytest.raises(ValueError, match="non-run"):
        runs.delete([run], tmp_path)
    assert stray.is_dir()


def test_delete_refuses_a_symlink(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "precious.txt").write_text("do not delete")
    when = dt.datetime.now()
    link = tmp_path / f"{when.strftime(runs.TIMESTAMP_FORMAT)}-play"
    link.symlink_to(real, target_is_directory=True)
    run = runs.RunDir(
        path=link, name=link.name, tag="play", when=when, size=0, kept=False
    )
    with pytest.raises(ValueError, match="symlink"):
        runs.delete([run], tmp_path)
    assert (real / "precious.txt").exists()


def test_discover_skips_symlinks_entirely(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    when = dt.datetime.now()
    (tmp_path / f"{when.strftime(runs.TIMESTAMP_FORMAT)}-play").symlink_to(
        real, target_is_directory=True
    )
    assert runs.discover(tmp_path) == []


# -- formatting ------------------------------------------------------------


def test_human_size_scales():
    assert runs.human_size(512) == "512B"
    assert runs.human_size(2048) == "2.0KB"
    assert runs.human_size(5 * 1024 * 1024) == "5.0MB"


def test_format_table_marks_doomed_and_pinned(tmp_path):
    _make(tmp_path, "play", age_days=9)
    _make(tmp_path, "probe", age_days=8, kept=True)
    found = runs.discover(tmp_path)
    doomed = {r.name for r in runs.select(found, keep=0)}
    table = runs.format_table(found, doomed)
    assert "-  " in table  # something marked for removal
    assert "*  " in table  # something pinned
    assert "play" in table and "probe" in table


def test_format_table_with_no_runs():
    assert runs.format_table([], set()) == "no run directories"
