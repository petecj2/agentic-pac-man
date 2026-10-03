"""The eval harness: statistics, resumption, reporting. No emulator."""

from __future__ import annotations

import json
import random

import pytest

from agentic_pac_man import evaluate
from agentic_pac_man.evaluate import AgentStats, compare, games_needed, tally


def _record(agent, seed, score, level=1, deaths=3, completed=True, error=None):
    return {
        "agent": agent, "seed": seed, "completed": completed, "error": error,
        "result": {"score": score, "level": level, "deaths": deaths},
    }


def _rng():
    return random.Random(12345)


# -- tallying --------------------------------------------------------------


def test_tally_groups_by_agent():
    records = [_record("a", 1, 100), _record("a", 2, 200), _record("b", 1, 300)]
    by_agent = tally(records)
    assert by_agent["a"].scores == [100, 200]
    assert by_agent["b"].scores == [300]


def test_failed_games_are_counted_not_scored_as_zero():
    """A bridge failure is not a bad game; averaging it in would be a lie."""
    records = [_record("a", 1, 100), _record("a", 2, 0, completed=False, error="boom")]
    entry = tally(records)["a"]
    assert entry.scores == [100]
    assert entry.errors == 1
    assert entry.mean == 100


def test_stats_on_an_empty_set_do_not_divide_by_zero():
    entry = AgentStats(agent="x")
    assert entry.n == 0 and entry.mean == 0 and entry.sd == 0


def test_sd_needs_two_games():
    assert AgentStats(agent="x", scores=[100]).sd == 0


# -- intervals -------------------------------------------------------------


def test_the_interval_brackets_the_mean():
    entry = AgentStats(agent="x", scores=[1000, 2000, 3000, 4000, 5000])
    lo, hi = entry.ci(_rng())
    assert lo < entry.mean < hi


def test_a_tighter_spread_gives_a_tighter_interval():
    wide = AgentStats(agent="w", scores=[0, 1000, 2000, 3000, 8000])
    tight = AgentStats(agent="t", scores=[2800, 2900, 3000, 3100, 3200])
    w_lo, w_hi = wide.ci(_rng())
    t_lo, t_hi = tight.ci(_rng())
    assert (t_hi - t_lo) < (w_hi - w_lo)


def test_the_interval_is_reproducible_for_the_same_data():
    """A report must not change between runs on identical results."""
    entry = AgentStats(agent="x", scores=[1000, 2000, 3000, 4000])
    assert entry.ci(_rng()) == entry.ci(_rng())


def test_a_single_game_has_no_interval():
    entry = AgentStats(agent="x", scores=[1234])
    assert entry.ci(_rng()) == (1234, 1234)


# -- comparisons -----------------------------------------------------------


def test_identical_agents_are_not_distinguishable():
    """The case that motivated this module: two policies that score the same."""
    scores = [1640, 2030, 3210, 3770, 4010, 4020, 4180, 4460, 5310, 7140]
    a = AgentStats(agent="a", scores=scores)
    b = AgentStats(agent="b", scores=list(reversed(scores)))
    result = compare(a, b, _rng())
    assert result.difference == 0
    assert not result.significant


def test_a_large_separation_is_distinguishable():
    a = AgentStats(agent="a", scores=[800] * 10)
    b = AgentStats(agent="b", scores=[4000] * 10)
    result = compare(a, b, _rng())
    assert result.difference == pytest.approx(3200)
    assert result.significant


def test_the_difference_is_later_minus_earlier():
    a = AgentStats(agent="a", scores=[1000, 1000, 1000])
    b = AgentStats(agent="b", scores=[1500, 1500, 1500])
    assert compare(a, b, _rng()).difference == pytest.approx(500)


def test_comparison_is_serialisable():
    a = AgentStats(agent="a", scores=[1, 2, 3])
    b = AgentStats(agent="b", scores=[4, 5, 6])
    json.dumps(compare(a, b, _rng()).to_json())


def test_too_few_games_gives_no_comparison():
    a = AgentStats(agent="a", scores=[100])
    b = AgentStats(agent="b", scores=[200])
    assert compare(a, b, _rng()).ci == (0.0, 0.0)


# -- sample size -----------------------------------------------------------


def test_sample_size_grows_with_variance():
    assert games_needed(1500, 400) > games_needed(500, 400)


def test_sample_size_shrinks_as_the_effect_grows():
    assert games_needed(1500, 1500) < games_needed(1500, 400)


def test_the_measured_case_needs_hundreds_of_games():
    """The finding that prompted this: sd ~1476, 10% of ~3977 is ~398 points."""
    assert games_needed(1476, 398) > 150


def test_a_zero_effect_is_rejected_rather_than_dividing_by_zero():
    assert games_needed(1000, 0) == 0


# -- resumption ------------------------------------------------------------


def test_pending_excludes_games_already_played():
    records = [_record("a", 1, 100), _record("b", 2, 200)]
    todo = evaluate.pending(records, ["a", "b"], [1, 2])
    assert ("a", 1) not in todo and ("b", 2) not in todo
    assert ("a", 2) in todo and ("b", 1) in todo


def test_pending_is_everything_when_nothing_has_run():
    assert len(evaluate.pending([], ["a", "b"], [1, 2, 3])) == 6


def test_load_skips_unparseable_lines(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps(_record("a", 1, 100)) + "\nnot json\n")
    assert len(evaluate.load(path)) == 1


def test_load_on_a_missing_file_is_empty(tmp_path):
    assert evaluate.load(tmp_path / "nope.jsonl") == []


# -- the report ------------------------------------------------------------


def test_report_lists_agents_best_first():
    by_agent = tally(
        [_record("slow", 1, 100), _record("slow", 2, 200),
         _record("fast", 1, 5000), _record("fast", 2, 6000)]
    )
    text = evaluate.format_report(by_agent, _rng())
    assert text.index("fast") < text.index("slow")


def test_report_states_the_required_sample_size():
    by_agent = tally([_record("a", i, 1000 * i) for i in range(1, 6)])
    assert "games per agent" in evaluate.format_report(by_agent, _rng())


def test_report_says_when_two_agents_cannot_be_told_apart():
    scores = [1640, 3210, 4010, 4460, 7140]
    by_agent = tally(
        [_record("a", i, s) for i, s in enumerate(scores)]
        + [_record("b", i, s) for i, s in enumerate(reversed(scores))]
    )
    assert "not distinguishable" in evaluate.format_report(by_agent, _rng())


def test_report_surfaces_failed_games():
    by_agent = tally([
        _record("a", 1, 100), _record("a", 2, 0, completed=False, error="x"),
    ])
    assert "failed to run" in evaluate.format_report(by_agent, _rng())


def test_empty_results_are_reported_not_crashed():
    assert evaluate.format_report({}, _rng()) == "no results"
