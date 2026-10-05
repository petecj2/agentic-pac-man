"""Decision records and their retroactive outcomes. No emulator."""

from __future__ import annotations

import json

from agentic_pac_man.agents.base import Instruction
from agentic_pac_man.agents.runner import Step
from agentic_pac_man.game import maze, vram
from agentic_pac_man.game.state import GameView
from agentic_pac_man.mame.protocol import Direction
from agentic_pac_man.recording import EndReason, Recorder

JUNCTION = next(t for t in maze.all_decision_points() if len(maze.open_directions(t)) > 2)


def _view(frame, tile=JUNCTION, heading=Direction.NONE, **kw) -> GameView:
    if tile is None:
        return GameView(frame=frame, heading=heading, tile=None, **kw)
    col, row = tile
    pixel = ((col + vram.PIXEL_COL_OFFSET) * vram.TILE_PX, row * vram.TILE_PX)
    return GameView(frame=frame, heading=heading, pixel=pixel, tile=tile, **kw)


def _step(instruction=Instruction.LEFT, **kw) -> Step:
    return Step(instruction=instruction, invoked=True, **kw)


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


# -- framing ---------------------------------------------------------------


def test_header_is_written_first(tmp_path):
    path = tmp_path / "e.jsonl"
    Recorder(path, header={"agent": "x", "seed": 1}).finish(EndReason.GAME_OVER, 10)
    rows = _lines(path)
    assert rows[0]["record"] == "header"
    assert rows[0]["agent"] == "x"


def test_a_summary_trailer_is_appended(tmp_path):
    path = tmp_path / "e.jsonl"
    Recorder(path).finish(EndReason.GAME_OVER, 10, summary={"score": 1530})
    assert _lines(path)[-1] == {"record": "summary", "score": 1530}


def test_nothing_is_written_for_a_decision_until_it_resolves(tmp_path):
    """Two-stage write: the outcome is not knowable when the choice is made."""
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    rec.decision(_view(100, score=0), _step(), life=1)
    assert _lines(path) == []
    rec.close(EndReason.GAME_OVER, 200)
    assert len(_lines(path)) == 1


def test_each_record_is_flushed_on_close(tmp_path):
    """A crash should cost one decision, not a whole game."""
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    for i in range(3):
        rec.decision(_view(100 + i * 10, score=0), _step(), life=1)
    # Two have resolved by being superseded; they are already on disk.
    assert len(_lines(path)) == 2


# -- outcomes --------------------------------------------------------------


def test_a_decision_is_resolved_by_the_next_one(tmp_path):
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    rec.decision(_view(100, score=0), _step(), life=1)
    rec.decision(_view(140, score=0), _step(), life=1)
    row = _lines(path)[0]
    assert row["outcome"]["end_reason"] == EndReason.NEXT_DECISION.value
    assert row["frame_end"] == 140


def test_score_delta_is_a_difference_not_a_total(tmp_path):
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    rec.decision(_view(100, score=500), _step(), life=1)
    for frame, score in ((110, 520), (120, 560)):
        rec.observe(_view(frame, score=score))
    rec.close(EndReason.GAME_OVER, 130)
    out = _lines(path)[0]["outcome"]
    assert out["score_delta"] == 60
    assert _lines(path)[0]["score_total"] == 560


def test_dots_eaten_is_a_difference(tmp_path):
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    start = frozenset({(1, 2), (3, 4), (5, 6), (7, 8)})
    rec.decision(_view(100, dots=start), _step(), life=1)
    rec.observe(_view(110, dots=frozenset({(1, 2), (3, 4)})))
    rec.close(EndReason.GAME_OVER, 120)
    assert _lines(path)[0]["outcome"]["dots_eaten"] == 2


def test_dots_eaten_is_none_when_dots_were_not_sampled(tmp_path):
    """Better absent than a wrong number: not every policy asks for dots."""
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    rec.decision(_view(100), _step(), life=1)
    rec.close(EndReason.GAME_OVER, 110)
    assert _lines(path)[0]["outcome"]["dots_eaten"] is None


def test_tiles_traveled_counts_movement_not_frames(tmp_path):
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    rec.decision(_view(100, tile=(6, 2)), _step(), life=1)
    for frame, tile in ((110, (6, 2)), (120, (5, 2)), (130, (4, 2))):
        rec.observe(_view(frame, tile=tile))
    rec.close(EndReason.GAME_OVER, 140)
    out = _lines(path)[0]["outcome"]
    assert out["tiles_traveled"] == 2
    assert out["frames"] == 3


def test_turn_accepted_when_the_heading_becomes_the_choice(tmp_path):
    """Pac-Man buffers the heading, so a choice is a request, not a command."""
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    rec.decision(_view(100, heading=Direction.UP), _step(Instruction.LEFT), life=1)
    rec.observe(_view(110, heading=Direction.UP))
    rec.observe(_view(120, heading=Direction.LEFT))
    rec.close(EndReason.GAME_OVER, 130)
    assert _lines(path)[0]["outcome"]["turn_accepted"] is True


def test_turn_not_accepted_when_the_heading_never_changes(tmp_path):
    """An agent whose requests are refused is misreading the board."""
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    rec.decision(_view(100, heading=Direction.UP), _step(Instruction.LEFT), life=1)
    for frame in (110, 120, 130):
        rec.observe(_view(frame, heading=Direction.UP))
    rec.close(EndReason.GAME_OVER, 140)
    assert _lines(path)[0]["outcome"]["turn_accepted"] is False


def test_hold_is_never_counted_as_an_accepted_turn(tmp_path):
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    rec.decision(_view(100, heading=Direction.UP), _step(Instruction.HOLD), life=1)
    rec.observe(_view(110, heading=Direction.UP))
    rec.close(EndReason.GAME_OVER, 120)
    assert _lines(path)[0]["outcome"]["turn_accepted"] is False


def test_death_is_recorded_as_the_outcome(tmp_path):
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    rec.decision(_view(100), _step(), life=2)
    rec.close(EndReason.DIED, 150)
    out = _lines(path)[0]
    assert out["outcome"]["died"] is True
    assert out["outcome"]["end_reason"] == "died"
    assert out["life"] == 2


def test_other_end_reasons_are_not_deaths(tmp_path):
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    for reason in (EndReason.LEVEL_CLEARED, EndReason.GAME_OVER, EndReason.STUCK):
        rec.decision(_view(100), _step(), life=1)
        rec.close(reason, 110)
    assert all(row["outcome"]["died"] is False for row in _lines(path))


# -- the stuck watchdog ----------------------------------------------------


def test_observe_reports_a_segment_that_never_resolves(tmp_path):
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    rec.decision(_view(100), _step(), life=1)
    ok = True
    for frame in range(101, 101 + Recorder.STUCK_AFTER_FRAMES + 5):
        ok = rec.observe(_view(frame))
        if not ok:
            break
    assert not ok, "a segment this long is a stuck Pac-Man or a desynced bridge"


def test_observe_is_safe_with_no_open_record(tmp_path):
    rec = Recorder(tmp_path / "e.jsonl")
    assert rec.observe(_view(100)) is True


def test_closing_with_nothing_open_is_a_no_op(tmp_path):
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    rec.close(EndReason.GAME_OVER, 10)
    assert _lines(path) == []


# -- stats -----------------------------------------------------------------


def test_stats_track_the_turn_accept_rate(tmp_path):
    rec = Recorder(tmp_path / "e.jsonl")
    # One accepted, one refused.
    rec.decision(_view(100, heading=Direction.UP), _step(Instruction.LEFT), life=1)
    rec.observe(_view(110, heading=Direction.LEFT))
    rec.close(EndReason.NEXT_DECISION, 120)
    rec.decision(_view(120, heading=Direction.UP), _step(Instruction.LEFT), life=1)
    rec.close(EndReason.NEXT_DECISION, 130)
    assert rec.stats.decisions == 2
    assert rec.stats.turn_accept_rate == 0.5


def test_stats_group_end_reasons(tmp_path):
    rec = Recorder(tmp_path / "e.jsonl")
    for reason in (EndReason.DIED, EndReason.DIED, EndReason.GAME_OVER):
        rec.decision(_view(100), _step(), life=1)
        rec.close(reason, 110)
    assert rec.stats.end_reasons == {"died": 2, "game_over": 1}


def test_stats_are_serialisable(tmp_path):
    rec = Recorder(tmp_path / "e.jsonl")
    rec.decision(_view(100), _step(), life=1)
    rec.close(EndReason.GAME_OVER, 110)
    json.dumps(rec.stats.to_json())


def test_turn_accept_rate_is_none_with_no_decisions(tmp_path):
    rec = Recorder(tmp_path / "e.jsonl")
    assert rec.stats.turn_accept_rate is None


def test_a_record_carries_the_runner_context(tmp_path):
    """Latency and violations come from the boundary and belong in the record."""
    path = tmp_path / "e.jsonl"
    rec = Recorder(path)
    rec.decision(
        _view(100, score=0),
        _step(latency=0.25, violation="illegal move LEFT", substituted=True),
        life=1,
    )
    rec.close(EndReason.GAME_OVER, 110)
    row = _lines(path)[0]
    assert row["latency_s"] == 0.25
    assert row["violation"] == "illegal move LEFT"
    assert row["substituted"] is True


# -- the agent's own account of a decision -----------------------------------


def test_a_note_is_written_into_the_decision_record(tmp_path):
    """Records held the move and its outcome but nothing about the intent, so a
    planner's death could not be attributed to the plan that caused it."""
    path = tmp_path / "n.jsonl"
    rec = Recorder(path)
    rec.decision(_view(frame=100), _step(), life=1,
                 note={"goal": "clear_bot-left", "kind": "clear_region"})
    rec.finish(EndReason.NEXT_DECISION, 120)
    decision = next(r for r in _lines(path) if r.get("record") == "decision")
    assert decision["agent"]["goal"] == "clear_bot-left"


def test_no_note_leaves_the_record_shape_unchanged(tmp_path):
    """Most agents have nothing to say, and an always-present null would widen
    every record in every run for them."""
    path = tmp_path / "n.jsonl"
    rec = Recorder(path)
    rec.decision(_view(frame=100), _step(), life=1)
    rec.finish(EndReason.NEXT_DECISION, 120)
    decision = next(r for r in _lines(path) if r.get("record") == "decision")
    assert "agent" not in decision


def test_the_note_is_optional_in_the_signature(tmp_path):
    """Every existing caller passes three positional arguments."""
    Recorder(tmp_path / "n.jsonl").decision(_view(frame=100), _step(), life=1)
