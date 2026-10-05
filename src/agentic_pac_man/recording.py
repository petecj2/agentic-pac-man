"""Decision records, with the outcome of each movement attached retroactively.

DESIGN section 7. The requirement is to record each movement *and what it led to* -
tiles travelled, dots eaten, score delta, whether Pac-Man died. None of that is
knowable when the decision is made, so records are written in two stages:

1. **open** a record when the agent chooses,
2. accumulate per-frame deltas while it plays out,
3. **close** it at the next terminating event, and flush.

At most one record is open at a time, and the file is flushed on close, so a crash
loses one decision rather than a whole game.

Why not simply log every frame
------------------------------
8000 lines a game of smoothly interpolating position is mostly redundant, and
the quantity of interest is the *delta across a segment* - which still has to be
computed. Per-frame tracing stays available behind a flag for diagnosing the kind
of problem that needed it before (an inverted axis, a frozen emulator), rather
than being the default.

``turn_accepted`` is the field worth noticing. Pac-Man buffers a desired heading
and commits the turn only when geometry allows, so an agent's choice is a
*request*. Whether it was honoured can only be known by watching the frames after,
and an agent whose requests are often refused is misreading the board.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TextIO

from .agents.base import Instruction
from .agents.runner import Step
from .game.state import GameView
from .mame.protocol import Direction


class EndReason(StrEnum):
    """Why a decision's segment ended."""

    #: The agent was consulted again, which is the ordinary case.
    NEXT_DECISION = "next_decision"
    DIED = "died"
    LEVEL_CLEARED = "level_cleared"
    GAME_OVER = "game_over"
    GAME_ABORTED = "game_aborted"
    #: Nothing resolved it for an implausibly long time.
    STUCK = "stuck"


@dataclass(slots=True)
class OpenDecision:
    """A decision in flight, accumulating what happens next."""

    index: int
    life: int
    frame_start: int
    tile: tuple[int, int] | None
    pixel: tuple[int, int] | None
    heading_in: Direction
    at_decision_point: bool
    legal: list[str]
    chosen: Instruction
    latency: float
    violation: str | None
    substituted: bool
    score_start: int
    lives_start: int | None
    level_start: int | None
    dots_start: int | None

    #: Whatever the agent wanted recorded alongside this decision, from its
    #: optional `note()` hook. For a planner this is the goal it was executing,
    #: which is the only way to attribute a death to a plan after the fact - the
    #: records held the move and the outcome but nothing about the intent, so the
    #: opening behaviour had to be reconstructed by replaying `candidates()`
    #: offline.
    note: dict | None = None

    # Accumulated while the segment plays out.
    frames: int = 0
    tiles_visited: set[tuple[int, int]] = field(default_factory=set)
    turn_accepted: bool = False
    score_end: int = 0
    dots_end: int | None = None
    pellet_eaten: bool = False

    def observe(self, view: GameView) -> None:
        """Fold one frame into this decision's outcome."""
        self.frames += 1
        if view.tile is not None:
            self.tiles_visited.add(view.tile)
        # The chosen direction became the actual heading at some point: the
        # hardware honoured the request.
        if self.chosen.is_movement and view.heading is self.chosen.direction:
            self.turn_accepted = True
        if view.score is not None:
            self.score_end = view.score
        if view.dots_left is not None:
            self.dots_end = view.dots_left

    def close(self, reason: EndReason, frame_end: int) -> dict:
        score_delta = self.score_end - self.score_start
        dots_eaten = (
            None
            if self.dots_start is None or self.dots_end is None
            else self.dots_start - self.dots_end
        )
        return {
            "record": "decision",
            "decision": self.index,
            "life": self.life,
            "frame_start": self.frame_start,
            "frame_end": frame_end,
            "tile": list(self.tile) if self.tile else None,
            "pixel": list(self.pixel) if self.pixel else None,
            "heading_in": self.heading_in.value,
            "at_decision_point": self.at_decision_point,
            "legal": self.legal,
            "chosen": self.chosen.value,
            "latency_s": round(self.latency, 6),
            "violation": self.violation,
            "substituted": self.substituted,
            "outcome": {
                "turn_accepted": self.turn_accepted,
                "frames": self.frames,
                "tiles_traveled": max(0, len(self.tiles_visited) - 1),
                "dots_eaten": dots_eaten,
                "score_delta": score_delta,
                "died": reason is EndReason.DIED,
                "end_reason": reason.value,
            },
            "score_total": self.score_end,
            "lives_remaining": self.lives_start,
            "level": self.level_start,
            **({"agent": self.note} if self.note else {}),
        }


@dataclass(slots=True)
class RecorderStats:
    decisions: int = 0
    turns_accepted: int = 0
    end_reasons: dict[str, int] = field(default_factory=dict)
    dots_eaten: int = 0
    score_from_decisions: int = 0

    @property
    def turn_accept_rate(self) -> float | None:
        if not self.decisions:
            return None
        return self.turns_accepted / self.decisions

    def to_json(self) -> dict:
        return {
            "decisions": self.decisions,
            "turns_accepted": self.turns_accepted,
            "turn_accept_rate": self.turn_accept_rate,
            "end_reasons": self.end_reasons,
            "dots_eaten": self.dots_eaten,
        }


class Recorder:
    """Writes one JSONL file per game, one line per resolved decision."""

    #: A segment that never resolves is a stuck Pac-Man or a desynced bridge.
    STUCK_AFTER_FRAMES = 1200

    def __init__(self, path: Path, header: dict | None = None) -> None:
        self.path = path
        self.stats = RecorderStats()
        self._file: TextIO = path.open("w", encoding="utf-8")
        self._open: OpenDecision | None = None
        self._index = 0
        if header is not None:
            self._write({"record": "header", **header})

    # -- the two stages ----------------------------------------------------

    def decision(
        self, view: GameView, step: Step, life: int, note: dict | None = None
    ) -> None:
        """Open a record. Closes any previous one as resolved by this decision.

        `note` is the agent's own account of why it chose this - see
        :attr:`OpenDecision.note`.
        """
        if self._open is not None:
            self.close(EndReason.NEXT_DECISION, view.frame)
        self._index += 1
        self._open = OpenDecision(
            index=self._index,
            life=life,
            frame_start=view.frame,
            tile=view.tile,
            pixel=view.pixel,
            heading_in=view.heading,
            at_decision_point=view.at_decision_point,
            legal=[d.value for d in view.legal_moves],
            chosen=step.instruction,
            latency=step.latency,
            violation=step.violation,
            substituted=step.substituted,
            score_start=view.score or 0,
            lives_start=view.lives,
            level_start=view.level,
            dots_start=view.dots_left,
            note=note,
        )
        self._open.score_end = view.score or 0
        self._open.dots_end = view.dots_left

    def observe(self, view: GameView) -> bool:
        """Fold a frame into the open record. False if it looks stuck."""
        if self._open is None:
            return True
        self._open.observe(view)
        return self._open.frames < self.STUCK_AFTER_FRAMES

    def close(self, reason: EndReason, frame_end: int) -> None:
        if self._open is None:
            return
        record = self._open.close(reason, frame_end)
        self._open = None

        self.stats.decisions += 1
        if record["outcome"]["turn_accepted"]:
            self.stats.turns_accepted += 1
        key = record["outcome"]["end_reason"]
        self.stats.end_reasons[key] = self.stats.end_reasons.get(key, 0) + 1
        eaten = record["outcome"]["dots_eaten"]
        if eaten:
            self.stats.dots_eaten += eaten
        self._write(record)

    # -- lifecycle ---------------------------------------------------------

    def finish(self, reason: EndReason, frame_end: int, summary: dict | None = None) -> None:
        """Close any open record and append a trailer."""
        self.close(reason, frame_end)
        if summary is not None:
            self._write({"record": "summary", **summary})
        self._file.close()

    def _write(self, obj: dict) -> None:
        self._file.write(json.dumps(obj) + "\n")
        # Flushed per record so a crash costs one decision, not an episode.
        self._file.flush()

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, *_exc) -> None:
        if not self._file.closed:
            self._file.close()
