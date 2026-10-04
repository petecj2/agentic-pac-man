"""`jev-offense`: composite scoring that can attack, not only flee.

`jev-composite` asked two things per direction - how dangerous, how much food - and
could therefore only ever run away or graze. Its question set folded the `O` energizer
and edible `B` ghosts into the single `food` dimension, so a **1,600-point ghost
competed with a 10-point dot on one 0-4 scale**, and nothing anywhere asked whether
taking an energizer was worth it. The offensive half of Pac-Man was simply absent from
the decomposition.

Four dimensions per legal direction instead:

======================  =========================================================
`danger_<D>`            lethal threats that way - `G`, and `W` because its window
                        is ending. A `B` is explicitly not a danger.
`food_<D>`              uneaten `.` only. `O` and `B` are scored separately now,
                        so dots stop being conflated with weapons and prey.
`prey_<D>`              how catchable an edible `B` is that way. The dimension
                        that lets this agent hunt.
`energizer_<D>`         how close an uneaten `O` is that way.
======================  =========================================================

Mode-aware weights, and the mode comes from RAM
-----------------------------------------------
`view.frightened` and `view.frightened_flashing` are read from verified memory
addresses, so they are exact. There is no reason to ask a model to infer them, and the
weights switch on them directly:

* **hunting** (frightened, not flashing) - `prey` dominates at 6.0 against food's 0.5,
  because the scoreboard says so: 200-1600 points against 10.
* **disengaging** (flashing) - `prey` drops to zero and `danger` rises to 4.0. The
  window is about to close and a `W` beside Pac-Man kills him.
* **normal** - `danger` 3.0, `food` 1.0, and `energizer` 2.0.

The energizer term is the interesting one. It is multiplied by how much danger is
about, so **an energizer is a weapon when ghosts are closing and a wasted 50 points
when they are not**. That is the judgement `ghost-aware` explicitly declines to make -
its docstring lists energizer timing under "deliberately left out", treating them as
dots worth more - so this is the one dimension where this rung is not simply importing
a hand-written policy.

Still a hybrid
--------------
Jev supplies perception; the weighting and mode-switching are code. A good score is
partly this file's. The weights are untuned starting values reflecting the scoreboard,
not measurements, and tuning them rather than the prompt is the point of the pattern.

Cost
----
Sixteen questions in one request measured 211 ms against eight at 174 ms, and about
$0.03 a game. Jev answers a whole request in a single parallel pass, so breadth is
nearly free.
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import config as _config  # noqa: F401  (side effect: loads .env)
from ..game.memory_map import GameMode
from ..game.state import GameView
from ..mame.protocol import Direction
from .base import Instruction
from .jev import JevClient, jev_state

OFFENSE_FILE = (
    Path(__file__).resolve().parents[3] / "prompts" / "jev-offense.json"
)

#: The four dimensions, and the modes they are weighted under.
DIMENSIONS = ("danger", "food", "prey", "energizer")
MODES = ("hunting", "disengaging", "normal")

#: Below this, TypeSafe's confidence-routing pattern says to use a fallback rather
#: than act. Counted, not acted on - gating would defer the hard decisions to a
#: hand-written policy and make this rung's score unattributable.
CONFIDENCE_FLOOR = 0.6


def load_offense(path: Path = OFFENSE_FILE) -> dict:
    """The sixteen questions and the per-mode weights, validated loudly."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise FileNotFoundError(f"jev-offense needs its questions at {path} ({exc})")

    weights = doc.get("weights") or {}
    for mode in MODES:
        if mode not in weights:
            raise ValueError(f"{path} has no weights for mode {mode!r}")
        for dimension in DIMENSIONS:
            if dimension not in weights[mode]:
                raise ValueError(f"{path}: mode {mode!r} has no {dimension!r} weight")

    questions = doc.get("questions") or {}
    levels = doc.get("max_level", 4) + 1
    for dimension in DIMENSIONS:
        for direction in ("UP", "DOWN", "LEFT", "RIGHT"):
            name = f"{dimension}_{direction}"
            question = questions.get(name)
            if not question:
                raise ValueError(f"{path} is missing question {name!r}")
            if question.get("type") != "score":
                raise ValueError(f"{name} must be a score question")
            if len(question.get("criteria") or []) != levels:
                raise ValueError(f"{name} does not have {levels} levels")
    return doc


def mode_of(view: GameView) -> str:
    """Which weighting applies, from RAM rather than from the model.

    `frightened` and `frightened_flashing` come from verified addresses, so they are
    exact. Asking a model to infer a fact we can read would be adding a chance to be
    wrong for nothing.
    """
    if view.frightened and not view.frightened_flashing:
        return "hunting"
    if view.frightened_flashing:
        return "disengaging"
    return "normal"


class JevOffenseAgent:
    """Four per-direction scores from Jev, weighted by mode in code."""

    def __init__(
        self,
        seed: int = 1337,
        client: JevClient | None = None,
        offense: dict | None = None,
        name: str = "jev-offense",
        confidence_floor: float = CONFIDENCE_FLOOR,
    ) -> None:
        self.name = name
        self.seed = seed
        self.doc = offense if offense is not None else load_offense()
        self.weights = self.doc["weights"]
        self.max_level = float(self.doc.get("max_level", 4))
        self.use_pressure = bool(self.doc.get("energizer_pressure", True))
        self.confidence_floor = confidence_floor
        self.client = client if client is not None else JevClient()
        self.model = self.client.model

        self.calls = 0
        self.questions_asked = 0
        self.errors = 0
        self.confidence: list[float] = []
        self.below_floor = 0
        self.cost = 0.0
        #: How many decisions were taken in each mode. The point of this rung is that
        #: `hunting` should stop being zero.
        self.modes: dict[str, int] = {m: 0 for m in MODES}
        #: Decisions where the energizer term actually changed the winner, i.e. where
        #: the agent went for a power pellet it would otherwise have ignored.
        self.energizer_swings = 0
        self.last_scores: dict[str, dict[str, float]] = {}

    def _questions_for(self, moves: list[Direction]) -> dict:
        return {
            f"{dimension}_{move.value}": self.doc["questions"][f"{dimension}_{move.value}"]
            for move in moves
            for dimension in DIMENSIONS
        }

    def decide(self, view: GameView):
        if view.tile is None or view.mode is not GameMode.PLAYING:
            return Instruction.HOLD
        moves = view.legal_moves
        if not moves:
            return Instruction.HOLD

        questions = self._questions_for(moves)
        self.calls += 1
        self.questions_asked += len(questions)
        try:
            answers = self.client.ask(jev_state(view), questions)
        except Exception:
            self.errors += 1
            raise
        self.cost += float((answers.pop("_usage", None) or {}).get("cost") or 0.0)

        mode = mode_of(view)
        self.modes[mode] += 1
        weights = self.weights[mode]

        raw: dict[str, dict[str, float]] = {}
        confidences: list[float] = []
        for move in moves:
            scores = {}
            for dimension in DIMENSIONS:
                answer = answers.get(f"{dimension}_{move.value}") or {}
                scores[dimension] = float(answer.get("score") or 0.0) / self.max_level
                if answer.get("confidence") is not None:
                    confidences.append(float(answer["confidence"]))
            raw[move.value] = scores

        # An energizer is worth taking in proportion to how much trouble is about.
        # Using the mean danger across directions as the pressure signal keeps this
        # inside Jev's own perception rather than recomputing ghost distances here.
        pressure = (
            sum(s["danger"] for s in raw.values()) / len(raw)
            if self.use_pressure else 1.0
        )

        table: dict[str, dict[str, float]] = {}
        for name, scores in raw.items():
            utility = (
                weights["food"] * scores["food"]
                + weights["prey"] * scores["prey"]
                + weights["energizer"] * scores["energizer"] * pressure
                - weights["danger"] * scores["danger"]
            )
            table[name] = {**scores, "pressure": pressure, "utility": utility}
        self.last_scores = table

        mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        self.confidence.append(mean_confidence)
        if mean_confidence < self.confidence_floor:
            self.below_floor += 1

        best = max(table, key=lambda name: table[name]["utility"])

        # Did the energizer term decide this? Worth counting separately: it is the
        # one dimension `ghost-aware` deliberately omits, so a swing here is this
        # agent doing something no hand-written policy in the project does.
        if weights["energizer"]:
            without = max(
                table,
                key=lambda name: table[name]["utility"]
                - weights["energizer"] * raw[name]["energizer"] * pressure,
            )
            if without != best:
                self.energizer_swings += 1

        return Instruction(best)
