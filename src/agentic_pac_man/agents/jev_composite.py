"""`jev-composite`: Jev does perception, this file does the arithmetic.

`jev-board` asks one broad question - *here is a maze, pick a direction* - which is
the shape TypeSafe's own guidance singles out as the mistake to avoid:

    "This is probably the most important concept in this guide. Broad questions hide
    several judgments behind one answer."

Ours hides at least five: where the food is, where the threats are, which frightened
flag applies, how far each is *around walls*, and how to trade those off. Jev
collapses all of it into one classification in 164 ms, and the result was a model that
executes beautifully - 86% of turns accepted, against 47-61% for the text models - and
chooses poorly. It also said so: every decision it has made for this project came back
**below 0.6 confidence**, which is the floor at which TypeSafe's confidence-routing
pattern says not to act automatically.

So this rung follows their **composite scoring** pattern instead: "break the judgment
into atomic scores, combine with weights you control in code." Two atomic Score
questions per legal direction - how dangerous, how much food - and the decision is
ordinary Python.

Why it is free
--------------
Measured on the real board, all in one request:

======================  ========  =============
request                 p50       cost per call
======================  ========  =============
1 broad Choice          185 ms    $0.000097
4 atomic Scores         267 ms    $0.000048
**8 atomic Scores**     **164 ms**  **$0.000068**
======================  ========  =============

Eight questions are no slower than one, because Jev answers a whole request in a
single parallel pass rather than token by token, and they are *cheaper* because each
question's instructions are shorter than the one big question object. Decomposition
costs nothing here, which is unusual enough to be worth stating.

What this is and is not
-----------------------
**It is a hybrid, and §9 should not let that blur.** The weights express
`ghost-aware`'s ordering - safety clearly ahead of food - so a good score is partly
this file's arithmetic rather than Jev's judgement. What Jev contributes is
perception: *how dangerous is that way*, *how much food is that way*. That is the part
it is demonstrably good at, scoring 79/80 across flee, chase, disengage and
dot-following probes.

The honest claim is therefore narrower than "the model got better": it is that moving
the arithmetic out of the model and into code helps, if it does.

Scores are fractional - the API returns a probability-weighted position across the
levels, so 1.4 rather than 1 - which is ideal for weighting and is why nothing here
rounds.
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import config as _config  # noqa: F401  (side effect: loads .env)
from ..game.memory_map import GameMode
from ..game.state import GameView
from ..mame.protocol import Direction
from .base import Instruction
from .jev import JevClient, JevError, jev_state

#: The question set and the weights, in one file, because the weights are the part
#: meant to be tuned. See its `_weights_note`.
COMPOSITE_FILE = (
    Path(__file__).resolve().parents[3] / "prompts" / "jev-composite.json"
)

#: Below this, TypeSafe's confidence-routing pattern says to use a fallback rather
#: than act: "the answer tells you what; confidence tells you whether to act."
#:
#: Recorded but **not acted on by default**. Gating would mean deferring to a
#: hand-written policy on the hard decisions, which would make this rung a blend of
#: two agents and its score impossible to attribute. The counter below measures how
#: often gating *would* fire, so the question can be answered before the behaviour
#: changes.
CONFIDENCE_FLOOR = 0.6


def load_composite(path: Path = COMPOSITE_FILE) -> dict:
    """The eight questions plus the weights, validated loudly."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise FileNotFoundError(f"jev-composite needs its questions at {path} ({exc})")

    questions = doc.get("questions") or {}
    weights = doc.get("weights") or {}
    for key in ("danger", "food"):
        if key not in weights:
            raise ValueError(f"{path} has no '{key}' weight")
    for direction in ("UP", "DOWN", "LEFT", "RIGHT"):
        for key in ("danger", "food"):
            name = f"{key}_{direction}"
            question = questions.get(name)
            if not question:
                raise ValueError(f"{path} is missing question {name!r}")
            if question.get("type") != "score":
                raise ValueError(f"{name} must be a score question")
            levels = question.get("criteria") or []
            if len(levels) != doc.get("max_level", 4) + 1:
                raise ValueError(
                    f"{name} has {len(levels)} levels but max_level is "
                    f"{doc.get('max_level')}"
                )
    return doc


class JevCompositeAgent:
    """Per-direction danger and food scores from Jev, combined here."""

    def __init__(
        self,
        seed: int = 1337,
        client: JevClient | None = None,
        composite: dict | None = None,
        name: str = "jev-composite",
        confidence_floor: float = CONFIDENCE_FLOOR,
    ) -> None:
        self.name = name
        self.seed = seed
        self.doc = composite if composite is not None else load_composite()
        self.weights = self.doc["weights"]
        self.max_level = float(self.doc.get("max_level", 4))
        self.confidence_floor = confidence_floor
        self.client = client if client is not None else JevClient()
        self.model = self.client.model

        #: Decisions asked for.
        self.calls = 0
        #: Score questions asked in total. One decision asks two per legal move, so
        #: this says how much of the request was wasted on walls (nothing should be).
        self.questions_asked = 0
        #: Failures after retries.
        self.errors = 0
        #: Mean confidence across the scores behind each decision, in order.
        self.confidence: list[float] = []
        #: Decisions whose mean confidence fell under the floor. Not acted on - see
        #: :data:`CONFIDENCE_FLOOR` - but counted, so gating can be judged before it
        #: is switched on.
        self.below_floor = 0
        #: Dollars, from the API's own usage figures.
        self.cost = 0.0
        #: The utility table for the last decision, for diagnosis.
        self.last_scores: dict[str, dict[str, float]] = {}

    def _questions_for(self, moves: list[Direction]) -> dict:
        """Only the legal directions. Scoring a wall wastes tokens and teaches
        nothing, and the question set is built per call anyway."""
        out = {}
        for move in moves:
            for kind in ("danger", "food"):
                name = f"{kind}_{move.value}"
                out[name] = self.doc["questions"][name]
        return out

    def decide(self, view: GameView):
        if view.tile is None or view.mode is not GameMode.PLAYING:
            # Attract mode and the gaps between lives. `view.in_play` is not the
            # test: it means only that the tile is readable.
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

        # Utility, not cost: higher is better, so food adds and danger subtracts.
        # Scores are fractional (a probability-weighted position across the levels),
        # so they are normalised rather than rounded - rounding 1.4 to 1 would throw
        # away most of what distinguishes two directions.
        table: dict[str, dict[str, float]] = {}
        confidences: list[float] = []
        for move in moves:
            danger = answers.get(f"danger_{move.value}") or {}
            food = answers.get(f"food_{move.value}") or {}
            d = float(danger.get("score") or 0.0) / self.max_level
            f = float(food.get("score") or 0.0) / self.max_level
            utility = self.weights["food"] * f - self.weights["danger"] * d
            table[move.value] = {"danger": d, "food": f, "utility": utility}
            for answer in (danger, food):
                if answer.get("confidence") is not None:
                    confidences.append(float(answer["confidence"]))

        self.last_scores = table
        mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        self.confidence.append(mean_confidence)
        if mean_confidence < self.confidence_floor:
            self.below_floor += 1

        best = max(table, key=lambda name: table[name]["utility"])
        return Instruction(best)
