"""`jev-board`: a decision model instead of a language model.

Jev is a "System One" model from TypeSafe, reached through OpenRouter. It does not
generate text at all. You hand it a `state` record and declare *typed questions*,
and it returns a choice from a fixed set along with a probability for every option
and a confidence value - in one parallel pass rather than token by token.

**That shape removes the failure mode that dominated this project's LLM work.** Every
text model here answers in prose that a regex has to mine for a direction, and the
token cap on that prose produced five separate bugs that each looked like a model
limitation: empty replies at 8 tokens, empty at 400, empty at 2,000 on a real board,
non-empty-but-useless at 8, and truncated mid-prose at 128. Jev cannot truncate an
answer, because the answer was never text. There is no cap to get wrong, no regex, and
no "the model said RIGHT somewhere in a paragraph about going LEFT".

Measured on the real board payload (AGENT-LADDER.md section 9.2 for the comparison):

===================  ==========  ================  ==============
model                p50         tiles of slip     cost per game
===================  ==========  ================  ==============
`jev-1.13`           **179 ms**  **1.1**           **$0.004**
`claude-haiku-4-5`   558 ms      3.4               $0.218
`claude-sonnet-5-5`  1,165 ms    7.1               $0.311
`qwen3.6:35b-a3b`    32,000 ms   67                local
===================  ==========  ================  ==============

Two things it buys beyond speed. The **confidence** value is decision quality we have
never had from a text model - it says which junctions were close, so a bad game can be
read rather than guessed at. And the input is ~853 tokens against Haiku's ~5,500,
because Jev takes short instructions rather than a 4,500-token prompt written to clear
a cache threshold.

What it cannot do is explain itself, which costs nothing here: the reply was always one
word.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from .. import config as _config  # noqa: F401  (side effect: loads .env)
from ..game.state import GameView
from .base import Instruction
from .llm_stateless import board_render, model_view

#: OpenRouter's Decisions surface. TypeSafe's own API is waitlisted in batches;
#: OpenRouter needs only an account with credit, which is why it is the default.
JEV_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"

#: Pinned rather than `jev-latest`, so a model change is a commit and not a surprise
#: in the middle of a measurement.
JEV_MODEL = "typesafe/jev-1.13"

_KEY_ENV = "OPENROUTER_API_KEY"
_MODEL_ENV = "PACMAN_JEV_MODEL"

#: Seconds for one decision. Generous against a measured 179 ms p50, because the
#: cost of waiting is a late instruction and the cost of giving up is none at all.
TIMEOUT_S = 20.0

#: Transient failures get this many extra attempts. A game is ~112 network calls,
#: so a 1-in-200 blip is otherwise a game-ending exception.
RETRIES = 3

#: The whole question as JSON, in the API's own shape, so there is no translation
#: layer to get wrong and a change to the policy is a readable diff.
#:
#: Its `criteria` offer **every** option on every call, including ones not currently
#: legal. Jev could be given only the legal moves, which would make an illegal answer
#: structurally impossible - but that would quietly narrow the action space and stop
#: this rung being comparable with the text models, which may answer anything and have
#: their off-menu rate counted. The structural win here is the typed answer, not a
#: narrowed menu.
QUESTION_FILE = Path(__file__).resolve().parents[3] / "prompts" / "jev-question.json"


def load_question(path: Path = QUESTION_FILE) -> dict:
    """The Choice question: typed `instructions` and per-option `criteria`.

    Both fields are structured rather than flat prose, which the API supports and
    TypeSafe recommends: an object for `instructions` "when a description needs
    several kinds of guidance", and per-option `criteria` objects whose field names
    the model also sees. Measured against the flat version on 80 paired scenarios -
    flee, chase, disengage, dots - accuracy is a tie at the ceiling (79/80 against
    78/80) but **confidence rises on every family**: flee 0.40 to 0.55, chase 0.64 to
    0.71, disengage 0.37 to 0.53, dots 0.51 to 0.57.

    One caution learned the hard way. The first structured version scored *worse* -
    12/20 on disengage against the flat version's 19/20 - because its `when` and
    `not_for` fields named "a lethal G", and a flashing ghost renders as `W`. Adding
    structure added a false specific, and the vaguer version it replaced had deferred
    to the instructions' flag table, which covered all three ghost states. Criteria
    must name every glyph they mean.
    """
    try:
        question = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise FileNotFoundError(f"jev-board needs its question at {path} ({exc})")
    if question.get("type") != "choice":
        raise ValueError(f"{path} must be a choice question, got {question.get('type')!r}")
    for field in ("instructions", "criteria"):
        if not question.get(field):
            raise ValueError(f"{path} is missing {field}")
    missing = {i.value for i in Instruction} - set(question["criteria"])
    if missing:
        raise ValueError(f"{path} has no criteria for {sorted(missing)}")
    return question


def jev_state(view: GameView) -> dict:
    """The `state` record Jev is given.

    The same flipped, screen-aligned view the text models get (`model_view`), with
    the board as one more field. Identical content, so a difference in play is a
    difference in the model rather than in what it was shown.
    """
    state = dict(model_view(view))
    state["board"] = board_render(view)
    return state


class JevError(RuntimeError):
    """A decision could not be obtained. Carries the status for diagnosis."""


class JevClient:
    """Minimal HTTP client for the Decisions API.

    `urllib` rather than a library: this is one POST with a JSON body, and the
    project's only runtime dependency so far is `langchain-ollama`. Adding an HTTP
    stack for a single endpoint is not worth it.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        endpoint: str = JEV_ENDPOINT,
        timeout: float = TIMEOUT_S,
        retries: int = RETRIES,
    ) -> None:
        self.model = model or os.getenv(_MODEL_ENV) or JEV_MODEL
        self.endpoint = endpoint
        self.timeout = timeout
        self.retries = retries
        self._key = api_key or os.getenv(_KEY_ENV)
        if not self._key:
            raise JevError(
                f"{_KEY_ENV} is not set. Put it in .env (which is gitignored) or "
                f"export it; an OpenRouter account with credit is all Jev needs."
            )

    def decide(self, state: dict, question: dict) -> dict:
        """One Choice question. Returns the raw `answers["move"]` record."""
        answers = self.ask(state, {"move": question})
        answer = answers.get("move")
        if not isinstance(answer, dict) or "choice" not in answer:
            raise JevError(f"no choice in response: {str(answers)[:200]}")
        answer["_usage"] = answers.get("_usage") or {}
        return answer

    def ask(self, state: dict, questions: dict) -> dict:
        """Any number of typed questions in **one** request.

        Jev answers a whole request in a single parallel pass, so eight questions
        cost no more wall clock than one - measured at 164 ms against 185 ms - which
        is what makes the composite-scoring pattern affordable here. Returns the
        `answers` record with the usage block attached under ``_usage``.
        """
        body = json.dumps({
            "model": self.model,
            "state": state,
            "questions": questions,
        }).encode()

        last: Exception | None = None
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(
                self.endpoint,
                data=body,
                headers={
                    "Authorization": f"Bearer {self._key}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read())
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:200]
                # 4xx is our mistake and will not fix itself; 5xx and 429 might.
                if exc.code < 500 and exc.code != 429:
                    raise JevError(f"HTTP {exc.code}: {detail}") from exc
                last = JevError(f"HTTP {exc.code}: {detail}")
            except Exception as exc:  # timeout, connection reset
                last = exc
            if attempt < self.retries:
                time.sleep(0.25 * (attempt + 1))
        else:
            raise JevError(f"no decision after {self.retries + 1} attempts: {last}")

        answers = (payload or {}).get("answers") or {}
        if not isinstance(answers, dict) or not answers:
            raise JevError(f"unexpected response shape: {str(payload)[:200]}")
        answers["_usage"] = (payload or {}).get("usage") or {}
        return answers


class JevAgent:
    """Asks Jev for a direction. Typed answer in, typed answer out."""

    def __init__(
        self,
        seed: int = 1337,
        client: JevClient | None = None,
        question: dict | None = None,
        name: str = "jev-board",
    ) -> None:
        self.name = name
        self.seed = seed
        self.question = question if question is not None else load_question()
        self.client = client if client is not None else JevClient()
        self.model = self.client.model

        #: Decisions actually asked for.
        self.calls = 0
        #: Choices naming a direction that is not currently legal. Counted rather
        #: than refused, exactly as for the text models: holding into a wall is how
        #: pre-turning works, so the rate is a quality signal and not an error.
        self.off_menu = 0
        #: Failures after retries. Surfaced to the runner, counted here.
        self.errors = 0
        #: Confidence for each decision, in order. The thing no text model gave us:
        #: it says which junctions were close, so a bad game can be read.
        self.confidence: list[float] = []
        #: Dollars, summed from the API's own usage figures rather than estimated.
        self.cost = 0.0

    def decide(self, view: GameView) -> Instruction:
        from ..game.memory_map import GameMode

        if view.tile is None or view.mode is not GameMode.PLAYING:
            # Attract mode and the gaps between lives. `view.in_play` is not the
            # test: it means only that the tile is readable, and Pac-Man's tile
            # reads perfectly well during the demo.
            return Instruction.HOLD

        self.calls += 1
        try:
            answer = self.client.decide(jev_state(view), self.question)
        except Exception:
            self.errors += 1
            raise

        self.confidence.append(float(answer.get("confidence") or 0.0))
        self.cost += float((answer.get("_usage") or {}).get("cost") or 0.0)

        choice = str(answer["choice"]).strip().upper()
        try:
            instruction = Instruction(choice)
        except ValueError:
            # Should be impossible - the API picks from `criteria` - so if it ever
            # happens, hand the raw value to the runner to be recorded rather than
            # silently substituting.
            return choice  # type: ignore[return-value]

        if (
            instruction.is_movement
            and instruction.direction is not None
            and instruction.direction not in view.legal_moves
        ):
            self.off_menu += 1
        return instruction
