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

#: Every option is offered on every call, including ones that are not currently
#: legal. Jev *could* be given only the legal moves, which would make an illegal
#: answer structurally impossible - but that would quietly change the action space
#: and stop this rung being comparable with the text models, which are free to
#: answer anything and have their off-menu rate counted. The structural win here is
#: the typed answer, not a narrowed menu.
CRITERIA: dict[str, str] = {
    "UP": "hold UP - towards a lower row number",
    "DOWN": "hold DOWN - towards a higher row number",
    "LEFT": "hold LEFT - towards a lower column number",
    "RIGHT": "hold RIGHT - towards a higher column number",
    "HOLD": "keep holding whatever direction is already held",
    "RELEASE": "let go of all directions",
}

_PROMPT_DEFAULT = (
    Path(__file__).resolve().parents[3] / "prompts" / "jev-instructions.md"
)


def load_instructions(path: Path = _PROMPT_DEFAULT) -> str:
    """The question's instructions, from a file for the same reason the prompts are.

    Loud on failure: a missing file silently replaced by a default would be a policy
    change invisible in a diff.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"jev-board needs its instructions at {path} ({exc})")
    if not text.strip():
        raise ValueError(f"instructions at {path} are empty")
    return text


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

    def decide(self, state: dict, instructions: str, criteria: dict[str, str]) -> dict:
        """One Choice question. Returns the raw `answers["move"]` record."""
        body = json.dumps({
            "model": self.model,
            "state": state,
            "questions": {
                "move": {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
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
        answer = answers.get("move")
        if not isinstance(answer, dict) or "choice" not in answer:
            raise JevError(f"unexpected response shape: {str(payload)[:200]}")
        answer["_usage"] = (payload or {}).get("usage") or {}
        return answer


class JevAgent:
    """Asks Jev for a direction. Typed answer in, typed answer out."""

    def __init__(
        self,
        seed: int = 1337,
        client: JevClient | None = None,
        instructions: str | None = None,
        name: str = "jev-board",
    ) -> None:
        self.name = name
        self.seed = seed
        self.instructions = (
            instructions if instructions is not None else load_instructions()
        )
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
            answer = self.client.decide(jev_state(view), self.instructions, CRITERIA)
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
