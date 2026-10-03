"""`llm-stateless`: a local model decides, with no memory between decisions.

The first rung with a model in it, and the simplest possible one - every decision
starts from nothing but the current state. `llm-st` adds a thread, `llm-st-lt` adds
a store; see AGENT-LADDER.md section 9. This file is deliberately the whole of it:
a prompt, a flip, a call, a parse.

Four decisions here were measured rather than guessed, and three of them are the
kind that fail quietly if forgotten.

**The coordinate frame is flipped before the model sees it.** ``maze.STEPS`` is
measured, and its horizontal axis is inverted: pressing LEFT *increases* the column
index, because the monitor is rotated 90 degrees in hardware and the column axis
stays aligned with video RAM rather than with the screen. Hand-written policies
never notice - they pick from ``legal_moves`` and reason over distance fields, so
nothing in them asserts "left means a smaller column". **A model does notice**,
because it reasons about the numbers: shown raw tiles it would conclude that a ghost
at a larger column is to its right, be wrong every time, and steer into every threat
it tried to avoid. So every column is presented as ``FLIP_COLUMN - column``, which
is the screen-aligned frame the prompt declares. Nothing fails loudly if this is
removed; play just gets quietly worse, which is why it is the first thing in the
file.

**No thinking, and that is now a correctness requirement.** The ladder runs
``mechanism=realtime`` at human speed, so emulation keeps advancing while the model
decides and a late answer is applied late. Pac-Man covers ~0.101 tiles/frame, so a
50 ms decision slips about a third of a tile and makes its turn, while a model that
reasons for 12 s travels 73 tiles without instructions. `qwen3-coder:30b` is the
default because it is the only model installed here with no thinking capability at
all; :data:`REASONING` forces it off for any model that has one.

**Generation is capped at :data:`MAX_REPLY_TOKENS`.** The reply is one word, so the
cap costs nothing when the model behaves - and when it misbehaves it is the
difference between a late decision and a game that runs on without input while the
model writes an essay. Under lockstep this would merely have been slow.

**The prompt is a file, not a string literal.** ``prompts/llm-stateless.md`` is the
whole prompt, no commentary to strip, so it reads as prose and loads verbatim - and
an edit to the policy shows up in ``git log`` as an edit to the policy.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ..game import vram
from ..game.memory_map import GameMode
from ..game.state import GameView
from .base import Instruction

#: Columns are presented as ``FLIP_COLUMN - column``. See the module docstring:
#: this is the whole defence against a model reasoning in a mirrored world.
FLIP_COLUMN = vram.FIELD_COLS - 1

#: Default model. The only one installed locally with no thinking capability, and
#: a mixture-of-experts with ~3B active parameters, which is why it answers in
#: ~50 ms rather than ~12 s. See AGENT-LADDER.md section 9.2 for the comparison.
DEFAULT_MODEL = "qwen3-coder:30b"

#: Pinned, never inherited. Unset, Ollama 0.32.15 picks 4k, 32k or 256k "based on
#: VRAM", which on this machine means 262,144 and a 45 GB resident model instead of
#: 19 GB. For a stateless rung the prompt is ~1.3k tokens and nothing needs more;
#: the window only becomes an experimental variable with `llm-st` (section 9.4.1).
DEFAULT_NUM_CTX = 8192

#: Zero, so the same state gives the same answer. The eval's "a seed is a sample"
#: property is already weakened by realtime emulation; sampling on top of that
#: would add variance for nothing, since there is no evidence a varied Pac-Man
#: policy beats a fixed one.
DEFAULT_TEMPERATURE = 0.0

#: Hard cap on the reply. One word is 2 tokens; this leaves room for a stray
#: newline or quote and stops a runaway generation from costing real game time.
MAX_REPLY_TOKENS = 8

#: Passed to ChatOllama for every model, including ones that cannot reason. Models
#: with a thinking mode cost 180x to 1500x more for an identical answer, and under
#: realtime that is not slowness but unplayability.
REASONING = False

#: Fields the model is shown, in the order the prompt documents them. The dot
#: *set* is deliberately absent: 240 coordinate pairs cost ~715 tokens against the
#: ~171 of everything else put together, and ``dots_left`` carries what a decision
#: needs. ``pixel`` is absent because sub-tile position is noise at this cadence.
MODEL_FIELDS = (
    "frame", "heading", "in_play", "at_decision_point",
    "legal_moves", "open_directions", "tile",
    "score", "lives", "level", "mode", "fruit",
    "frightened", "frightened_flashing", "ghosts", "dots_left",
)

#: Matches the first instruction word anywhere in a reply, so "DOWN." and
#: "I would go LEFT" both parse. A reply needing this is still *recorded* as
#: untidy via :attr:`LlmStatelessAgent.untidy_replies` - the prompt asks for one
#: bare word and how often that is obeyed is worth knowing.
_WORD = re.compile(
    r"\b(UP|DOWN|LEFT|RIGHT|HOLD|RELEASE)\b", re.IGNORECASE
)

#: Overridable so an installed copy, or a test, can point elsewhere.
_PROMPT_ENV = "PACMAN_LLM_PROMPT"
_PROMPT_DEFAULT = Path(__file__).resolve().parents[3] / "prompts" / "llm-stateless.md"


def prompt_path() -> Path:
    override = os.getenv(_PROMPT_ENV)
    return Path(override) if override else _PROMPT_DEFAULT


def load_prompt() -> str:
    """The whole file, verbatim.

    Loud on failure on purpose: a missing prompt silently replaced by a default
    would be a policy change nobody could see in a diff.
    """
    path = prompt_path()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(
            f"llm-stateless needs its system prompt at {path}. "
            f"Set {_PROMPT_ENV} to point elsewhere. ({exc})"
        ) from exc
    if not text.strip():
        raise ValueError(f"system prompt at {path} is empty")
    return text


def flip_tile(tile: tuple[int, int] | None) -> list[int] | None:
    """Raw ``(column, row)`` into the screen-aligned frame the prompt declares."""
    if tile is None:
        return None
    column, row = tile
    return [FLIP_COLUMN - column, row]


def model_view(view: GameView) -> dict:
    """The JSON the model is shown: trimmed, flipped, and ordered like the prompt.

    Built from :meth:`GameView.to_dict` rather than from the dataclass so there is
    one serialisation to keep correct, shared with out-of-process agents.
    """
    full = view.to_dict()
    out: dict = {}
    for key in MODEL_FIELDS:
        if key not in full:
            continue
        value = full[key]
        if key == "tile":
            value = flip_tile(view.tile)
        elif key == "ghosts":
            value = [
                {
                    "name": ghost["name"],
                    "tile": flip_tile(tuple(ghost["tile"]) if ghost["tile"] else None),
                    "on_playfield": ghost["on_playfield"],
                }
                for ghost in value
            ]
        out[key] = value
    return out


def parse_reply(text: str) -> Instruction | None:
    """First instruction word in ``text``, or None if there is none.

    None rather than a raised exception: the runner already records an unusable
    reply as a violation and applies the failure policy, and routing a model's bad
    day through the same path as a crashing policy loses that distinction.
    """
    match = _WORD.search(text or "")
    if match is None:
        return None
    return Instruction(match.group(1).upper())


class LlmStatelessAgent:
    """Asks a local model for a direction, with nothing remembered between asks."""

    def __init__(
        self,
        seed: int = 1337,
        model: str = DEFAULT_MODEL,
        num_ctx: int = DEFAULT_NUM_CTX,
        temperature: float = DEFAULT_TEMPERATURE,
        base_url: str | None = None,
        chat=None,
        system_prompt: str | None = None,
    ) -> None:
        self.name = "llm-stateless"
        self.seed = seed
        self.model = model
        self.system_prompt = (
            system_prompt if system_prompt is not None else load_prompt()
        )

        #: Decisions the model was actually asked for.
        self.calls = 0
        #: Replies carrying more than the one bare word the prompt asks for.
        self.untidy_replies = 0
        #: Replies with no instruction word in them at all.
        self.unparseable = 0
        #: Replies naming a direction that is not in ``legal_moves``. Counted, not
        #: refused: holding into a wall is how pre-turning works, so the spec does
        #: not set ``strict_moves``. The rate is a quality signal.
        self.off_menu = 0
        #: Exceptions from the model call - Ollama not running, a timeout, a model
        #: that is not pulled. Surfaced to the runner, counted here.
        self.errors = 0

        self._chat = chat if chat is not None else self._build_chat(
            model, num_ctx, temperature, base_url
        )

    @staticmethod
    def _build_chat(model: str, num_ctx: int, temperature: float, base_url):
        """Imported lazily so the rest of the ladder needs no LangChain installed.

        ``ChatOllama`` is what ``init_chat_model("ollama:...")`` resolves to; it is
        constructed directly because the options that matter here - ``num_ctx``,
        ``num_predict``, ``reasoning`` - are explicit on it rather than passed
        through a string. Swapping provider later is a change to this one method.
        """
        from langchain_ollama import ChatOllama

        kwargs = dict(
            model=model,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=MAX_REPLY_TOKENS,
            reasoning=REASONING,
        )
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOllama(**kwargs)

    # -- the decision ------------------------------------------------------

    def decide(self, view: GameView) -> Instruction | str | None:
        """One model call per decision. No history, by definition of the rung.

        Returns an :class:`Instruction` when the reply parses. When it does not,
        the raw text is returned so the runner records *what* the model actually
        said rather than a generic failure - the violation string ends up in the
        game record, which is how a prompt problem gets diagnosed.
        """
        if view.tile is None or view.mode is not GameMode.PLAYING:
            # ``view.in_play`` is deliberately NOT the test here. It means only
            # "the tile is readable", and Pac-Man's tile reads perfectly well
            # during the attract-mode demo - 63% of the decisions in an early run
            # turned out to be the demo. Steering a demo would cost a model call
            # and real game time for a game nobody is playing, so this is the one
            # place the MODE capability earns its declaration.
            return Instruction.HOLD

        payload = json.dumps(model_view(view), separators=(",", ":"))
        self.calls += 1
        try:
            reply = self._chat.invoke(
                [("system", self.system_prompt), ("human", payload)]
            )
        except Exception:
            self.errors += 1
            raise

        text = getattr(reply, "content", reply)
        if not isinstance(text, str):
            text = str(text)

        instruction = parse_reply(text)
        if instruction is None:
            self.unparseable += 1
            return text
        if text.strip().upper() != instruction.value:
            self.untidy_replies += 1
        if (
            instruction.is_movement
            and instruction.direction is not None
            and instruction.direction not in view.legal_moves
        ):
            self.off_menu += 1
        return instruction
