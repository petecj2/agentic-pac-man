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

# Imported for its side effect: loading .env, which is where ANTHROPIC_API_KEY
# lives. The agent must not depend on some other module having been imported first
# - a construction path that skipped config.py got "no API key provided" while the
# CLI worked, purely because cli.py imports config for other reasons.
from .. import config as _config  # noqa: F401  (side effect: loads .env)
from ..game import maze, vram
from ..game.memory_map import GameMode
from ..game.state import GameView
from .base import Instruction

#: Columns are presented as ``FLIP_COLUMN - column``. See the module docstring:
#: this is the whole defence against a model reasoning in a mirrored world.
FLIP_COLUMN = vram.FIELD_COLS - 1

#: Default model. The only one installed locally with no thinking capability, and
#: a mixture-of-experts with ~3B active parameters, which is why it answers in
#: ~130 ms rather than ~12 s. See AGENT-LADDER.md section 9.2 for the comparison.
#:
#: ``PACMAN_LLM_MODEL`` overrides it, which is how the ladder is swept across models
#: without touching the policy. The point of a sweep is that the *representation*
#: stays fixed - same board, same prompt, same payload - so a difference in play is
#: a difference in the model and nothing else.
_MODEL_ENV = "PACMAN_LLM_MODEL"
FALLBACK_MODEL = "qwen3-coder:30b"


def default_model() -> str:
    return os.getenv(_MODEL_ENV) or FALLBACK_MODEL


DEFAULT_MODEL = default_model()

#: Pinned, never inherited. Unset, Ollama 0.32.15 picks 4k, 32k or 256k "based on
#: VRAM", which on this machine means 262,144 and a 45 GB resident model instead of
#: 19 GB. For a stateless rung the prompt is ~1.3k tokens and nothing needs more;
#: the window only becomes an experimental variable with `llm-st` (section 9.4.1).
DEFAULT_NUM_CTX = 8192
_NUM_CTX_ENV = "PACMAN_LLM_NUM_CTX"


def default_num_ctx() -> int:
    """Context window, pinned rather than inherited.

    **It bounds prompt plus generation together**, which is the trap: with the
    board prompt at ~3,100 tokens and the payload at ~310, a window of 8,192 leaves
    under 4,800 for thinking. `qwen3.6:35b-a3b` wants ~2,000 on a real board and
    came back *empty* at 8,192/2,000 - its reasoning cut off at 1,330 tokens - then
    answered correctly at 16,384/6,000. Raising the reply cap alone does not help if
    the window cannot hold the result.
    """
    raw = os.getenv(_NUM_CTX_ENV)
    return int(raw) if raw and raw.isdigit() else DEFAULT_NUM_CTX

#: Zero, so the same state gives the same answer. The eval's "a seed is a sample"
#: property is already weakened by realtime emulation; sampling on top of that
#: would add variance for nothing, since there is no evidence a varied Pac-Man
#: policy beats a fixed one.
DEFAULT_TEMPERATURE = 0.0

#: Hard cap on the reply, for a model that answers directly. One word is 2 tokens;
#: this leaves room for a stray newline or quote and stops a runaway generation
#: from costing real game time.
#:
#: **It is only safe for a model with no thinking mode**, which is why
#: :data:`FALLBACK_MODEL` is one. A reasoning model spends the budget on hidden
#: thinking and returns *empty* visible content, which the parser then records as an
#: unparseable reply - so a cap of 8 does not make a reasoning model fast, it makes
#: it silently fail every decision. Measured: `gpt-oss:120b` at 8 tokens returns ""
#: with its reasoning truncated mid-sentence, and answers normally at 120.
MAX_REPLY_TOKENS = 8

#: Enough room for a reasoning model to finish thinking and still emit an answer.
#: A ceiling, not a target - a direct model stops at EOS after one word and pays
#: nothing for the headroom. Applied automatically when the model reasons.
#:
#: **How much room is a property of the model, not a constant.** 400 was not enough
#: for `qwen3.6:35b-a3b`, which returned 18 of 20 replies *empty* at that cap and
#: all 20 correctly at 2,000; its median was 716 tokens of thinking, and
#: `gpt-oss:120b` used 505. 2,000 leaves headroom above both. Too small does not
#: make a reasoning model fast - it makes it fail silently, because the budget goes
#: on hidden thinking and the visible answer never arrives.
#:
#: ``PACMAN_LLM_REPLY_TOKENS`` overrides it.
REASONING_REPLY_TOKENS = 2000
_TOKENS_ENV = "PACMAN_LLM_REPLY_TOKENS"


def default_reply_tokens() -> int | None:
    """Explicit reply cap, or None to let the reasoning flag decide."""
    raw = os.getenv(_TOKENS_ENV)
    return int(raw) if raw and raw.isdigit() else None

#: Default for whether the model may think before answering. False because under
#: ``mechanism=realtime`` reasoning is not slowness but unplayability: a model that
#: deliberates takes 11-26 s a decision, which is 67-157 tiles of travel with no
#: input applied.
#:
#: **But it is what makes the board legible for some models.** `qwen3.6:35b-a3b`
#: scores 65% on the board probe with reasoning off and 100% with it on - same
#: weights, same board (AGENT-LADDER.md section 9.2). So this is a parameter, not a
#: constant: under a lockstep mechanism, where emulated time does not pass while the
#: model thinks, reasoning costs wall clock and nothing else.
#:
#: ``PACMAN_LLM_REASONING`` overrides it - "1"/"true"/"on" to enable, or a provider
#: value like "low"/"medium"/"high" for a model that grades its effort.
REASONING = False
_REASONING_ENV = "PACMAN_LLM_REASONING"
_GRADED = ("low", "medium", "high")


def default_reasoning() -> bool | str:
    raw = (os.getenv(_REASONING_ENV) or "").strip().lower()
    if not raw:
        return REASONING
    if raw in _GRADED:
        return raw
    return raw in ("1", "true", "yes", "on")

#: What the model is shown, decision-relevant fields first. Measured at ~45 tokens
#: against ~152 for the fuller view this replaced, which cut the per-decision
#: latency from 121 ms to 84 ms - and latency is missed turns, so the payload is a
#: play-quality knob and not merely a cost one.
#:
#: The marginal cost is ~0.33 ms per token above a ~49 ms floor of request overhead
#: and generation, so trimming further could win at most ~15 ms. This is close to
#: the useful limit.
#:
#: **Only two kinds of field were removed: ones constant at every call site, and
#: ones the model cannot act on.** Nothing derived was added. Keeping that line
#: matters, because adding hints - distances, danger scores - would improve play for
#: a different reason and confound "faster" with "better informed", which is a
#: separate experiment.
#:
#: Removed as constant here: ``in_play`` and ``mode`` (the guard in
#: :meth:`LlmStatelessAgent.decide` means play is always in progress),
#: ``at_decision_point`` (the DECISION_POINT trigger means it is always true) and
#: ``frame`` (a counter means nothing to an agent with no memory).
#:
#: Removed as unactionable: ``score`` and ``pixel``; ``open_directions``, which adds
#: only "you could reverse" over ``legal`` and the prompt already explains why
#: reversal is withheld; ghost ``name``, since the model is told nothing about
#: per-ghost behaviour it could use; and the ``fruit`` object, which is derived
#: purely from ``level`` - ``GameView.fruit`` notes Pac-Man keeps no current-fruit
#: byte - so ``level`` carries it losslessly and more cheaply.
#:
#: The dot *set* was never included: 240 coordinate pairs cost ~715 tokens, more
#: than everything else combined, and ``dots_left`` carries what a decision needs.
MODEL_FIELDS = (
    "tile", "heading", "legal", "ghosts",
    "frightened", "flashing", "dots_left", "level", "lives",
)

#: The board glyphs. **The legend is chosen to avoid fighting the model's priors,
#: which an earlier version did.**
#:
#: That version used ``.`` for an uneaten dot and a space for cleared floor. In
#: roguelike convention - which is most of what a model has read - ``.`` *is* empty
#: floor and ``#`` is wall, so the one glyph the model has the strongest prior about
#: meant the opposite of what the prompt said. Measured: with that legend the model
#: followed the dots 30% of the time against a 50% chance baseline, and its answers
#: changed markedly when the board was added, so it was reading the board and
#: misreading it rather than ignoring it.
#:
#: So ``-`` is cleared floor and ``.`` is a dot. Now "nothing here" has its own
#: glyph, and ``.`` is unambiguously *a thing* because ``-`` is unambiguously not.
#: Spaces are avoided entirely: trailing whitespace is easy to strip by accident and
#: runs of it tokenise unpredictably.
WALL = "#"
FLOOR = "-"
DOT = "."
ENERGIZER = "O"
PACMAN = "P"
#: Ghosts carry their danger in the glyph rather than only in a flag, so the board
#: alone says what is safe to touch. Frightened state is global in Pac-Man, so all
#: ghosts on the playfield share a glyph.
GHOST_LETHAL = "G"
GHOST_EDIBLE = "B"
GHOST_FLASHING = "W"


def board_render(view: GameView) -> str:
    """The whole 28x32 board as ASCII, in the screen-aligned frame.

    One character per tile, rows top to bottom, columns left to right, so a row
    index and column index in the text are the same ``[column, row]`` the JSON
    header uses. **No rows are trimmed even though the top two and bottom one are
    solid wall**, because dropping them would shift every row index and silently
    break that correspondence - which is the only thing making the picture and the
    coordinates talk about the same board.
    """
    pac = view.tile
    ghost_glyph = (
        GHOST_FLASHING if view.frightened and view.frightened_flashing
        else GHOST_EDIBLE if view.frightened
        else GHOST_LETHAL
    )
    ghosts = {g.tile for g in view.ghosts if g.on_playfield}
    dots = view.dots or frozenset()
    energizers = view.energizers or frozenset()

    rows = []
    for row in range(vram.FIELD_ROWS):
        line = []
        for column in range(vram.FIELD_COLS):
            # The text is screen-aligned, so walk it left to right and flip back to
            # raw coordinates to ask the maze and the dot set about each tile.
            raw = (FLIP_COLUMN - column, row)
            if raw == pac:
                line.append(PACMAN)
            elif raw in ghosts:
                line.append(ghost_glyph)
            elif raw in energizers:
                line.append(ENERGIZER)
            elif raw in dots:
                line.append(DOT)
            elif maze.is_open(*raw):
                line.append(FLOOR)
            else:
                line.append(WALL)
        rows.append("".join(line))
    return "\n".join(rows)


#: Matches the first instruction word anywhere in a reply, so "DOWN." and
#: "I would go LEFT" both parse. A reply needing this is still *recorded* as
#: untidy via :attr:`LlmStatelessAgent.untidy_replies` - the prompt asks for one
#: bare word and how often that is obeyed is worth knowing.
_WORD = re.compile(
    r"\b(UP|DOWN|LEFT|RIGHT|HOLD|RELEASE)\b", re.IGNORECASE
)

#: Overridable so an installed copy, or a test, can point elsewhere.
_PROMPT_ENV = "PACMAN_LLM_PROMPT"
_PROMPTS = Path(__file__).resolve().parents[3] / "prompts"

#: Mechanics only - what the game is and how it responds, then it stops.
MECHANICS_PROMPT = _PROMPTS / "llm-stateless.md"

#: The same file with strategy appended: ghost avoidance, hunting while blue,
#: disengaging on the flash, heading where the dots are. Deliberately a *second*
#: prompt rather than an edit to the first, so the pair is an A/B: does a model
#: derive Pac-Man strategy from the rules, or does it have to be told?
#:
#: Nearly free, which is what makes the experiment cheap. The system prompt is
#: identical on every call and so is a prefix-cache hit - measured at ~8 ms against
#: the ~109 ms a decision costs - so tripling its length barely touches latency.
#: Only the state payload is re-evaluated each time (see :data:`MODEL_FIELDS`).
STRATEGY_PROMPT = _PROMPTS / "llm-stateless-strategy.md"

#: Strategy, plus `ghost-aware`'s actual decision procedure written out as an
#: algorithm: the distance-to-food cost, the 12-per-step danger penalty inside a
#: radius of 4, the flat 500 for a ghost on the destination, and the chase branch
#: while frightened. Deliberate distillation - it asks whether a model can *execute*
#: a described algorithm, which is a different question from whether it can devise
#: one, and §9.2 says so rather than letting the two blur.
#:
#: **Needs the board to be actionable.** Every step is phrased in steps-away through
#: the maze, and the JSON payload carries only `dots_left`, a scalar. Paired with a
#: prompt that does not document the board render, the procedure describes
#: measurements the model cannot take.
STRATEGY2_PROMPT = _PROMPTS / "llm-stateless-strategy2.md"

#: The runnable combination: mechanics, strategy, the board legend, and
#: `ghost-aware`'s procedure written out with two worked examples - one invented,
#: one computed from a real frame where the danger penalty flips the choice.
#:
#: This exists because `STRATEGY2_PROMPT` describes measurements it does not supply.
#: Every step of the procedure is phrased in steps-away through the maze, and the
#: JSON payload carries only `dots_left`, a scalar - so the procedure is only
#: actionable paired with a documented board.
#:
#: **Verified at 4,249 tokens by the API's own counter**, which clears Anthropic's
#: 4,096 minimum by 153. That margin is thin and the estimate used elsewhere in this
#: file (chars/3.5) reads 183 tokens *high* on prose, so shortening this prompt can
#: silently drop it below the threshold and cost the 5.6x caching speedup. Measure,
#: do not estimate.
PROCEDURE_PROMPT = _PROMPTS / "llm-stateless-board-procedure.md"

#: Strategy, plus a documented legend for the full-board render. Pairs with
#: ``send_board=True``; the two must travel together, since a board the prompt does
#: not explain is worse than no board at all (see :data:`FLOOR`).
BOARD_PROMPT = _PROMPTS / "llm-stateless-board.md"


def prompt_path(default: Path = MECHANICS_PROMPT) -> Path:
    """``default``, unless ``PACMAN_LLM_PROMPT`` overrides it."""
    override = os.getenv(_PROMPT_ENV)
    return Path(override) if override else default


def load_prompt(default: Path = MECHANICS_PROMPT) -> str:
    """The whole file, verbatim.

    Loud on failure on purpose: a missing prompt silently replaced by a default
    would be a policy change nobody could see in a diff.
    """
    path = prompt_path(default)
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
    """The JSON the model is shown: flipped, lean, and ordered like the prompt.

    Read from the view directly rather than through :meth:`GameView.to_dict`, which
    would serialise the 240-tile dot set on every decision only for this to discard
    it. The keys here are the prompt's schema, so the two must change together -
    :mod:`tests.test_llm_stateless` asserts the pairing.

    Ghosts are **filtered to the playfield** rather than flagged. A ghost inside the
    house cannot reach Pac-Man, so an ``on_playfield: false`` entry is a coordinate
    the model must learn to ignore; omitting it is both cheaper and harder to
    misread. The count of ghosts is not information a direction choice needs.
    """
    return {
        "tile": flip_tile(view.tile),
        "heading": view.heading.value,
        "legal": [d.value for d in view.legal_moves],
        "ghosts": [flip_tile(g.tile) for g in view.ghosts if g.on_playfield],
        "frightened": view.frightened,
        "flashing": view.frightened_flashing,
        "dots_left": view.dots_left,
        "level": view.level,
        "lives": view.lives,
    }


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
        model: str | None = None,
        num_ctx: int | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        base_url: str | None = None,
        chat=None,
        system_prompt: str | None = None,
        prompt_file: Path = MECHANICS_PROMPT,
        name: str = "llm-stateless",
        send_board: bool = False,
        reasoning: bool | str | None = None,
    ) -> None:
        self.name = name
        model = model or default_model()
        num_ctx = default_num_ctx() if num_ctx is None else num_ctx
        #: Whether to append :func:`board_render`. Off for the rungs whose prompts
        #: do not document it - an undocumented board is measurably worse than none,
        #: because the model reads it and cannot interpret it.
        self.send_board = send_board
        self.seed = seed
        self.model = model
        self.prompt_file = prompt_file
        self.system_prompt = (
            system_prompt if system_prompt is not None else load_prompt(prompt_file)
        )

        #: Decisions the model was actually asked for.
        self.calls = 0
        #: Replies carrying more than the one bare word the prompt asks for.
        self.untidy_replies = 0
        #: Replies with no instruction word in them at all.
        self.unparseable = 0
        #: Replies with no visible content whatsoever - the reasoning-budget trap.
        self.empty_replies = 0
        #: Unparseable replies that filled the token cap, which means thinking
        #: leaked into the answer and was truncated. A distinct failure from a
        #: model that answered something short and unusable.
        self.truncated_replies = 0
        #: Replies naming a direction that is not in ``legal_moves``. Counted, not
        #: refused: holding into a wall is how pre-turning works, so the spec does
        #: not set ``strict_moves``. The rate is a quality signal.
        self.off_menu = 0
        #: Exceptions from the model call - Ollama not running, a timeout, a model
        #: that is not pulled. Surfaced to the runner, counted here.
        self.errors = 0

        #: Whether this agent lets the model think. Recorded so a game summary says
        #: which configuration produced it - the same model scores 65% or 100% on
        #: the board depending only on this.
        self.reasoning = default_reasoning() if reasoning is None else reasoning
        self.reply_tokens = self._reply_budget(self.reasoning)
        self.num_ctx = num_ctx
        #: Whether to mark the system prompt cacheable. Only Anthropic, and only
        #: when the prompt actually clears the minimum - below it the request is
        #: identical in effect but the markup is noise.
        self.cache_prompt = (
            self.is_anthropic(model)
            and len(self.system_prompt) / 3.5 >= self.ANTHROPIC_CACHE_MINIMUM_TOKENS
        )
        self._chat = chat if chat is not None else self._build_chat(
            model, num_ctx, temperature, base_url, self.reasoning
        )
        #: Whether the sampling temperature we asked for actually took. False means
        #: the model refused it and runs at its default, so the same seed will not
        #: replay and scores carry extra variance.
        self.deterministic = getattr(self._chat, "temperature", temperature) == temperature
        if not self.deterministic:
            # Loud, because a non-replayable run invalidates the eval's core
            # assumption and would otherwise be invisible in the summary.
            print(
                f"  note: {model} refused temperature={temperature}; running at its "
                f"default, so this game cannot be replayed from its seed"
            )

    @staticmethod
    def _reply_budget(reasoning) -> int:
        """Tokens to allow for one reply.

        A reasoning model needs room for thinking it does not show; starve it and
        the visible answer never arrives. See :data:`MAX_REPLY_TOKENS`.
        """
        # An explicit override wins **regardless of the reasoning flag**. It used to
        # apply only when reasoning was on, which silently ignored the setting for a
        # model that reasons without being asked to: `claude-haiku-4-5` answers in 4
        # tokens sometimes and ~220 others, from the same prompt, and a cap of 8
        # truncated the latter into unparseable prose. The cap is a property of how
        # verbose the model is, not of whether we asked it to think.
        override = default_reply_tokens()
        if override is not None:
            return override
        return MAX_REPLY_TOKENS if reasoning is False else REASONING_REPLY_TOKENS

    #: Models whose name starts with this go to Anthropic rather than Ollama.
    ANTHROPIC_PREFIX = "claude"

    @classmethod
    def is_anthropic(cls, model: str) -> bool:
        return model.startswith(cls.ANTHROPIC_PREFIX)

    #: Anthropic declines to cache a prompt below this, **silently** - no error, the
    #: cache counters just stay zero. Measured on `claude-haiku-4-5`: 3,646 tokens
    #: not cached, 4,196 cached. So a prompt under it pays full price on every call
    #: for content that never changes.
    #:
    #: This is why the board prompt carries worked examples. At 2,986 tokens it sat
    #: ~1,100 short and could not be cached at all; past 4,096 the system prompt -
    #: 97% of the input - drops from $1.00/Mtok to $0.10. A longer prompt is
    #: genuinely cheaper, which is not obvious and is worth not re-deriving.
    ANTHROPIC_CACHE_MINIMUM_TOKENS = 4096

    @staticmethod
    def _build_chat(model: str, num_ctx: int, temperature: float, base_url,
                    reasoning=None):
        """Imported lazily so the rest of the ladder needs no LangChain installed.

        ``ChatOllama`` is what ``init_chat_model("ollama:...")`` resolves to; it is
        constructed directly because the options that matter here - ``num_ctx``,
        ``num_predict``, ``reasoning`` - are explicit on it rather than passed
        through a string. Swapping provider later is a change to this one method.
        """
        if reasoning is None:
            reasoning = default_reasoning()

        if LlmStatelessAgent.is_anthropic(model):
            # A hosted model: no num_ctx (the window is fixed), and the reply cap is
            # max_tokens. Retries matter here in a way they never did on loopback -
            # a game is ~112 calls over a network.
            from langchain_anthropic import ChatAnthropic

            kwargs = dict(
                model=model,
                max_tokens=LlmStatelessAgent._reply_budget(reasoning),
                max_retries=3,
            )
            # Some models reject a non-default temperature - measured on
            # `claude-sonnet-5-5`: "`temperature` is not supported at non-default
            # values". **The check happens when the request payload is built, inside
            # invoke, not in the constructor**, so it cannot be caught by wrapping
            # construction. An earlier version of this did exactly that: the client
            # built fine, every decide() then raised, the runner substituted HOLD on
            # each one, and Pac-Man held his opening direction into a wall and stood
            # there for the whole game. So the client is validated with one real
            # call, which is the only way to find out.
            #
            # Temperature is worth this trouble rather than simply omitting it:
            # temperature 0 is what makes a seed a sample for this project (§3.1).
            # Where a model refuses it, games are not replayable and scores carry
            # extra variance - a fact about the model, recorded in `deterministic`.
            from langchain_core.messages import HumanMessage

            try:
                client = ChatAnthropic(temperature=temperature, **kwargs)
                client.invoke([HumanMessage(content="ok")])
                return client
            except Exception as exc:
                if "temperature" not in str(exc):
                    raise
            return ChatAnthropic(**kwargs)

        from langchain_ollama import ChatOllama
        kwargs = dict(
            model=model,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=LlmStatelessAgent._reply_budget(reasoning),
            reasoning=reasoning,
        )
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOllama(**kwargs)

    def _messages(self, payload: str):
        """System prompt plus this decision's state.

        For Anthropic the system prompt is sent as a content block marked
        cacheable, because it is byte-identical on every call and is ~97% of the
        input. The payload stays outside the cached block, since it changes every
        time and a cache entry is only reused on an exact prefix match.
        """
        if self.cache_prompt:
            from langchain_core.messages import HumanMessage, SystemMessage

            return [
                SystemMessage(content=[{
                    "type": "text",
                    "text": self.system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }]),
                HumanMessage(content=payload),
            ]
        return [("system", self.system_prompt), ("human", payload)]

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
        if self.send_board:
            payload = f"{payload}\n{board_render(view)}"
        self.calls += 1
        try:
            reply = self._chat.invoke(self._messages(payload))
        except Exception:
            self.errors += 1
            raise

        text = getattr(reply, "content", reply)
        if not isinstance(text, str):
            text = str(text)
        if not text.strip():
            # A reasoning model that ran out of budget mid-thought sends empty
            # content. Say so, rather than reporting "unparseable reply ''" and
            # leaving the real cause - a token cap - to be guessed at.
            self.empty_replies += 1
            budget = self.reply_tokens
            return (
                f"empty reply from {self.model} (num_predict={budget}); a reasoning "
                f"model needs more room than a direct one"
            )

        instruction = parse_reply(text)
        if instruction is None:
            self.unparseable += 1
            # A reply with no instruction word in it has two very different
            # causes, and saying which saves a day of blaming the model.
            #
            # If it is long and runs right up to the token cap, this is almost
            # certainly thinking that leaked into the visible content and then got
            # truncated before the answer - `qwen3:4b` does exactly that with
            # reasoning nominally off, returning 8 tokens of deliberation and no
            # direction. That is a configuration fault, not a model that cannot
            # play, and it scored a spurious 0/20 before this message existed.
            #
            # If it is short, the model genuinely answered something unusable.
            if len(text) / 3.5 >= self.reply_tokens * 0.75:
                self.truncated_replies += 1
                return (
                    f"reply from {self.model} has no direction in it and fills the "
                    f"{self.reply_tokens}-token cap - thinking is probably leaking "
                    f"into the answer and being cut off: {text[:80]!r}"
                )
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
