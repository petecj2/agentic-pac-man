"""`haiku-planner`: the two-loop planner with a text model choosing the goals.

Why this exists
---------------
Over 100 games per arm on identical seeds, `code-planner` beat `jev-planner` by
**+1,071 points [+418, +1,725]** - a hand-written ranking over the same goals, the
same measured facts and the same executor outscored the model, and the two agents
differ by one function. That result cannot distinguish two very different
explanations:

1. **Jev specifically** chose badly - one model, one prompt, one shape of output.
2. **Goal selection on this board is simply arithmetic**, and any model will lose to
   it, because every judgement asked for is a function of facts the harness measures
   exactly.

This rung is the second data point. It is the same agent with Haiku 4.5 in the Goal
Loop instead, so `jev-planner` stands for typed-decision models and this stands for
ordinary text models. Only `_choose` and `__init__` are overridden, which a test
enforces: candidates, facts, triggers, the latch, the staleness guards and the whole
Tactical Loop are inherited, so a difference in play is a difference in the model.

What was ported from the earlier measurements, and why each matters
------------------------------------------------------------------
**Typed output, not prose.** Jev returns an enumerated choice. If this rung parsed
prose it would confound "text model vs typed-decision model" with "parsing vs typed
output", and the comparison would be worthless. So the goal arrives through a forced
tool call whose `goal` property is an **enum built per request from the goals actually
on offer** - an illegal answer is impossible, exactly as Jev's `criteria` made it.

**The system prompt is padded over 4,096 tokens on purpose.** Anthropic declines to
cache below that, *silently* - no error, the counters just stay zero - and a prompt
that sat under the line in this project ran at 3.1 s instead of 558 ms. Caching is a
**5.6x latency** fix here as well as 3.6x on cost, so it is the difference between
this rung being playable and not. :func:`build_system` therefore folds in the
unfilled criteria templates and the board legend, which are stable, and
:meth:`cache_report` exists so the engagement is *checked* rather than assumed.

**The stable and varying halves are separated.** A cache entry is only reused on an
exact prefix match, so the system block holds the instructions, the goal-kind
templates and the legend; the per-call state and the filled criteria go in the user
message. Nothing per-call may leak into the system block or caching stops working
and nothing says so.

**Output budget is generous.** A tiny `max_tokens` is how five different local
configurations looked incapable when they were merely starved, and a truncated reply
needs its own diagnostic rather than being read as a bad answer.

What this rung is expected to cost
----------------------------------
Haiku measured **558 ms** on a cached board prompt against Jev's 179 ms. That is
~34 frames of plan lag instead of ~20, well inside the 150-frame staleness guard, so
the architecture should absorb it - that claim is the point of the experiment rather
than an assumption. One consequence is not obvious: **only one request is in flight
at a time**, so a slower model makes *fewer* plans per game, because triggers that
fire while a request is outstanding are skipped. Since commitment has helped
everywhere else in this project, that could cut either way.
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import config as _config  # noqa: F401  (side effect: loads .env)
from ..game.state import GameView
from .jev import jev_state
from .jev_planner import Goal, JevPlannerAgent, load_planner

#: Haiku 4.5. Pinned: a silent model upgrade would invalidate the comparison.
MODEL = "claude-haiku-4-5-20251001"

#: Anthropic declines to cache a prompt below this, and says nothing about it.
CACHE_MINIMUM_TOKENS = 4096

#: Dollars per million tokens, from the model's listed pricing. Cache reads are the
#: reason this rung is affordable: the system block is most of the input.
PRICE_PER_MTOK = {
    "input": 1.00,
    "output": 5.00,
    "cache_write": 1.25,
    "cache_read": 0.10,
}

#: Enough for a goal name, a confidence and a short reason. Deliberately not tight:
#: a starved budget is how five local configurations looked incapable when they were
#: only truncated.
MAX_OUTPUT_TOKENS = 256

#: Seconds for one plan request. Measured calls run ~558 ms; the executor never waits
#: on this, so the only cost of a slow reply is a staler plan.
REQUEST_TIMEOUT_S = 8.0

#: The tool the model must call.
TOOL_NAME = "choose_plan"


def all_goal_names() -> list[str]:
    """Every goal name the agent can ever offer, which is a fixed set of eleven.

    The enum has to be **stable across calls**, and that is not a stylistic choice.
    Anthropic builds its cache prefix as tools, then system, then messages - so a tool
    schema that changes invalidates the cached system block behind it. Enumerating
    only the goals currently on offer did exactly that: measured, two calls with the
    same eight goals cached, and every call with nine did not, which cost roughly a
    second each.

    So the enum is the whole universe and the *offered* subset is named in the user
    message instead. The model can therefore name a goal that is not on offer, where
    Jev structurally could not - `unmatched_answers` counts how often it does, so the
    size of that difference is measured rather than assumed.
    """
    from ..game import maze

    from .jev_planner import REGIONS, SCREEN_REGION
    from .llm_stateless import flip_tile

    names = [f"clear_{SCREEN_REGION[r]}" for r in REGIONS]
    names += [
        f"energizer_{flip_tile(t)[0]}_{flip_tile(t)[1]}"
        for t in sorted(maze.ENERGIZER_TILES)
    ]
    return sorted(names) + ["finish_level", "hunt", "escape"]

#: Stable Pac-Man domain knowledge. This is in the *system* block for two reasons:
#: it never changes, and the cached prefix has to clear 4,096 tokens on its own - see
#: :data:`CACHE_MINIMUM_TOKENS`. It is also the kind of context a typed-decision model
#: receives implicitly through its criteria and a text model does not.
GAME = """\
Scoring. A dot is 10 and an energizer 50. Eating frightened ghosts within one window
pays 200, then 400, then 800, then 1,600 - so a single window worked properly is worth
3,000, which is more than every dot in the bottom half of the board. Fruit is 100 at
level 1. A bonus life arrives at 10,000 points, which needs the first board cleared and
real progress into the second.

Clearing the board. Eating the last dot restarts the maze full, with all four
energizers back. That is worth more than any plan on the current board, and it is the
only way the game goes on indefinitely. Nothing else resets.

The ghost house. Ghosts do not all start on the playfield. At level 1 blinky and pinky
leave almost immediately, inky leaves after about 30 dots are eaten and clyde after
about 60. A ghost in the house cannot be eaten and cannot chase, so it is absent from
`ghost_distance` entirely - a board with two ghosts caged looks identical to an empty
one unless you read `ghosts_housed`.

Frightened windows shrink. At level 1 an energizer frightens the ghosts for about six
seconds; by level 5 it is barely two, and later levels have none at all. `flashing`
means the window is ending and the ghosts are about to be lethal again - a ghost that
stops being edible beside Pac-Man kills him, so a flashing ghost is a threat, not a
target.

Ghosts speed up with the level and never slow down, except in the side tunnels, where
they move at reduced speed and Pac-Man does not. That makes the tunnel row the one
place on the board where Pac-Man is reliably faster than his pursuers, which is why
`escape` aims there.

Ghosts follow. Occupancy figures measured from past games describe where ghosts were
under a policy that avoided them; the moment Pac-Man commits to a region, ghosts come
to it. `ghosts_if_committed` is the honest number and should be read as a floor rather
than a forecast.

Pac-Man cannot reverse. A direction can only be changed at a junction or a corner, so
entering a corridor commits to traversing it. A plan that looks safe at its entrance
can be fatal if a ghost is behind, because there is no turning round.\
"""

LEGEND = """\
The `board` field is the maze as 32 lines of 28 characters, in the same
screen-aligned frame as every tile coordinate you are given:

  `#` wall          `.` uneaten dot      `-` cleared floor
  `O` uneaten energizer                  `P` Pac-Man
  `G` lethal ghost  `B` edible ghost     `W` flashing ghost (lethal again shortly)

Row 0 is the top of the picture and column 0 is its left edge. The game's own
memory is rotated 90 degrees and column-major; everything here has already been
translated, so the labels, the coordinates and the picture agree with each other.
Do not re-derive distances from the coordinates - breadth-first distances through
the maze are given to you, and straight-line coordinate arithmetic is wrong in a
maze. Two tiles 6 apart in column number were measured 17 steps apart.\
"""

ANSWER = f"""\
Answer by calling the `{TOOL_NAME}` tool exactly once. Its `goal` argument must be
one of the goal names offered in this request and nothing else - the list changes
every time, because a cleared region or an eaten energizer stops being an option and
hunting only exists while ghosts are edible. Give `confidence` as your own estimate
between 0 and 1 of whether this is the right plan.

Do not write any prose outside the tool call.\
"""


#: Worked goal choices. These are not filler to clear the cache floor, though they do
#: clear it: the measured precedent in this project is that adding four worked
#: examples to a Haiku prompt made it both cheaper and faster *and* improved play,
#: because it crossed the 4,096-token caching threshold at the same time. Each one
#: below encodes a conclusion that cost a ten-game run to find.
WORKED_EXAMPLES = """\
### 1. The opening board, nothing loose yet

`ghosts_loose: 0`, `ghosts_housed: 4`, and the quadrant Pac-Man is standing in holds
a quarter of the dots at distance 0. **Choose that quadrant.** Do not take an
energizer: `ghost_distance: -1` means no lethal ghost is on the playfield at all,
which is the *least* urgent moment to spend one of four, and a pellet eaten while
ghosts are still in the house turns one ghost edible instead of four.

### 2. A quadrant that is busy but holds most of the board

`clear_top-left` reads `share_of_remaining_dots: 55%` with `ghosts_if_committed:
70%`, while the bottom quadrant Pac-Man is in has 12% of the dots left at 15%
occupancy. **Choose the top quadrant.** Refusing a busy half of the board is locally
correct and loses the level: those dots have to be eaten eventually, and eating them
with three lives and an unspent energizer in hand is cheaper than eating them last.
Measured, an agent that always took the safe quadrant chose the top two for 1.7% of
its decisions and never once finished a board.

### 3. Something is closing and a pellet is near

`ghosts_threatening: ["blinky", "pinky"]`, nearest lethal ghost 4 steps, an energizer
7 steps away with `ghosts_loose: 4`, `ghosts_housed: 0`. **Take the energizer.** This
is the move that converts a threat worth minus one life into 200, 400, 800 and 1,600
points. Escaping instead keeps the life and scores nothing.

### 4. Frightened, with one ghost catchable and one not

`frightened: true`, `flashing: false`, `prey_distances: [5, 21]`, window opened 90
frames ago. **Hunt.** A ghost at 5 steps is reachable well inside the window; the one
at 21 is not, and chasing it would spend the whole window for nothing. If `flashing`
were true, do not hunt at all - a ghost that stops being edible beside Pac-Man kills
him.

### 5. The last scattered dots

38 dots left, spread 11/10/9/8 across the four quadrants, so no quadrant clears the
4-dot floor as a sensible unit of work. **Choose `finish_level`.** It is the only plan
with no quadrant floor, so it is the only one that will chase stragglers instead of
writing them off, and a cleared board restarts full - which is worth more than any
single plan on this one.

### 6. Cornered with nothing to convert

`ghosts_threatening: ["blinky"]` at 2 steps, every energizer more than 20 steps away,
and the nearest dots lie the same way blinky is coming from. **Choose `escape`.** It
heads for the tunnel row where ghosts move slowly and Pac-Man does not, and it ends by
itself once the gap reopens. Dots keep; a life does not. But do not choose it when
nothing is near or gaining - running from nothing scores nothing, and it was the least
productive plan in every game measured.

### 7. A long way to a pellet across a busy half

An energizer 26 steps away whose `route_danger` is 2 and whose `route_crosses` includes
the quadrant where most deaths happen. **Do not choose it.** `distance` describes the
destination and `route_danger` describes the journey; eight deaths in thirty happened
in transit to a far pellet. Judge the trip.\
"""

#: How the facts relate to each other. Stated once, because the same mistakes recur:
#: reading a destination as if it were a journey, reading -1 as "very close", and
#: treating an occupancy prior as a forecast rather than a floor.
WEIGHING = """\
Roughly in order of how much they decide:

1. **Is anything about to kill him?** `ghosts_threatening` lists ghosts that are near
   *or* gaining - both halves matter, because a ghost holding station three steps
   behind is as dangerous as one closing. An empty list means nothing is hunting him,
   however many ghosts are on the board.
2. **Is there a window open or purchasable?** An open window is worth more than any
   corridor of dots. A purchasable one is worth it only when ghosts are loose and
   something is threatening.
3. **Where is the food, as a share of what is left?** `share_of_remaining_dots` is the
   counterweight to occupancy. A quadrant with most of the board in it has to be
   entered at some point.
4. **How dangerous is getting there?** `distance` is the destination;
   `route_danger` and `route_crosses` are the journey. A value of -1 for any ghost
   distance means no lethal ghost is on the playfield - the safest case, not the
   nearest.
5. **Is the plan worth several seconds?** A goal is held until it is achieved or stops
   making sense, so prefer something worth committing to over the best next step.
   Changing plans every junction wastes the travelling already done.\
"""


def build_system(doc: dict) -> str:
    """The stable half of the prompt: identical on every call, so it caches.

    Holds the instructions, the *unfilled* goal-kind templates - which describe what
    each kind of plan means and when it applies - and the board legend. Nothing
    per-call may appear here: a cache entry is reused only on an exact prefix match,
    so one varying byte silently costs the 5.6x latency saving.
    """
    parts = ["You are choosing Pac-Man's next tactical goal.", ""]
    for key, value in doc["instructions"].items():
        parts.append(f"## {key.replace('_', ' ')}")
        parts.append(value if isinstance(value, str) else json.dumps(value, indent=2))
        parts.append("")
    parts.append("## the goals that can be offered")
    parts.append(
        "Each request offers some subset of these, with the braces filled in from "
        "exact measurements. `what` is the plan, `when` is the case for it, "
        "`not_for` is the case against."
    )
    for kind, template in doc["criteria_templates"].items():
        parts.append(f"\n### {kind}")
        for field, text in template.items():
            parts.append(f"- **{field}**: {text}")
    parts += ["", "## the game", GAME]
    parts += ["", "## weighing the facts", WEIGHING]
    parts += ["", "## worked choices", WORKED_EXAMPLES]
    parts += ["", "## the board", LEGEND, "", "## answering", ANSWER]
    return "\n".join(parts)


def build_payload(state: dict, goals: list[Goal], doc: dict) -> str:
    """The varying half: this decision's state and the goals actually on offer."""
    templates = doc["criteria_templates"]
    offered = {}
    for goal in goals:
        template = templates[goal.kind]
        offered[goal.name] = {
            "facts": goal.facts,
            **{k: v.format(**goal.facts) for k, v in template.items()},
        }
    board = state.pop("board", "")
    lines = [json.dumps(state, separators=(",", ":")), board, "", "GOALS ON OFFER:"]
    for name, body in offered.items():
        lines.append(f"\n{name}:")
        for key, value in body.items():
            lines.append(f"  {key}: {value if not isinstance(value, dict) else json.dumps(value)}")
    return "\n".join(lines)


def plan_tool(explain: bool) -> dict:
    """The tool schema. Byte-identical on every call, so the cache prefix survives.

    An enum rather than a free string, so the answer is a typed choice from a known
    set rather than prose to be parsed - which is what keeps this comparison about
    judgement and not about output handling. See :func:`all_goal_names` for why the
    enum is the full universe rather than the goals on offer.
    """
    properties: dict = {
        "goal": {
            "type": "string",
            "enum": all_goal_names(),
            "description": (
                "The plan to commit to. Must be one of the goals listed as on offer "
                "in this request; the others exist in this list but are unavailable."
            ),
        },
        "confidence": {
            "type": "number",
            "description": "0 to 1: how sure you are this is the right plan.",
        },
    }
    required = ["goal", "confidence"]
    if explain:
        properties["because"] = {
            "type": "string",
            "description": "One short clause. For diagnosis only.",
        }
        required.append("because")
    return {
        "name": TOOL_NAME,
        "description": "Commit Pac-Man to one tactical goal.",
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


def match_goal(answer: str, goals: list[Goal]) -> Goal | None:
    """Resolve the model's answer to one of the offered goals, or None.

    The enum turns out to be **advisory, not enforced**: Haiku returned
    `clear_bot_left` for the enum value `clear_bot-left` and the API accepted it. One
    answer in five on the first probe was a near miss of that kind.

    Left alone that would measure the model's string formatting rather than its
    judgement, which is the one thing this comparison exists to isolate - the same
    reason the answer is a tool call and not prose. So separators and case are
    normalised before matching. Anything still unresolved is counted, not guessed at.
    """
    def key(name: str) -> str:
        return name.strip().lower().replace("_", "-").replace(" ", "-")

    wanted = key(answer)
    for goal in goals:
        if key(goal.name) == wanted:
            return goal
    return None


def price(usage: dict) -> float:
    """Dollars for one call, from the response's own token counts."""
    details = usage.get("input_token_details") or {}
    read = float(details.get("cache_read") or 0)
    write = float(details.get("cache_creation") or 0)
    plain = max(0.0, float(usage.get("input_tokens") or 0) - read - write)
    out = float(usage.get("output_tokens") or 0)
    return (
        plain * PRICE_PER_MTOK["input"]
        + read * PRICE_PER_MTOK["cache_read"]
        + write * PRICE_PER_MTOK["cache_write"]
        + out * PRICE_PER_MTOK["output"]
    ) / 1_000_000


class HaikuPlannerAgent(JevPlannerAgent):
    """The two-loop planner with Haiku 4.5 choosing the goals."""

    def __init__(
        self,
        seed: int = 1337,
        name: str = "haiku-planner",
        model: str = MODEL,
        chat=None,
        explain: bool = False,
        **kwargs,
    ) -> None:
        # The base class builds a Jev client it will never use here, so a null one
        # keeps construction from needing an OpenRouter key and makes a stray call
        # fail loudly instead of quietly reaching the wrong provider.
        class _NoJev:
            model = "none"

            def ask(self, state, questions):  # pragma: no cover - must never run
                raise AssertionError("haiku-planner must not call Jev")

        kwargs.setdefault("client", _NoJev())
        super().__init__(seed=seed, name=name, **kwargs)
        self.model = model
        #: Ask for a one-clause reason. Costs output tokens and latency, so it is off
        #: for measured runs and on while bringing the rung up.
        self.explain = explain
        self.system_prompt = build_system(self.doc)
        self._chat = chat if chat is not None else self._build_chat(model)
        # Bound once, so the tool schema is identical on every call and the cached
        # system block behind it is not invalidated.
        self._bound = self._chat.bind_tools(
            [plan_tool(self.explain)],
            tool_choice={"type": "tool", "name": TOOL_NAME},
        )
        #: Cache engagement, which must be *checked*: Anthropic declines to cache
        #: under 4,096 tokens and reports nothing when it does.
        self.cache_reads = 0
        self.cache_writes = 0
        self.uncached_calls = 0
        #: The last answer, for diagnosis during bring-up.
        self.last_answer: dict = {}
        #: Answers naming a goal that was not on offer. The price of a stable tool
        #: schema; near zero means the price was nothing.
        self.unmatched_answers = 0

    @staticmethod
    def _build_chat(model: str):
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,
            temperature=0,
            max_tokens=MAX_OUTPUT_TOKENS,
            timeout=REQUEST_TIMEOUT_S,
            max_retries=1,
        )

    def cache_report(self) -> dict:
        """Whether caching actually engaged. Zero reads after the first call means
        the system prompt is under the 4,096-token floor and the rung is paying 5.6x
        in latency for nothing."""
        return {
            "system_prompt_chars": len(self.system_prompt),
            "cache_reads": self.cache_reads,
            "cache_writes": self.cache_writes,
            "uncached_calls": self.uncached_calls,
            "unmatched_answers": self.unmatched_answers,
        }

    def stats(self) -> dict:
        """The base counters plus cache engagement and answer matching.

        Both of these have to reach the run summary rather than living on the object,
        because both fail *silently*: caching declines below the token floor with no
        error, and an unenforced enum accepts a near-miss name. A 100-game run that
        did not record them could not tell afterwards whether it had been paying
        several times over in latency.
        """
        return super().stats() | self.cache_report()

    def _choose(self, view: GameView, goals: list[Goal]) -> Goal:
        if len(goals) == 1:
            self.goal_kinds[goals[0].kind] += 1
            return goals[0]

        from langchain_core.messages import HumanMessage, SystemMessage

        payload = build_payload(jev_state(view), goals, self.doc)
        reply = self._bound.invoke([
            SystemMessage(content=[{
                "type": "text",
                "text": self.system_prompt,
                # The system block is most of the input and byte-identical every
                # call. Without this the rung runs at ~3.1 s instead of ~558 ms.
                "cache_control": {"type": "ephemeral"},
            }]),
            HumanMessage(content=payload),
        ])

        usage = getattr(reply, "usage_metadata", None) or {}
        self.cost += price(usage)
        details = usage.get("input_token_details") or {}
        if details.get("cache_read"):
            self.cache_reads += 1
        elif details.get("cache_creation"):
            self.cache_writes += 1
        else:
            self.uncached_calls += 1

        calls = getattr(reply, "tool_calls", None) or []
        answer = dict(calls[0].get("args") or {}) if calls else {}
        self.last_answer = answer
        self.confidence.append(float(answer.get("confidence") or 0.0))
        matched = match_goal(str(answer.get("goal") or ""), goals)
        if matched is not None:
            self.goal_kinds[matched.kind] += 1
            return matched
        # Either a goal that exists but is not on offer, or one that does not exist.
        # Counted rather than guessed at, because the enum is the full universe and
        # is not enforced anyway - see `all_goal_names` and `match_goal`.
        self.unmatched_answers += 1
        self.goal_kinds[goals[0].kind] += 1
        return goals[0]
