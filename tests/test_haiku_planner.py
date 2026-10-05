"""`haiku-planner` with the network stubbed.

Under test is only what differs from `jev-planner`: the prompt split, the tool schema,
answer matching, cost and cache accounting. Everything else is inherited and is
covered by `test_jev_planner.py` - which is the point of the rung, so the first test
here checks exactly that.
"""

from __future__ import annotations

import json

import pytest

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.base import Trigger
from agentic_pac_man.agents.haiku_planner import (
    CACHE_MINIMUM_TOKENS,
    MAX_OUTPUT_TOKENS,
    MODEL,
    PRICE_PER_MTOK,
    TOOL_NAME,
    HaikuPlannerAgent,
    all_goal_names,
    build_payload,
    build_system,
    match_goal,
    plan_tool,
    price,
)
from agentic_pac_man.agents.jev_planner import (
    REGIONS,
    SCREEN_REGION,
    Goal,
    JevPlannerAgent,
    load_planner,
)
from agentic_pac_man.game import maze
from agentic_pac_man.game.ghosts import Ghost
from agentic_pac_man.game.maze import Direction
from agentic_pac_man.game.memory_map import GameMode
from agentic_pac_man.game.state import GameView

ALL_DOTS = frozenset(maze.all_open_tiles()) - frozenset(maze.ENERGIZER_TILES)


def make_view(tile=(15, 24), dots=None, ghosts=(), frightened=False,
              heading=Direction.NONE, frame=1000):
    return GameView(
        frame=frame, heading=heading, pixel=(136, 196), tile=tile, score=0, lives=3,
        level=1, mode=GameMode.PLAYING,
        ghosts=tuple(Ghost(name=n, tile=t, pixel=(0, 0)) for n, t in ghosts),
        frightened=frightened, frightened_flashing=False,
        dots=ALL_DOTS if dots is None else frozenset(dots),
        energizers=frozenset(maze.ENERGIZER_TILES), raw={})


class FakeReply:
    def __init__(self, goal, confidence=0.8, usage=None):
        self.tool_calls = [{"name": TOOL_NAME,
                            "args": {"goal": goal, "confidence": confidence}}]
        self.usage_metadata = usage or {
            "input_tokens": 7000, "output_tokens": 20,
            "input_token_details": {"cache_read": 4400, "cache_creation": 0},
        }
        self.response_metadata = {}


class FakeChat:
    """Stands in for ChatAnthropic. Records how it was bound and invoked."""

    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.bound_with = []
        self.invocations = []

    def bind_tools(self, tools, tool_choice=None):
        self.bound_with.append((tools, tool_choice))
        return self

    def invoke(self, messages):
        self.invocations.append(messages)
        return self.replies.pop(0) if self.replies else FakeReply("hunt")


def agent(replies=None, **kw):
    chat = FakeChat(replies)
    kw.setdefault("occupancy", {})
    kw.setdefault("deaths", dict.fromkeys(REGIONS, 0))
    return HaikuPlannerAgent(chat=chat, **kw), chat


# -- it must differ from jev-planner by exactly the choice --------------------


def test_only_the_choice_is_overridden():
    """Candidates, facts, triggers, latch, staleness guards and the whole Tactical
    Loop must be inherited, or a difference in play is not a difference in model."""
    shared = {
        name for name in vars(HaikuPlannerAgent)
        if not name.startswith("__") and hasattr(JevPlannerAgent, name)
    }
    # `stats` is instrumentation, not behaviour: it adds the cache and answer-matching
    # counters to the summary and calls super() for everything else. Nothing it does
    # can change a move.
    assert shared <= {"_choose", "stats"}, f"haiku-planner also overrides {shared}"
    assert "_route" not in shared and "candidates" not in shared


def test_it_never_reaches_jev():
    a, _ = agent()
    with pytest.raises(AssertionError, match="must not call Jev"):
        a.client.ask({}, {})


def test_it_uses_the_same_question_document_as_jev():
    """Same instructions and same criteria templates, so the two rungs are shown the
    same reasoning and differ only in who reads it."""
    a, _ = agent()
    assert a.doc == load_planner()


# -- the cache floor, which is about the prefix and not the request -----------


def test_the_system_block_clears_the_cache_floor():
    """Anthropic declines to cache below 4,096 tokens *silently*, and the floor applies
    to the cached prefix rather than the request. A measured request of 7,321 input
    tokens still did not cache, because the system block alone was ~3,300."""
    system = build_system(load_planner())
    # Measured at 3.82 chars/token for this prose; the conservative end of that.
    assert len(system) / 4.0 >= CACHE_MINIMUM_TOKENS, (
        f"system block is {len(system)} chars, likely under the {CACHE_MINIMUM_TOKENS}"
        " token floor - caching will silently not happen"
    )


def test_the_system_block_holds_nothing_per_call():
    """A cache entry is reused only on an exact prefix match, so one varying byte
    costs the whole 5.6x latency saving and reports nothing."""
    doc = load_planner()
    assert build_system(doc) == build_system(doc)
    system = build_system(doc)
    for leak in ("dots_left", '"tile"', "GOALS ON OFFER"):
        assert leak not in system, f"{leak!r} varies per call and must not be cached"


def test_the_stable_half_explains_every_goal_kind():
    system = build_system(load_planner())
    for kind in load_planner()["criteria_templates"]:
        assert kind in system


def test_the_payload_carries_the_state_and_the_offered_goals():
    a, _ = agent()
    view = make_view()
    goals = a.candidates(view)
    from agentic_pac_man.agents.jev import jev_state
    payload = build_payload(jev_state(view), goals, a.doc)
    assert "GOALS ON OFFER" in payload
    for goal in goals:
        assert goal.name in payload
    assert "P" in payload, "the board goes in the varying half"


# -- the tool schema must be byte-identical every call -----------------------


def test_the_tool_schema_is_stable_across_goal_sets():
    """The bug this guards, measured: Anthropic's cache prefix is tools, then system,
    then messages. An enum of only the *offered* goals changed with the board, which
    invalidated the system block behind it - two calls with the same eight goals
    cached and every call with nine did not, costing about a second each."""
    assert plan_tool(False) == plan_tool(False)


def test_the_enum_is_the_whole_universe_of_goal_names():
    names = all_goal_names()
    assert len(names) == 11, names
    for region in REGIONS:
        assert f"clear_{SCREEN_REGION[region]}" in names
    assert {"finish_level", "hunt", "escape"} <= set(names)
    assert sum(1 for n in names if n.startswith("energizer_")) == 4


def test_every_offerable_goal_name_is_in_the_enum():
    """Otherwise the model is told to pick something it cannot name."""
    a, _ = agent()
    names = set(all_goal_names())
    for view in (make_view(), make_view(dots=sorted(ALL_DOTS)[:20]),
                 make_view(ghosts=(("blinky", (18, 24)),), frightened=True)):
        for goal in a.candidates(view):
            assert goal.name in names, goal.name


def test_the_tool_call_is_forced():
    """Prose would confound 'text model vs typed-decision model' with 'parsing vs
    typed output', which is the one thing this comparison must not do."""
    a, chat = agent([FakeReply("clear_bot-left")])
    a._choose(make_view(), a.candidates(make_view()))
    tools, choice = chat.bound_with[0]
    assert choice == {"type": "tool", "name": TOOL_NAME}
    assert tools[0]["input_schema"]["required"] == ["goal", "confidence"]


def test_the_schema_is_bound_once_not_per_call():
    a, chat = agent([FakeReply("hunt"), FakeReply("hunt")])
    view = make_view()
    a._choose(view, a.candidates(view))
    a._choose(view, a.candidates(view))
    assert len(chat.bound_with) == 1, "re-binding risks a differing schema"


# -- answer matching, because the enum is advisory ---------------------------


def test_an_exact_name_matches():
    goals = [Goal(kind="hunt", name="hunt", targets=frozenset(), facts={})]
    assert match_goal("hunt", goals) is goals[0]


@pytest.mark.parametrize("answer", [
    "clear_bot_left", "CLEAR_BOT-LEFT", " clear_bot-left ", "clear bot left",
])
def test_near_misses_are_normalised(answer):
    """Measured: Haiku returned `clear_bot_left` for the enum value `clear_bot-left`
    and the API accepted it - the enum is advisory, not enforced. One answer in five
    on the first probe. Left alone this would measure string formatting rather than
    judgement."""
    goals = [Goal(kind="clear_region", name="clear_bot-left",
                  targets=frozenset(), facts={})]
    assert match_goal(answer, goals) is goals[0]


def test_a_goal_that_is_not_on_offer_does_not_match():
    goals = [Goal(kind="hunt", name="hunt", targets=frozenset(), facts={})]
    assert match_goal("clear_top-left", goals) is None
    assert match_goal("", goals) is None


def test_an_unmatched_answer_is_counted_not_guessed_at():
    a, _ = agent([FakeReply("no_such_goal")])
    view = make_view()
    goals = a.candidates(view)
    chosen = a._choose(view, goals)
    assert a.unmatched_answers == 1
    assert chosen in goals, "must still return something playable"


def test_a_single_candidate_asks_nothing():
    a, chat = agent()
    only = [Goal(kind="hunt", name="hunt", targets=frozenset(), facts={})]
    assert a._choose(make_view(), only) is only[0]
    assert chat.invocations == []


# -- accounting --------------------------------------------------------------


def test_cost_comes_from_the_reported_token_counts():
    usage = {"input_tokens": 5000, "output_tokens": 100,
             "input_token_details": {"cache_read": 4000, "cache_creation": 0}}
    expected = (1000 * PRICE_PER_MTOK["input"]
                + 4000 * PRICE_PER_MTOK["cache_read"]
                + 100 * PRICE_PER_MTOK["output"]) / 1_000_000
    assert price(usage) == pytest.approx(expected)


def test_a_cache_read_is_cheaper_than_the_same_tokens_uncached():
    cached = {"input_tokens": 5000, "output_tokens": 10,
              "input_token_details": {"cache_read": 4400, "cache_creation": 0}}
    cold = {"input_tokens": 5000, "output_tokens": 10, "input_token_details": {}}
    assert price(cached) < price(cold) / 2


def test_cache_engagement_is_counted_so_it_can_be_checked():
    """Zero reads after the first call means the prefix is under the floor and the
    rung is paying several times over in latency for nothing - silently."""
    a, _ = agent([FakeReply("hunt"), FakeReply("hunt")])
    view = make_view()
    a._choose(view, a.candidates(view))
    a._choose(view, a.candidates(view))
    report = a.cache_report()
    assert report["cache_reads"] == 2
    assert report["uncached_calls"] == 0
    assert report["system_prompt_chars"] > 0


def test_an_uncached_call_is_counted_separately():
    a, _ = agent([FakeReply("hunt", usage={
        "input_tokens": 7000, "output_tokens": 20, "input_token_details": {}})])
    view = make_view()
    a._choose(view, a.candidates(view))
    assert a.cache_report()["uncached_calls"] == 1


def test_cache_and_matching_reach_the_run_summary():
    """Both fail silently - caching declines below the token floor with no error, and
    the enum accepts a near-miss name - so a long run that did not record them could
    not tell afterwards whether it had been paying several times over in latency."""
    a, _ = agent([FakeReply("hunt")])
    view = make_view()
    a._choose(view, a.candidates(view))
    out = a.stats()
    for key in ("cache_reads", "uncached_calls", "unmatched_answers",
                "system_prompt_chars", "plan_lag_frames", "cost_usd"):
        assert key in out, key
    json.dumps(out)


def test_confidence_is_recorded_per_plan():
    a, _ = agent([FakeReply("hunt", confidence=0.31)])
    view = make_view()
    a._choose(view, a.candidates(view))
    assert a.confidence == [pytest.approx(0.31)]


def test_the_output_budget_is_not_tight():
    """A starved budget is how five local configurations looked incapable when they
    were only truncated."""
    assert MAX_OUTPUT_TOKENS >= 64


def test_the_model_is_pinned():
    """A silent upgrade would invalidate the comparison with jev-planner."""
    assert MODEL.startswith("claude-haiku-4-5")


# -- registry ----------------------------------------------------------------


def test_registered_alongside_the_other_planners():
    spec = registry.get("haiku-planner")
    assert spec.runnable
    assert spec.trigger is Trigger.DECISION_POINT
    assert spec.requires == registry.get("jev-planner").requires
    assert spec.tier == registry.get("jev-planner").tier


def test_registry_creates_one_without_touching_the_network(monkeypatch):
    monkeypatch.setattr(
        "agentic_pac_man.agents.haiku_planner.HaikuPlannerAgent._build_chat",
        staticmethod(lambda model: FakeChat()))
    made = registry.create("haiku-planner", seed=7)
    assert made.name == "haiku-planner"
    assert made.seed == 7


def test_all_three_planners_coexist():
    for name in ("jev-planner", "code-planner", "haiku-planner"):
        assert registry.get(name).runnable


# -- the two rungs must be told the same things ------------------------------


def test_both_rungs_read_the_same_substance():
    """The confound this prevents: the domain knowledge, weighing order and worked
    choices were written for haiku-planner, to clear Anthropic's 4,096-token
    cache-prefix floor. Left in that module they would have given one model 1,754
    tokens of strategy the other never saw - and these two rungs exist only to
    compare models, so that would have made the comparison worthless."""
    doc = load_planner()
    for key in ("the_game", "weighing_the_facts", "worked_choices"):
        assert key in doc["instructions"], f"{key} must live in the shared document"
    system = build_system(doc)
    for key in doc["instructions"]:
        assert doc["instructions"][key] in system, f"haiku drops {key}"


def test_the_haiku_module_defines_no_strategy_of_its_own():
    """Only mechanics may be local: the board legend (Jev gets glyphs explained inside
    its criteria) and how to make a tool call (Jev's answer shape is structural)."""
    import agentic_pac_man.agents.haiku_planner as mod

    local = {
        name for name, value in vars(mod).items()
        if name.isupper() and isinstance(value, str) and len(value) > 400
    }
    assert local <= {"LEGEND", "ANSWER"}, f"strategy living outside the shared doc: {local}"


def test_the_shared_document_says_why_it_is_shared():
    doc = load_planner()
    assert "haiku-planner" in doc.get("_shared_note", "")
