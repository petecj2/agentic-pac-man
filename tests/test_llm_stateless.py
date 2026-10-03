"""`llm-stateless` without an emulator and without Ollama.

The model is replaced by a stub, so what is under test is everything around it:
the coordinate flip, the payload trimming, the reply parsing and the counters. The
flip is the part worth the most tests - it is the one mistake here that produces no
error, just worse play.
"""

from __future__ import annotations

import json

import pytest

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.base import Instruction, Trigger
from agentic_pac_man.agents.llm_stateless import (
    FLIP_COLUMN,
    MAX_REPLY_TOKENS,
    MECHANICS_PROMPT,
    MODEL_FIELDS,
    STRATEGY_PROMPT,
    LlmStatelessAgent,
    flip_tile,
    load_prompt,
    model_view,
    parse_reply,
    prompt_path,
)
from agentic_pac_man.game import maze, vram
from agentic_pac_man.game.ghosts import Ghost
from agentic_pac_man.game.maze import Direction
from agentic_pac_man.game.memory_map import GameMode
from agentic_pac_man.game.state import GameView

PROMPT = "SYSTEM PROMPT FOR TESTS"

#: An open tile with all four neighbours open, so a parametrised step always
#: exists. Asserted rather than assumed - the maze is frozen, but a silently
#: walled neighbour would make the flip tests vacuous.
FOUR_WAY = (6, 6)


class StubChat:
    """Stands in for ChatOllama. Records what it was asked, returns a script."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[list[tuple[str, str]]] = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        reply = self.replies.pop(0) if self.replies else "HOLD"
        if isinstance(reply, Exception):
            raise reply

        class Msg:
            content = reply

        return Msg()


def make_view(
    tile=(9, 24),
    heading=Direction.RIGHT,
    ghosts=((("blinky"), (14, 12), True),),
    mode=GameMode.PLAYING,
    frightened=False,
    flashing=False,
):
    ghost_objs = tuple(
        Ghost(name=name, tile=gt, pixel=(0, 0)) for name, gt, _ in ghosts
    )
    dots = frozenset(sorted(maze.all_open_tiles())[:200])
    return GameView(
        frame=1114,
        heading=heading,
        pixel=(136, 196),
        tile=tile,
        score=50,
        lives=3,
        level=1,
        mode=mode,
        ghosts=ghost_objs,
        frightened=frightened,
        frightened_flashing=flashing,
        dots=dots,
        energizers=frozenset(maze.ENERGIZER_TILES),
        raw={},
    )


def agent(replies=("DOWN",)):
    chat = StubChat(replies)
    return LlmStatelessAgent(chat=chat, system_prompt=PROMPT), chat


# -- the coordinate flip ------------------------------------------------------


def test_four_way_fixture_really_is_four_way():
    assert len(maze.open_directions(FOUR_WAY)) == 4


def test_flip_column_is_the_last_column():
    assert FLIP_COLUMN == vram.FIELD_COLS - 1 == 27


def test_flip_is_an_involution():
    for tile in [(0, 0), (9, 24), (27, 31), (14, 12)]:
        assert flip_tile(flip_tile(tile)) == list(tile)


def test_flip_passes_none_through():
    assert flip_tile(None) is None


@pytest.mark.parametrize(
    "direction",
    [Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT],
)
def test_flipped_frame_makes_directions_mean_what_they_say(direction):
    """The whole point of the flip.

    In raw coordinates LEFT *increases* the column. In the frame the model is
    shown, LEFT must decrease it and RIGHT increase it, with rows untouched -
    otherwise every spatial inference the model makes is mirrored.
    """
    tile = FOUR_WAY
    moved = maze.step(tile, direction)
    assert moved is not None, "FOUR_WAY should be open in every direction"

    before = flip_tile(tile)
    after = flip_tile(moved)
    d_col = after[0] - before[0]
    d_row = after[1] - before[1]

    expected = {
        Direction.UP: (0, -1),
        Direction.DOWN: (0, 1),
        Direction.LEFT: (-1, 0),
        Direction.RIGHT: (1, 0),
    }[direction]
    assert (d_col, d_row) == expected


def test_a_ghost_at_a_larger_shown_column_is_really_to_the_right():
    """The inference the model will actually make, checked end to end."""
    pac = FOUR_WAY
    right_of_pac = maze.step(pac, Direction.RIGHT)
    assert right_of_pac is not None
    view = make_view(tile=pac, ghosts=(("blinky", right_of_pac, True),))

    shown = model_view(view)
    assert shown["ghosts"][0][0] > shown["tile"][0]


# -- the payload --------------------------------------------------------------


def test_model_view_omits_the_dot_set_but_keeps_the_count():
    shown = model_view(make_view())
    assert "dots" not in shown
    assert "energizers" not in shown
    assert shown["dots_left"] == 200


@pytest.mark.parametrize(
    "field",
    # Constant at every call site, or unactionable. See MODEL_FIELDS for why each
    # one went; the point of the test is that none of them creep back in, because
    # every token in this payload costs game time.
    ["pixel", "frame", "in_play", "at_decision_point", "mode",
     "open_directions", "score", "fruit", "legal_moves"],
)
def test_model_view_omits_what_was_deliberately_cut(field):
    assert field not in model_view(make_view())


def test_model_view_is_exactly_the_declared_fields_in_order():
    assert list(model_view(make_view())) == list(MODEL_FIELDS)


def test_the_payload_stays_small():
    """~43 tokens. Latency is missed turns, so this is a play-quality budget.

    Generous bound: the measured payload is ~150 chars and the fuller view it
    replaced was ~531, which cost 37 ms more per decision.
    """
    payload = json.dumps(model_view(make_view()), separators=(",", ":"))
    assert len(payload) < 300, payload


def test_model_view_flips_pacman_and_every_ghost():
    view = make_view(tile=(9, 24), ghosts=(("blinky", (14, 12), True),))
    shown = model_view(view)
    assert shown["tile"] == [27 - 9, 24]
    assert shown["ghosts"] == [[27 - 14, 12]]


def test_ghosts_are_bare_tiles_with_no_names_or_flags():
    shown = model_view(make_view(ghosts=(("blinky", (14, 12), True),)))
    assert shown["ghosts"] == [[13, 12]]


def test_housed_ghosts_are_omitted_rather_than_flagged():
    """A ghost in the house cannot reach Pac-Man, so it is not a coordinate the
    model should have to learn to ignore."""
    house = (14, 15)
    assert not maze.is_open(*house), "the house should read as wall"
    view = make_view(ghosts=(("blinky", (14, 12), True), ("pinky", house, False)))
    assert model_view(view)["ghosts"] == [[27 - 14, 12]]


def test_model_view_drops_a_ghost_with_no_tile():
    view = make_view(ghosts=(("blinky", None, False),))
    assert model_view(view)["ghosts"] == []


def test_payload_sent_is_compact_json_of_the_model_view():
    a, chat = agent()
    view = make_view()
    a.decide(view)
    (_, (_, payload)) = chat.calls[0][0], chat.calls[0][1]
    assert json.loads(payload) == model_view(view)
    assert ", " not in payload, "separators should be compact"


def test_system_prompt_is_sent_first_and_verbatim():
    a, chat = agent()
    a.decide(make_view())
    role, content = chat.calls[0][0]
    assert role == "system"
    assert content == PROMPT


# -- reply parsing ------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("DOWN", Instruction.DOWN),
        ("up", Instruction.UP),
        ("  LEFT\n", Instruction.LEFT),
        ("RIGHT.", Instruction.RIGHT),
        ("I would go LEFT here", Instruction.LEFT),
        ("HOLD", Instruction.HOLD),
        ("RELEASE", Instruction.RELEASE),
    ],
)
def test_parse_reply_accepts_what_a_model_actually_says(text, expected):
    assert parse_reply(text) is expected


@pytest.mark.parametrize("text", ["", "   ", "no idea", "NORTH", "DOWNWARD"])
def test_parse_reply_rejects_what_is_not_an_instruction(text):
    assert parse_reply(text) is None


def test_downward_is_not_down():
    """A substring match would make this DOWN, which is a different instruction."""
    assert parse_reply("DOWNWARD") is None


# -- the agent ----------------------------------------------------------------


def test_returns_the_parsed_instruction():
    a, _ = agent(["DOWN"])
    assert a.decide(make_view()) is Instruction.DOWN


def test_counts_calls():
    a, _ = agent(["DOWN", "LEFT"])
    a.decide(make_view())
    a.decide(make_view())
    assert a.calls == 2


def test_untidy_reply_is_counted_but_still_obeyed():
    a, _ = agent(["I would go LEFT here"])
    assert a.decide(make_view()) is Instruction.LEFT
    assert a.untidy_replies == 1


def test_a_bare_word_is_not_untidy():
    a, _ = agent(["LEFT"])
    a.decide(make_view())
    assert a.untidy_replies == 0


def test_unparseable_reply_returns_the_raw_text_for_the_record():
    a, _ = agent(["no idea what to do"])
    out = a.decide(make_view())
    assert out == "no idea what to do"
    assert a.unparseable == 1


def test_unparseable_reply_is_a_violation_the_runner_can_use():
    """The contract: a str the runner cannot coerce becomes a recorded violation."""
    with pytest.raises(ValueError):
        Instruction("no idea what to do".strip().upper())


def test_off_menu_move_is_counted_but_passed_through():
    view = make_view(tile=(9, 24), heading=Direction.RIGHT)
    legal = view.legal_moves
    off = next(
        d for d in (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT)
        if d not in legal
    )
    a, _ = agent([off.value])
    assert a.decide(view) is Instruction.of(off)
    assert a.off_menu == 1


def test_a_legal_move_is_not_off_menu():
    view = make_view()
    a, _ = agent([view.legal_moves[0].value])
    a.decide(view)
    assert a.off_menu == 0


def test_holds_without_calling_the_model_when_not_in_play():
    a, chat = agent(["DOWN"])
    out = a.decide(make_view(mode=GameMode.ATTRACT))
    assert out is Instruction.HOLD
    assert chat.calls == [], "no model call should be made outside play"
    assert a.calls == 0


def test_model_errors_are_counted_and_re_raised():
    a, _ = agent([RuntimeError("ollama is not running")])
    with pytest.raises(RuntimeError):
        a.decide(make_view())
    assert a.errors == 1


def test_no_state_carries_between_decisions():
    """The defining property of the rung: every call is the same two messages."""
    a, chat = agent(["DOWN", "LEFT", "UP"])
    view = make_view()
    for _ in range(3):
        a.decide(view)
    assert all(len(call) == 2 for call in chat.calls)
    assert len({tuple(call) for call in chat.calls}) == 1


# -- the real prompt and the registry ----------------------------------------


def test_the_shipped_prompt_exists_and_is_substantial():
    text = load_prompt()
    assert len(text) > 1000, f"{prompt_path()} looks truncated"


def test_the_shipped_prompt_declares_the_screen_aligned_frame():
    """If the prompt and the flip ever disagree, play degrades silently."""
    text = load_prompt().lower()
    assert "column - 1" in text or "column − 1" in text
    assert "column + 1" in text
    assert "top left" in text


def test_the_shipped_prompt_example_matches_the_payload_exactly():
    """The prompt documents the schema; `model_view` produces it.

    They are two halves of one contract and nothing fails if they drift - the
    model is simply handed keys it was never told about, and quietly decides
    worse. So the example in the prompt is parsed and compared field for field.
    """
    import re

    match = re.search(r"```json\n(.*?)\n```", load_prompt(), re.S)
    assert match, "the prompt should carry a JSON example of the state"
    assert list(json.loads(match.group(1))) == list(MODEL_FIELDS)


def test_the_shipped_prompt_does_not_mention_cut_fields():
    """A leftover mention would describe a field the model never receives."""
    text = load_prompt()
    for stale in ("legal_moves", "open_directions", "frightened_flashing",
                  "at_decision_point", "in_play"):
        assert stale not in text, f"prompt still documents {stale}"


def test_the_shipped_prompt_names_every_instruction():
    text = load_prompt()
    for instruction in Instruction:
        assert instruction.value in text


def test_the_shipped_prompt_does_not_promise_the_game_waits():
    """It did once, and it was wrong: the ladder runs in real time."""
    text = load_prompt().lower()
    assert "take as long as you need" not in text
    assert "the game is paused while you decide" not in text


def test_registered_and_runnable():
    spec = registry.get("llm-stateless")
    assert spec.runnable
    assert spec.trigger is Trigger.DECISION_POINT
    assert not spec.strict_moves


def test_registry_creates_one_without_touching_ollama(monkeypatch):
    built = {}

    def fake_build(model, num_ctx, temperature, base_url):
        built.update(model=model, num_ctx=num_ctx, temperature=temperature)
        return StubChat(["DOWN"])

    monkeypatch.setattr(LlmStatelessAgent, "_build_chat", staticmethod(fake_build))
    made = registry.create("llm-stateless", seed=7)
    assert made.name == "llm-stateless"
    assert made.seed == 7
    assert built["temperature"] == 0.0
    assert built["model"] == "qwen3-coder:30b"


def test_planned_memory_rungs_are_visible_but_not_runnable():
    for name in ("llm-st", "llm-st-lt"):
        assert not registry.get(name).runnable


def test_reply_token_cap_leaves_room_for_one_word():
    assert MAX_REPLY_TOKENS >= 2


# -- the strategy variant -----------------------------------------------------


def test_strategy_prompt_starts_with_the_mechanics_prompt_verbatim():
    """"Same content, plus strategy" is the contract, so it is asserted.

    If the mechanics prompt is edited and this fails, the fix is to propagate the
    edit - not to relax the test. The two prompts are only a clean A/B while
    everything except the strategy section is identical; any other difference makes
    the comparison measure two things at once.
    """
    base = MECHANICS_PROMPT.read_text(encoding="utf-8").rstrip("\n")
    assert STRATEGY_PROMPT.read_text(encoding="utf-8").startswith(base)


def test_strategy_prompt_actually_adds_strategy():
    extra = STRATEGY_PROMPT.read_text(encoding="utf-8")[
        len(MECHANICS_PROMPT.read_text(encoding="utf-8").rstrip("\n")):
    ]
    assert len(extra) > 1500, "the appended section looks truncated"
    lowered = extra.lower()
    for topic in ("ghost", "energizer", "flashing", "tunnel", "dots_left"):
        assert topic in lowered, f"strategy says nothing about {topic}"


def test_mechanics_prompt_stays_free_of_strategy():
    """The baseline has to remain mechanics-only or the A/B collapses."""
    text = MECHANICS_PROMPT.read_text(encoding="utf-8").lower()
    for leaked in ("how to play well", "prefer the direction", "escape route"):
        assert leaked not in text, f"strategy leaked into the baseline: {leaked!r}"


def test_energizer_coordinates_in_the_strategy_prompt_are_in_the_shown_frame():
    """The prompt names energizer tiles, and the model sees flipped columns.

    These happen to be symmetric about the column axis, so the raw set and the
    flipped set are identical and the prompt is right in either frame. That is a
    coincidence of this maze, not a guarantee - so if the tiles ever change, this
    fails rather than the prompt quietly lying to the model about where they are.
    """
    raw = set(maze.ENERGIZER_TILES)
    flipped = {tuple(flip_tile(t)) for t in raw}
    assert raw == flipped

    text = STRATEGY_PROMPT.read_text(encoding="utf-8")
    for col, row in sorted(flipped):
        assert f"[{col}, {row}]" in text, f"energizer [{col}, {row}] not named"


def test_strategy_prompt_names_the_real_tunnel_row():
    assert f"row {maze.TUNNEL_ROW}" in STRATEGY_PROMPT.read_text(encoding="utf-8")


def test_strategy_variant_is_registered_and_runnable():
    spec = registry.get("llm-stateless-strategy")
    assert spec.runnable
    assert spec.trigger is Trigger.DECISION_POINT
    assert spec.requires == registry.get("llm-stateless").requires


def test_strategy_variant_loads_the_longer_prompt(monkeypatch):
    monkeypatch.setattr(
        LlmStatelessAgent, "_build_chat",
        staticmethod(lambda *a, **k: StubChat(["DOWN"])),
    )
    plain = registry.create("llm-stateless", seed=1)
    fancy = registry.create("llm-stateless-strategy", seed=1)
    assert fancy.name == "llm-stateless-strategy"
    assert len(fancy.system_prompt) > len(plain.system_prompt)
    assert fancy.system_prompt.startswith(plain.system_prompt.rstrip("\n"))


def test_the_two_variants_differ_only_in_the_prompt(monkeypatch):
    """Same payload, same model, same options - one variable."""
    monkeypatch.setattr(
        LlmStatelessAgent, "_build_chat",
        staticmethod(lambda *a, **k: StubChat(["DOWN"])),
    )
    plain = registry.create("llm-stateless", seed=1)
    fancy = registry.create("llm-stateless-strategy", seed=1)
    view = make_view()
    plain.decide(view)
    fancy.decide(view)
    assert plain._chat.calls[0][1] == fancy._chat.calls[0][1]


def test_prompt_path_env_override_wins(monkeypatch, tmp_path):
    custom = tmp_path / "other.md"
    custom.write_text("x" * 50, encoding="utf-8")
    monkeypatch.setenv("PACMAN_LLM_PROMPT", str(custom))
    assert prompt_path() == custom
    assert prompt_path(STRATEGY_PROMPT) == custom
