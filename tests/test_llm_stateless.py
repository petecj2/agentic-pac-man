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
    MODEL_FIELDS,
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
    assert shown["ghosts"][0]["tile"][0] > shown["tile"][0]


# -- the payload --------------------------------------------------------------


def test_model_view_omits_the_dot_set_but_keeps_the_count():
    shown = model_view(make_view())
    assert "dots" not in shown
    assert "energizers" not in shown
    assert shown["dots_left"] == 200


def test_model_view_omits_pixel():
    assert "pixel" not in model_view(make_view())


def test_model_view_fields_are_a_subset_of_the_declared_order():
    shown = model_view(make_view())
    assert list(shown) == [f for f in MODEL_FIELDS if f in shown]


def test_model_view_flips_pacman_and_every_ghost():
    view = make_view(tile=(9, 24), ghosts=(("blinky", (14, 12), True),))
    shown = model_view(view)
    assert shown["tile"] == [27 - 9, 24]
    assert shown["ghosts"][0]["tile"] == [27 - 14, 12]


def test_model_view_handles_a_ghost_with_no_tile():
    view = make_view(ghosts=(("blinky", None, False),))
    shown = model_view(view)
    assert shown["ghosts"][0]["tile"] is None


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
