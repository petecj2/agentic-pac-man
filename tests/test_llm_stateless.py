"""`llm-stateless` without an emulator and without Ollama.

The model is replaced by a stub, so what is under test is everything around it:
the coordinate flip, the payload trimming, the reply parsing and the counters. The
flip is the part worth the most tests - it is the one mistake here that produces no
error, just worse play.
"""

from __future__ import annotations

import json
import os

import pytest

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.base import Instruction, Trigger
from agentic_pac_man.agents.llm_stateless import (
    BOARD_PROMPT,
    DOT,
    ENERGIZER,
    FLIP_COLUMN,
    FLOOR,
    GHOST_EDIBLE,
    GHOST_FLASHING,
    GHOST_LETHAL,
    PACMAN,
    WALL,
    board_render,
    MAX_REPLY_TOKENS,
    REASONING_REPLY_TOKENS,
    MECHANICS_PROMPT,
    MODEL_FIELDS,
    PROCEDURE_PROMPT,
    STRATEGY2_PROMPT,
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

    def fake_build(model, num_ctx, temperature, base_url, reasoning=None):
        built.update(model=model, num_ctx=num_ctx, temperature=temperature,
                     reasoning=reasoning)
        return StubChat(["DOWN"])

    monkeypatch.setattr(LlmStatelessAgent, "_build_chat", staticmethod(fake_build))
    made = registry.create("llm-stateless", seed=7)
    assert made.name == "llm-stateless"
    assert made.seed == 7
    assert built["temperature"] == 0.0
    assert built["model"] == "qwen3-coder:30b"
    assert built["reasoning"] is False, "reasoning stays off unless asked for"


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


# -- the board render ---------------------------------------------------------


def test_board_is_the_full_grid_with_no_rows_trimmed():
    """Row and column indices must line up with `tile`, so nothing is cropped -
    not even the solid-wall rows at the top and bottom."""
    rows = board_render(make_view()).split("\n")
    assert len(rows) == vram.FIELD_ROWS
    assert all(len(r) == vram.FIELD_COLS for r in rows)


def test_board_puts_pacman_where_tile_says_he_is():
    pac = (9, 24)
    rows = board_render(make_view(tile=pac)).split("\n")
    col, row = flip_tile(pac)
    assert rows[row][col] == PACMAN


def test_board_legend_does_not_use_dot_for_empty_floor():
    """The bug this legend exists to fix.

    An earlier version used `.` for a dot and a space for cleared floor, which
    inverts roguelike convention where `.` *is* empty floor. Measured at 30%
    against a 50% chance baseline. `-` now carries "nothing here".
    """
    assert FLOOR == "-"
    assert DOT == "."
    assert FLOOR != DOT
    assert " " not in {FLOOR, DOT, WALL, PACMAN, ENERGIZER}


def test_board_marks_dots_and_cleared_floor_distinctly():
    all_open = sorted(maze.all_open_tiles())
    eaten, left = set(all_open[:30]), set(all_open[30:])
    view = make_view(tile=(9, 24))
    object.__setattr__(view, "dots", frozenset(left))
    rows = board_render(view).split("\n")

    def glyph(tile):
        col, row = flip_tile(tile)
        return rows[row][col]

    sample_left = next(t for t in left if t != view.tile)
    sample_eaten = next(t for t in eaten
                        if t != view.tile and t not in maze.ENERGIZER_TILES)
    assert glyph(sample_left) == DOT
    assert glyph(sample_eaten) == FLOOR


def test_board_marks_walls():
    house = (14, 15)
    assert not maze.is_open(*house)
    rows = board_render(make_view()).split("\n")
    col, row = flip_tile(house)
    assert rows[row][col] == WALL


@pytest.mark.parametrize(
    "frightened,flashing,expected",
    [(False, False, GHOST_LETHAL),
     (True, False, GHOST_EDIBLE),
     (True, True, GHOST_FLASHING)],
)
def test_ghost_glyph_carries_its_danger(frightened, flashing, expected):
    """The board alone should say what is safe to touch."""
    spot = (14, 12)
    view = make_view(tile=(9, 24), ghosts=(("blinky", spot, True),),
                     frightened=frightened, flashing=flashing)
    rows = board_render(view).split("\n")
    col, row = flip_tile(spot)
    assert rows[row][col] == expected


def test_board_omits_housed_ghosts_like_the_json_does():
    house = (14, 15)
    view = make_view(tile=(9, 24), ghosts=(("pinky", house, False),))
    rows = board_render(view).split("\n")
    col, row = flip_tile(house)
    assert rows[row][col] == WALL


def test_board_is_screen_aligned_like_the_json():
    """One frame, not two. A board in raw columns beside a flipped `tile` would
    be a mirror image of the numbers, which is the whole bug the flip prevents."""
    pac = FOUR_WAY
    right = maze.step(pac, Direction.RIGHT)
    view = make_view(tile=pac, ghosts=(("blinky", right, True),))
    rows = board_render(view).split("\n")
    pcol, prow = flip_tile(pac)
    gcol, grow = flip_tile(right)
    assert rows[prow][pcol] == PACMAN
    assert rows[grow][gcol] == GHOST_LETHAL
    assert gcol > pcol, "RIGHT must be a larger column in the rendered frame"


# -- the board agent ---------------------------------------------------------


def test_board_agent_appends_the_board_to_the_payload(monkeypatch):
    monkeypatch.setattr(
        LlmStatelessAgent, "_build_chat",
        staticmethod(lambda *a, **k: StubChat(["DOWN"])),
    )
    agent_ = registry.create("llm-stateless-board", seed=1)
    view = make_view()
    agent_.decide(view)
    _, payload = agent_._chat.calls[0][1]
    head, _, board = payload.partition("\n")
    assert json.loads(head) == model_view(view)
    assert board == board_render(view)


def test_the_other_rungs_send_no_board(monkeypatch):
    """An undocumented board is worse than none: the model reads it and cannot
    interpret it, which measured below chance."""
    monkeypatch.setattr(
        LlmStatelessAgent, "_build_chat",
        staticmethod(lambda *a, **k: StubChat(["DOWN"])),
    )
    for name in ("llm-stateless", "llm-stateless-strategy"):
        a = registry.create(name, seed=1)
        assert a.send_board is False
        a.decide(make_view())
        _, payload = a._chat.calls[0][1]
        assert "\n" not in payload


def test_board_prompt_documents_every_glyph_the_renderer_emits():
    """Prompt and renderer are one contract. A glyph the prompt never explains is
    a character the model has to guess at."""
    text = BOARD_PROMPT.read_text(encoding="utf-8")
    for glyph in (WALL, DOT, FLOOR, ENERGIZER, PACMAN,
                  GHOST_LETHAL, GHOST_EDIBLE, GHOST_FLASHING):
        assert f"`{glyph}`" in text, f"prompt does not document {glyph!r}"


def test_board_prompt_states_the_real_grid_size():
    text = BOARD_PROMPT.read_text(encoding="utf-8")
    assert f"{vram.FIELD_ROWS} rows" in text
    assert f"{vram.FIELD_COLS} characters" in text


def test_board_prompt_warns_about_the_glyph_that_was_misread():
    text = BOARD_PROMPT.read_text(encoding="utf-8")
    assert "`.` is food and `-` is" in text


def test_board_prompt_keeps_the_strategy_section():
    assert "# How to play well" in BOARD_PROMPT.read_text(encoding="utf-8")


def test_board_prompt_no_longer_claims_nothing_else_is_sent():
    assert "Nothing else is sent" not in BOARD_PROMPT.read_text(encoding="utf-8")


# -- the reasoning-budget trap -----------------------------------------------


def test_direct_models_get_the_tight_budget():
    assert LlmStatelessAgent._reply_budget(False) == MAX_REPLY_TOKENS


@pytest.mark.parametrize("reasoning", [True, "low", "high", None])
def test_reasoning_models_get_room_to_finish_thinking(reasoning):
    """A reasoning model starved of tokens returns EMPTY visible content, which
    would otherwise be recorded as an unparseable reply - blaming the model for a
    token cap. Measured: gpt-oss:120b returns "" at 8 tokens, answers at 120."""
    assert LlmStatelessAgent._reply_budget(reasoning) == REASONING_REPLY_TOKENS
    assert REASONING_REPLY_TOKENS > MAX_REPLY_TOKENS


def test_empty_reply_is_reported_as_a_budget_problem():
    a, _ = agent([""])
    out = a.decide(make_view())
    assert a.empty_replies == 1
    assert "empty reply" in out and "num_predict" in out


def test_whitespace_only_reply_counts_as_empty():
    a, _ = agent(["  \n "])
    a.decide(make_view())
    assert a.empty_replies == 1
    assert a.unparseable == 0, "an empty reply is a distinct failure, not unparseable"


def test_model_is_selectable_by_env(monkeypatch):
    """The sweep varies the model while holding the representation fixed."""
    from agentic_pac_man.agents.llm_stateless import default_model
    monkeypatch.setenv("PACMAN_LLM_MODEL", "some-other-model")
    assert default_model() == "some-other-model"
    a = LlmStatelessAgent(chat=StubChat(["DOWN"]), system_prompt=PROMPT)
    assert a.model == "some-other-model"


def test_model_falls_back_when_env_is_unset(monkeypatch):
    from agentic_pac_man.agents.llm_stateless import default_model, FALLBACK_MODEL
    monkeypatch.delenv("PACMAN_LLM_MODEL", raising=False)
    assert default_model() == FALLBACK_MODEL


# -- reasoning as a parameter -------------------------------------------------


def test_reasoning_is_off_by_default(monkeypatch):
    """Under realtime, reasoning is unplayability rather than slowness."""
    from agentic_pac_man.agents.llm_stateless import default_reasoning
    monkeypatch.delenv("PACMAN_LLM_REASONING", raising=False)
    assert default_reasoning() is False


@pytest.mark.parametrize("raw,expected",
    [("1", True), ("true", True), ("on", True), ("yes", True),
     ("0", False), ("false", False), ("", False),
     ("low", "low"), ("medium", "medium"), ("high", "high")])
def test_reasoning_env_parsing(monkeypatch, raw, expected):
    from agentic_pac_man.agents.llm_stateless import default_reasoning
    monkeypatch.setenv("PACMAN_LLM_REASONING", raw)
    assert default_reasoning() == expected


def test_reply_budget_tracks_the_configured_size(monkeypatch):
    """An explicit cap applies whether or not reasoning is on.

    It used to apply only with reasoning enabled, which ignored the setting for a
    model that reasons unbidden: claude-haiku-4-5 answers in 4 tokens sometimes and
    ~220 others from the same prompt, and a cap of 8 truncated the latter.
    """
    monkeypatch.setenv("PACMAN_LLM_REPLY_TOKENS", "1234")
    assert LlmStatelessAgent._reply_budget(True) == 1234
    assert LlmStatelessAgent._reply_budget(False) == 1234


def test_reply_budget_falls_back_to_the_reasoning_flag(monkeypatch):
    monkeypatch.delenv("PACMAN_LLM_REPLY_TOKENS", raising=False)
    assert LlmStatelessAgent._reply_budget(False) == MAX_REPLY_TOKENS
    assert LlmStatelessAgent._reply_budget(True) == REASONING_REPLY_TOKENS


def test_default_reasoning_budget_covers_what_models_actually_use():
    """qwen3.6:35b-a3b used a median of 716 thinking tokens and failed at a cap of
    400 (18 of 20 empty); gpt-oss:120b used 505. The default must clear both."""
    assert REASONING_REPLY_TOKENS >= 1000


def test_agent_records_which_configuration_it_ran(monkeypatch):
    monkeypatch.setenv("PACMAN_LLM_REASONING", "true")
    a = LlmStatelessAgent(chat=StubChat(["DOWN"]), system_prompt=PROMPT)
    assert a.reasoning is True
    assert a.reply_tokens == REASONING_REPLY_TOKENS


def test_explicit_reasoning_beats_the_env(monkeypatch):
    monkeypatch.setenv("PACMAN_LLM_REASONING", "true")
    a = LlmStatelessAgent(chat=StubChat(["DOWN"]), system_prompt=PROMPT,
                          reasoning=False)
    assert a.reasoning is False
    assert a.reply_tokens == MAX_REPLY_TOKENS


def test_num_ctx_is_configurable(monkeypatch):
    """It bounds prompt AND generation together, so a reasoning model on the board
    prompt can be starved by the window even with a generous reply cap."""
    from agentic_pac_man.agents.llm_stateless import default_num_ctx, DEFAULT_NUM_CTX
    monkeypatch.delenv("PACMAN_LLM_NUM_CTX", raising=False)
    assert default_num_ctx() == DEFAULT_NUM_CTX
    monkeypatch.setenv("PACMAN_LLM_NUM_CTX", "16384")
    assert default_num_ctx() == 16384
    a = LlmStatelessAgent(chat=StubChat(["DOWN"]), system_prompt=PROMPT)
    assert a.num_ctx == 16384


def test_window_must_hold_prompt_and_reasoning_together(monkeypatch):
    """Guards the arithmetic that caught me: board prompt ~3,100 tokens plus payload
    ~310 plus ~2,000 of thinking does not fit in 8,192 with room to answer."""
    from agentic_pac_man.agents.llm_stateless import (
        load_prompt, BOARD_PROMPT, REASONING_REPLY_TOKENS)
    prompt_tokens = len(load_prompt(BOARD_PROMPT)) / 3.5
    assert prompt_tokens + REASONING_REPLY_TOKENS > 4000, (
        "if this ever fits comfortably in 8192, revisit default_num_ctx"
    )


def test_unparseable_reply_that_fills_the_cap_is_named_as_truncation():
    """Third variant of the same trap. qwen3:4b with reasoning nominally off
    spends its 8-token budget deliberating inside `content` and returns no
    direction - which scored a spurious 0/20 before this was distinguished."""
    a, _ = agent(["x" * (MAX_REPLY_TOKENS * 4)])
    out = a.decide(make_view())
    assert a.truncated_replies == 1
    assert "thinking is probably leaking" in out
    assert str(a.reply_tokens) in out


def test_a_short_unusable_reply_is_not_called_truncation():
    a, _ = agent(["no idea"])
    out = a.decide(make_view())
    assert a.truncated_replies == 0
    assert a.unparseable == 1
    assert out == "no idea"


def test_a_model_refusing_temperature_still_builds(monkeypatch):
    """claude-sonnet-5-5 rejects a non-default temperature **at invoke time**, not
    at construction - langchain validates when it builds the request payload.

    This test previously used a fake that raised in __init__, which encoded the
    wrong assumption and passed against code that was broken in play: the client
    built, every decide() raised, the runner substituted HOLD, and Pac-Man held his
    opening direction into a wall for a whole game. The fake now fails where the
    real one does.
    """
    import agentic_pac_man.agents.llm_stateless as mod
    calls = []

    class FakeChat:
        def __init__(self, **kw):
            calls.append(kw)
            self.temperature = kw.get("temperature", 1.0)

        def invoke(self, messages):
            if "temperature" in calls[-1]:
                raise ValueError(
                    "`temperature` is not supported for x at non-default values."
                )
            return type("M", (), {"content": "LEFT"})()

    class FakeModule:
        ChatAnthropic = FakeChat

    monkeypatch.setitem(__import__("sys").modules, "langchain_anthropic", FakeModule)
    chat = mod.LlmStatelessAgent._build_chat("claude-sonnet-5-5", 8192, 0.0, None, False)
    assert len(calls) == 2, "should try with temperature, then without"
    assert "temperature" in calls[0] and "temperature" not in calls[1]
    assert chat.temperature == 1.0


def test_a_model_accepting_temperature_is_used_as_is(monkeypatch):
    """The happy path must not be broken by the fallback, and must cost exactly one
    validation call rather than building twice."""
    import agentic_pac_man.agents.llm_stateless as mod
    calls = []

    class FakeChat:
        def __init__(self, **kw):
            calls.append(kw); self.temperature = kw.get("temperature")

        def invoke(self, messages):
            return type("M", (), {"content": "LEFT"})()

    class FakeModule:
        ChatAnthropic = FakeChat

    monkeypatch.setitem(__import__("sys").modules, "langchain_anthropic", FakeModule)
    chat = mod.LlmStatelessAgent._build_chat("claude-haiku-4-5", 8192, 0.0, None, False)
    assert len(calls) == 1
    assert chat.temperature == 0.0


def test_an_unrelated_build_error_is_not_swallowed(monkeypatch):
    import agentic_pac_man.agents.llm_stateless as mod

    class Boom:
        def __init__(self, **kw):
            raise ValueError("no such model")

    class FakeModule:
        ChatAnthropic = Boom

    monkeypatch.setitem(__import__("sys").modules, "langchain_anthropic", FakeModule)
    with pytest.raises(ValueError, match="no such model"):
        mod.LlmStatelessAgent._build_chat("claude-whatever", 8192, 0.0, None, False)


def test_deterministic_flag_tracks_whether_temperature_took():
    a = LlmStatelessAgent(chat=StubChat(["DOWN"]), system_prompt=PROMPT)
    assert a.deterministic is True, "a stub has no temperature, so the ask stands"


def test_importing_the_agent_loads_dotenv():
    """The agent must not rely on another module having imported config first.
    A path that skipped it failed with "no API key provided" while the CLI worked,
    because cli.py imports config for unrelated reasons."""
    import subprocess, sys
    out = subprocess.run(
        [sys.executable, "-c",
         "import agentic_pac_man.agents.llm_stateless as m;"
         "import os;"
         "print('loaded' if 'ANTHROPIC_API_KEY' in os.environ else 'missing')"],
        capture_output=True, text=True, cwd="/Users/pete.johnson/agentic-pac-man",
        env={**os.environ, "PYTHONPATH": "/Users/pete.johnson/agentic-pac-man/src"},
    )
    # Only meaningful when a .env actually exists; skip rather than fail otherwise.
    from pathlib import Path
    if not Path("/Users/pete.johnson/agentic-pac-man/.env").is_file():
        pytest.skip("no .env in this checkout")
    assert "loaded" in out.stdout, out.stderr[-300:]


# -- strategy2: ghost-aware's procedure written out --------------------------


def test_strategy2_starts_with_the_strategy_prompt_verbatim():
    """"Same as the original, plus a section" is the contract. If the strategy
    prompt is edited and this fails, propagate the edit - do not relax the test,
    because the pair is only a clean comparison while nothing else differs."""
    base = STRATEGY_PROMPT.read_text(encoding="utf-8").rstrip("\n")
    assert STRATEGY2_PROMPT.read_text(encoding="utf-8").startswith(base)


def test_strategy2_states_ghost_awares_real_constants():
    """The numbers must match the code, or the prompt teaches a different policy
    than the one it claims to describe."""
    from agentic_pac_man.agents import ghost_aware as ga

    text = STRATEGY2_PROMPT.read_text(encoding="utf-8")
    assert str(ga.DANGER_WEIGHT) in text, "danger penalty per step"
    assert str(ga.DANGER_RADIUS) in text, "radius within which danger counts"
    assert str(ga.DANGER_OCCUPIED) in text, "flat cost for a ghost on the tile"


def test_strategy2_describes_the_chase_branch():
    text = STRATEGY2_PROMPT.read_text(encoding="utf-8").lower()
    assert "edible" in text and "flashing" in text


def test_strategy2_warns_that_coordinates_are_not_distances():
    """ghost-aware measures through the maze. Manhattan arithmetic on this board is
    wrong by a factor of two or more - two ghosts measured at 6 and 17 apart in
    coordinates were both 12 steps away."""
    text = STRATEGY2_PROMPT.read_text(encoding="utf-8")
    assert "steps-away" in text
    assert "around" in text and "walls" in text


def test_strategy2_records_what_the_procedure_omits():
    """Stating the limits keeps it a baseline rather than a ceiling."""
    text = STRATEGY2_PROMPT.read_text(encoding="utf-8").lower()
    assert "does not save energizers" in text
    assert "all four ghosts identically" in text


def test_strategy2_is_not_yet_long_enough_to_cache_on_anthropic():
    """Documents a live constraint rather than asserting a target: at 3,567 tokens
    it sits under the measured 4,096 minimum, so an Anthropic run of this prompt
    pays full input price on every call and loses the 5.6x latency win."""
    tokens = len(STRATEGY2_PROMPT.read_text(encoding="utf-8")) / 3.5
    assert tokens < LlmStatelessAgent.ANTHROPIC_CACHE_MINIMUM_TOKENS


# -- the runnable combination -------------------------------------------------


def test_procedure_prompt_starts_with_the_board_prompt_verbatim():
    base = BOARD_PROMPT.read_text(encoding="utf-8").rstrip("\n")
    assert PROCEDURE_PROMPT.read_text(encoding="utf-8").startswith(base)


def test_procedure_prompt_documents_the_board_and_the_procedure():
    """The whole reason this file exists: strategy2's steps-away instructions are
    unactionable without a documented board."""
    text = PROCEDURE_PROMPT.read_text(encoding="utf-8")
    assert "# The map" in text, "board legend missing"
    assert "floor you have already cleared" in text
    assert "steps-away" in text, "procedure missing"


def test_procedure_prompt_carries_the_real_worked_example():
    """Computed from an actual frame where the danger penalty flips the choice -
    food 0 steps away but a ghost 3 steps away, so the greedy move is the worst."""
    text = PROCEDURE_PROMPT.read_text(encoding="utf-8")
    assert "from a real board" in text
    assert "12 x (4 - 3)" in text


def test_procedure_prompt_stays_long_enough_to_cache():
    """Guards a thin margin. The API counter puts this at 4,249 tokens against a
    4,096 minimum - 153 to spare - and the chars/3.5 estimate used elsewhere reads
    183 *high* on prose, so it cannot be trusted to protect the threshold. This
    watermark is the character count at the verified measurement; dropping below it
    risks silently losing caching, which is worth 5.6x on latency.
    """
    chars = len(PROCEDURE_PROMPT.read_text(encoding="utf-8"))
    assert chars >= 14_400, (
        f"{chars} chars; verified cacheable at 14,471. Re-measure with "
        f"anthropic count_tokens before shortening."
    )


def test_procedure_agent_is_registered_and_sends_the_board(monkeypatch):
    monkeypatch.setattr(
        LlmStatelessAgent, "_build_chat",
        staticmethod(lambda *a, **k: StubChat(["DOWN"])),
    )
    spec = registry.get("llm-stateless-procedure")
    assert spec.runnable and not spec.strict_moves
    made = registry.create("llm-stateless-procedure", seed=1)
    assert made.send_board is True
    assert "steps-away" in made.system_prompt
