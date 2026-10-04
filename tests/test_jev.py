"""`jev-board` with the network replaced by a stub.

What matters here is everything around the call: the request shape (learned by
probing the API, so it is worth pinning), the state passed, the typed answer, the
retry policy, and the counters. No credit is spent.
"""

from __future__ import annotations

import json

import pytest

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.base import Instruction, Trigger
from agentic_pac_man.agents.jev import (
    JEV_MODEL,
    QUESTION_FILE,
    JevAgent,
    JevClient,
    JevError,
    jev_state,
    load_question,
)
from agentic_pac_man.agents.llm_stateless import board_render, model_view
from agentic_pac_man.game import maze
from agentic_pac_man.game.ghosts import Ghost
from agentic_pac_man.game.maze import Direction
from agentic_pac_man.game.memory_map import GameMode
from agentic_pac_man.game.state import GameView

FOUR_WAY = (6, 6)


def make_view(tile=(9, 24), heading=Direction.RIGHT, ghosts=(("blinky", (14, 12)),),
              mode=GameMode.PLAYING, frightened=False, flashing=False):
    return GameView(
        frame=1114, heading=heading, pixel=(136, 196), tile=tile, score=50, lives=3,
        level=1, mode=mode,
        ghosts=tuple(Ghost(name=n, tile=t, pixel=(0, 0)) for n, t in ghosts),
        frightened=frightened, frightened_flashing=flashing,
        dots=frozenset(sorted(maze.all_open_tiles())[:200]),
        energizers=frozenset(maze.ENERGIZER_TILES), raw={},
    )


class StubClient:
    """Stands in for the HTTP client. Records requests, returns a script."""

    def __init__(self, answers=None):
        self.model = "stub-jev"
        self.answers = list(answers or [{"choice": "DOWN", "confidence": 0.7}])
        self.requests: list[tuple] = []

    def decide(self, state, question):
        self.requests.append((state, question))
        answer = self.answers.pop(0) if self.answers else {"choice": "HOLD"}
        if isinstance(answer, Exception):
            raise answer
        answer.setdefault("_usage", {"cost": 0.000036})
        return answer


def agent(answers=None):
    client = StubClient(answers)
    question = {"type": "choice", "instructions": "INSTRUCTIONS",
                "criteria": {i.value: None for i in Instruction}}
    return JevAgent(client=client, question=question), client


# -- the state Jev is given ---------------------------------------------------


def test_state_is_the_same_view_the_text_models_get_plus_the_board():
    """Identical content, so a difference in play is a difference in the model."""
    view = make_view()
    state = jev_state(view)
    expected = dict(model_view(view))
    expected["board"] = board_render(view)
    assert state == expected


def test_state_carries_the_board_as_one_field():
    state = jev_state(make_view())
    assert state["board"].count("\n") == 31, "32 rows"
    assert "P" in state["board"]


def test_state_is_json_serialisable():
    json.dumps(jev_state(make_view()))


# -- the typed answer, which is the whole point -------------------------------


def test_a_typed_choice_needs_no_parsing():
    a, _ = agent([{"choice": "LEFT", "confidence": 0.9}])
    assert a.decide(make_view()) is Instruction.LEFT


@pytest.mark.parametrize("value", ["UP", "down", " RIGHT ", "HOLD", "RELEASE"])
def test_choices_are_coerced_without_a_regex(value):
    a, _ = agent([{"choice": value}])
    assert a.decide(make_view()) is Instruction(value.strip().upper())


def test_confidence_is_recorded_per_decision():
    """The thing no text model gave us: which junctions were close."""
    a, _ = agent([{"choice": "DOWN", "confidence": 0.9},
                  {"choice": "RIGHT", "confidence": 0.34}])
    a.decide(make_view()); a.decide(make_view())
    assert a.confidence == [0.9, 0.34]


def test_cost_sums_the_api_figure_rather_than_estimating():
    a, _ = agent([{"choice": "DOWN", "_usage": {"cost": 0.000036}},
                  {"choice": "DOWN", "_usage": {"cost": 0.000040}}])
    a.decide(make_view()); a.decide(make_view())
    assert a.cost == pytest.approx(0.000076)


def test_missing_confidence_does_not_crash():
    a, _ = agent([{"choice": "DOWN"}])
    a.decide(make_view())
    assert a.confidence == [0.0]


# -- every option is offered, so this stays comparable ----------------------


def test_all_six_instructions_are_offered():
    """Jev could be given only the legal moves, which would make an illegal answer
    impossible - and would quietly narrow the action space, so this rung would stop
    being comparable with the text models."""
    assert set(load_question()["criteria"]) == {i.value for i in Instruction}


# -- the request shape, learned by probing the live API -----------------------


def test_request_shape_matches_what_the_api_accepts(monkeypatch):
    """Pinned because it was found by trial and error against 400s: `questions` is a
    record keyed by name, not an array; the choice variant needs `instructions` and
    `criteria`, and `criteria` is a record of option to description."""
    sent = {}

    class FakeResponse:
        def __init__(self, payload): self.payload = payload
        def read(self): return json.dumps(self.payload).encode()
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(request, timeout=None):
        sent["url"] = request.full_url
        sent["headers"] = dict(request.header_items())
        sent["body"] = json.loads(request.data)
        return FakeResponse({"answers": {"move": {"choice": "DOWN",
                                                  "confidence": 0.5}},
                             "usage": {"cost": 0.000036}})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = JevClient(api_key="k")
    client.decide({"tile": [1, 2]},
                  {"type": "choice", "instructions": "do the thing",
                   "criteria": {"UP": "up", "DOWN": "down"}})

    body = sent["body"]
    assert body["model"] == JEV_MODEL
    assert isinstance(body["state"], dict)
    assert isinstance(body["questions"], dict), "a record keyed by name, not an array"
    q = body["questions"]["move"]
    assert q["type"] == "choice"
    assert isinstance(q["instructions"], str)
    assert isinstance(q["criteria"], dict), "option -> description"
    assert sent["url"].endswith("/api/alpha/decisions")


def test_a_missing_api_key_says_what_to_do(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(JevError, match="OPENROUTER_API_KEY"):
        JevClient()


# -- failure handling, because a game is ~112 network calls -------------------


def test_a_server_error_is_retried(monkeypatch):
    import urllib.error
    attempts = {"n": 0}

    class FakeResponse:
        def read(self): return json.dumps(
            {"answers": {"move": {"choice": "UP"}}, "usage": {}}).encode()
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def flaky(request, timeout=None):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", flaky)
    monkeypatch.setattr("time.sleep", lambda s: None)
    out = JevClient(api_key="k").decide(
        {}, {"type": "choice", "instructions": "x", "criteria": {"UP": "up"}})
    assert out["choice"] == "UP"
    assert attempts["n"] == 3


def test_a_client_error_is_not_retried(monkeypatch):
    """A 400 is our mistake and will not fix itself; retrying wastes a game."""
    import urllib.error
    attempts = {"n": 0}

    def bad(request, timeout=None):
        attempts["n"] += 1
        raise urllib.error.HTTPError(request.full_url, 400, "nope", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", bad)
    with pytest.raises(JevError, match="400"):
        JevClient(api_key="k").decide(
            {}, {"type": "choice", "instructions": "x", "criteria": {"UP": "up"}})
    assert attempts["n"] == 1, "should fail immediately"


def test_an_unexpected_response_shape_is_an_error(monkeypatch):
    class FakeResponse:
        def read(self): return b'{"answers": {}}'
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr("urllib.request.urlopen", lambda r, timeout=None: FakeResponse())
    with pytest.raises(JevError, match="unexpected response"):
        JevClient(api_key="k").decide(
            {}, {"type": "choice", "instructions": "x", "criteria": {"UP": "up"}})


def test_errors_are_counted_and_re_raised():
    a, _ = agent([JevError("boom")])
    with pytest.raises(JevError):
        a.decide(make_view())
    assert a.errors == 1


# -- the mode guard, same as the text rungs -----------------------------------


def test_no_call_is_made_outside_play():
    a, client = agent([{"choice": "DOWN"}])
    assert a.decide(make_view(mode=GameMode.ATTRACT)) is Instruction.HOLD
    assert client.requests == []
    assert a.calls == 0


def test_no_call_is_made_without_a_tile():
    a, client = agent()
    assert a.decide(make_view(tile=None)) is Instruction.HOLD
    assert client.requests == []


# -- the shipped question and the registry -----------------------------------


def test_the_shipped_question_is_a_valid_choice_question():
    q = load_question()
    assert q["type"] == "choice"
    assert isinstance(q["instructions"], dict), "structured, per TypeSafe guidance"
    assert isinstance(q["criteria"], dict)


def test_every_glyph_is_explained_somewhere_in_the_question():
    text = QUESTION_FILE.read_text(encoding="utf-8")
    for glyph in ("'#'", "'.'", "'-'", "'O'", "'P'", "'G'", "'B'", "'W'"):
        assert glyph in text, f"question does not explain {glyph}"


def test_criteria_name_the_flashing_glyph_not_just_the_lethal_one():
    """The bug this guards: an earlier structured version said "a lethal G" in its
    when/not_for fields, which taught that W does not trigger avoidance. It scored
    12/20 on disengage against the flat version's 19/20."""
    q = load_question()
    for d in ("UP", "DOWN", "LEFT", "RIGHT"):
        blob = json.dumps(q["criteria"][d])
        assert "'W'" in blob, f"{d} criteria never mention W"


def test_the_question_warns_against_subtracting_coordinates():
    text = QUESTION_FILE.read_text(encoding="utf-8")
    assert "around walls" in text
    assert "6 and 17" in text, "the measured counterexample is the persuasive part"


def test_a_malformed_question_fails_loudly(tmp_path):
    bad = tmp_path / "q.json"
    bad.write_text('{"type": "score", "instructions": "x", "criteria": {}}')
    with pytest.raises(ValueError, match="choice"):
        load_question(bad)
    bad.write_text('{"type": "choice", "instructions": "x", "criteria": {"UP": null}}')
    with pytest.raises(ValueError, match="no criteria"):
        load_question(bad)


def test_registered_and_runnable():
    spec = registry.get("jev-board")
    assert spec.runnable
    assert spec.trigger is Trigger.DECISION_POINT
    assert not spec.strict_moves
    assert spec.requires == registry.get("llm-stateless-board").requires


def test_registry_creates_one_without_touching_the_network(monkeypatch):
    monkeypatch.setattr("agentic_pac_man.agents.jev.JevClient",
                        lambda *a, **k: StubClient())
    made = registry.create("jev-board", seed=7)
    assert made.name == "jev-board"
    assert made.seed == 7


def test_no_state_carries_between_decisions():
    """Stateless by definition of the rung: each call sends one state and nothing
    accumulates."""
    a, client = agent([{"choice": "DOWN"}, {"choice": "LEFT"}, {"choice": "UP"}])
    view = make_view()
    for _ in range(3):
        a.decide(view)
    states = [r[0] for r in client.requests]
    assert all(s == states[0] for s in states)
    assert all(r[1]["instructions"] == "INSTRUCTIONS" for r in client.requests)
