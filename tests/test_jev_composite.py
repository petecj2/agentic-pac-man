"""`jev-composite` with the network stubbed.

Under test is the part that is *ours*: which questions get asked, how fractional
scores are normalised and weighted, which direction wins, and the confidence
bookkeeping. No credit is spent.
"""

from __future__ import annotations

import json

import pytest

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.base import Instruction, Trigger
from agentic_pac_man.agents.jev_composite import (
    COMPOSITE_FILE,
    CONFIDENCE_FLOOR,
    JevCompositeAgent,
    load_composite,
)
from agentic_pac_man.game import maze
from agentic_pac_man.game.ghosts import Ghost
from agentic_pac_man.game.maze import Direction
from agentic_pac_man.game.memory_map import GameMode
from agentic_pac_man.game.state import GameView


def make_view(tile=(9, 24), heading=Direction.RIGHT, mode=GameMode.PLAYING):
    return GameView(
        frame=1114, heading=heading, pixel=(136, 196), tile=tile, score=50, lives=3,
        level=1, mode=mode,
        ghosts=(Ghost(name="blinky", tile=(14, 12), pixel=(0, 0)),),
        frightened=False, frightened_flashing=False,
        dots=frozenset(sorted(maze.all_open_tiles())[:200]),
        energizers=frozenset(maze.ENERGIZER_TILES), raw={},
    )


class StubClient:
    """Returns a score for every question asked, from a table keyed by name."""

    def __init__(self, scores=None, confidence=0.5):
        self.model = "stub-jev"
        self.scores = scores or {}
        self.confidence = confidence
        self.asked: list[dict] = []

    def ask(self, state, questions):
        self.asked.append(questions)
        out = {
            name: {"type": "score",
                   "score": self.scores.get(name, 0.0),
                   "confidence": self.confidence}
            for name in questions
        }
        out["_usage"] = {"cost": 0.000068}
        return out


def agent(scores=None, confidence=0.5, **kw):
    client = StubClient(scores, confidence)
    return JevCompositeAgent(client=client, **kw), client


# -- which questions are asked ------------------------------------------------


def test_only_legal_directions_are_scored():
    """Scoring a wall wastes tokens and teaches nothing, and the question set is
    built per call anyway."""
    view = make_view()
    a, client = agent()
    a.decide(view)
    asked = set(client.asked[0])
    expected = {f"{k}_{m.value}" for m in view.legal_moves
                for k in ("danger", "food")}
    assert asked == expected
    assert len(asked) == 2 * len(view.legal_moves)


def test_every_question_asked_is_a_score_question():
    a, client = agent()
    a.decide(make_view())
    assert all(q["type"] == "score" for q in client.asked[0].values())


def test_all_questions_go_in_one_request():
    """The whole reason decomposition is affordable: Jev answers a request in one
    parallel pass, so eight questions cost no more wall clock than one."""
    a, client = agent()
    a.decide(make_view())
    assert len(client.asked) == 1


def test_questions_asked_is_counted():
    view = make_view()
    a, _ = agent()
    a.decide(view)
    assert a.questions_asked == 2 * len(view.legal_moves)


# -- the arithmetic, which is the point ---------------------------------------


def _pair():
    """A view plus its first two legal moves, so a winner is unambiguous."""
    view = make_view()
    assert len(view.legal_moves) >= 2, "fixture needs a junction"
    first, second = (m.value for m in view.legal_moves[:2])
    return view, first, second


def test_more_food_wins_when_danger_is_equal():
    view, first, second = _pair()
    ag, _ = agent({f"food_{first}": 4.0, f"food_{second}": 0.0,
                   f"danger_{first}": 1.0, f"danger_{second}": 1.0})
    assert ag.decide(view) is Instruction(first)


def test_less_danger_wins_when_food_is_equal():
    view, first, second = _pair()
    ag, _ = agent({f"food_{first}": 2.0, f"food_{second}": 2.0,
                   f"danger_{first}": 4.0, f"danger_{second}": 0.0})
    assert ag.decide(view) is Instruction(second)


def test_danger_outweighs_food_at_the_shipped_weights():
    """The ordering the weights encode: safety clearly ahead of food. Maximum food
    down a maximally dangerous path must still lose to an empty safe one."""
    view = make_view()
    first, second = [m.value for m in view.legal_moves][:2]
    ag, _ = agent({f"food_{first}": 4.0, f"danger_{first}": 4.0,
                   f"food_{second}": 0.0, f"danger_{second}": 0.0})
    assert ag.decide(view) is Instruction(second)


def test_fractional_scores_are_not_rounded():
    """The API returns a probability-weighted position across levels, so 1.4 rather
    than 1. Rounding would discard most of what separates two directions."""
    view = make_view()
    first, second = [m.value for m in view.legal_moves][:2]
    ag, _ = agent({f"food_{first}": 1.4, f"food_{second}": 1.0,
                   f"danger_{first}": 0.0, f"danger_{second}": 0.0})
    ag.decide(view)
    assert ag.last_scores[first]["food"] == pytest.approx(1.4 / 4)
    assert ag.last_scores[first]["food"] != ag.last_scores[second]["food"]


def test_scores_are_normalised_by_max_level():
    view = make_view()
    first = [m.value for m in view.legal_moves][0]
    ag, _ = agent({f"food_{first}": 4.0, f"danger_{first}": 2.0})
    ag.decide(view)
    assert ag.last_scores[first]["food"] == pytest.approx(1.0)
    assert ag.last_scores[first]["danger"] == pytest.approx(0.5)


def test_the_chosen_direction_is_always_legal():
    view = make_view()
    ag, _ = agent({f"food_{m.value}": 1.0 for m in view.legal_moves})
    out = ag.decide(view)
    assert out.direction in view.legal_moves


# -- confidence bookkeeping ---------------------------------------------------


def test_mean_confidence_is_recorded_per_decision():
    ag, _ = agent(confidence=0.42)
    ag.decide(make_view())
    assert ag.confidence == [pytest.approx(0.42)]


def test_low_confidence_is_counted_but_not_acted_on():
    """Gating would defer the hard decisions to a hand-written policy, making this
    rung a blend of two agents whose score could not be attributed. Counted instead,
    so gating can be judged before it is switched on."""
    view, first, second = _pair()
    ag, _ = agent({f"food_{first}": 4.0, f"food_{second}": 0.0}, confidence=0.1)
    out = ag.decide(view)
    assert ag.below_floor == 1
    assert out is Instruction(first), "the answer still stands"


def test_high_confidence_does_not_trip_the_counter():
    ag, _ = agent(confidence=0.9)
    ag.decide(make_view())
    assert ag.below_floor == 0


def test_the_floor_matches_typesafes_documented_value():
    assert CONFIDENCE_FLOOR == 0.6


# -- the mode guard and failures ----------------------------------------------


def test_no_request_is_made_outside_play():
    ag, client = agent()
    assert ag.decide(make_view(mode=GameMode.ATTRACT)) is Instruction.HOLD
    assert client.asked == []
    assert ag.calls == 0


def test_errors_are_counted_and_re_raised():
    class Boom:
        model = "stub"
        def ask(self, state, questions):
            raise RuntimeError("nope")

    ag = JevCompositeAgent(client=Boom())
    with pytest.raises(RuntimeError):
        ag.decide(make_view())
    assert ag.errors == 1


def test_cost_comes_from_the_api_figure():
    ag, _ = agent()
    ag.decide(make_view())
    assert ag.cost == pytest.approx(0.000068)


# -- the shipped question file ------------------------------------------------


def test_the_shipped_file_has_all_eight_questions():
    doc = load_composite()
    for d in ("UP", "DOWN", "LEFT", "RIGHT"):
        for k in ("danger", "food"):
            assert f"{k}_{d}" in doc["questions"]


def test_every_level_set_matches_max_level():
    doc = load_composite()
    for name, q in doc["questions"].items():
        assert len(q["criteria"]) == doc["max_level"] + 1, name


def test_weights_put_safety_ahead_of_food():
    w = load_composite()["weights"]
    assert w["danger"] > w["food"], "ghost-aware's ordering, not its constants"


def test_the_file_explains_that_the_weights_are_untuned():
    """They encode an ordering, not a measurement, and should not be mistaken for
    ghost-aware's constants - those are in maze steps and do not transfer to 0-4."""
    text = COMPOSITE_FILE.read_text(encoding="utf-8")
    assert "Untuned starting values" in text


def test_the_questions_explain_every_glyph():
    text = COMPOSITE_FILE.read_text(encoding="utf-8")
    for glyph in ("'#'", "'.'", "'-'", "'O'", "'P'", "'G'", "'B'", "'W'"):
        assert glyph in text, f"composite questions do not explain {glyph}"


def test_the_questions_treat_flashing_as_lethal():
    """The regression that cost the choice version 12/20 on disengage: criteria must
    name W, not only G."""
    doc = load_composite()
    for d in ("UP", "DOWN", "LEFT", "RIGHT"):
        blob = json.dumps(doc["questions"][f"danger_{d}"])
        assert "'W'" in blob, f"danger_{d} never mentions W"


def test_a_malformed_file_fails_loudly(tmp_path):
    bad = tmp_path / "c.json"
    bad.write_text(json.dumps({"weights": {"danger": 1}, "questions": {}}))
    with pytest.raises(ValueError, match="food"):
        load_composite(bad)
    bad.write_text(json.dumps(
        {"weights": {"danger": 1, "food": 1}, "max_level": 4, "questions": {}}))
    with pytest.raises(ValueError, match="missing question"):
        load_composite(bad)


# -- the registry -------------------------------------------------------------


def test_registered_and_runnable():
    spec = registry.get("jev-composite")
    assert spec.runnable
    assert spec.trigger is Trigger.DECISION_POINT
    assert spec.requires == registry.get("jev-board").requires


def test_registry_creates_one_without_touching_the_network(monkeypatch):
    monkeypatch.setattr("agentic_pac_man.agents.jev_composite.JevClient",
                        lambda *a, **k: StubClient())
    made = registry.create("jev-composite", seed=7)
    assert made.name == "jev-composite"
    assert made.seed == 7


def test_both_jev_agents_coexist():
    """The broad-question version is kept so the two can be compared."""
    assert registry.get("jev-board").runnable
    assert registry.get("jev-composite").runnable
