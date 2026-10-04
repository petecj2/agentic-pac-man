"""`jev-offense` with the network stubbed.

The point of this rung is the offensive dimensions and the mode switch, so that is
what is tested: that prey is scored separately from food, that the mode comes from
RAM, and that an energizer becomes attractive in proportion to danger.
"""

from __future__ import annotations

import json

import pytest

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.base import Instruction, Trigger
from agentic_pac_man.agents.jev_offense import (
    DIMENSIONS,
    MODES,
    OFFENSE_FILE,
    JevOffenseAgent,
    load_offense,
    mode_of,
)
from agentic_pac_man.game import maze
from agentic_pac_man.game.ghosts import Ghost
from agentic_pac_man.game.maze import Direction
from agentic_pac_man.game.memory_map import GameMode
from agentic_pac_man.game.state import GameView


def make_view(tile=(9, 24), frightened=False, flashing=False, mode=GameMode.PLAYING):
    return GameView(
        frame=1114, heading=Direction.RIGHT, pixel=(136, 196), tile=tile, score=50,
        lives=3, level=1, mode=mode,
        ghosts=(Ghost(name="blinky", tile=(14, 12), pixel=(0, 0)),),
        frightened=frightened, frightened_flashing=flashing,
        dots=frozenset(sorted(maze.all_open_tiles())[:200]),
        energizers=frozenset(maze.ENERGIZER_TILES), raw={},
    )


class StubClient:
    def __init__(self, scores=None, confidence=0.5):
        self.model = "stub-jev"
        self.scores = scores or {}
        self.confidence = confidence
        self.asked = []

    def ask(self, state, questions):
        self.asked.append(questions)
        out = {n: {"type": "score", "score": self.scores.get(n, 0.0),
                   "confidence": self.confidence} for n in questions}
        out["_usage"] = {"cost": 0.0003}
        return out


def agent(scores=None, **kw):
    client = StubClient(scores)
    return JevOffenseAgent(client=client, **kw), client


def _pair(**kw):
    view = make_view(**kw)
    assert len(view.legal_moves) >= 2
    first, second = (m.value for m in view.legal_moves[:2])
    return view, first, second


# -- the mode comes from RAM, not the model ----------------------------------


def test_mode_is_read_from_the_frightened_flags():
    assert mode_of(make_view()) == "normal"
    assert mode_of(make_view(frightened=True)) == "hunting"
    assert mode_of(make_view(frightened=True, flashing=True)) == "disengaging"


def test_flashing_wins_over_frightened():
    """Both bytes can be set at once; flashing is the one that matters."""
    assert mode_of(make_view(frightened=True, flashing=True)) == "disengaging"


def test_decisions_are_tallied_by_mode():
    a, _ = agent()
    a.decide(make_view())
    a.decide(make_view(frightened=True))
    assert a.modes["normal"] == 1 and a.modes["hunting"] == 1


# -- prey is its own dimension, which is the whole point ---------------------


def test_all_four_dimensions_are_asked_per_legal_direction():
    view = make_view()
    a, client = agent()
    a.decide(view)
    expected = {f"{d}_{m.value}" for m in view.legal_moves for d in DIMENSIONS}
    assert set(client.asked[0]) == expected


def test_prey_decides_the_move_while_hunting():
    """A 1,600-point ghost should beat a corridor of 10-point dots."""
    view, first, second = _pair(frightened=True)
    a, _ = agent({f"prey_{first}": 4.0, f"food_{second}": 4.0})
    assert a.decide(view) is Instruction(first)


def test_prey_is_ignored_while_flashing():
    """The window is closing and a 'W' beside Pac-Man kills him."""
    view, first, second = _pair(frightened=True, flashing=True)
    a, _ = agent({f"prey_{first}": 4.0, f"food_{second}": 4.0})
    assert a.decide(view) is Instruction(second)


def test_prey_is_ignored_when_no_ghost_is_edible():
    view, first, second = _pair()
    a, _ = agent({f"prey_{first}": 4.0, f"food_{second}": 2.0})
    assert a.decide(view) is Instruction(second), "prey weight is 0 in normal mode"


def test_food_no_longer_carries_energizers_or_prey():
    """The flaw in jev-composite: one scale for a 1,600-point ghost and a 10-point
    dot. Each now has its own question, and the food note says so."""
    doc = load_offense()
    note = doc["questions"]["food_UP"]["instructions"]["note"]
    assert "Ignore 'O' and 'B' here" in note
    assert "prey_UP" in doc["questions"] and "energizer_UP" in doc["questions"]


# -- the energizer as a weapon -----------------------------------------------


def test_an_energizer_is_more_attractive_when_danger_is_high():
    """The judgement ghost-aware explicitly declines to make. Its docstring lists
    energizer timing under "deliberately left out", treating them as dots worth more.
    """
    view, first, second = _pair()
    # same energizer, but one board is calm and the other is not
    calm, _ = agent({f"energizer_{first}": 4.0, f"food_{second}": 1.0})
    calm.decide(view)
    pressed, _ = agent({f"energizer_{first}": 4.0, f"food_{second}": 1.0,
                        f"danger_{first}": 2.0, f"danger_{second}": 2.0})
    pressed.decide(view)
    assert (pressed.last_scores[first]["utility"] - pressed.last_scores[second]["utility"]) > \
           (calm.last_scores[first]["utility"] - calm.last_scores[second]["utility"]), \
           "danger should raise the energizer's relative value"


def test_energizer_swings_are_counted():
    """Counted separately because it is the one dimension no hand-written policy in
    this project uses, so a swing is this agent doing something novel."""
    view, first, second = _pair()
    a, _ = agent({f"energizer_{first}": 4.0, f"danger_{first}": 1.0,
                  f"danger_{second}": 1.0, f"food_{second}": 0.5})
    a.decide(view)
    assert a.energizer_swings == 1


def test_no_swing_is_counted_when_the_energizer_did_not_matter():
    view, first, second = _pair()
    a, _ = agent({f"food_{first}": 4.0})
    a.decide(view)
    assert a.energizer_swings == 0


def test_pressure_is_the_mean_danger():
    view = make_view()
    first = [m.value for m in view.legal_moves][0]
    a, _ = agent({f"danger_{m.value}": 2.0 for m in view.legal_moves})
    a.decide(view)
    assert a.last_scores[first]["pressure"] == pytest.approx(0.5)


# -- bookkeeping and the shipped file ----------------------------------------


def test_the_chosen_direction_is_always_legal():
    view = make_view()
    a, _ = agent({f"food_{m.value}": 1.0 for m in view.legal_moves})
    assert a.decide(view).direction in view.legal_moves


def test_no_request_outside_play():
    a, client = agent()
    assert a.decide(make_view(mode=GameMode.ATTRACT)) is Instruction.HOLD
    assert client.asked == []


def test_every_mode_has_every_weight():
    w = load_offense()["weights"]
    for mode in MODES:
        for dimension in DIMENSIONS:
            assert dimension in w[mode], f"{mode} missing {dimension}"


def test_hunting_weights_prey_above_food():
    w = load_offense()["weights"]["hunting"]
    assert w["prey"] > w["food"], "a ghost is 200-1600 against a dot's 10"


def test_disengaging_stops_hunting_and_raises_danger():
    w = load_offense()["weights"]
    assert w["disengaging"]["prey"] == 0
    assert w["disengaging"]["danger"] > w["normal"]["danger"]


def test_only_normal_mode_chases_energizers():
    """While ghosts are already edible an energizer is worth 50 points and nothing
    else; the window does not stack."""
    w = load_offense()["weights"]
    assert w["normal"]["energizer"] > 0
    assert w["hunting"]["energizer"] == 0


def test_danger_criteria_name_the_flashing_glyph():
    doc = load_offense()
    for d in ("UP", "DOWN", "LEFT", "RIGHT"):
        assert "'W'" in json.dumps(doc["questions"][f"danger_{d}"])


def test_prey_criteria_exclude_g_and_w():
    doc = load_offense()
    note = doc["questions"]["prey_UP"]["instructions"]["note"]
    assert "Only 'B' counts" in note


def test_a_malformed_file_fails_loudly(tmp_path):
    bad = tmp_path / "o.json"
    bad.write_text(json.dumps({"weights": {"normal": {}}, "questions": {}}))
    with pytest.raises(ValueError, match="hunting"):
        load_offense(bad)


def test_registered_and_runnable():
    spec = registry.get("jev-offense")
    assert spec.runnable
    assert spec.trigger is Trigger.DECISION_POINT


def test_all_three_jev_agents_coexist():
    for name in ("jev-board", "jev-composite", "jev-offense"):
        assert registry.get(name).runnable
