"""The pre-turn wrapper (AGENT-LADDER 9.12): the inner agent is asked exactly when the
decision-point runner would ask it, and the next corner's exit is held early."""

from __future__ import annotations

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.base import Instruction
from agentic_pac_man.agents.preturn import PreturnAgent, next_corner_exit
from agentic_pac_man.game import maze
from agentic_pac_man.game.maze import Direction

from test_jev_planner import make_view


class Scripted:
    """An inner agent that answers a fixed move and counts its calls."""

    name = "scripted"
    seed = 1

    def __init__(self, move):
        self.move, self.calls = move, 0

    def decide(self, view):
        self.calls += 1
        return Instruction.of(self.move)

    def note(self):
        return {"goal": "x"}

    def stats(self):
        return {}


def corridor_to_corner():
    """A decision tile, a move from it, the straight corridor after, and its corner."""
    for tile in maze.all_decision_points():
        for move in maze.open_directions(tile):
            found = next_corner_exit(tile, move)
            if found is None:
                continue
            path, here = [], maze.step(tile, move)
            while here != found[0]:
                path.append(here)
                here = maze.step(here, move)
            return tile, move, path, found
    raise AssertionError("no corridor ends in a corner")


def test_next_corner_exit_walks_straight_to_a_corner():
    tile, move, path, (corner, exit_) = corridor_to_corner()
    assert path and all(not maze.is_decision_point(t) for t in path)
    assert maze.is_decision_point(corner)
    assert [d for d in maze.open_directions(corner) if d is not move.opposite] == [exit_]


def test_no_preturn_towards_a_junction():
    for tile in maze.all_decision_points():
        for move in maze.open_directions(tile):
            found = next_corner_exit(tile, move)
            if found is not None:
                exits = [d for d in maze.open_directions(found[0]) if d is not move.opposite]
                assert len(exits) == 1


def test_the_exit_is_held_once_pacman_leaves_the_decided_tile():
    tile, move, path, (corner, exit_) = corridor_to_corner()
    inner = Scripted(move)
    a = PreturnAgent(inner, name="t")
    frame = 1000
    # Arrival on the decision tile: the inner agent is asked; the move is passed on.
    assert a.decide(make_view(tile=tile, heading=move, frame=frame)) == Instruction.of(move)
    assert inner.calls == 1
    # Still on that tile: nothing new.
    assert a.decide(make_view(tile=tile, heading=move, frame=frame + 1)) == Instruction.HOLD
    # First corridor tile: the corner's exit is held, without asking the inner agent.
    held = a.decide(make_view(tile=path[0], heading=move, frame=frame + 2))
    assert held == Instruction.of(exit_) and inner.calls == 1
    assert a.note()["preturn"] == {"corner": list(corner), "exit": exit_.value}
    # Once only.
    assert a.decide(make_view(tile=path[0], heading=move, frame=frame + 3)) == Instruction.HOLD
    assert "preturn" not in a.note()
    # Arrival at the corner: the inner agent is asked again, as the runner would.
    inner.move = exit_
    a.decide(make_view(tile=corner, heading=move, frame=frame + 9))
    assert inner.calls == 2 and a.preturns == 1


def test_off_the_field_nothing_is_asked():
    """No tile (death, level transition): the runner would not ask, nor does this."""
    inner = Scripted(Direction.LEFT)
    a = PreturnAgent(inner, name="t")
    assert a.decide(make_view(tile=None)) == Instruction.HOLD
    assert inner.calls == 0


def test_the_inner_planner_holds_through_attract_as_before():
    """In attract mode with a tile the runner asks, and the planner holds while priming."""
    from agentic_pac_man.game.state import GameMode
    a = registry.create("code-planner-preturn", seed=1)
    assert a.decide(make_view(tile=(14, 24), mode=GameMode.ATTRACT)) == Instruction.HOLD


def test_the_registered_arm_wraps_no_escape():
    a = registry.create("code-planner-preturn", seed=1)
    assert isinstance(a, PreturnAgent) and a.name == "code-planner-preturn"
    assert (a.race_check, a.offer_escape, a.log_menu) == (True, False, True)
    assert registry.get("code-planner-preturn").trigger.value == "every_frame"


class Recording(Scripted):
    """Scripted, keeping the views it was shown."""

    def __init__(self, move):
        super().__init__(move)
        self.views = []

    def decide(self, view):
        self.views.append(view)
        return super().decide(view)


def test_the_held_exit_does_not_read_as_a_blocked_heading():
    """The view's heading is the held input. Once the exit is held, the corridor frames
    report it - a wall - as the heading; the inner agent must not be asked there, and at
    the corner it must see the direction Pac-Man is actually travelling."""
    tile, move, path, (corner, exit_) = corridor_to_corner()
    inner = Recording(move)
    a = PreturnAgent(inner, name="t")
    a.decide(make_view(tile=tile, heading=move, frame=1000))
    assert a.decide(make_view(tile=path[0], heading=move, frame=1002)) == Instruction.of(exit_)
    # The game now reports the held exit as the heading, in every corridor tile.
    for i, t in enumerate(path[1:] or path[:1]):
        assert a.decide(make_view(tile=t, heading=exit_, frame=1004 + i)) == Instruction.HOLD
    assert inner.calls == 1, "asked mid-corridor: the held exit read as a blocked heading"
    inner.move = exit_
    a.decide(make_view(tile=corner, heading=exit_, frame=1020))
    assert inner.calls == 2
    seen = inner.views[-1]
    assert seen.heading is move
    assert move.opposite not in seen.legal_moves
