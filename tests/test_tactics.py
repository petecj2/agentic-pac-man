"""Tactical Loop changes, each behind a flag so every measured agent is unchanged.

The corridor race is tested on the real geometry of the opening trap the death
census found: screen (21,15) is raw (6,15), and DOWN from there commits Pac-Man to
the six-tile corridor ending at raw (6,21), where Pinky met him head-on 340 times.
"""

from __future__ import annotations

import pytest

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.jev_planner import (
    DOT_DRAG,
    RACE_MARGIN,
    RACE_PENALTY,
    REGIONS,
    Goal,
    JevPlannerAgent,
    forced_run,
)
from agentic_pac_man.game import maze, pathing
from agentic_pac_man.game.maze import Direction

from test_jev_planner import ALL_DOTS, StubClient, make_view

TRAP = (6, 15)          # raw; screen (21,15)
EXIT = (6, 21)          # raw; screen (21,21), the census's 388-death tile


def tile_at(distance_to_exit: int, away_from: tuple, at_least: int) -> tuple:
    """An open tile exactly ``distance_to_exit`` from the corridor's far end and at
    least ``at_least`` from ``away_from`` - a ghost racing for the exit that is not
    near Pac-Man, so no existing danger term sees it."""
    to_exit = pathing.distance_field({EXIT})
    from_pac = pathing.distance_field({away_from})
    for t in sorted(maze.all_open_tiles()):
        if to_exit.get(t) == distance_to_exit and from_pac.get(t, 0) >= at_least \
                and not (t[0] == 6 and 15 <= t[1] <= 21):
            return t
    raise AssertionError("no such tile")


def agent(race_check):
    a = JevPlannerAgent(client=StubClient(), occupancy={}, race_check=race_check,
                        deaths=dict.fromkeys(REGIONS, 0))
    # Aim below the trap, so DOWN is the move the router wants on distance alone.
    a.goal = Goal(kind="clear_region", name="clear_bot-right",
                  targets=frozenset(t for t in ALL_DOTS if t[1] >= 22 and t[0] < 14),
                  facts={})
    a._goal_frame = 1000
    a._last_mode = (False, False)
    return a


def route(a, ghost_tile):
    view = make_view(tile=TRAP, heading=Direction.RIGHT, frame=1001,
                     ghosts=(("pinky", ghost_tile),))
    a.decide(view)
    return a._last_route


def test_the_trap_corridor_is_six_tiles_ending_at_the_death_tile():
    run = forced_run(TRAP, maze.step(TRAP, Direction.DOWN))
    assert len(run) == 6 and run[-1] == EXIT


def test_a_ghost_racing_for_the_far_end_is_invisible_without_the_check():
    """The bug the census found: Pinky 12 from the entrance, nearer the exit."""
    ghost = tile_at(6, TRAP, at_least=10)
    r = route(agent(False), ghost)
    assert r["chosen"] == "DOWN"
    assert "race" not in r


def test_the_race_check_charges_that_move_and_turns_away():
    ghost = tile_at(6, TRAP, at_least=10)
    r = route(agent(True), ghost)
    assert "DOWN" in r["race"]
    assert r["chosen"] != "DOWN"
    assert r["options"]["DOWN"] >= RACE_PENALTY


def test_a_race_pac_man_wins_is_not_charged():
    ghost = tile_at(12, TRAP, at_least=10)
    r = route(agent(True), ghost)
    assert "DOWN" not in r["race"]
    assert r["chosen"] == "DOWN"


def test_the_race_counts_the_dots_on_the_way():
    run = forced_run(TRAP, maze.step(TRAP, Direction.DOWN))
    threat = pathing.distance_field({tile_at(8, TRAP, at_least=10)})
    # Empty corridor: 6 + 1 < 8, Pac-Man wins.
    assert JevPlannerAgent._race(threat, run, frozenset()) is None
    # A full one slows him by DOT_DRAG a dot: 6 + 6/8 + 1 = 7.75, still a win at 8 -
    # but only just, which is the point of counting them.
    full = frozenset(run)
    pac = len(run) + DOT_DRAG * len(run)
    assert (JevPlannerAgent._race(threat, run, full) is None) == (8 > pac + RACE_MARGIN)


def test_no_killer_no_race():
    run = forced_run(TRAP, maze.step(TRAP, Direction.DOWN))
    assert JevPlannerAgent._race({}, run, frozenset()) is None


def test_the_check_is_off_for_every_existing_agent():
    for name in ("jev-planner", "code-planner", "haiku-planner", "jev-planner-throttled"):
        spec = registry.get(name)
        if not spec.runnable:
            continue
        try:
            a = registry.create(name, seed=1)
        except registry.AgentUnavailable:
            continue
        assert a.race_check is False, name


def test_the_tactics_agent_is_code_planner_with_the_check_on():
    a = registry.create("code-planner-tactics", seed=1)
    assert a.race_check is True
    assert type(a).__name__ == "CodePlannerAgent"
