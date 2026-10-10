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


# -- the lookahead race ---------------------------------------------------------

from agentic_pac_man.agents.jev_planner import LOOKAHEAD_DEPTH, TRAP_PENALTY  # noqa: E402


def onward_exits():
    """The far ends of every corridor onward from the trap's exit, arriving DOWN."""
    exits = []
    for move in maze.legal_moves(EXIT, Direction.DOWN):
        run = forced_run(EXIT, maze.step(EXIT, move))
        exits.append(run[-1])
    return exits


def test_a_junction_whose_every_way_on_is_lost_is_not_escapable():
    """The 86% case: Pac-Man wins the race to a junction and is trapped there."""
    exits = onward_exits()
    assert len(exits) >= 2
    threat = {tile: 1 for tile in exits}
    assert not JevPlannerAgent._escapes(threat, EXIT, Direction.DOWN, 6.0, frozenset(), 1)


def test_one_way_on_is_enough():
    exits = onward_exits()
    threat = {exits[0]: 1}
    assert JevPlannerAgent._escapes(threat, EXIT, Direction.DOWN, 6.0, frozenset(), 1)


def test_time_accumulates_down_the_search():
    """A killer 12 from an onward exit loses to Pac-Man arriving at 6 + 3, but not to
    one arriving much later - the elapsed time is what makes depth meaningful."""
    exits = onward_exits()
    threat = {tile: 12 for tile in exits}
    assert JevPlannerAgent._escapes(threat, EXIT, Direction.DOWN, 6.0, frozenset(), 1)
    assert not JevPlannerAgent._escapes(threat, EXIT, Direction.DOWN, 30.0, frozenset(), 1)


def test_depth_zero_is_always_escapable():
    assert JevPlannerAgent._escapes({EXIT: 0}, EXIT, Direction.DOWN, 99.0, frozenset(), 0)


def test_a_won_race_into_a_trap_is_charged(monkeypatch):
    a = agent(True)
    a.lookahead = LOOKAHEAD_DEPTH
    monkeypatch.setattr(JevPlannerAgent, "_escapes", classmethod(lambda *args: False))
    r = route(a, tile_at(12, TRAP, at_least=10))
    assert "DOWN" in r["trap"] and "DOWN" not in r["race"]
    assert r["options"]["DOWN"] >= TRAP_PENALTY


def test_the_lookahead_is_off_unless_asked():
    a = agent(True)
    r = route(a, tile_at(12, TRAP, at_least=10))
    assert "trap" not in r


def test_the_lookahead_agent_adds_only_the_lookahead():
    a = registry.create("code-planner-lookahead", seed=1)
    assert (a.race_check, a.lookahead) == (True, LOOKAHEAD_DEPTH)
    assert registry.create("code-planner-tactics", seed=1).lookahead == 0


# -- graded slack ----------------------------------------------------------------

from agentic_pac_man.agents.jev_planner import SLACK_SAFE, SLACK_WEIGHT  # noqa: E402


def test_best_slack_takes_the_best_route_and_its_worst_junction():
    """Every way on is threatened - one lightly, the rest closely - so the best route's
    slack is set by the light one."""
    routes = {}
    for move in maze.legal_moves(EXIT, Direction.DOWN):
        run = forced_run(EXIT, maze.step(EXIT, move))
        routes[run[-1]] = run
    good, *rest = sorted(routes)
    threat = {good: 20, **{tile: 2 for tile in rest}}
    best = JevPlannerAgent._best_slack(threat, EXIT, Direction.DOWN, 6.0, frozenset(), 1)
    assert best == pytest.approx(20 - (6.0 + len(routes[good])) - RACE_MARGIN)


def test_best_slack_is_unbounded_with_no_killer_and_at_depth_zero():
    assert JevPlannerAgent._best_slack({}, EXIT, Direction.DOWN, 6.0, frozenset(), 3) == float("inf")
    assert JevPlannerAgent._best_slack({EXIT: 0}, EXIT, Direction.DOWN, 6.0, frozenset(), 0) == float("inf")


def graded(lookahead=0):
    a = agent(True)
    a.graded, a.lookahead = True, lookahead
    return a


def test_graded_charges_in_proportion_to_the_shortfall():
    """Same board with and without grading: the only difference in a move's cost is
    SLACK_WEIGHT for every tile its slack falls short of SLACK_SAFE."""
    for distance in (6, 9):
        ghost = tile_at(distance, TRAP, at_least=10)
        with_slack, without = route(graded(), ghost), route(agent(False), ghost)
        slack = with_slack["slack"]["DOWN"]
        expected = SLACK_WEIGHT * max(0.0, SLACK_SAFE - slack)
        assert with_slack["options"]["DOWN"] - without["options"]["DOWN"] == pytest.approx(
            expected, abs=0.11)


def test_graded_still_turns_away_from_the_opening_trap():
    r = route(graded(), tile_at(6, TRAP, at_least=10))
    assert r["chosen"] != "DOWN"
    assert "race" not in r and "trap" not in r


def test_the_graded_agents_differ_from_tactics_only_by_grading_and_depth():
    g = registry.create("code-planner-graded", seed=1)
    gl = registry.create("code-planner-graded-lookahead", seed=1)
    assert (g.race_check, g.graded, g.lookahead) == (True, True, 0)
    assert (gl.race_check, gl.graded, gl.lookahead) == (True, True, LOOKAHEAD_DEPTH)
    assert registry.create("code-planner-tactics", seed=1).graded is False


# -- the predicted-ghost race ------------------------------------------------------

from agentic_pac_man.agents.jev_planner import GHOST_SPEED, NEAR_RANGE  # noqa: E402

TRAP_RUN = forced_run(TRAP, maze.step(TRAP, Direction.DOWN))      # (6,16)..(6,21)


def test_a_ghost_coming_up_the_corridor_meets_pac_man():
    state = {"blinky": [(6, 24), Direction.UP, 0.0]}
    _, hit = JevPlannerAgent._advance(state, TRAP, TRAP_RUN, frozenset(), "chase",
                                      GHOST_SPEED[1])
    assert hit


def test_a_slower_ghost_behind_does_not_catch_him_in_one_corridor():
    state = {"blinky": [(6, 12), Direction.DOWN, 0.0]}
    _, hit = JevPlannerAgent._advance(state, TRAP, TRAP_RUN, frozenset(), "chase",
                                      GHOST_SPEED[1])
    assert not hit


def test_a_scattering_ghost_heading_away_is_not_a_threat():
    """Worst case would charge any ghost within reach of the exit; the model knows
    this one is going to its corner, the other way."""
    state = {"clyde": [(6, 24), Direction.DOWN, 0.0]}
    _, hit = JevPlannerAgent._advance(state, TRAP, TRAP_RUN, frozenset(), "scatter",
                                      GHOST_SPEED[1])
    assert not hit


def test_rollouts_do_not_mutate_the_state_they_are_given():
    state = {"blinky": [(6, 24), Direction.UP, 0.0]}
    JevPlannerAgent._advance(state, TRAP, TRAP_RUN, frozenset(), "chase", GHOST_SPEED[1])
    assert state == {"blinky": [(6, 24), Direction.UP, 0.0]}


def test_no_ghosts_means_clear_ahead():
    assert JevPlannerAgent._clear_ahead({}, TRAP_RUN, TRAP, frozenset(), "chase", 1.0, 2)


def predictor():
    a = agent(True)
    a.predict = True
    return a


def test_a_near_killer_keeps_the_worst_case_race():
    """Within NEAR_RANGE the model is not trusted: a close killer racing for the exit
    is charged whatever its predicted path."""
    a = predictor()
    near = next(t for t in sorted(maze.all_open_tiles())
                if 2 <= pathing.distance_field({TRAP}).get(t, 99) <= NEAR_RANGE
                and pathing.distance_field({EXIT}).get(t, 99) <= 6)
    r = route(a, near)
    assert "DOWN" in r["race"]


def test_the_record_says_which_mode_was_assumed():
    r = route(predictor(), tile_at(12, TRAP, at_least=10))
    assert r["mode"] in ("scatter", "chase")
    assert "trap" in r


def test_the_predict_agent_is_tactics_plus_prediction():
    a = registry.create("code-planner-predict", seed=1)
    assert (a.race_check, a.predict, a.lookahead, a.graded) == (True, True, 0, False)
    assert registry.create("code-planner-tactics", seed=1).predict is False


# -- the hybrid: worst-case race, predicted lookahead -------------------------------

def hybrid():
    a = agent(True)
    a.predict_lookahead = True
    return a


def test_the_hybrid_keeps_every_worst_case_race_warning():
    """The +1,928 tactic stays intact: a ghost racing for the far end is charged
    whatever its predicted path."""
    ghost = tile_at(6, TRAP, at_least=10)
    assert "DOWN" in route(hybrid(), ghost)["race"]
    assert route(hybrid(), ghost)["chosen"] != "DOWN"


def test_the_hybrid_adds_a_trap_when_prediction_says_so(monkeypatch):
    monkeypatch.setattr(JevPlannerAgent, "_clear_ahead", classmethod(lambda *a: False))
    r = route(hybrid(), tile_at(12, TRAP, at_least=10))
    assert "DOWN" in r["trap"] and "DOWN" not in r["race"]


def test_the_hybrid_agent_is_tactics_plus_a_predicted_lookahead():
    a = registry.create("code-planner-hybrid", seed=1)
    assert (a.race_check, a.predict_lookahead, a.predict, a.lookahead) == (True, True, False, 0)


# -- the threat set: killers GameView.threats cannot see -----------------------------

from agentic_pac_man.agents.jev_planner import DOOR_TILES  # noqa: E402

HOUSE = (13, 14)                                       # inside the house: wall in the grid


def wide():
    a = agent(True)
    a.wide_threats = True
    return a


def view(frightened=False, flashing=False, ghosts=(), frame=1001):
    return make_view(tile=TRAP, heading=Direction.RIGHT, frame=frame, ghosts=ghosts,
                     frightened=frightened, flashing=flashing)


def test_outside_a_window_every_ghost_kills_and_the_door_does_while_one_is_in():
    a = wide()
    tiles = a._killer_tiles(view(ghosts=(("blinky", (1, 4)), ("pinky", HOUSE))))
    assert (1, 4) in tiles and DOOR_TILES <= tiles


def test_a_fresh_window_has_no_killers():
    a = wide()
    v = view(frightened=True, ghosts=(("blinky", (1, 4)), ("pinky", (26, 4))))
    a._watch_window(v)
    assert a._killer_tiles(v) == frozenset()


def test_a_ghost_eaten_and_back_out_kills_again():
    a = wide()
    seq = [(("inky", (1, 4)),), (("inky", HOUSE),), (("inky", (13, 12)),)]
    for i, ghosts in enumerate(seq):
        v = view(frightened=True, ghosts=ghosts, frame=1000 + 20 * i)
        a._watch_window(v)
    assert (13, 12) in a._killer_tiles(v)


def test_while_it_is_still_in_the_house_the_door_is_the_threat():
    a = wide()
    for i, ghosts in enumerate([(("inky", (1, 4)),), (("inky", HOUSE),)]):
        v = view(frightened=True, ghosts=ghosts, frame=1000 + 20 * i)
        a._watch_window(v)
    assert a._killer_tiles(v) == DOOR_TILES


def test_a_flashing_window_counts_every_ghost():
    a = wide()
    v = view(frightened=True, flashing=True, ghosts=(("blinky", (1, 4)), ("pinky", (26, 4))))
    a._watch_window(v)
    assert {(1, 4), (26, 4)} <= a._killer_tiles(v)


def test_the_window_bookkeeping_resets_when_it_ends():
    a = wide()
    for i, ghosts in enumerate([(("inky", (1, 4)),), (("inky", HOUSE),)]):
        a._watch_window(view(frightened=True, ghosts=ghosts, frame=1000 + 20 * i))
    a._watch_window(view(frightened=False, ghosts=(("inky", (1, 4)),)))
    assert not a._window_eaten and not a._window_seen


def test_the_race_sees_a_respawned_ghost_mid_window():
    """The blind spot itself: mid-window, a ghost back out of the house racing for
    the trap corridor's far end is charged, where the plain agent sees nothing."""
    ghost = tile_at(6, TRAP, at_least=10)
    plain, a = agent(True), wide()
    for i, ghosts in enumerate([(("pinky", (1, 4)),), (("pinky", HOUSE),), (("pinky", ghost),)]):
        v = view(frightened=True, ghosts=ghosts, frame=1000 + 20 * i)
        a.decide(v)
        plain.decide(v)
    assert "DOWN" in a._last_route["race"]
    assert "DOWN" not in plain._last_route["race"]


def test_the_wide_agent_is_tactics_plus_the_threat_set():
    a = registry.create("code-planner-wide", seed=1)
    assert (a.race_check, a.wide_threats, a.predict, a.predict_lookahead) == (True, True, False, False)
    assert registry.create("code-planner-tactics", seed=1).wide_threats is False


# -- the tunnel as an escape -----------------------------------------------------------

from agentic_pac_man.agents.jev_planner import PURSUIT_RADIUS, TUNNEL_TILES  # noqa: E402

MOUTH = (9, 15)          # raw junction beside the tunnel row's left run; RIGHT leads in


def chased(tunnel, ghost_path=((9, 9), (9, 11), (9, 12))):
    a = agent(True)
    a.tunnel_escape = tunnel
    for i, g in enumerate(ghost_path):
        a.decide(make_view(tile=MOUTH, heading=Direction.UP, frame=1001 + 16 * i,
                           ghosts=(("blinky", g),)))
    return a._last_route


def test_the_tunnel_tiles_are_the_slow_section():
    assert TUNNEL_TILES and all(t[1] == maze.TUNNEL_ROW for t in TUNNEL_TILES)
    assert all(t[0] <= 5 or t[0] >= 22 for t in TUNNEL_TILES)


def test_a_close_closing_killer_pulls_towards_the_tunnel():
    with_pull, without = chased(True), chased(False)
    assert with_pull["tunnel_pull"] > 0
    into = "RIGHT"
    assert maze.step(MOUTH, Direction.RIGHT)[0] < MOUTH[0]      # raw RIGHT is towards col 0
    away = [m for m in with_pull["options"] if m != into]
    gap_with = min(with_pull["options"][m] for m in away) - with_pull["options"][into]
    gap_without = min(without["options"][m] for m in away) - without["options"][into]
    assert gap_with > gap_without, "the tunnel move did not gain on the others"


def test_no_pull_without_a_pursuer():
    r = chased(True, ghost_path=((26, 2), (26, 2), (26, 2)))
    assert r["tunnel_pull"] == 0


def test_the_pull_is_off_unless_asked():
    assert "tunnel_pull" not in chased(False)


def test_no_pull_beyond_the_reach():
    """At the mouth the tunnel is a few tiles off; a reach shorter than that turns the
    pull off, so the reach is the only thing `code-planner-tunnel-8` changes."""
    from agentic_pac_man.agents.jev_planner import _tunnel_field
    from agentic_pac_man.game import pathing
    reach = pathing.directed_cost(_tunnel_field(), MOUTH, Direction.UP)
    assert 0 < reach <= 8
    a = agent(True)
    a.tunnel_escape, a.tunnel_reach = True, reach - 1
    for i, g in enumerate(((9, 9), (9, 11), (9, 12))):
        a.decide(make_view(tile=MOUTH, heading=Direction.UP, frame=1001 + 16 * i,
                           ghosts=(("blinky", g),)))
    assert a._last_route["tunnel_pull"] == 0
    assert chased(True)["tunnel_pull"] > 0


def test_the_tunnel_8_agent_differs_only_in_reach():
    a, b = (registry.create(n, seed=1) for n in ("code-planner-tunnel-8", "code-planner-tunnel"))
    assert (a.tunnel_reach, b.tunnel_reach) == (8, 12)
    assert (a.race_check, a.tunnel_escape, a.wide_threats, a.predict) == (True, True, False, False)


def raced(ghost_path, race=True):
    a = agent(True)
    a.tunnel_escape, a.tunnel_race = True, race
    for i, g in enumerate(ghost_path):
        a.decide(make_view(tile=MOUTH, heading=Direction.UP, frame=1001 + 16 * i,
                           ghosts=(("blinky", g),)))
    return a


def test_the_race_pulls_towards_an_entrance_won():
    """Blinky closes from above, behind Pac-Man's way out: the left entrance is won."""
    a = raced(((9, 9), (9, 11), (9, 12)))
    assert a._last_route["tunnel_pull"] > 0
    assert a._last_route["tunnel_side"] == "left"


def test_no_pull_with_the_killer_between_pacman_and_the_tunnel():
    """Blinky comes along the tunnel row from the left entrance: that race is lost, so
    the ordinary pull would fire and the raced one does not."""
    path = ((5, 15), (6, 15), (7, 15))
    assert chased(True, ghost_path=path)["tunnel_pull"] > 0
    a = raced(path)
    assert a._last_route["tunnel_pull"] == 0
    assert a._last_route["tunnel_side"] is None


def test_an_escape_is_held_once_begun():
    """With no fresh pull, an escape under way keeps its side and its pull."""
    a = raced(((9, 9), (9, 11), (9, 12)))
    held = a._last_route["tunnel_pull"]
    view = make_view(tile=MOUTH, heading=Direction.UP, frame=2000, ghosts=())
    pull, field = a._tunnel_escape_race(view, {}, 0.0)
    assert (pull, a._tunnel_side) == (held, "left")


def test_a_frightened_window_ends_the_escape():
    a = raced(((9, 9), (9, 11), (9, 12)))
    view = make_view(tile=MOUTH, heading=Direction.UP, frame=2000, ghosts=(), frightened=True)
    assert a._tunnel_escape_race(view, {}, 0.0)[0] == 0
    assert a._tunnel_side is None


def test_the_tunnel_race_agent_is_tunnel_plus_the_race():
    a = registry.create("code-planner-tunnel-race", seed=1)
    assert (a.race_check, a.tunnel_escape, a.tunnel_race, a.tunnel_reach) == (True, True, True, 12)
    assert registry.create("code-planner-tunnel", seed=1).tunnel_race is False


def test_the_tunnel_agent_is_tactics_plus_the_pull():
    a = registry.create("code-planner-tunnel", seed=1)
    assert (a.race_check, a.tunnel_escape, a.wide_threats, a.predict) == (True, True, False, False)


def test_jev_planner_tactics_is_jev_planner_with_only_the_race_check():
    a = registry.create("jev-planner-tactics", seed=1)
    assert type(a) is JevPlannerAgent
    assert (a.race_check, a.lookahead, a.graded, a.predict, a.predict_lookahead,
            a.wide_threats, a.tunnel_escape) == (True, 0, False, False, False, False, False)


# -- the endgame prompt -----------------------------------------------------------------

import json  # noqa: E402

from agentic_pac_man.agents.jev_planner import (  # noqa: E402
    ENDGAME_PLANNER_FILE, PLANNER_FILE, load_planner)


def test_the_endgame_prompt_only_adds():
    """Every key of the shared prompt survives unchanged except the three edits, so a
    difference in play is the endgame rule and nothing else."""
    base, endgame = load_planner(PLANNER_FILE), load_planner(ENDGAME_PLANNER_FILE)
    added = set(endgame["instructions"]) - set(base["instructions"])
    assert added == {"the_endgame"}
    for key, value in base["instructions"].items():
        if key == "worked_choices":
            assert endgame["instructions"][key].startswith(value)
            assert "### 8. An uneven endgame" in endgame["instructions"][key]
        else:
            assert endgame["instructions"][key] == value, key
    for kind, template in base["criteria_templates"].items():
        if kind != "finish_level":
            assert endgame["criteria_templates"][kind] == template, kind
    assert endgame["criteria_templates"]["finish_level"]["what"] == \
        base["criteria_templates"]["finish_level"]["what"]


def test_only_the_endgame_agent_reads_the_endgame_prompt():
    a = registry.create("jev-endgame-tactics", seed=1)
    assert a.race_check and "the_endgame" in a.doc["instructions"]
    for name in ("jev-planner", "jev-planner-tactics"):
        assert "the_endgame" not in registry.create(name, seed=1).doc["instructions"]


# -- the bottom-left trap: two escape fixes ---------------------------------------------

from agentic_pac_man.agents.code_planner import ESCAPE_RADIUS  # noqa: E402
from agentic_pac_man.agents.jev_planner import ESCAPE_BLOCK_FRAMES  # noqa: E402


def trailed(path, heading=Direction.LEFT, tile=(12, 6)):
    """Pac-Man at ``tile`` heading ``heading``, Blinky stepping along ``path``."""
    a = agent(True)
    for i, g in enumerate(path):
        view = make_view(tile=tile, heading=heading, frame=1001 + 16 * i,
                         ghosts=(("blinky", g),))
        a.decide(view)
    return a, view


def test_a_pursuer_holding_station_behind_is_only_trailing():
    # Raw (12,6) heading LEFT came from (11,6). Blinky follows along row 6, its gap
    # flickering 6, 7, 6, 6 - threatening only because 6 < the window's 7, as in the
    # bottom-left trap - and never below its earlier low.
    a, view = trailed([(6, 6), (5, 6), (6, 6), (6, 6)])
    assert a._gaps["blinky"] == 6 and "blinky" in a._threatening
    assert a.only_trailing(view, ESCAPE_RADIUS)


def test_a_pursuer_making_a_new_low_is_not_trailing():
    a, view = trailed([(5, 6), (5, 6), (5, 6), (6, 6)])
    assert a._gaps["blinky"] == 6 and "blinky" in a._threatening
    assert not a.only_trailing(view, ESCAPE_RADIUS)


def test_a_pursuer_ahead_is_not_trailing():
    # The same flicker at the same gap, on the side Pac-Man is heading towards.
    a, view = trailed([(18, 6), (19, 6), (18, 6), (18, 6)])
    assert a._gaps["blinky"] == 6 and "blinky" in a._threatening
    assert not a.only_trailing(view, ESCAPE_RADIUS)


def test_a_close_pursuer_is_never_trailing():
    a, view = trailed([(7, 6), (8, 6), (7, 6), (7, 6)])
    assert a._gaps["blinky"] <= 5
    assert not a.only_trailing(view, ESCAPE_RADIUS)


def test_a_refused_tunnel_blocks_the_escape():
    """An escape whose move into the tunnel loses its race is dropped at the next
    decision, and escape is not re-offered for ESCAPE_BLOCK_FRAMES."""
    a = agent(True)
    a.escape_tunnel_abort = True
    a.goal = Goal(kind="escape", name="escape", targets=TUNNEL_TILES, facts={})
    a._goal_frame = 2000
    # Raw (21,15): LEFT runs into the right-hand slow section; Inky waits beyond it.
    a.decide(make_view(tile=(21, 15), heading=Direction.LEFT, frame=2000,
                       ghosts=(("inky", (3, 15)),)))
    assert "LEFT" in a._last_route["race"]
    assert a._escape_blocked_until == 2000 + ESCAPE_BLOCK_FRAMES
    # Next decision: a ghost still near enough that the escape is not achieved.
    near = make_view(tile=(21, 18), frame=2016, ghosts=(("inky", (21, 21)),))
    a._last_mode = a._mode(near)
    assert not a.goal.achieved(near)
    assert a._replan_reason(near) == "escape_blocked"


def test_an_unrefused_escape_is_not_blocked():
    a = agent(True)
    a.escape_tunnel_abort = True
    a.goal = Goal(kind="escape", name="escape", targets=TUNNEL_TILES, facts={})
    a.decide(make_view(tile=(21, 15), heading=Direction.LEFT, frame=2000,
                       ghosts=(("inky", (14, 27)),)))
    assert "LEFT" not in (a._last_route.get("race") or {})
    assert a._escape_blocked_until == -1


def test_the_escape_fixes_are_off_unless_asked():
    a = registry.create("code-planner-tactics", seed=1)
    assert (a.escape_tunnel_abort, a.escape_ignores_trailing) == (False, False)
    b = registry.create("code-planner-escape-abort", seed=1)
    c = registry.create("code-planner-escape-trailing", seed=1)
    assert (b.race_check, b.escape_tunnel_abort, b.escape_ignores_trailing) == (True, True, False)
    assert (c.race_check, c.escape_tunnel_abort, c.escape_ignores_trailing) == (True, False, True)


def escape_goal(nearest, threatening):
    return Goal(kind="escape", name="escape", targets=TUNNEL_TILES,
                facts={"ghost_distance": nearest, "ghosts_threatening": threatening})


def test_escape_pressure_comes_from_the_threatening_ghost():
    """Blinky at 6 not threatening, Pinky at 12 threatening: the old rule escaped on
    Blinky's distance; with escape_same_ghost the pressure is Pinky's, beyond reach."""
    old = registry.create("code-planner-tactics", seed=1)
    new = registry.create("code-planner-escape-threat", seed=1)
    for a in (old, new):
        a._gaps = {"blinky": 6, "pinky": 12}
    view = make_view(tile=(12, 6), heading=Direction.LEFT, frame=1000, ghosts=())
    goal = escape_goal(6, ["pinky"])
    assert old._value(view, goal) > 0
    assert new._value(view, goal) == -1.0


def test_a_near_threatening_ghost_still_licenses_an_escape():
    new = registry.create("code-planner-escape-threat", seed=1)
    new._gaps = {"blinky": 4, "pinky": 12}
    view = make_view(tile=(12, 6), heading=Direction.LEFT, frame=1000, ghosts=())
    assert new._value(view, escape_goal(4, ["blinky"])) == 500.0 - 4
    assert new.escape_same_ghost and not registry.create(
        "code-planner-tactics", seed=1).escape_same_ghost


# -- energizers in the endgame ----------------------------------------------------------

import dataclasses  # noqa: E402

from agentic_pac_man.agents.code_planner import (  # noqa: E402
    ENDGAME_ENERGIZER_REACH, ENDGAME_MAX_HOUSED, FINISH_VALUE)


def endgame_value(name="code-planner-endgame-energizer", dots=40, frightened=False,
                  housed=0, distance=8):
    a = registry.create(name, seed=1)
    view = make_view(tile=(12, 6), heading=Direction.LEFT, frame=1000, ghosts=(),
                     frightened=frightened)
    view = dataclasses.replace(view, dots=frozenset(sorted(ALL_DOTS)[:dots]))
    goal = Goal(kind="energizer", name="energizer_1_24", targets=frozenset({(26, 24)}),
                facts={"distance": distance, "ghost_distance": 20,
                       "ghosts_housed": housed, "route_danger": -1})
    return a._value(view, goal)


def test_an_endgame_energizer_outranks_finishing():
    assert endgame_value() > FINISH_VALUE
    assert endgame_value(name="code-planner-tactics") < FINISH_VALUE


def test_no_endgame_energizer_outside_the_endgame_or_the_rules():
    assert endgame_value(dots=100) < FINISH_VALUE
    assert endgame_value(frightened=True) < FINISH_VALUE
    assert endgame_value(housed=ENDGAME_MAX_HOUSED + 1) < FINISH_VALUE
    assert endgame_value(housed=ENDGAME_MAX_HOUSED) > FINISH_VALUE
    assert endgame_value(distance=ENDGAME_ENERGIZER_REACH + 1) < FINISH_VALUE


def test_the_endgame_energizer_setting_is_off_unless_asked():
    assert registry.create("code-planner-tactics", seed=1).endgame_energizers is False
    a = registry.create("code-planner-endgame-energizer", seed=1)
    assert (a.race_check, a.endgame_energizers, a.escape_same_ghost) == (True, True, False)


# -- scatter timing ---------------------------------------------------------------------

from agentic_pac_man.agents.code_planner import (  # noqa: E402
    SCATTER_BONUS, SCATTER_MIN_FRAMES, SCATTER_REGION)
from agentic_pac_man.game import ghost_model  # noqa: E402


def clocked(elapsed, frightened=False, name="code-planner-scatter"):
    a = registry.create(name, seed=1)
    a._life_key, a._life_start, a._fright_frames = (3, 1), 1000, 0
    view = make_view(tile=(12, 6), heading=Direction.LEFT, frame=1000 + elapsed,
                     ghosts=(), frightened=frightened)
    return a, view


def test_scatter_left_follows_the_schedule():
    first = ghost_model.SCHEDULE[1][0]
    a, view = clocked(0)
    assert a.scatter_left(view) == first
    a, view = clocked(first + 10)               # into the first chase
    assert a.scatter_left(view) == 0
    a, view = clocked(10, frightened=True)
    assert a.scatter_left(view) == 0


def region_value(name, elapsed, region=SCATTER_REGION):
    a, view = clocked(elapsed, name=name)
    goal = Goal(kind="clear_region", name=f"clear_{region}", targets=frozenset(),
                facts={"region": region, "dots": 20, "distance": 5,
                       "ghosts_if_committed": "40%", "share_of_remaining_dots": "25%",
                       "route_danger": -1})
    return a._value(view, goal)


def test_scatter_doubles_the_top_right_only_with_time_left():
    base = region_value("code-planner-tactics", 0)
    assert region_value("code-planner-scatter", 0) == SCATTER_BONUS * base
    late = ghost_model.SCHEDULE[1][0] - SCATTER_MIN_FRAMES + 1
    assert region_value("code-planner-scatter", late) == base
    assert region_value("code-planner-scatter", 0, region="top-left") == region_value(
        "code-planner-tactics", 0, region="top-left")


def test_scatter_timing_is_off_unless_asked():
    assert registry.create("code-planner-tactics", seed=1).scatter_timing is False
    a = registry.create("code-planner-scatter", seed=1)
    assert (a.race_check, a.scatter_timing, a.endgame_energizers) == (True, True, False)


# -- threat onset as a replan trigger ---------------------------------------------------

from agentic_pac_man.agents.code_planner import THREAT_ENERGIZER_VALUE  # noqa: E402


def threat_agent(name="code-planner-threat-replan"):
    a = registry.create(name, seed=1)
    a.decide(make_view(tile=(12, 6), heading=Direction.LEFT, frame=1000,
                       ghosts=(("blinky", (26, 30)),)))           # far: calm
    return a


def test_threat_onset_triggers_one_plan():
    a = threat_agent()
    plans = a.plans
    # Blinky closes in along row 6 behind Pac-Man: threatening and within six.
    for i, g in enumerate([(4, 6), (5, 6), (6, 6), (7, 6)]):
        a.decide(make_view(tile=(12, 6), heading=Direction.LEFT, frame=1016 + 16 * i,
                           ghosts=(("blinky", g),)))
    assert a.replan_reasons["threat_onset"] == 1
    assert a.plans >= plans + 1


def test_no_threat_trigger_unless_asked():
    a = threat_agent("code-planner-tactics")
    for i, g in enumerate([(4, 6), (5, 6), (6, 6), (7, 6)]):
        a.decide(make_view(tile=(12, 6), heading=Direction.LEFT, frame=1016 + 16 * i,
                           ghosts=(("blinky", g),)))
    assert a.replan_reasons["threat_onset"] == 0


def test_under_threat_a_near_energizer_outranks_escape():
    a = registry.create("code-planner-threat-energizer", seed=1)
    a._threatening, a._gaps = frozenset({"blinky"}), {"blinky": 3}
    view = make_view(tile=(12, 6), heading=Direction.LEFT, frame=1000, ghosts=())
    energizer = Goal(kind="energizer", name="energizer_x", targets=frozenset({(1, 6)}),
                     facts={"distance": 6, "ghost_distance": 3, "ghosts_housed": 0,
                            "route_danger": -1})
    escape = Goal(kind="escape", name="escape", targets=frozenset({(0, 15)}),
                  facts={"ghost_distance": 3, "ghosts_threatening": ["blinky"]})
    assert a._value(view, energizer) == THREAT_ENERGIZER_VALUE - 6
    assert a._value(view, energizer) > a._value(view, escape)
    b = registry.create("code-planner-threat-replan", seed=1)
    b._threatening, b._gaps = a._threatening, a._gaps
    assert b._value(view, energizer) < b._value(view, escape)


# -- escape off the menu ----------------------------------------------------------------

def test_no_escape_on_the_menu_when_asked():
    view = make_view(tile=(12, 6), heading=Direction.LEFT, frame=1000,
                     ghosts=(("blinky", (9, 6)),))
    with_escape = registry.create("code-planner-tactics", seed=1)
    without = registry.create("code-planner-no-escape", seed=1)
    assert "escape" in {g.kind for g in with_escape.candidates(view)}
    kinds = {g.kind for g in without.candidates(view)}
    assert "escape" not in kinds and "clear_region" in kinds
    assert with_escape.offer_escape and not without.offer_escape
    assert (without.race_check, without.threat_replan) == (True, False)


def test_jev_no_escape_is_jev_tactics_without_escape():
    a, b = (registry.create(n, seed=1) for n in ("jev-planner-no-escape", "jev-planner-tactics"))
    assert type(a) is type(b) is JevPlannerAgent
    assert (a.race_check, a.offer_escape, a.log_menu) == (True, False, True)
    assert (b.race_check, b.offer_escape, b.log_menu) == (True, True, True)
    view = make_view(tile=(12, 6), heading=Direction.LEFT, frame=1000,
                     ghosts=(("blinky", (9, 6)),))
    assert "escape" in {g.kind for g in b.candidates(view)}
    assert "escape" not in {g.kind for g in a.candidates(view)}


# -- Jev given the death model's risks (9.11 step 5) ------------------------------------

from agentic_pac_man.agents.jev_planner import RISK_PLANNER_FILE  # noqa: E402


def test_the_risk_prompt_only_adds():
    base, risk = load_planner(PLANNER_FILE), load_planner(RISK_PLANNER_FILE)
    assert set(risk["instructions"]) == set(base["instructions"]) | {"the_death_risk"}
    for key, text in base["instructions"].items():
        assert risk["instructions"][key] == text
    for kind, template in base["criteria_templates"].items():
        r = risk["criteria_templates"][kind]
        assert r["when"] == template["when"] and r["not_for"] == template["not_for"]
        assert r["what"].startswith(template["what"].rstrip()) and "{death_risk}" in r["what"]


def test_jev_risk_sees_each_goals_risk():
    a = registry.create("jev-planner-risk", seed=1)
    a.client = StubClient()
    view = make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1000)
    a.decide(view)
    goals = a.candidates(view)
    a._choose(view, goals)
    assert all(g.facts["death_risk"].endswith("%") for g in goals)
    question = a._question(goals)
    assert all("Measured chance of dying" in c["what"] and c["what"].count("%") >= 1
               for c in question["criteria"].values())
    control = registry.create("jev-planner-no-escape", seed=1)
    control.client = StubClient()
    cgoals = control.candidates(view)
    control._choose(view, cgoals)
    assert all("death_risk" not in g.facts for g in cgoals)
    assert (a.offer_escape, a.race_check, a.risk_facts) == (False, True, True)


def test_the_risk_endgame_prompt_is_risk_plus_exactly_the_endgame_changes():
    from agentic_pac_man.agents.jev_planner import RISK_ENDGAME_PLANNER_FILE
    base, endgame = load_planner(PLANNER_FILE), load_planner(ENDGAME_PLANNER_FILE)
    risk, both = load_planner(RISK_PLANNER_FILE), load_planner(RISK_ENDGAME_PLANNER_FILE)
    changed = {k for k in endgame["instructions"]
               if endgame["instructions"][k] != base["instructions"].get(k)}
    assert changed == {"the_endgame", "worked_choices"}
    assert set(both["instructions"]) == set(risk["instructions"]) | changed
    for k, text in both["instructions"].items():
        assert text == (endgame["instructions"][k] if k in changed else risk["instructions"][k])
    for kind, template in both["criteria_templates"].items():
        source = endgame if endgame["criteria_templates"][kind] != base["criteria_templates"][kind] else risk
        expect = dict(source["criteria_templates"][kind])
        if source is endgame:
            expect["what"] = expect["what"].rstrip() + (
                " Measured chance of dying within about 15 seconds if chosen now: {death_risk}.")
        assert template == expect, kind
    a = registry.create("jev-planner-risk-endgame", seed=1)
    assert (a.risk_facts, a.offer_escape, a.race_check) == (True, False, True)
