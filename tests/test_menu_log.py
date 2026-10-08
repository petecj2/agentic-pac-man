"""The menu record (AGENT-LADDER 9.11, step 1): every plan's whole menu, once.

Logging only - these pin that it is off by default, that it records every goal on
offer with the chooser's value, the choice and its probability, that it appears on
exactly one decision per plan, and that it survives JSON.
"""

from __future__ import annotations

import json

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.jev_planner import JevPlannerAgent, REGIONS
from agentic_pac_man.game.maze import Direction
from agentic_pac_man.game.state import GameMode

from test_jev_planner import StubClient, make_view


def first_plan(agent):
    view = make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1000)
    agent.decide(view)
    return agent, view, agent.note()


def test_no_menu_unless_asked():
    _, _, note = first_plan(registry.create("code-planner-tactics", seed=1))
    assert note is not None and "menus" not in note


def test_the_ranking_logs_its_whole_menu_once():
    a = registry.create("code-planner-tactics", seed=1)
    a.log_menu = True
    a, view, note = first_plan(a)
    (menu,) = note["menus"]
    offered = [g.name for g in a.candidates(view)]
    assert [g["name"] for g in menu["goals"]] == offered
    assert menu["chosen"] == a.goal.name and menu["chosen"] in offered
    assert menu["chooser"] == "ranking" and menu["p_chosen"] == 1.0
    assert all(isinstance(g["value"], float) for g in menu["goals"])
    best = max(menu["goals"], key=lambda g: g["value"])
    assert best["name"] == menu["chosen"]
    assert menu["adopted"] is True and menu["reason"] == "no_goal"
    assert {"lives", "level", "dots_left", "scatter_left", "gaps"} <= set(menu["state"])
    json.dumps(menu)
    # The next decision, with no new plan, carries no menu.
    a.decide(make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1016))
    assert "menus" not in a.note()


def test_a_model_chooser_logs_no_values():
    a = JevPlannerAgent(client=StubClient(), occupancy={}, blocking=True,
                        deaths=dict.fromkeys(REGIONS, 0), log_menu=True)
    _, _, note = first_plan(a)
    (menu,) = note["menus"]
    assert menu["chooser"] == "model"
    assert all(g["value"] is None for g in menu["goals"])
    assert menu["confidence"] == 0.7


def test_priming_logs_the_opening_menu():
    a = registry.create("code-planner-tactics", seed=1)
    a.log_menu = True
    a.prime(make_view(tile=(14, 24), heading=Direction.NONE, frame=400,
                      mode=GameMode.ATTRACT))
    assert a.primed
    primed = a.goal.name
    # The first decision plans again (the mode changes as play starts); the opening
    # menu must survive it - the first functional check lost it.
    a._last_mode = None
    a.decide(make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1000))
    menus = a.note()["menus"]
    assert [m["reason"] for m in menus] == ["primed", "mode_changed"]
    assert menus[0]["chosen"] == primed


def test_a_threaded_plan_logs_its_menu_when_adopted():
    """Jev's plans arrive on a thread; the menu is written on the decision that adopts
    the plan, with the lag it arrived after."""
    import time

    from agentic_pac_man.agents.jev_planner import MAX_GOAL_FRAMES

    a = JevPlannerAgent(client=StubClient(), occupancy={},
                        deaths=dict.fromkeys(REGIONS, 0), log_menu=True)
    first_plan(a)                                    # synchronous: no goal yet
    stale = 1000 + MAX_GOAL_FRAMES + 1
    a.decide(make_view(tile=(9, 24), heading=Direction.RIGHT, frame=stale))
    assert "menus" not in a.note()                   # requested, not yet adopted
    deadline = time.time() + 2
    while a._inflight and time.time() < deadline:
        time.sleep(0.01)
    a.decide(make_view(tile=(9, 24), heading=Direction.RIGHT, frame=stale + 16))
    (menu,) = a.note()["menus"]
    assert menu["reason"] == "stale" and menu["adopted"] is True
    assert menu["lag_frames"] == 16 and menu["frame"] == stale


def test_the_logged_control_plays_as_the_tactics_agent():
    a, b = (registry.create(n, seed=1) for n in ("code-planner-menu", "code-planner-tactics"))
    assert a.log_menu and not b.log_menu
    flags = ("race_check", "lookahead", "graded", "predict", "predict_lookahead",
             "wide_threats", "tunnel_escape", "tunnel_race", "escape_tunnel_abort",
             "escape_ignores_trailing", "escape_same_ghost", "endgame_energizers",
             "scatter_timing")
    assert [getattr(a, f) for f in flags] == [getattr(b, f) for f in flags]
    view = make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1000)
    assert a.decide(view) == b.decide(view) and a.goal.name == b.goal.name
