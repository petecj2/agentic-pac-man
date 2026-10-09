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


# -- the exploration arm (9.11 step 2) --------------------------------------------------

import collections  # noqa: E402

from agentic_pac_man.agents.jev_planner import (  # noqa: E402
    CANDIDATE_KINDS, SWEEP_RADIUS, Goal, half_of)
from agentic_pac_man.game import maze, pathing  # noqa: E402


def explorer(rate=None):
    a = registry.create("code-planner-explore", seed=1)
    if rate is not None:
        a.explore_rate = rate
    return a


def test_candidates_are_on_the_explorer_menu_only():
    view = make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1000)
    kinds = {g.kind for g in explorer().candidates(view)}
    assert CANDIDATE_KINDS <= kinds
    plain = {g.kind for g in registry.create("code-planner-menu", seed=1).candidates(view)}
    assert not (CANDIDATE_KINDS & plain)


def test_the_ranking_never_chooses_a_candidate():
    a = explorer(rate=0.0)
    view = make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1000)
    goals = a.candidates(view)
    chosen = a._choose(view, goals)
    assert chosen.kind not in CANDIDATE_KINDS and a._last_choice_p == 1.0
    assert all(a._last_values.get(g.name) is None for g in goals if g.kind in CANDIDATE_KINDS)


def test_exploration_draws_kind_first_and_logs_the_probability():
    a = explorer(rate=1.0)
    view = make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1000)
    goals = a.candidates(view)
    by_kind = collections.Counter(g.kind for g in goals)
    seen = collections.Counter()
    for _ in range(600):
        g = a._choose(view, goals)
        seen[g.kind] += 1
        assert a._last_explored
        assert a._last_choice_p == round(1.0 / (len(by_kind) * by_kind[g.kind]), 6)
    # Kind-first: each kind drawn about equally, however many goals it has.
    share = {k: n / 600 for k, n in seen.items()}
    assert set(share) == set(by_kind)
    assert all(abs(v - 1 / len(by_kind)) < 0.08 for v in share.values())


def test_the_chosen_probability_mixes_ranking_and_draw():
    a = explorer(rate=0.2)
    view = make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1000)
    goals = a.candidates(view)
    kinds = collections.Counter(g.kind for g in goals)
    for _ in range(50):
        g = a._choose(view, goals)
        draw = 0.2 / (len(kinds) * kinds[g.kind])
        best = max((x for x in goals if x.kind not in CANDIDATE_KINDS),
                   key=lambda x: a._last_values[x.name])
        expect = (0.8 if g is best else 0.0) + draw
        assert a._last_choice_p == round(expect, 6)


def test_halves_partition_each_quadrant():
    view = make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1000)
    halves = [g for g in explorer().candidates(view) if g.kind == "clear_half"]
    assert len(halves) == 8
    for g in halves:
        assert {half_of(t) for t in g.targets} == {g.facts["half"]}


def sweep_goal(a, view):
    return next(g for g in a.candidates(view) if g.kind == "energizer_sweep")


def test_a_sweep_takes_the_pellet_then_the_dots_near_it():
    a = explorer(rate=0.0)
    view = make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1000)
    goal = sweep_goal(a, view)
    pellet = goal.targets & maze.ENERGIZER_TILES
    assert len(pellet) == 1
    field = pathing.distance_field(pellet)
    assert all(pathing.distance_to_nearest(field, t) <= SWEEP_RADIUS
               for t in goal.targets - pellet)
    a.goal, a._goal_frame = goal, 1000
    a._last_mode = a._mode(view)
    a.decide(make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1016))
    assert a._last_route["live_targets"] == 1                  # the pellet alone
    eaten = make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1032,
                      frightened=True, ghosts=())
    eaten = dataclasses_replace(eaten, energizers=frozenset(maze.ENERGIZER_TILES) - pellet)
    assert not goal.achieved(eaten)                            # window open, dots left
    # Its own pellet's mode change must not end it.
    assert a._replan_reason(eaten) != "mode_changed"
    calm = dataclasses_replace(eaten, frightened=False)
    assert goal.achieved(calm)                                 # window over


def dataclasses_replace(view, **kw):
    import dataclasses
    return dataclasses.replace(view, **kw)


# -- the learned planner (9.11 step 4) --------------------------------------------------

from agentic_pac_man.agents.death_model import FEATURES, DeathModel  # noqa: E402


class FixedRisk:
    """A death model stub: risk by goal kind."""

    def __init__(self, by_kind, default=0.5):
        self.by_kind, self.default = by_kind, default

    def risk(self, kind, facts, state):
        return self.by_kind.get(kind, self.default)


def learned_choice(by_kind, margin=0.10):
    a = registry.create("code-planner-learned", seed=1)
    a.death_model, a.safety_margin = FixedRisk(by_kind), margin
    view = make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1000)
    goals = a.candidates(view)
    ranked = registry.create("code-planner-no-escape", seed=1)
    ranked_pick = ranked._choose(view, [g for g in goals if g.kind not in CANDIDATE_KINDS])
    return a, a._choose(view, goals), ranked_pick


def test_the_ranking_stands_unless_another_option_is_much_safer():
    # Every option equally risky: the ranking's pick stands.
    a, chosen, ranked = learned_choice({}, margin=0.10)
    assert chosen.name == ranked.name
    # Half-quadrants 15 points safer than everything else: the safest half is taken.
    a, chosen, ranked = learned_choice({"clear_half": 0.35})
    assert chosen.kind == "clear_half"
    # Only 5 points safer, under the margin: the ranking's pick stands.
    a, chosen, ranked = learned_choice({"clear_half": 0.45})
    assert chosen.name == ranked.name


def test_the_learned_menu_logs_each_risk():
    a = registry.create("code-planner-learned", seed=1)
    a, view, note = first_plan(a)
    (menu,) = note["menus"]
    assert all(0.0 <= g["risk"] <= 1.0 for g in menu["goals"])
    assert {"lives", "dots_left", "scatter_left", "gaps"} <= set(menu["state"])


def test_the_shipped_model_loads_and_is_fast():
    import time

    model = DeathModel.load()
    assert model.meta["horizon_frames"] == 1200 and len(model.trees) > 0
    a = registry.create("code-planner-learned", seed=1)
    view = make_view(tile=(9, 24), heading=Direction.RIGHT, frame=1000)
    a.decide(view)
    goals = a.candidates(view)
    t = time.perf_counter()
    for _ in range(20):
        a._choose(view, goals)
    per_plan_ms = (time.perf_counter() - t) / 20 * 1000
    assert per_plan_ms < 8, per_plan_ms        # a plan must fit well inside a frame


def test_a_model_on_other_features_is_refused():
    import pytest
    with pytest.raises(ValueError):
        DeathModel({"features": list(FEATURES)[:-1], "baseline": 0.0, "trees": []})
