"""code-pattern (AGENT-LADDER 9.12): the recorded route, the holds the follower uses, and
the handover to the fallback."""

from __future__ import annotations

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.base import Instruction
from agentic_pac_man.agents.pattern import PatternAgent, Route, direction, load_route
from agentic_pac_man.game import maze
from agentic_pac_man.game.maze import Direction

from test_jev_planner import make_view
from test_preturn import Scripted


def test_the_route_is_a_walk_over_open_tiles_covering_every_dot():
    tiles = load_route()
    assert all(maze.is_open(*t) for t in tiles)
    for a, b in zip(tiles, tiles[1:]):
        direction(a, b)          # raises unless adjacent
    assert set(maze.INITIAL_DOTS) <= set(tiles)
    assert set(maze.ENERGIZER_TILES) <= set(tiles)


def test_a_corner_exit_is_held_from_the_corridor_before_it():
    route = Route(load_route())
    for k in range(1, len(route.moves) - 1):
        if route.key[k]:
            continue
        m = next((m for m in range(k + 1, len(route.moves)) if route.key[m]), None)
        if m is None:
            continue
        exit_ = route.moves[m]
        if exit_ is route.moves[k].opposite:
            assert route.hold(k) is route.moves[k]
        else:
            assert route.hold(k) is exit_
            # ... which is a wall here unless it is the way on: no side openings.
            assert exit_ is route.moves[k] or maze.step(route.tiles[k], exit_) is None


def test_a_reversal_is_held_only_on_its_tile():
    route = Route(load_route())
    reversals = [k for k in range(1, len(route.moves))
                 if route.moves[k] is route.moves[k - 1].opposite]
    assert reversals
    for k in reversals:
        assert route.hold(k) is route.moves[k]
        assert route.hold(k - 1) is route.moves[k - 1]


def follower(route=None):
    inner = Scripted(Direction.UP)
    return PatternAgent(inner, name="t", route=route), inner


def test_the_follower_walks_the_route_without_asking_the_fallback():
    agent, inner = follower()
    tiles = agent.route.tiles
    for k, tile in enumerate(tiles[:40]):
        reply = agent.decide(make_view(tile=tile, frame=1000 + k))
        assert reply == Instruction.of(agent.route.hold(k))
    assert inner.calls == 0 and agent.following and agent.index == 39
    assert agent.note() == {"pattern": 39, "pattern_level": 1}


def test_off_the_route_the_fallback_plays_at_decision_points_only():
    agent, inner = follower()
    route = agent.route
    # A corridor tile two past a decision tile, where the next corner's exit - a wall
    # here - is being held, and the tile behind it is a corridor tile too.
    k = next(k for k in range(3, len(route.moves))
             if not any(route.key[k - 2:k + 1]) and not maze.is_decision_point(route.tiles[k - 1])
             and route.hold(k) is not route.moves[k])
    held = route.hold(k)
    for j, tile in enumerate(route.tiles[:k + 1]):
        agent.decide(make_view(tile=tile, frame=1000 + j))
    assert agent.following and inner.calls == 0
    # Pac-Man is back on the tile behind - not the route's next - with the exit held.
    here = route.tiles[k - 1]
    agent.decide(make_view(tile=here, frame=2000, heading=held))
    assert not agent.following and agent.stop_reason.startswith("off route")
    assert agent._moving is route.moves[k - 1].opposite
    frame = 2001
    while True:
        nxt = maze.step(here, agent._moving)
        if nxt is None or maze.is_decision_point(nxt):
            break
        agent.decide(make_view(tile=nxt, frame=frame, heading=held))
        here, frame = nxt, frame + 1
    # In the corridor the held input is a wall; the fallback is not asked for it ...
    assert inner.calls == 0
    # ... and is asked on arriving at the decision tile.
    agent.decide(make_view(tile=nxt, frame=frame, heading=held))
    assert inner.calls == 1


def test_a_lost_life_or_level_two_ends_the_pattern():
    agent, _ = follower()
    agent.decide(make_view(tile=agent.route.tiles[0]))
    view = make_view(tile=agent.route.tiles[1])
    view.lives = 2
    agent.decide(view)
    assert agent.stop_reason == "life lost"
    agent, _ = follower()
    view = make_view(tile=agent.route.tiles[0])
    view.level = 2
    agent.decide(view)
    assert agent.stop_reason == "level 2"


def test_registered_per_frame_with_a_lockstep_twin():
    a = registry.create("code-pattern", seed=1)
    assert isinstance(a, PatternAgent) and a.name == "code-pattern"
    assert registry.get("code-pattern").trigger.value == "every_frame"
    assert registry.get("code-pattern").mechanism == "realtime"
    assert registry.get("code-pattern-lockstep").mechanism == "block"


def test_the_mid_fruit_routes_cover_every_dot_on_their_levels():
    from agentic_pac_man.agents.pattern import mid_fruit_routes
    routes = mid_fruit_routes()
    assert sorted(routes) == [1, 2, 3, 4]
    for level, tiles in routes.items():
        Route(tiles)                         # every step adjacent
        if level < 4:                        # level 4 hands over before the last dots
            assert set(maze.INITIAL_DOTS) | set(maze.ENERGIZER_TILES) <= set(tiles)
    assert routes[4] == routes[3][:len(routes[4])]


def test_each_level_with_a_route_is_followed_from_its_start():
    a = registry.create("code-pattern-mid-fruit", seed=1)
    two = a.routes[2].tiles
    a.decide(make_view(tile=a.routes[1].tiles[0]))
    view = make_view(tile=a.routes[1].tiles[1]); view.lives = 2
    a.decide(view)                           # a death on level 1 ...
    assert not a.following and a.stop_reason == "life lost"
    for k, tile in enumerate(two[:5]):       # ... and level 2 starts its own route
        view = make_view(tile=tile, frame=5000 + k); view.level, view.lives = 2, 2
        assert a.decide(view) == Instruction.of(a.routes[2].hold(k))
    assert a.following and a.route is a.routes[2]
    assert [e["level"] for e in a.levels] == [1, 2] and a.levels[0]["stop"] == "life lost"
    view = make_view(tile=two[5]); view.level, view.lives = 5, 2
    a.decide(view)                           # no route for level 5
    assert not a.following and a.levels[-1]["stop"] == "level 5"


def test_the_apple_route_covers_every_dot_and_plays_from_level_five():
    from agentic_pac_man.agents.pattern import APPLE_CUT, APPLE_FILE, apple_routes
    full = load_route(APPLE_FILE)
    Route(full)
    assert set(maze.INITIAL_DOTS) | set(maze.ENERGIZER_TILES) <= set(full)
    routes = apple_routes()
    assert routes[5] == full[:APPLE_CUT] and routes[16] == routes[5] and routes[255] == routes[5]
    assert routes[4] == apple_routes()[4]
    a = registry.create("code-pattern-apple", seed=1)
    view = make_view(tile=routes[5][0]); view.level = 9
    a.decide(view)
    assert a.following and a.route is a.routes[9]


def _pixel_of(tile, offset=(4, 4)):
    from agentic_pac_man.game import vram
    return ((tile[0] + vram.PIXEL_COL_OFFSET) * vram.TILE_PX + offset[0],
            tile[1] * vram.TILE_PX + offset[1])


def walk_towards_reversal(px_per_state, skew=0):
    route = Route(load_route())
    k = next(k for k in range(1, len(route.moves)) if route.moves[k] is route.moves[k - 1].opposite)
    before = route.tiles[k - 1]
    agent = PatternAgent(Scripted(Direction.UP), name="t", route=route.tiles, lead=True)
    agent._level, agent.following, agent._started, agent.index = 1, True, True, k - 1
    step = maze.STEPS[route.moves[k - 1]]
    # Start at the tile's far edge from the reversal tile.
    centre = _pixel_of(before, (skew if step[0] >= 0 else 7 - skew,
                                skew if step[1] >= 0 else 7 - skew))
    sent = []
    for s in range(0, 12, px_per_state):
        p = (centre[0] + step[0] * s, centre[1] + step[1] * s)
        view = make_view(tile=maze.tile_of_pixel(*p), frame=1)
        view.pixel = p
        reply = agent.decide(view)
        if maze.tile_of_pixel(*p) != before:
            break
        sent.append((p, reply))
    return route, k, step, sent


def test_with_lead_a_reversal_is_sent_early_enough_to_land_inside_its_tile():
    found = False
    for skew in (0, 1):                      # which pixels the states fall on
        route, k, step, sent = walk_towards_reversal(2, skew)
        rev = Instruction.of(route.moves[k])
        early = [p for p, r in sent if r == rev]
        found = found or bool(early)
        # Sent only once the input, landing two pixels on, is at least a pixel inside.
        for p in early:
            landing = (p[0] + 2 * step[0], p[1] + 2 * step[1])
            assert maze.tile_of_pixel(*landing) == route.tiles[k]
    # At two pixels a state (human speed) it is sent from the tile before on one of them.
    assert found


def test_with_lead_lockstep_timing_is_unchanged():
    route, k, _, sent = walk_towards_reversal(1)
    assert all(r != Instruction.of(route.moves[k]) for _, r in sent)


def test_without_lead_the_follower_waits_to_see_the_tile():
    agent, _ = follower()
    assert agent.lead is False
