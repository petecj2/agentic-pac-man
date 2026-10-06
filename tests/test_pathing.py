"""Shortest paths through the maze. Pure logic, no emulator."""

from __future__ import annotations

from agentic_pac_man.game import maze, pathing

OPEN = maze.all_open_tiles()
A_DOT = sorted(maze.INITIAL_DOTS)[0]


def test_distance_field_covers_the_whole_maze():
    """294 tiles, fully connected, so every tile has a route to some dot."""
    field = pathing.distance_field(maze.INITIAL_DOTS)
    assert len(field) == len(OPEN)


def test_a_target_tile_is_distance_zero():
    field = pathing.distance_field(maze.INITIAL_DOTS)
    assert field[A_DOT] == 0


def test_distance_matches_the_actual_route_length():
    """The field and the explicit path must agree, or one of them is wrong."""
    target = {(1, 2)}
    field = pathing.distance_field(target)
    start = (26, 30)
    route = pathing.path_to_nearest(start, target)
    assert route[0] == start
    assert route[-1] in target
    assert field[start] == len(route) - 1


def test_neighbours_differ_by_exactly_one_step():
    field = pathing.distance_field(maze.INITIAL_DOTS)
    for tile in OPEN:
        for neighbour in maze.neighbours(tile):
            assert abs(field[tile] - field[neighbour]) <= 1


def test_no_targets_gives_an_empty_field():
    assert pathing.distance_field([]) == {}


def test_wall_targets_are_ignored():
    wall = next((c, r) for r in range(maze.ROWS) for c in range(maze.COLS)
                if not maze.is_open(c, r))
    assert pathing.distance_field([wall]) == {}


def test_distance_to_nearest_handles_absence():
    field = pathing.distance_field({(1, 2)})
    assert pathing.distance_to_nearest(field, None) == pathing.UNREACHABLE
    wall = next((c, r) for r in range(maze.ROWS) for c in range(maze.COLS)
                if not maze.is_open(c, r))
    assert pathing.distance_to_nearest(field, wall) == pathing.UNREACHABLE


def test_the_tunnel_is_used_when_it_is_shorter():
    """A route across the wrap must be found, or the maze is a rectangle to BFS."""
    left_mouth = (0, maze.TUNNEL_ROW)
    right_mouth = (27, maze.TUNNEL_ROW)
    field = pathing.distance_field({right_mouth})
    # One step through the tunnel, versus the long way round the maze.
    assert field[left_mouth] == 1


def test_path_is_contiguous_and_walkable():
    route = pathing.path_to_nearest((26, 30), {(1, 2)})
    assert route
    for tile in route:
        assert maze.is_open(*tile)
    for current, nxt in zip(route, route[1:]):
        assert nxt in maze.neighbours(current)


def test_path_from_a_target_is_just_that_tile():
    assert pathing.path_to_nearest(A_DOT, maze.INITIAL_DOTS) == [A_DOT]


def test_path_from_a_wall_is_empty():
    wall = next((c, r) for r in range(maze.ROWS) for c in range(maze.COLS)
                if not maze.is_open(c, r))
    assert pathing.path_to_nearest(wall, maze.INITIAL_DOTS) == []


def test_path_with_no_targets_is_empty():
    assert pathing.path_to_nearest((14, 24), []) == []


def test_a_single_dot_is_reachable_from_everywhere():
    """Connectivity again, but through the pathing code rather than the grid."""
    field = pathing.distance_field({A_DOT})
    assert len(field) == len(OPEN)


# -- tolled fields: walkable but unwanted tiles ------------------------------
#
# A `clear_region` plan used to walk straight over the energizers in the bottom
# corners, spending them at 17-28 dots with two ghosts still in the house. They sit
# on row 24, Pac-Man's own starting row, so the bottom sweep crosses them without
# ever taking a decision on them - which is why a destination-only penalty cannot
# fix it and the route's own cost has to carry the toll.


def test_no_toll_is_the_same_field_as_before():
    """The fast path must stay the fast path: every existing caller passes no toll
    and must get identical numbers."""
    targets = [(1, 4), (26, 24)]
    assert pathing.distance_field(targets) == pathing.distance_field(targets, {})
    assert pathing.distance_field(targets, None) == pathing.distance_field(targets)


def test_a_toll_raises_the_cost_of_crossing_that_tile():
    """Tolls every tile adjacent to the target, so there is no untolled way in. The
    maze is full of loops, so tolling one tile on *a* shortest path proves nothing -
    an equal-length alternative usually exists."""
    target = (26, 24)
    ring = {t: 50 for t in maze.neighbours(target)}
    plain = pathing.distance_field([target])
    tolled = pathing.distance_field([target], ring)
    assert tolled[(15, 24)] == plain[(15, 24)] + 50


def test_a_tolled_tile_stays_passable():
    """A veto could strand a goal - the maze has corridors with no alternative - so
    this is a price, not a wall."""
    targets = [(26, 24)]
    everywhere = {t: 100 for t in maze.all_open_tiles()}
    tolled = pathing.distance_field(targets, everywhere)
    assert tolled.get((15, 24), pathing.UNREACHABLE) != pathing.UNREACHABLE


def test_the_route_goes_around_rather_than_paying_a_huge_toll():
    """A toll is only worth having if the search will actually detour. Tolling one
    of two ways round a loop must leave the cost near the detour's length, not near
    the toll."""
    target = (26, 24)
    start = (15, 24)
    plain = pathing.distance_field([target])[start]
    # A tile on one shortest route, but not a bottleneck: the loop offers another.
    route = pathing.path_to_nearest(start, [target])
    on_route = route[len(route) // 2]
    dear = pathing.distance_field([target], {on_route: 10_000})[start]
    assert dear < 10_000, "paid the toll instead of going around"
    assert dear >= plain, "a detour cannot be shorter than the shortest path"


def test_a_toll_on_the_target_itself_is_counted():
    """So that heading *to* an unwanted tile is discouraged too, not only crossing
    one on the way somewhere else."""
    assert pathing.distance_field([(26, 24)], {(26, 24): 7})[(26, 24)] == 7
    assert pathing.distance_field([(26, 24)])[(26, 24)] == 0


def test_tolled_distances_are_still_exact_where_no_toll_applies():
    """A region of the maze away from every toll must measure the same as before,
    or the search has stopped being a shortest-path search."""
    targets = [(26, 24)]
    plain = pathing.distance_field(targets)
    tolled = pathing.distance_field(targets, {(1, 4): 500})
    near = [t for t in maze.all_open_tiles() if plain.get(t, 99) < 5]
    assert all(tolled[t] == plain[t] for t in near)


# -- directed fields: Pac-Man cannot reverse ---------------------------------
#
# The undirected field reports distances Pac-Man is unable to achieve, and that cost
# whole lives. In live play `nearest` hit 1 three times in one life while the
# remaining-target count moved 17 to 16: the dot was one tile *behind* him, no legal
# move reached it, and he orbited the same circuit passing a tile away from the same
# dots until he died.


def test_a_target_behind_pacman_is_not_one_step_away():
    """The bug, in one assertion. The undirected field says 1; the real cost is the
    way round."""
    from agentic_pac_man.game.maze import Direction
    tile, heading = (24, 27), Direction.LEFT
    dot = maze.step(tile, heading.opposite)
    assert pathing.distance_to_nearest(pathing.distance_field({dot}), tile) == 1
    directed = pathing.directed_cost(pathing.directed_field({dot}), tile, heading)
    assert directed > 1, "a dot behind him must not read as adjacent"
    assert directed == 21


def test_a_target_straight_ahead_is_unchanged():
    from agentic_pac_man.game.maze import Direction
    tile, heading = (24, 27), Direction.LEFT
    dot = maze.step(tile, heading)
    assert pathing.distance_to_nearest(pathing.distance_field({dot}), tile) == 1
    assert pathing.directed_cost(pathing.directed_field({dot}), tile, heading) == 1


def test_standing_on_a_target_costs_nothing_whatever_the_heading():
    from agentic_pac_man.game.maze import Direction
    field = pathing.directed_field({(15, 24)})
    for h in (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT):
        assert pathing.directed_cost(field, (15, 24), h) == 0


def test_none_is_not_treated_as_a_heading():
    """NONE is a member of the enum and is its own opposite, so including it would
    create states from which nothing counts as a reversal."""
    from agentic_pac_man.game.maze import Direction
    field = pathing.directed_field({(15, 24)})
    assert all(h is not Direction.NONE for (_t, h) in field)


def test_the_state_space_is_tiles_times_four():
    from agentic_pac_man.game.maze import Direction
    field = pathing.directed_field({(15, 24)})
    assert len(field) <= 4 * len(maze.all_open_tiles())
    assert len(field) > 3 * len(maze.all_open_tiles()), "most states must be reachable"


def test_a_directed_cost_is_never_cheaper_than_the_undirected_one():
    """It is the same maze with fewer moves allowed, so every cost can only rise."""
    from agentic_pac_man.game.maze import Direction
    targets = {(15, 24), (1, 4)}
    un, di = pathing.distance_field(targets), pathing.directed_field(targets)
    for (tile, heading), cost in di.items():
        assert cost >= un[tile], f"{tile} {heading} directed {cost} < undirected {un[tile]}"


def test_an_unknown_state_is_unreachable():
    from agentic_pac_man.game.maze import Direction
    field = pathing.directed_field({(15, 24)})
    assert pathing.directed_cost(field, None, Direction.UP) == pathing.UNREACHABLE
    assert pathing.directed_cost(field, (0, 0), Direction.UP) == pathing.UNREACHABLE


def test_tolls_apply_to_directed_fields_too():
    from agentic_pac_man.game.maze import Direction
    target, tile, heading = (26, 24), (15, 24), Direction.LEFT
    plain = pathing.directed_cost(pathing.directed_field({target}), tile, heading)
    ring = {t: 50 for t in maze.neighbours(target)}
    tolled = pathing.directed_cost(
        pathing.directed_field({target}, ring), tile, heading)
    assert tolled == plain + 50


def test_no_toll_matches_the_untolled_directed_field():
    t = {(26, 24)}
    assert pathing.directed_field(t) == pathing.directed_field(t, {})
