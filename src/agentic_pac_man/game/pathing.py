"""Shortest paths through the maze, for policies with somewhere to go.

The useful primitive is not "path from Pac-Man to a dot" but **distance from every
tile to the nearest dot**, computed by one breadth-first search seeded with every
dot at once. A policy then picks its move with four dictionary lookups instead of
one search per candidate, and the whole thing is recomputed only when the dots
change - which, since dots only ever disappear, is a few dozen times a game.

The maze is unweighted and fully connected (294 tiles, verified), so BFS is exact
and cheap. The tunnel wrap is handled by :func:`maze.neighbours`, so no caller has
to know the maze is not a plain rectangle.

:func:`distance_field` also takes an optional per-tile `toll`, which makes it a
uniform-cost search rather than a BFS. That exists because some tiles are walkable
but *unwanted* - an uneaten energizer the planner is saving for later, say. A toll
cannot be expressed by removing the tile, because removal would make a corridor
impassable and the maze has corridors with no alternative; and it cannot be expressed
by penalising the chosen destination, because a tile mid-corridor is crossed without
any decision being taken on it. Only the route's own cost can carry it.
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Iterable, Mapping

from . import maze

Tile = tuple[int, int]

#: Returned for a tile with no route to any target. The maze is connected, so this
#: only happens when there are no targets at all.
UNREACHABLE = -1


def distance_field(
    targets: Iterable[Tile],
    toll: Mapping[Tile, int] | None = None,
) -> dict[Tile, int]:
    """Steps from each walkable tile to the nearest target.

    One multi-source BFS: every target starts at distance 0 and the frontier
    expands outward, so a single pass answers "how far to the closest one" for
    the entire maze.

    `toll` adds a cost for *crossing* a tile, which turns the search into a
    uniform-cost one. A tile with a toll stays passable - the maze has corridors
    with no alternative, so a veto could strand a goal - it just costs more, and the
    route around it wins when the detour is cheaper than the toll. See the module
    docstring for why a destination-only penalty cannot do this job.
    """
    if not toll:
        field: dict[Tile, int] = {}
        queue: deque[Tile] = deque()
        for tile in targets:
            if maze.is_open(*tile) and tile not in field:
                field[tile] = 0
                queue.append(tile)

        while queue:
            current = queue.popleft()
            step = field[current] + 1
            for neighbour in maze.neighbours(current):
                if neighbour not in field:
                    field[neighbour] = step
                    queue.append(neighbour)
        return field

    # Tolled: equal step costs no longer mean the frontier is ordered by distance,
    # so the queue has to be a priority queue. The field records the cost of
    # reaching a target *from* each tile, with the toll of every tile crossed on
    # the way - including the starting tile's own, so stepping onto a tolled tile
    # is itself discouraged.
    best: dict[Tile, int] = {}
    heap: list[tuple[int, Tile]] = []
    for tile in targets:
        if maze.is_open(*tile):
            cost = int(toll.get(tile, 0))
            if tile not in best or cost < best[tile]:
                best[tile] = cost
                heapq.heappush(heap, (cost, tile))

    while heap:
        cost, current = heapq.heappop(heap)
        if cost > best.get(current, cost):
            continue
        for neighbour in maze.neighbours(current):
            step = cost + 1 + int(toll.get(neighbour, 0))
            if neighbour not in best or step < best[neighbour]:
                best[neighbour] = step
                heapq.heappush(heap, (step, neighbour))
    return best


def distance_to_nearest(field: dict[Tile, int], tile: Tile | None) -> int:
    """Look up a tile in a distance field, or :data:`UNREACHABLE`."""
    if tile is None:
        return UNREACHABLE
    return field.get(tile, UNREACHABLE)


def path_to_nearest(start: Tile, targets: Iterable[Tile]) -> list[Tile]:
    """The actual tile-by-tile route, for tests and debugging.

    Policies use :func:`distance_field` instead - they only need to know which
    neighbour is closest, not the whole route.
    """
    target_set = {t for t in targets if maze.is_open(*t)}
    if not target_set or not maze.is_open(*start):
        return []
    if start in target_set:
        return [start]

    came_from: dict[Tile, Tile | None] = {start: None}
    queue: deque[Tile] = deque([start])
    while queue:
        current = queue.popleft()
        for neighbour in maze.neighbours(current):
            if neighbour in came_from:
                continue
            came_from[neighbour] = current
            if neighbour in target_set:
                route = [neighbour]
                while came_from[route[-1]] is not None:
                    route.append(came_from[route[-1]])  # type: ignore[arg-type]
                return list(reversed(route))
            queue.append(neighbour)
    return []
