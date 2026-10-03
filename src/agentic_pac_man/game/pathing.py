"""Shortest paths through the maze, for policies with somewhere to go.

The useful primitive is not "path from Pac-Man to a dot" but **distance from every
tile to the nearest dot**, computed by one breadth-first search seeded with every
dot at once. A policy then picks its move with four dictionary lookups instead of
one search per candidate, and the whole thing is recomputed only when the dots
change - which, since dots only ever disappear, is a few dozen times a game.

The maze is unweighted and fully connected (294 tiles, verified), so BFS is exact
and cheap. The tunnel wrap is handled by :func:`maze.neighbours`, so no caller has
to know the maze is not a plain rectangle.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from . import maze

Tile = tuple[int, int]

#: Returned for a tile with no route to any target. The maze is connected, so this
#: only happens when there are no targets at all.
UNREACHABLE = -1


def distance_field(targets: Iterable[Tile]) -> dict[Tile, int]:
    """Steps from each walkable tile to the nearest target.

    One multi-source BFS: every target starts at distance 0 and the frontier
    expands outward, so a single pass answers "how far to the closest one" for
    the entire maze.
    """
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
