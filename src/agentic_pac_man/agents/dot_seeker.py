"""Greedy dot seeking: head for the nearest remaining dot.

The first policy with an *objective* rather than a distribution. `random-walk`
samples uniformly, `random-intersection` samples uniformly among legal moves; this
one actually wants something, which is what should make the score jump rather than
drift.

How it chooses
--------------
At each decision point it scores every legal move by how far the resulting tile is
from the nearest remaining dot, and takes the smallest. Because the distances come
from a single multi-source breadth-first search over the whole maze
(:mod:`agentic_pac_man.game.pathing`), that is four dictionary lookups rather than
four searches.

Scoring the *destination* tile rather than pathing from Pac-Man is what keeps the
choice legal for free: reversal is already excluded from ``legal_moves`` unless it
is the only way out, so the move it picks is always one the maze permits.

Energizers count as targets. They are edible and worth more than a dot, and
without ghost awareness there is nothing else to say about them - deciding when an
energizer is worth a detour needs to know where the ghosts are, which is the next
rung's problem.

What it still does not know
---------------------------
Ghosts. It will path straight through Blinky to reach a dot two tiles beyond him.
That is the point of keeping it a separate rung: it isolates "having a goal" from
"avoiding danger", so the contribution of each is measurable.
"""

from __future__ import annotations

import random

from ..game import pathing
from ..game.state import GameView
from ..mame.protocol import Direction
from .base import Instruction

Tile = tuple[int, int]


class DotSeekerAgent:
    """Greedy nearest-dot seeking, with random tie-breaking."""

    def __init__(self, seed: int = 1337) -> None:
        self.name = "dot-seeker"
        self.seed = seed
        self.rng = random.Random(seed)
        self.decisions = 0
        #: Decisions made with no dot information, which fall back to a random
        #: legal move. Worth counting: a high number means the dot sampling
        #: cadence is too slow for this policy, not that the policy is bad.
        self.blind_decisions = 0

        #: The distance field, rebuilt only when the target set changes. Dots only
        #: ever disappear, so this is a few dozen rebuilds a game rather than one
        #: per decision.
        self._targets: frozenset[Tile] | None = None
        self._field: dict[Tile, int] = {}

    def _distance_field(self, targets: frozenset[Tile]) -> dict[Tile, int]:
        if targets != self._targets:
            self._targets = targets
            self._field = pathing.distance_field(targets)
        return self._field

    def decide(self, view: GameView) -> Instruction:
        moves = view.legal_moves
        if not moves:
            return Instruction.HOLD

        self.decisions += 1
        targets = _targets_of(view)

        if view.tile is None or not targets:
            # No dots sampled yet, or none left (a level is about to clear).
            # A random legal move keeps Pac-Man moving; holding could stall him
            # against a wall.
            self.blind_decisions += 1
            return Instruction.of(self.rng.choice(moves))

        field = self._distance_field(targets)

        best: list[Direction] = []
        best_distance = None
        for move in moves:
            destination = _maze_step(view.tile, move)
            distance = pathing.distance_to_nearest(field, destination)
            if distance == pathing.UNREACHABLE:
                continue
            if best_distance is None or distance < best_distance:
                best_distance, best = distance, [move]
            elif distance == best_distance:
                best.append(move)

        if not best:
            self.blind_decisions += 1
            return Instruction.of(self.rng.choice(moves))

        # Ties are broken randomly rather than by direction order, so the policy
        # has no systematic bias and a seeded run stays reproducible.
        return Instruction.of(self.rng.choice(best))


def _targets_of(view: GameView) -> frozenset[Tile]:
    """Everything edible. Energizers are dots that are worth more."""
    dots = view.dots or frozenset()
    energizers = view.energizers or frozenset()
    return frozenset(dots | energizers)


def _maze_step(tile: Tile, direction: Direction) -> Tile | None:
    from ..game import maze

    return maze.step(tile, direction)
