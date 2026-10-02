"""Tier 1: choose uniformly among legal moves, at genuine decision points.

This is the policy DESIGN.md specifies, and the first one that knows the maze
exists. It still knows nothing about dots or ghosts - it is a baseline, not an
attempt to play well - but every move it makes is a real choice between real
options, which makes its decision records meaningful as eval data in a way the
tier-0 walk's are not.

The policy is now two lines, because the hard part is not here. Deciding *when* to
decide was three separate bugs when it lived in this file: arrival has to be
tracked against the previous frame's tile rather than the last tile decided on,
dead ends are decision points, and a blocked heading is itself a reason to decide.
All of that is now the runner's job, declared by ``Trigger.DECISION_POINT`` in the
registry, so every agent gets it rather than each one rediscovering it.

Pac-Man buffers the desired heading and commits the turn when geometry allows, so a
direction chosen a frame or two early is held and applied at the right moment.
Nothing here needs to be frame-perfect.
"""

from __future__ import annotations

import random

from ..game.state import GameView
from .base import Instruction


class RandomIntersectionAgent:
    """Uniform random choice among legal moves, asked only when it matters."""

    def __init__(self, seed: int = 1337) -> None:
        self.name = "random-intersection"
        self.seed = seed
        self.rng = random.Random(seed)
        self.decisions = 0

    def decide(self, view: GameView) -> Instruction:
        moves = view.legal_moves
        if not moves:
            # Reachable only if asked while off the playfield, which the
            # DECISION_POINT trigger prevents. Holding is the honest answer.
            return Instruction.HOLD
        self.decisions += 1
        return Instruction.of(self.rng.choice(moves))
