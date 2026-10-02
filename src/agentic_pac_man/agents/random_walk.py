"""A naive random-walk policy. The stopgap before the real thing.

This is NOT the random-at-intersections agent the design calls for. It cannot be
yet: choosing among *legal* moves at an *intersection* needs Pac-Man's tile
position (step 4 must verify the address) and the maze wall grid (step 5). This
agent has neither, so it just picks a random direction on a fixed frame cadence
and lets the hardware sort out which turns are actually possible.

That is less silly than it sounds, because Pac-Man buffers the desired heading
and commits the turn only when tile geometry allows: an impossible direction is
simply ignored, and Pac-Man carries on. So a random direction every ~10 frames
produces real, watchable movement. It is just unprincipled - it has no idea where
the walls, dots or ghosts are, and it will happily hold a direction into a corner
until a ghost arrives.

Replaced in step 6 by the agent that chooses uniformly among legal moves at
genuine decision points.
"""

from __future__ import annotations

import random

from ..game.state import GameView
from ..mame.protocol import Direction
from .base import Instruction

#: The four real headings. Direction.NONE is not a choice an agent makes.
MOVES = (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT)


class RandomWalkAgent:
    """Uniform random direction, re-rolled on a fixed cadence.

    ``avoid_reversal`` drops the direction straight back the way we came. Without
    maze knowledge this is the one piece of structure worth keeping: reversing
    immediately undoes the previous decision, so a pure uniform walk spends most
    of its time oscillating in place rather than covering the maze.
    """

    def __init__(
        self, seed: int = 1337, avoid_reversal: bool = True, decide_every: int = 10
    ) -> None:
        self.name = "random-walk"
        self.seed = seed
        self.avoid_reversal = avoid_reversal
        #: Frames between re-rolls. A Pac-Man tile is 8px and Pac-Man covers
        #: roughly 0.8px per frame, so ~10 frames is about one tile.
        self.decide_every = decide_every
        self.rng = random.Random(seed)
        self.last = Direction.NONE

    def decide(self, view: GameView) -> Instruction:
        """Re-roll on a fixed frame cadence, ignoring everything about the game.

        Keeps its own cadence rather than declaring a trigger: a fixed frame
        interval is the policy here, not a concession to cost.
        """
        if view.frame % self.decide_every:
            return Instruction.HOLD
        choices = list(MOVES)
        if self.avoid_reversal and self.last is not Direction.NONE:
            without_reversal = [d for d in choices if d is not self.last.opposite]
            # Guard the empty case defensively; with four headings it cannot
            # happen, but a future MOVES of length 1 should not crash.
            choices = without_reversal or choices
        chosen = self.rng.choice(choices)
        self.last = chosen
        return Instruction.of(chosen)
