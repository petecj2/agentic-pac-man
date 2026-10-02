"""Tier 1: choose uniformly among legal moves, at genuine decision points.

This is the policy DESIGN.md specifies, and the first one that knows the maze
exists. It still knows nothing about dots or ghosts - it is a baseline, not an
attempt to play well - but every move it makes is a real choice between real
options, which makes its decision records meaningful as training and eval data in
a way the tier-0 walk's are not.

Three details matter, and all three are about *when* to decide rather than what to
choose:

**Decide once per *arrival*, not once per tile.** Pac-Man sits on a decision tile
for several consecutive frames, so answering every frame would log a dozen
decisions for one junction and re-roll the direction while crossing it. But the
guard has to be "did we just arrive here", tracked against the *previous frame's*
tile - not "is this the last tile we decided on". The latter silently suppresses
every return visit, and Pac-Man revisits junctions constantly: reversing out of a
dead end brings him straight back to the one he just left, and he would then sail
through it holding a stale direction.

**Do not decide while off the playfield.** During the boot self-test, death and
level transitions, position reads 0 and there is no meaningful tile. The agent
returns None rather than acting on noise.

**Speak up when the held direction is blocked.** Pac-Man can leave a junction on a
heading that later runs into a wall - he overshoots a turn, or the chosen direction
was never takeable. He then stops dead on a corridor tile, where a
decision-point-only policy has nothing to say, and stands there until a ghost
arrives. So a blocked heading is itself a reason to decide, wherever it happens.

**Let the hardware handle the turn.** Pac-Man buffers the desired heading and
commits the turn when geometry allows, so a direction chosen a frame or two early
is held and applied at the right moment. Nothing here needs to be frame-perfect.
"""

from __future__ import annotations

import random

from ..game.state import GameView
from ..mame.protocol import Direction


class RandomIntersectionAgent:
    """Uniform random choice among legal moves at each decision point."""

    def __init__(self, seed: int = 1337) -> None:
        self.name = "random-intersection"
        self.seed = seed
        self.rng = random.Random(seed)
        #: The tile seen on the previous frame, used to detect arrival. Updated
        #: every frame regardless of whether a decision was made.
        self.prev_tile: tuple[int, int] | None = None
        self.decisions = 0

    def decide(self, view: GameView) -> Direction | None:
        # Advance the arrival tracker first, so every exit path leaves it correct.
        previous, self.prev_tile = self.prev_tile, view.tile

        if not view.in_play:
            # Off the playfield: boot, death or a level change. prev_tile is now
            # None, so the first frame back on the field counts as an arrival.
            return None

        blocked = (
            view.heading is not Direction.NONE
            and view.heading not in view.open_directions
        )

        if view.tile == previous and not blocked:
            return None  # still crossing the tile we already answered for

        if not view.at_decision_point and not blocked:
            return None  # a corridor tile; nothing to decide, keep holding

        moves = view.legal_moves
        if not moves:
            return None

        self.decisions += 1
        return self.rng.choice(moves)
