"""Follow a recorded level-1 route, then hand over to a planner (AGENT-LADDER 9.12).

Pac-Man's ghosts are deterministic: given the same inputs on the same frames they move the
same way, so a route that once cleared level 1 without a death clears it again if it is
replayed exactly. `samples/pattern-level1.json` is one such route, taken from a video of a
human playing (`tools/extract_pattern.py`, `tools/build_pattern_route.py`): every tile
Pac-Man entered, in order, mid-corridor reversals included.

The follower is asked every frame. It keeps an index into the route, advancing it as
Pac-Man reaches the next tile, and holds the direction the route takes at the *next*
decision tile (or reversal) as soon as Pac-Man is past the previous one. Between decision
tiles the corridor has no side openings, so a held perpendicular exit is a wall until the
corner, where Pac-Man turns on the first frame geometry allows - the earliest any player
could - and decision latency cannot shift the turn. A reversal is held on arrival at its
tile, since holding it earlier would reverse at once.

It stops following - for good, this game - when Pac-Man is on a tile that is not the next
on the route (the game has diverged), when a life is lost, on level 2, or at the route's
end. From then on the fallback, `code-planner-no-escape` by default, plays: it is asked
exactly when the decision-point runner would ask it, with the view's heading replaced by
the direction of travel until it has decided once (the held input may be a corner exit
held early - the `preturn` lesson).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from ..game import maze
from ..game.state import GameView
from ..mame.protocol import Direction
from .base import Instruction

ROUTE_FILE = Path(__file__).resolve().parents[3] / "samples" / "pattern-level1.json"
MOVES = (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT)
#: How many route tiles ahead a frame may find Pac-Man and still be on the route: one
#: tile a frame is beyond his speed, but the tunnel's off-screen tiles read oddly.
LOOKAHEAD = 2


def direction(a: maze.Tile, b: maze.Tile) -> Direction:
    """The move from ``a`` to the adjacent tile ``b`` (the tunnel wraps)."""
    for d in MOVES:
        if maze.step(a, d) == b:
            return d
    raise ValueError(f"{a} and {b} are not adjacent")


def load_route(path: Path = ROUTE_FILE) -> list[maze.Tile]:
    return [tuple(t) for t in json.loads(Path(path).read_text())["tiles"]]


class Route:
    """The tiles, the move out of each, and the holds the follower uses."""

    def __init__(self, tiles: list[maze.Tile]) -> None:
        self.tiles = tiles
        self.moves = [direction(a, b) for a, b in zip(tiles, tiles[1:])]
        #: Index of a tile where the route's move is a choice: a decision tile, or a
        #: reversal (the move out is not the move in).
        self.key = [maze.is_decision_point(t) or (k > 0 and self.moves[k] is not self.moves[k - 1])
                    for k, t in enumerate(tiles[:-1])]

    def __len__(self) -> int:
        return len(self.tiles)

    def hold(self, k: int) -> Direction:
        """The direction to hold while Pac-Man is on route tile ``k``."""
        if k >= len(self.moves):
            return self.moves[-1]
        if self.key[k]:
            return self.moves[k]
        travel = self.moves[k]
        for m in range(k + 1, len(self.moves)):
            if self.key[m]:
                exit_ = self.moves[m]
                # A reversal ahead is held on arrival; until then, keep going.
                return travel if exit_ is travel.opposite else exit_
        return travel


class PatternAgent:
    """Plays a recorded route on level 1, life 1; then a fallback agent plays."""

    def __init__(self, fallback, name: str, route: list[maze.Tile] | None = None) -> None:
        self.inner = fallback
        self.inner.name = name
        self.name = name
        self.seed = getattr(fallback, "seed", -1)
        self.route = Route(route if route is not None else load_route())
        self.index = 0
        self.following = True
        self.stop_reason: str | None = None
        self.stop_frame: int | None = None
        self._started = False
        self._lives: int | None = None
        self._prev_tile: maze.Tile | None = None
        self._travelling: Direction | None = None
        #: The direction of Pac-Man's last change of tile - his travel, unlike the
        #: view's heading, which is the held input.
        self._moving: Direction | None = None
        #: Game frame of arrival at each decision tile of the route, for comparing the
        #: replay's timing with the video's.
        self.arrivals: list[tuple[int, int]] = []
        self.follow_frames = 0
        self.inner_decisions = 0
        self._note: dict | None = None

    def __getattr__(self, attr):
        if attr == "inner":
            raise AttributeError(attr)
        return getattr(self.inner, attr)

    # -- following -------------------------------------------------------------------

    def _stop(self, reason: str, view: GameView) -> None:
        self.following = False
        self.stop_reason = reason
        self.stop_frame = view.frame
        self._travelling = self._moving

    def _sync(self, view: GameView) -> bool:
        """Advance the index to Pac-Man's tile; False if he is off the route."""
        tile = view.tile
        if tile == self.route.tiles[self.index]:
            return True
        for k in range(self.index + 1, min(self.index + 1 + LOOKAHEAD, len(self.route))):
            if tile == self.route.tiles[k]:
                self.index = k
                if maze.is_decision_point(tile):
                    self.arrivals.append((k, view.frame))
                return True
        return False

    def _follow(self, view: GameView) -> Instruction | None:
        if view.level is not None and view.level > 1:
            self._stop("level 2", view)
            return None
        if self._lives is not None and view.lives is not None and view.lives < self._lives:
            self._stop("life lost", view)
            return None
        if view.lives is not None:
            self._lives = view.lives if self._lives is None else min(self._lives, view.lives)
        if not self._started:
            # The game may put Pac-Man on either of the two tiles he straddles.
            if view.tile in self.route.tiles[:2]:
                self.index = self.route.tiles.index(view.tile)
            self._started = True
        if not maze.is_open(*view.tile):
            # Off the grid in the tunnel: keep the hold.
            return Instruction.of(self.route.hold(self.index))
        if not self._sync(view):
            self._stop(f"off route at {list(view.tile)}", view)
            return None
        if self.index >= len(self.route) - 1:
            self._stop("route end", view)
            return None
        self.follow_frames += 1
        self._note = {"pattern": self.index}
        return Instruction.of(self.route.hold(self.index))

    # -- the fallback ----------------------------------------------------------------

    def _fallback(self, view: GameView, previous: maze.Tile | None) -> Instruction:
        if self._travelling is not None:
            view = dataclasses.replace(view, heading=self._travelling)
        arrived = view.tile != previous
        blocked = (view.heading is not Direction.NONE
                   and view.heading not in view.open_directions)
        if (arrived and view.at_decision_point) or blocked:
            self._travelling = None
            self.inner_decisions += 1
            self._note = None
            return self.inner.decide(view)
        return Instruction.HOLD

    def decide(self, view: GameView) -> Instruction:
        previous, self._prev_tile = self._prev_tile, view.tile
        self._note = None
        if previous is not None and view.tile is not None and previous != view.tile:
            try:
                self._moving = direction(previous, view.tile)
            except ValueError:
                pass
        if not view.in_play:
            if self.following and self._started and view.lives is not None \
                    and self._lives is not None and view.lives < self._lives:
                self._stop("life lost", view)
            return Instruction.HOLD
        if self.following:
            reply = self._follow(view)
            if reply is not None:
                return reply
        return self._fallback(view, previous)

    def note(self) -> dict | None:
        if self._note is not None:
            return self._note
        note = self.inner.note()
        if note is not None and self.stop_reason is not None:
            note = {**note, "pattern_stopped": self.stop_reason}
        return note

    def stats(self) -> dict:
        stats = dict(self.inner.stats())
        stats.update({
            "pattern_tiles": len(self.route), "pattern_reached": self.index,
            "pattern_stop": self.stop_reason, "pattern_stop_frame": self.stop_frame,
            "pattern_follow_frames": self.follow_frames,
            "pattern_arrivals": self.arrivals,
            "inner_decisions": self.inner_decisions,
        })
        return stats
