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

It stops following when Pac-Man is on a tile that is not the next on the route (the game
has diverged), when a life is lost, or at the route's end, and starts again at the start
of the next level that has a route of its own - a level starts the ghosts afresh. From
the stop to then, the fallback, `code-planner-no-escape` by default, plays: it is asked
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

SAMPLES = Path(__file__).resolve().parents[3] / "samples"
#: Level 1's route: the cherry pattern (AGENT-LADDER 9.12).
ROUTE_FILE = SAMPLES / "pattern-level1.json"
#: Levels 2-3's routes: the "mid-fruit" pattern, one recording per level (the two
#: differ: the shorter frightened time changes which ghosts are eaten, and so the way).
MID_FRUIT_FILES = {level: SAMPLES / f"pattern-level{level}.json" for level in (2, 3)}
#: Level 4 plays level 3's route up to this tile, then the fallback. The video's own
#: level-4 route replays point for point - the same 1,380 points by the corridor under
#: the house - but Clyde is elsewhere in this ROM and kills Pac-Man there, 131 tiles in;
#: level 3's route (levels 3 and 4 differ only in frightened time) runs to 377 of 387
#: before Blinky catches him on the final stretch. Handing over at 366 or 372 the
#: fallback finished the level, in lockstep, both times.
LEVEL4_CUT = 372
#: Levels 5 on: the apple pattern, designed to take a player through level 16 (its
#: video, https://www.youtube.com/watch?v=EZwYP3uKmSw, clears levels 5 and 6 with it).
#: The level-6 run is the route; the level-5 run differs at four places and, replayed,
#: dies at its tile 320 on every level. Both runs end differently from each other, and
#: replayed whole the route dies at tile 422 on levels 7, 8 and 11; handing over at 410
#: took a lockstep game from level 11 to 13.
APPLE_FILE = SAMPLES / "pattern-apple.json"
APPLE_CUT = 410
#: The last level the apple route is used on. Levels 21 on play as level 21 does.
LAST_LEVEL = 255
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


def mid_fruit_routes() -> dict[int, list[maze.Tile]]:
    """Level 1's cherry route and levels 2-4's mid-fruit routes."""
    routes = {1: load_route(), **{lvl: load_route(p) for lvl, p in MID_FRUIT_FILES.items()}}
    routes[4] = routes[3][:LEVEL4_CUT]
    return routes


def apple_routes() -> dict[int, list[maze.Tile]]:
    """The mid-fruit agent's routes, and the apple route on every level from 5."""
    apple = load_route(APPLE_FILE)[:APPLE_CUT]
    return {**mid_fruit_routes(), **{lvl: apple for lvl in range(5, LAST_LEVEL + 1)}}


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
    """Plays a recorded route from the start of each level that has one, until the
    game leaves it; a fallback agent plays the rest."""

    def __init__(self, fallback, name: str, route: list[maze.Tile] | None = None,
                 routes: dict[int, list[maze.Tile]] | None = None,
                 lead: bool = False, lead_margin: int = 1) -> None:
        self.inner = fallback
        self.inner.name = name
        self.name = name
        self.seed = getattr(fallback, "seed", -1)
        if routes is None:
            routes = {1: route if route is not None else load_route()}
        self.routes = {level: Route(tiles) for level, tiles in routes.items()}
        #: The route in force (or last in force) and Pac-Man's index into it.
        self.route = self.routes[min(self.routes)]
        self.index = 0
        self.following = False
        self.stop_reason: str | None = None
        self.stop_frame: int | None = None
        self._level: int | None = None
        self._started = False
        self._lives: int | None = None
        self._prev_tile: maze.Tile | None = None
        self._travelling: Direction | None = None
        #: The direction of Pac-Man's last change of tile - his travel, unlike the
        #: view's heading, which is the held input.
        self._moving: Direction | None = None
        #: Game frame of arrival at each decision tile of the route, for comparing the
        #: replay's timing with the video's (the current level's; all are in `levels`).
        self.arrivals: list[tuple[int, int]] = []
        #: One entry per level a route was followed on: how far, and why it stopped.
        self.levels: list[dict] = []
        self.follow_frames = 0
        self.inner_decisions = 0
        self._note: dict | None = None
        #: Hold the next tile's move once Pac-Man will be on it when the input lands,
        #: rather than once he is seen on it (`_landing_tile`).
        self.lead = lead
        #: Pixels inside the next tile the input must land at least (`_landing_tile`).
        self.lead_margin = lead_margin
        self._prev_pixel: tuple[int, int] | None = None
        self._last_pixel: tuple[int, int] | None = None
        self.leads = 0

    def __getattr__(self, attr):
        if attr == "inner":
            raise AttributeError(attr)
        return getattr(self.inner, attr)

    # -- following -------------------------------------------------------------------

    def _begin(self, view: GameView) -> None:
        """A new level: follow its route from the start, if it has one."""
        if self.following:
            self._stop(f"level {view.level}", view)
        self._level = view.level
        route = self.routes.get(view.level)
        if route is None:
            if not self.levels and self.stop_reason is None:
                self.stop_reason, self.stop_frame = f"level {view.level}", view.frame
            return
        self.route, self.index, self.arrivals = route, 0, []
        self.following, self._started, self._lives = True, False, view.lives
        self.stop_reason = self.stop_frame = None
        self.levels.append({"level": view.level, "tiles": len(route), "reached": 0,
                            "stop": None, "start_frame": view.frame, "stop_frame": None,
                            "arrivals": self.arrivals})

    def _stop(self, reason: str, view: GameView) -> None:
        self.following = False
        self.stop_reason = reason
        self.stop_frame = view.frame
        self._travelling = self._moving
        if self.levels:
            self.levels[-1].update(reached=self.index, stop=reason, stop_frame=view.frame)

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

    def _landing_tile(self, view: GameView) -> maze.Tile | None:
        """Pac-Man's tile when an input sent now takes effect, at least a pixel in.

        An input lands as many frames after the state it answers as there are between
        the states this agent sees: one in lockstep, two at human speed (`lag`). So
        the move since the last state seen, added again, is where he will be. A pixel
        is taken off so a reversal never lands before he is inside the tile; in
        lockstep that makes the switch fall on the frame it did before.
        """
        last = self._last_pixel
        if view.pixel is None or last is None:
            return None
        dx, dy = view.pixel[0] - last[0], view.pixel[1] - last[1]
        if (dx == 0) == (dy == 0) or abs(dx) + abs(dy) > 4:
            return None                     # standing, cornering, or wrapping
        ux, uy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
        m = self.lead_margin
        return maze.tile_of_pixel(view.pixel[0] + dx - m * ux, view.pixel[1] + dy - m * uy)

    def _follow(self, view: GameView) -> Instruction | None:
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
        self._note = {"pattern": self.index, "pattern_level": self._level}
        k = self.index
        if self.lead and k + 1 < len(self.route) - 1 \
                and self._landing_tile(view) == self.route.tiles[k + 1]:
            if self.route.hold(k + 1) is not self.route.hold(k):
                self.leads += 1
            k += 1
        return Instruction.of(self.route.hold(k))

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
        #: The pixel at the previous state seen, for `_landing_tile`.
        self._last_pixel, self._prev_pixel = self._prev_pixel, view.pixel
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
        if view.level is not None and view.level != self._level:
            self._begin(view)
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
            "pattern_levels": self.levels,
            "inner_decisions": self.inner_decisions,
            "pattern_leads": self.leads,
        })
        return stats
