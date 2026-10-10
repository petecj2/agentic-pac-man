"""Pre-turning: hold the next corner's exit before Pac-Man reaches it (AGENT-LADDER 9.12).

Pac-Man buffers the held direction and starts a turn the moment geometry allows, cutting
the corner diagonally - something ghosts cannot do. Decision-point agents are asked on
the first frame of each decision tile, and their answer lands about a frame later, so in
2,792 recorded turns Pac-Man cut a mean of 1.2 frames of each corner against about 4
for a direction already held on entry, and 12% of turns not at all.

A corner has exactly one way on, so its exit is known as soon as the previous decision is
made. This wrapper asks the inner agent exactly when the decision-point runner would -
arrival on a decision tile, or a blocked heading - so the inner agent's tracking and
choices are untouched; and once Pac-Man has left the tile it decided on, it holds the next
corner's exit. In the straight corridor before the corner that direction is a wall, so
Pac-Man keeps going; at the corner he turns at the first frame he can.

`GameView.heading` is the *held input*, not the direction of travel. Once the exit is
held early, the view reports it as the heading - a wall in the corridor - so the
blocked-heading trigger would fire on every corridor frame, and at the corner the inner
agent would exclude the wrong reversal from its legal moves. The first version did both
and tripled the death rate. While an early hold is in force this wrapper therefore uses
the direction Pac-Man is actually travelling, for its own trigger and in the view it
hands the inner agent.
"""

from __future__ import annotations

import dataclasses

from ..game import maze
from ..game.state import GameView
from ..mame.protocol import Direction
from .base import Instruction

#: Longest straight run walked looking for the next decision tile (the maze is 28 wide).
WALK_LIMIT = 40


def next_corner_exit(tile: maze.Tile, move: Direction) -> tuple[maze.Tile, Direction] | None:
    """The next decision tile along ``move`` from ``tile``, and its exit, if it is a corner.

    Between decision tiles Pac-Man runs straight (corners are decision tiles), so the walk
    is a straight line. None when the next decision tile is a junction or a dead end, or
    is the very next tile - there is no corridor in which to hold the exit early.
    """
    here = maze.step(tile, move)
    if here is None or maze.is_decision_point(here):
        return None
    for _ in range(WALK_LIMIT):
        here = maze.step(here, move)
        if here is None:
            return None
        if maze.is_decision_point(here):
            exits = [d for d in maze.open_directions(here) if d is not move.opposite]
            if len(exits) == 1 and exits[0] is not move:
                return here, exits[0]
            return None
    return None


class PreturnAgent:
    """Wraps a decision-point agent; asked every frame, it consults the inner agent only
    at decision points and in between holds the next corner's exit early."""

    def __init__(self, inner, name: str) -> None:
        self.inner = inner
        self.inner.name = name
        self.name = name
        self.seed = getattr(inner, "seed", -1)
        self._prev_tile: maze.Tile | None = None
        self._decided_at: maze.Tile | None = None
        self._pending: tuple[maze.Tile, Direction] | None = None
        self._last_preturn: tuple[maze.Tile, Direction] | None = None
        #: Pac-Man's direction of travel while an early hold is in force, when the
        #: view's heading (the held input) is the corner's exit instead.
        self._travelling: Direction | None = None
        self._move: Direction | None = None
        #: Corner exits held early, and inner decisions made.
        self.preturns = 0
        self.inner_decisions = 0

    def __getattr__(self, attr):
        # Anything not defined here - prime, attributes read by tests - is the inner
        # agent's. Guarded so a half-built instance cannot recurse.
        if attr == "inner":
            raise AttributeError(attr)
        return getattr(self.inner, attr)

    def decide(self, view: GameView) -> Instruction:
        previous, self._prev_tile = self._prev_tile, view.tile
        self._last_preturn = None
        if not view.in_play:
            # The decision-point runner never asks off the field; priming is a
            # separate hook the play loop calls.
            self._pending = None
            self._travelling = None
            return Instruction.HOLD
        if self._travelling is not None:
            view = dataclasses.replace(view, heading=self._travelling)
        arrived = view.tile != previous
        blocked = (view.heading is not Direction.NONE
                   and view.heading not in view.open_directions)
        if (arrived and view.at_decision_point) or blocked:
            reply = self.inner.decide(view)
            self.inner_decisions += 1
            self._decided_at = view.tile
            self._travelling = None
            move = reply.direction if isinstance(reply, Instruction) else None
            self._move = move if move is not None else self._move
            self._pending = (next_corner_exit(view.tile, move)
                             if move is not None and view.tile is not None else None)
            return reply
        if (self._pending is not None and view.tile is not None
                and view.tile != self._decided_at):
            self._last_preturn, self._pending = self._pending, None
            self._travelling = self._move
            self.preturns += 1
            return Instruction.of(self._last_preturn[1])
        return Instruction.HOLD

    def note(self) -> dict | None:
        note = self.inner.note()
        if self._last_preturn is not None and note is not None:
            corner, exit_ = self._last_preturn
            note = {**note, "preturn": {"corner": list(corner), "exit": exit_.value}}
        return note

    def stats(self) -> dict:
        stats = dict(self.inner.stats())
        stats["preturns"] = self.preturns
        stats["inner_decisions"] = self.inner_decisions
        return stats
