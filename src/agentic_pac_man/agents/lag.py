"""Human-speed timing, reproduced in lockstep (AGENT-LADDER 9.12).

Under the realtime mechanism the bridge sends the state after a counted frame and then
yields while Python answers. MAME emulates one more frame in that wait, uncounted and
under the old input, and the answer is applied for the frame after it. So a realtime
agent sees every second emulated frame, and what it decides lands two frames after the
state it decided on - which is why a realtime game's frame counter runs at half a
lockstep game's.

`LagAgent` gives a lockstep (``block``) game the same timing: the inner agent is asked
on every second frame only; the frame between holds, and the inner agent's answer is
sent on it, landing two frames after the state it was given. Lockstep is deterministic,
so a failure that is about this timing - not about the frame or two of jitter on top
- repeats on every game, and a fix can be tried in one game instead of ten. The phase
(which frames are seen) is the game's second source of variation; ``phase`` picks it.
"""

from __future__ import annotations

from ..game.state import GameView
from .base import Instruction


class LagAgent:
    """Asks the inner agent on alternate frames and sends its answer a frame late."""

    def __init__(self, inner, name: str, phase: int = 0) -> None:
        self.inner = inner
        self.inner.name = name
        self.name = name
        self.seed = getattr(inner, "seed", -1)
        self.phase = phase
        self._pending: Instruction | None = None
        self._calls = 0

    def __getattr__(self, attr):
        if attr == "inner":
            raise AttributeError(attr)
        return getattr(self.inner, attr)

    def decide(self, view: GameView) -> Instruction:
        self._calls += 1
        if self._calls % 2 == self.phase:
            # The frame the bridge waits through: the old input stays, and the answer
            # to the last state goes out now, for the frame after this one.
            reply, self._pending = self._pending, None
            return Instruction.HOLD if reply is None else reply
        self._pending = self.inner.decide(view)
        return Instruction.HOLD

    def note(self) -> dict | None:
        return self.inner.note()

    def stats(self) -> dict:
        return self.inner.stats()
