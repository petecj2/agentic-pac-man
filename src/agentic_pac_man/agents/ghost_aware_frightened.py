"""Chase the ghosts while they are blue; back off once they start flashing.

An improvement on `ghost-aware`, which treats the whole frightened window as open
season. It is not: the window ends, and a ghost that un-freezes next to Pac-Man
kills him. Pac-Man warns you first - the ghosts flash white for the last stretch -
so the right behaviour is to commit early and disengage late.

Measured on level 1: a frightened window runs about **470 frames (7.9 s)**, and the
flash begins about **294 frames in**, leaving roughly **3 seconds** of warning. That
is a long time at Pac-Man's speed, which is what makes this a strategy rather than a
reflex.

**The window is level-dependent, so nothing here counts frames.** Pac-Man shortens
it as levels progress - non-monotonically, lengthening again around levels 6, 10 and
14 - until at high levels an energizer stops frightening the ghosts at all. This
policy reads the live colour signal instead of timing from the energizer, which is
what keeps it correct as the window shrinks: a one-second window is handled the same
way as an eight-second one, and a zero-length window simply means ``view.frightened``
never becomes true and the policy behaves exactly like `ghost-aware`.

The whole change is two overridden judgements; all the plumbing - the distance
fields, the danger gradient, the legality - is inherited:

* ``_should_chase`` becomes "frightened **and not yet flashing**"
* ``_killers`` adds the flashing ghosts to the set to avoid, so the inherited danger
  penalty pushes Pac-Man away from them exactly as it does from a normal ghost

Latching the flash
------------------
``view.frightened_flashing`` is instantaneous, and the flash *oscillates* roughly
every 14 frames - so reading it directly makes the policy flip between chasing and
fleeing several times a second. It is latched instead: once a flash has been seen,
stay disengaged until the window ends. The latch resets when frightened mode does,
which also covers the case where Pac-Man eats every ghost and the window ends early
without ever flashing.
"""

from __future__ import annotations

from ..game.state import GameView
from .ghost_aware import GhostAwareAgent

Tile = tuple[int, int]


class GhostAwareFrightenedAgent(GhostAwareAgent):
    """`ghost-aware`, but it knows the frightened window is running out."""

    def __init__(self, seed: int = 1337) -> None:
        super().__init__(seed=seed)
        self.name = "ghost-aware-frightened"
        #: Latched: True once the flash has been seen in the current window.
        self.flashing = False
        #: Decisions taken while disengaging from a window that is nearly over.
        self.disengage_decisions = 0
        #: Frightened windows in which a flash was seen at all. A window that ends
        #: without one means every ghost was eaten, which is the good outcome.
        self.windows_flashed = 0

    def _update_latch(self, view: GameView) -> None:
        if not view.frightened:
            # Window over, by expiry or by Pac-Man eating everything.
            self.flashing = False
        elif view.frightened_flashing and not self.flashing:
            self.flashing = True
            self.windows_flashed += 1

    def decide(self, view: GameView):
        self._update_latch(view)
        if view.frightened and self.flashing:
            self.disengage_decisions += 1
        return super().decide(view)

    # -- the two overridden judgements ------------------------------------

    def _should_chase(self, view: GameView) -> bool:
        """Only while the ghosts are solidly blue."""
        return view.frightened and not self.flashing

    def _killers(self, view: GameView) -> frozenset[Tile]:
        """Normal threats, plus any ghost whose edible time is nearly up.

        Reusing the inherited danger gradient rather than inventing a separate
        avoidance rule means a flashing ghost is avoided with exactly the same
        caution as a dangerous one, which is what it is about to become.
        """
        killers = set(super()._killers(view))
        if view.frightened and self.flashing:
            killers.update(g.tile for g in view.prey if g.on_playfield)
        return frozenset(killers)
