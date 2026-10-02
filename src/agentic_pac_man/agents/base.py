"""The Agent seam: one protocol, and a declaration of what each policy needs.

Policies in this project differ mostly in *how much they can see*. The random walk
sees nothing. An intersection-aware policy needs Pac-Man's tile and the maze. A
ghost-avoiding one needs ghost positions. A Phase 2 LangChain agent wants all of
it plus the score.

Capabilities make that explicit. Each agent declares what it requires, and the
runtime refuses to launch one whose requirements are not met yet - with a message
naming the missing piece and the build step that supplies it. That beats the
alternative, which is an agent that silently reads an unverified address and plays
badly for reasons nobody can see.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol, runtime_checkable

from ..game.state import GameView
from ..mame.protocol import Direction


class Capability(StrEnum):
    """Something an agent may need from the environment.

    Each value names a fact about the game that has to be established before a
    policy depending on it can work, and the build step that establishes it.
    """

    #: Pac-Man's pixel position, and the tile it falls in. Established in step 4.
    POSITION = "position"
    #: Score and lives, decoded from verified addresses. Step 4.
    SCORE = "score"
    #: Static maze wall grid, and the tile a pixel position falls in. Step 5.
    MAZE = "maze"
    #: Which tiles still hold dots, read from the video-RAM tilemap. Step 5.
    DOTS = "dots"
    #: Game state machine: attract / ready / playing / dying / game over. Step 6.
    MODE = "mode"
    #: Ghost positions and their chase/scatter/frightened modes. Phase 2.
    GHOSTS = "ghosts"


#: What the project can currently supply, and why anything absent is absent.
#: Updated as build steps land; the registry reads this to decide availability.
AVAILABLE: dict[Capability, bool] = {
    Capability.POSITION: True,   # step 4: 0x4D08/0x4D09, chosen
    Capability.SCORE: True,      # step 4: 0x4E80 bcd-le, lives 0x4E00
    Capability.MAZE: True,       # step 5: frozen grid derived from video RAM
    Capability.DOTS: True,       # step 5: read from the video-RAM tilemap
    Capability.MODE: False,      # step 6
    Capability.GHOSTS: False,    # Phase 2
}

#: Why a capability is missing, shown when an agent cannot run.
BLOCKED_BY: dict[Capability, str] = {
    Capability.MODE: "step 6: game-state values are not decoded yet",
    Capability.GHOSTS: "Phase 2: ghost addresses have not been probed",
}


@runtime_checkable
class Agent(Protocol):
    """A policy.

    ``decide`` is called every frame and returns the direction to hold, or None to
    leave the current one alone. Returning None is how a policy sets its own
    cadence: the random walk re-rolls every N frames, an intersection-aware one
    answers only at decision points. Putting that in the policy rather than the
    play loop is what lets agents with different cadences share one loop.
    """

    name: str

    def decide(self, view: GameView) -> Direction | None: ...


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """Registry metadata for one policy.

    ``tier`` is a rough ordering of sophistication, used only for display - it
    makes the ladder from "sees nothing" to "reasons about the board" legible when
    listing agents. ``requires`` is the part with teeth.
    """

    name: str
    tier: int
    summary: str
    requires: frozenset[Capability] = field(default_factory=frozenset)
    #: Set when a policy is designed but not written yet, so `agents` can show the
    #: intended ladder rather than only what exists today.
    planned: bool = False

    @property
    def missing(self) -> list[Capability]:
        return sorted(c for c in self.requires if not AVAILABLE.get(c, False))

    @property
    def runnable(self) -> bool:
        return not self.planned and not self.missing

    def why_not(self) -> str:
        """Every reason this cannot run, not just the first one.

        A planned agent is usually *also* waiting on capabilities, and reporting
        only "not implemented yet" hides the dependency that actually gates it -
        which is the more useful half when deciding what to build next.
        """
        reasons = []
        if self.planned:
            reasons.append("not implemented yet")
        reasons.extend(
            BLOCKED_BY.get(c, f"{c.value} unavailable") for c in self.missing
        )
        return "; ".join(reasons)
