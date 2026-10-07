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
    #: Game state: attract / credit / playing. Step 6. Mostly a host concern -
    #: an agent is only ever asked while playing - but exposed for completeness.
    MODE = "mode"
    #: Ghost positions, and whether they are edible. Chase/scatter is not
    #: decoded; frightened is, and globally rather than per ghost.
    GHOSTS = "ghosts"


#: What the project can currently supply, and why anything absent is absent.
#: Updated as build steps land; the registry reads this to decide availability.
AVAILABLE: dict[Capability, bool] = {
    Capability.POSITION: True,   # step 4: 0x4D08/0x4D09, chosen
    Capability.SCORE: True,      # step 4: 0x4E80 bcd-le, lives 0x4E00
    Capability.MAZE: True,       # step 5: frozen grid derived from video RAM
    Capability.DOTS: True,       # step 5: read from the video-RAM tilemap
    Capability.MODE: True,       # step 6: 0x4E00, attract/credit/playing
    Capability.GHOSTS: True,     # step 6+: 0x4D00-0x4D07, frightened from sprite colour
}

#: Why a capability is missing, shown when an agent cannot run.
#: Nothing is blocked any more; kept because the registry reads it and the next
#: capability to be added will need it again.
BLOCKED_BY: dict[Capability, str] = {}


class Instruction(StrEnum):
    """The six replies an agent may give. This is the protocol.

    ``HOLD`` and ``RELEASE`` are distinct and both needed: holding keeps Pac-Man
    travelling as before, releasing lets go of every input. Encoding "hold" as a
    returned ``None`` - which is how this started - does not survive serialisation
    to a wire or a text completion, which is why it is a named member now.
    """

    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    #: Change nothing; bridge.lua keeps holding the last direction.
    HOLD = "HOLD"
    #: Let go of all four direction inputs.
    RELEASE = "RELEASE"

    @property
    def is_movement(self) -> bool:
        return self in _MOVEMENT

    @property
    def direction(self) -> Direction | None:
        """The Direction to send, or None for HOLD (which sends nothing).

        RELEASE maps to ``Direction.NONE``, which bridge.lua applies by holding no
        direction field at all.
        """
        if self is Instruction.HOLD:
            return None
        if self is Instruction.RELEASE:
            return Direction.NONE
        return Direction(self.value)

    @classmethod
    def of(cls, direction: Direction) -> "Instruction":
        """Coerce a bare Direction into an Instruction."""
        return cls.RELEASE if direction is Direction.NONE else cls(direction.value)


_MOVEMENT = frozenset(
    {Instruction.UP, Instruction.DOWN, Instruction.LEFT, Instruction.RIGHT}
)


class Trigger(StrEnum):
    """When the runner should bother asking an agent.

    ``DECISION_POINT`` exists so an expensive agent does not have to implement
    arrival detection itself purely to avoid being asked 8000 times. The logic it
    replaces was three separate bugs when it lived inside a policy - see DESIGN
    section 5.3 - so it belongs in one place every agent shares.
    """

    EVERY_FRAME = "every_frame"
    DECISION_POINT = "decision_point"


class OnFailure(StrEnum):
    """What to do when an agent raises, or answers with something unusable."""

    #: Keep the current direction. The safest default: Pac-Man carries on.
    HOLD = "hold"
    #: Substitute a uniformly random legal move, so the run keeps progressing.
    RANDOM_LEGAL = "random_legal"
    #: End the episode immediately.
    ABORT = "abort"


@runtime_checkable
class Agent(Protocol):
    """A policy: game state in, one of six instructions out.

    ``decide`` is called by the runner, not the play loop, and how often depends on
    the spec's :class:`Trigger`. It should return an :class:`Instruction`; a bare
    ``Direction`` or ``None`` is accepted and coerced, because a Python policy is
    allowed to be lazy, but the protocol is the enum.

    Implementations need not validate their own output. The runner rejects an
    illegal or unparseable reply, records it as a violation, and applies the
    configured failure policy.
    """

    name: str

    def decide(self, view: GameView) -> Instruction | Direction | None: ...


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """Registry metadata for one policy.

    ``tier`` orders the listing from "sees nothing" to "reasons about the board".
    It is never displayed - agents are identified by name, which is what anyone
    actually types - but it keeps the ladder in a sensible order. ``requires`` is
    the part with teeth.
    """

    name: str
    tier: int
    summary: str
    requires: frozenset[Capability] = field(default_factory=frozenset)
    #: How often the runner asks this agent. Cheap policies can be asked every
    #: frame; expensive ones should declare DECISION_POINT and be handed arrival
    #: and blocked-heading detection for free.
    trigger: Trigger = Trigger.EVERY_FRAME
    #: Whether a movement into a wall should be *refused* rather than merely
    #: counted.
    #:
    #: Off by default, because holding a direction into a wall is legitimate play:
    #: Pac-Man buffers the desired heading and commits the turn the instant
    #: geometry allows, so pre-turning into a wall is how a good player takes a
    #: corner cleanly. Refusing it by default silently removed that from the
    #: tier-0 baseline and improved its score, which is the opposite of what a
    #: control should do.
    #:
    #: An agent standing *at* a decision point and choosing a wall is making a
    #: real mistake, so a policy that claims to read the maze can opt in and have
    #: the runner correct it.
    strict_moves: bool = False
    #: How the bridge waits for this agent (see `BridgeConfig.mechanism`). Every
    #: ladder agent plays in "realtime", where emulation keeps running while the
    #: agent thinks. "block" freezes the game until the agent answers, which
    #: measures a policy with its latency removed - only for an agent whose point
    #: is that comparison.
    mechanism: str = "realtime"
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
