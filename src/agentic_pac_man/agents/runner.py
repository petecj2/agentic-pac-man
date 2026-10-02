"""The seam between the play loop and a policy.

Everything that should not be every agent's problem lives here: when to ask, what
to do with a reply that makes no sense, what to do when the agent raises, and how
long it took. A policy implements only "game state in, one of six instructions
out".

This matters most for agents that are expensive or untrusted. A local model will
answer with a wall direction, with ``"NORTH"``, or not at all; it will time out and
it will raise. None of that should end an episode, and all of it should be
*recorded*, because an illegal-move rate and a latency distribution are the two
numbers that say whether such an agent is usable.

It matters for hand-written policies too. Arrival-and-blocked detection used to
live inside ``random-intersection``, where it was three separate bugs (DESIGN
§5.3). As a trigger it is written once and every agent gets it.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from ..game.state import GameView
from ..mame.protocol import Direction
from .base import Agent, AgentSpec, Instruction, OnFailure, Trigger


@dataclass(slots=True)
class Step:
    """What the runner decided this frame, and what happened getting there."""

    instruction: Instruction = Instruction.HOLD
    #: False when the trigger said not to bother asking. Latency and violations
    #: are only meaningful when this is True.
    invoked: bool = False
    #: Seconds spent inside ``decide``. Zero when not invoked.
    latency: float = 0.0
    #: Set when the reply was unusable, naming why. Recorded, not raised.
    violation: str | None = None
    #: True when ``instruction`` came from the failure policy, not the agent.
    substituted: bool = False
    #: True when the failure policy says to end the episode.
    abort: bool = False

    @property
    def direction(self) -> Direction | None:
        return self.instruction.direction

    @property
    def changes_input(self) -> bool:
        """Whether this needs to be sent at all. HOLD is a genuine no-op."""
        return self.instruction is not Instruction.HOLD


@dataclass(slots=True)
class RunnerStats:
    """Aggregates worth reporting, accumulated across an episode."""

    invocations: int = 0
    instructions: dict[str, int] = field(default_factory=dict)
    violations: dict[str, int] = field(default_factory=dict)
    substitutions: int = 0
    exceptions: int = 0
    #: Movements into a wall. Counted always; only refused under strict_moves,
    #: because pre-turning into a wall is legitimate play.
    illegal_moves: int = 0
    latencies: list[float] = field(default_factory=list)

    def percentile(self, pct: float) -> float | None:
        """Nearest-rank percentile of decide() latency, in seconds."""
        if not self.latencies:
            return None
        ordered = sorted(self.latencies)
        index = min(len(ordered) - 1, int(round(pct / 100 * (len(ordered) - 1))))
        return ordered[index]

    @property
    def total_violations(self) -> int:
        return sum(self.violations.values())

    def to_json(self) -> dict:
        return {
            "invocations": self.invocations,
            "instructions": self.instructions,
            "violations": self.violations,
            "substitutions": self.substitutions,
            "exceptions": self.exceptions,
            "illegal_moves": self.illegal_moves,
            "latency_s": {
                "p50": self.percentile(50),
                "p95": self.percentile(95),
                "max": max(self.latencies) if self.latencies else None,
                "total": sum(self.latencies),
            },
        }


class AgentRunner:
    """Wraps a policy with triggering, validation, failure handling and timing."""

    def __init__(
        self,
        agent: Agent,
        spec: AgentSpec,
        on_failure: OnFailure = OnFailure.HOLD,
        max_consecutive_failures: int = 10,
        seed: int = 0,
    ) -> None:
        self.agent = agent
        self.spec = spec
        self.on_failure = on_failure
        self.max_consecutive_failures = max_consecutive_failures
        self.stats = RunnerStats()
        #: Separate RNG from the agent's, so substituting a fallback move never
        #: perturbs the agent's own sequence and break reproducibility.
        self._rng = random.Random(seed ^ 0x5EED)
        self._prev_tile: tuple[int, int] | None = None
        self._consecutive_failures = 0

    # -- triggering --------------------------------------------------------

    def _should_invoke(self, view: GameView, previous: tuple[int, int] | None) -> bool:
        """``previous`` is last frame's tile, passed in rather than read from the
        instance: ``step`` has already advanced ``_prev_tile`` by this point, so
        reading it here compares the tile against itself and arrival never fires.
        """
        if self.spec.trigger is Trigger.EVERY_FRAME:
            return True

        # DECISION_POINT. Two conditions, both learned the hard way:
        #
        #  - *Arrival*, compared against the previous frame's tile. Comparing
        #    against "the last tile we decided on" instead silently suppresses
        #    every return visit, and Pac-Man revisits junctions constantly.
        #  - *A blocked heading*, wherever it happens. Pac-Man can leave a
        #    junction on a heading that later runs into a wall and stop dead on a
        #    corridor tile, where a junction-only trigger would never ask again.
        if not view.in_play:
            return False
        arrived = view.tile != previous
        blocked = (
            view.heading is not Direction.NONE
            and view.heading not in view.open_directions
        )
        return (arrived and view.at_decision_point) or blocked

    # -- the step ----------------------------------------------------------

    def step(self, view: GameView) -> Step:
        """Ask the agent if the trigger allows, and sanitise whatever comes back."""
        # Updated every frame regardless of invocation, or arrival detection
        # drifts the moment the trigger declines to ask.
        previous, self._prev_tile = self._prev_tile, view.tile

        if not self._should_invoke(view, previous):
            return Step(instruction=Instruction.HOLD, invoked=False)

        started = time.perf_counter()
        try:
            reply = self.agent.decide(view)
        except Exception as exc:
            latency = time.perf_counter() - started
            self.stats.exceptions += 1
            return self._fail(
                view, f"{type(exc).__name__}: {exc}", latency, counts_as_failure=True
            )
        latency = time.perf_counter() - started

        self.stats.invocations += 1
        self.stats.latencies.append(latency)

        instruction, problem = self._normalise(reply, view)
        if problem is not None:
            # Unusable: there is no instruction to send, so one must be invented.
            return self._fail(view, problem, latency, counts_as_failure=True)

        if self._illegal(instruction, view):
            self.stats.illegal_moves += 1
            if self.spec.strict_moves:
                return self._fail(
                    view,
                    f"illegal move {instruction.value}",
                    latency,
                    counts_as_failure=False,
                )
            # Passed through deliberately: see _illegal. Counted, not corrected.
            self._consecutive_failures = 0
            self.stats.instructions[instruction.value] = (
                self.stats.instructions.get(instruction.value, 0) + 1
            )
            return Step(instruction=instruction, invoked=True, latency=latency)

        self._consecutive_failures = 0
        self.stats.instructions[instruction.value] = (
            self.stats.instructions.get(instruction.value, 0) + 1
        )
        return Step(instruction=instruction, invoked=True, latency=latency)

    # -- validation --------------------------------------------------------

    def _normalise(
        self, reply: object, view: GameView
    ) -> tuple[Instruction, str | None]:
        """Coerce a reply to an Instruction, or say why it cannot be used.

        ``None`` and a bare ``Direction`` are accepted because a Python policy is
        allowed to be lazy. A string is accepted too - that is what a model
        returns - but only an exact member name; guessing at near-misses would
        hide a prompt that is not working.
        """
        if reply is None:
            return Instruction.HOLD, None

        if isinstance(reply, Instruction):
            instruction = reply
        elif isinstance(reply, Direction):
            instruction = Instruction.of(reply)
        elif isinstance(reply, str):
            try:
                instruction = Instruction(reply.strip().upper())
            except ValueError:
                return Instruction.HOLD, f"unparseable reply {reply!r}"
        else:
            return Instruction.HOLD, f"wrong type {type(reply).__name__}"

        return instruction, None

    def _illegal(self, instruction: Instruction, view: GameView) -> bool:
        """Whether this movement currently runs into a wall.

        Not automatically an error. Pac-Man buffers the desired heading and
        commits the turn when geometry allows, so holding into a wall is how
        pre-turning works - a legitimate technique, not a mistake. It is counted
        either way, because for an agent that claims to read the maze the rate is
        a quality signal; it is only *refused* when the spec sets `strict_moves`.
        """
        if not instruction.is_movement or not view.in_play:
            return False
        direction = instruction.direction
        return direction is not None and direction not in view.open_directions

    # -- failure handling --------------------------------------------------

    def _fail(
        self, view: GameView, violation: str, latency: float, counts_as_failure: bool
    ) -> Step:
        kind = violation.split(":")[0].split(" ")[0] if violation else "unknown"
        self.stats.violations[kind] = self.stats.violations.get(kind, 0) + 1

        if counts_as_failure:
            self._consecutive_failures += 1

        if (
            self.on_failure is OnFailure.ABORT
            or self._consecutive_failures >= self.max_consecutive_failures
        ):
            return Step(
                instruction=Instruction.HOLD,
                invoked=True,
                latency=latency,
                violation=violation,
                abort=True,
            )

        instruction = Instruction.HOLD
        if self.on_failure is OnFailure.RANDOM_LEGAL and view.legal_moves:
            instruction = Instruction.of(self._rng.choice(view.legal_moves))

        self.stats.substitutions += 1
        return Step(
            instruction=instruction,
            invoked=True,
            latency=latency,
            violation=violation,
            substituted=True,
        )
