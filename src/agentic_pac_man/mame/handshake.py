"""Build step 3: prove the bridge round-trips and that input reaches Pac-Man.

The driver below is shared by the real MAME path and the mock path, so a green
mock run genuinely exercises the same Python code that will face the emulator.
Only the far end of the socket differs.

Success criteria for step 3:
  1. bridge.lua connects and its hello reports every input bound.
  2. State packets arrive at the expected cadence.
  3. Actions sent from Python change what the emulator does - specifically,
     raw RAM values move after a coin, a start, and a held direction.

Criterion 3 is why the report tallies per-address change counts: a field that
never moves is either the wrong address or an input that is not landing, and
those tallies are the first real evidence for build step 4's RAM probe.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import protocol
from .bridge import BridgeServer
from .protocol import Direction, Hello, State


@dataclass(slots=True)
class FieldStats:
    """How one watched RAM address behaved over a session."""

    first: int
    last: int
    changes: int = 0
    minimum: int = 0
    maximum: int = 0

    @property
    def moved(self) -> bool:
        return self.changes > 0


@dataclass(slots=True)
class HandshakeReport:
    hello: Hello | None = None
    exchanges: int = 0
    first_frame: int = 0
    last_frame: int = 0
    stats: dict[str, FieldStats] = field(default_factory=dict)
    lua_logs: list[str] = field(default_factory=list)
    error: str | None = None

    #: True when run against a set other than pacman. The bridge checks still
    #: apply, but unbound joysticks and static RAM are the expected outcome on
    #: foreign hardware, so counting them as failures would be noise.
    bridge_only: bool = False

    @property
    def frames_advanced(self) -> int:
        return self.last_frame - self.first_frame

    @property
    def moved_fields(self) -> list[str]:
        return sorted(name for name, s in self.stats.items() if s.moved)

    @property
    def static_fields(self) -> list[str]:
        return sorted(name for name, s in self.stats.items() if not s.moved)

    def bridge_problems(self) -> list[str]:
        """Faults in the transport itself. Hardware-independent.

        These are what the step-3 smoke test is actually for: does Lua run, does
        the socket round-trip, does the emulator advance under our control.
        """
        problems: list[str] = []
        if self.error:
            problems.append(self.error)
        if self.hello is None:
            problems.append("no hello packet: bridge.lua never identified itself")
        elif self.hello.protocol != protocol.PROTOCOL_VERSION:
            problems.append(
                f"protocol mismatch: Lua speaks v{self.hello.protocol}, "
                f"Python speaks v{protocol.PROTOCOL_VERSION}"
            )
        if self.exchanges == 0:
            problems.append("no state packets received")
        if self.frames_advanced <= 0 and self.exchanges > 1:
            problems.append("frame counter never advanced: emulation is not running")
        return problems

    def game_problems(self) -> list[str]:
        """Faults that only mean something on real Pac-Man hardware."""
        problems: list[str] = []
        if self.hello is not None and self.hello.missing_inputs:
            problems.append(
                "unbound inputs: " + ", ".join(sorted(self.hello.missing_inputs))
            )
        if self.exchanges > 1 and not self.moved_fields:
            problems.append(
                "no watched RAM address ever changed: either every address is wrong "
                "or input is not reaching the game"
            )
        return problems

    def verdict(self) -> tuple[bool, list[str]]:
        """(passed, reasons). Reasons are listed whether it passed or not.

        In bridge-only mode the game checks are reported but do not fail the run.
        """
        bridge = self.bridge_problems()
        game = self.game_problems()
        if self.bridge_only:
            return (not bridge, bridge)
        return (not (bridge + game), bridge + game)


def run_echo_session(
    server: BridgeServer,
    *,
    direction: Direction = Direction.LEFT,
    exchanges: int = 600,
    coin_at: int = 120,
    start_at: int = 180,
    step_timeout: float = 30.0,
    bridge_only: bool = False,
) -> HandshakeReport:
    """Drive the bridge: coin up, press start, then hold one direction.

    Holding a single direction forever is the right test rather than a weak one.
    Pac-Man buffers the desired heading and commits the turn when geometry
    allows, so a held LEFT produces visible, continuous motion the moment the
    maze permits it - which is exactly the signal step 3 needs.
    """
    report = HandshakeReport(bridge_only=bridge_only)
    try:
        report.hello = server.wait_for_hello(timeout=step_timeout)
    except Exception as exc:  # surfaced in the report, not raised
        report.error = f"{type(exc).__name__}: {exc}"
        return report

    for i in range(exchanges):
        try:
            state = server.recv_state(timeout=step_timeout)
        except Exception as exc:
            report.error = f"{type(exc).__name__}: {exc} (after {i} exchanges)"
            break

        _record(report, state, first=(i == 0))
        report.exchanges = i + 1

        if i == coin_at:
            packet = protocol.coin()
        elif i == start_at:
            packet = protocol.start()
        else:
            packet = protocol.action(direction)

        try:
            server.send(packet)
        except Exception as exc:
            report.error = f"{type(exc).__name__}: {exc} (sending exchange {i})"
            break

    try:
        server.send(protocol.quit_())
    except Exception:
        pass  # MAME may already be gone; not a failure of the handshake

    report.lua_logs = [f"[{log.level}] {log.msg}" for log in server.drain_logs()]
    return report


def _record(report: HandshakeReport, state: State, *, first: bool) -> None:
    if first:
        report.first_frame = state.frame
    report.last_frame = state.frame
    for name, value in state.raw.items():
        stats = report.stats.get(name)
        if stats is None:
            report.stats[name] = FieldStats(
                first=value, last=value, minimum=value, maximum=value
            )
            continue
        if value != stats.last:
            stats.changes += 1
        stats.last = value
        stats.minimum = min(stats.minimum, value)
        stats.maximum = max(stats.maximum, value)


def format_report(report: HandshakeReport) -> str:
    """Human-readable summary, printed by the CLI."""
    lines: list[str] = []
    hello = report.hello
    if hello is not None:
        lines.append(f"MAME         {hello.mame_version}   game={hello.game}")
        lines.append(f"protocol     v{hello.protocol} (Python v{protocol.PROTOCOL_VERSION})")
        lines.append(f"mechanism    {hello.mechanism}")
        if hello.api:
            lines.append("Lua API      " + ", ".join(f"{k}={v}" for k, v in sorted(hello.api.items())))
        bound = ", ".join(f"{k}={v or 'UNBOUND'}" for k, v in sorted(hello.inputs.items()))
        lines.append(f"inputs       {bound}")
        lines.append("")

    lines.append(
        f"exchanges    {report.exchanges}    "
        f"frames {report.first_frame} -> {report.last_frame} "
        f"({report.frames_advanced} advanced)"
    )
    lines.append("")

    if report.stats:
        lines.append(f"{'address':<10} {'first':>6} {'last':>6} {'min':>6} {'max':>6} {'changes':>8}")
        lines.append("-" * 48)
        for name in sorted(report.stats, key=lambda n: -report.stats[n].changes):
            s = report.stats[name]
            lines.append(
                f"{name:<10} {s.first:>6} {s.last:>6} {s.minimum:>6} {s.maximum:>6} {s.changes:>8}"
            )
        lines.append("")
        lines.append("Addresses that moved are live. Static ones are wrong, or their input")
        lines.append("never landed - that is build step 4's job to sort out.")
        lines.append("")

    if report.lua_logs:
        lines.append("Lua reported:")
        lines.extend(f"  {entry}" for entry in report.lua_logs)
        lines.append("")

    passed, problems = report.verdict()
    if report.bridge_only:
        lines.append(
            "PASS: bridge round-trips" if passed else "FAIL: bridge is broken"
        )
        lines.extend(f"  - {p}" for p in problems)
        skipped = report.game_problems()
        if skipped:
            lines.append("")
            lines.append("Not checked (foreign hardware, expected to differ):")
            lines.extend(f"  - {p}" for p in skipped)
    else:
        lines.append("PASS: bridge round-trips" if passed else "FAIL")
        lines.extend(f"  - {p}" for p in problems)
    return "\n".join(lines)
