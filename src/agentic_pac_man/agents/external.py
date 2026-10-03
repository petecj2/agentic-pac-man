"""Adapter that makes an out-of-process agent look like any other policy.

``ExternalAgent`` satisfies the same ``Agent`` protocol as a built-in, so
everything already built at the boundary applies unchanged: the runner's triggers,
coercion, validation, failure policy, timing and records. An agent in another
language is not a special case - it is one more ``decide`` implementation that
happens to answer over a socket.

The host listens and the agent connects in, the same way round as the MAME bridge,
which is what lets a single mechanism serve both "spawn this command" and "connect
to something already running, possibly on another machine".

Everything that can go wrong with a remote peer is turned into something the
runner already understands:

* a reply that is garbage, or an instruction name that does not exist, becomes a
  violation
* a peer that hangs becomes a timeout, raised as an exception the runner catches
  and applies the failure policy to
* a peer that dies mid-episode becomes an exception, not a crash

The one genuinely new risk is the timeout. An in-process policy cannot hang
indefinitely; a remote one can, and because emulation is frozen while we wait,
hanging would stall the run forever rather than noisily.
"""

from __future__ import annotations

import os
import shlex
import socket
import subprocess
from pathlib import Path

from ..game.state import GameView
from . import wire
from .base import Capability, Instruction, Trigger

#: Read size for socket recv. A view with the full dot set is a few KB.
_CHUNK = 65536


class ExternalAgentError(Exception):
    """The external agent could not be established or has broken the protocol."""


class ExternalAgentTimeout(ExternalAgentError):
    """The agent did not answer in time."""


class ExternalAgentClosed(ExternalAgentError):
    """The agent hung up."""


class ExternalAgentHost:
    """Listens for one external agent, performs the handshake, and adapts it.

    Usage::

        with ExternalAgentHost(port=0) as host:
            host.spawn("python examples/random_agent.py")   # or skip, and connect
            agent = host.accept(game="puckman")
            # `agent` is now usable anywhere a built-in policy is
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        decide_timeout: float = 30.0,
    ) -> None:
        self.host = host
        self.port = port
        self.decide_timeout = decide_timeout
        self._listener: socket.socket | None = None
        self._proc: subprocess.Popen | None = None
        self._log_path: Path | None = None
        self._log_file = None

    # -- lifecycle ---------------------------------------------------------

    def listen(self) -> int:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((self.host, self.port))
        listener.listen(1)
        self._listener = listener
        self.port = listener.getsockname()[1]
        return self.port

    def spawn(self, command: str, run_dir: Path | None = None) -> None:
        """Start an agent process, telling it where to connect via the environment.

        Its stdout and stderr go to a file rather than the terminal, for the same
        reason MAME's do: an agent's own logging would otherwise bury the episode
        report. Diagnostics meant for us travel in band as `log` packets.
        """
        if self._listener is None:
            raise ExternalAgentError("listen() must be called before spawn()")
        env = os.environ | {
            wire.ENV_HOST: self.host,
            wire.ENV_PORT: str(self.port),
        }
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            self._log_path = run_dir / "agent.log"
            self._log_file = self._log_path.open("wb")
        self._proc = subprocess.Popen(
            shlex.split(command),
            stdout=self._log_file or subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
        )

    def accept(self, game: str, timeout: float = 30.0) -> "ExternalAgent":
        """Wait for the agent, handshake, and return it as a policy."""
        if self._listener is None:
            raise ExternalAgentError("listen() must be called before accept()")
        self._listener.settimeout(timeout)
        try:
            conn, _addr = self._listener.accept()
        except socket.timeout as exc:
            raise ExternalAgentTimeout(
                f"no agent connected within {timeout:g}s on {self.host}:{self.port}"
                + (f"; see {self._log_path}" if self._log_path else "")
            ) from exc
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return ExternalAgent(
            conn, game=game, decide_timeout=self.decide_timeout, host=self
        )

    def tail_log(self, lines: int = 20) -> str:
        if self._log_path is None or not self._log_path.is_file():
            return "(no agent log)"
        text = self._log_path.read_text(errors="replace").splitlines()
        return "\n".join(text[-lines:]) or "(agent log is empty)"

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
            self._listener = None

    def __enter__(self) -> "ExternalAgentHost":
        self.listen()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class ExternalAgent:
    """One connected out-of-process agent, usable as a policy."""

    def __init__(
        self,
        conn: socket.socket,
        game: str,
        decide_timeout: float = 30.0,
        host: ExternalAgentHost | None = None,
    ) -> None:
        self._conn = conn
        self._buf = bytearray()
        self._host = host
        self.decide_timeout = decide_timeout
        #: Diagnostics the agent sent in band, drained into the episode report.
        self.logs: list[str] = []

        declaration = self._handshake(game)
        self.name = declaration["name"]
        self.trigger = declaration["trigger"]
        self.requires = declaration["requires"]
        self.strict_moves = declaration["strict_moves"]
        #: Only the declared capabilities are serialised, so the declaration
        #: cannot be a lie and the payload stays small.
        self._capabilities = frozenset(c.value for c in self.requires)
        #: Agents are given a seed for parity with built-ins; an external agent
        #: may ignore it, so reproducibility is its own responsibility.
        self.seed = -1

    # -- handshake ---------------------------------------------------------

    def _handshake(self, game: str) -> dict:
        packet = self._recv(timeout=30.0)
        if packet["type"] != "hello":
            raise ExternalAgentError(f"expected hello, got {packet['type']!r}")
        if packet.get("protocol") != wire.PROTOCOL:
            raise ExternalAgentError(
                f"protocol mismatch: agent speaks v{packet.get('protocol')}, "
                f"host speaks v{wire.PROTOCOL}"
            )
        name = str(packet.get("name") or "external")

        try:
            trigger = Trigger(str(packet.get("trigger", Trigger.DECISION_POINT.value)))
        except ValueError as exc:
            raise ExternalAgentError(
                f"agent {name!r} declared an unknown trigger "
                f"{packet.get('trigger')!r}; expected one of "
                f"{[t.value for t in Trigger]}"
            ) from exc

        requires = set()
        for raw in packet.get("requires") or []:
            try:
                requires.add(Capability(str(raw)))
            except ValueError as exc:
                raise ExternalAgentError(
                    f"agent {name!r} requires unknown capability {raw!r}; "
                    f"expected from {[c.value for c in Capability]}"
                ) from exc

        self._send(wire.ready(game))
        return {
            "name": name,
            "trigger": trigger,
            "requires": frozenset(requires),
            "strict_moves": bool(packet.get("strict_moves", False)),
        }

    # -- the policy interface ---------------------------------------------

    def decide(self, view: GameView) -> Instruction | str:
        """Send the view, wait for one instruction.

        Returns the raw string when it is not a known member, deliberately: the
        runner's validation turns that into a recorded violation, which is more
        useful than raising here and losing the distinction between "the agent
        said something odd" and "the agent broke".
        """
        self._send(wire.state(view.to_dict(self._capabilities)))
        packet = self._recv(timeout=self.decide_timeout)
        if packet["type"] != "instruction":
            raise ExternalAgentError(
                f"expected an instruction, got {packet['type']!r}"
            )
        value = packet.get("value")
        try:
            return Instruction(str(value).strip().upper())
        except ValueError:
            return str(value)

    def close(self, reason: str = "episode complete") -> None:
        try:
            self._send(wire.bye(reason))
        except Exception:
            pass  # the agent may already be gone; nothing left to tell it
        try:
            self._conn.close()
        except OSError:
            pass

    def drain_logs(self) -> list[str]:
        logs, self.logs = self.logs, []
        return logs

    # -- framing -----------------------------------------------------------

    def _send(self, packet: dict) -> None:
        try:
            self._conn.sendall(wire.encode(packet))
        except OSError as exc:
            raise ExternalAgentClosed(f"send failed: {exc}") from exc

    def _recv(self, timeout: float) -> dict:
        """Next packet that is not a log; logs are absorbed into ``logs``."""
        while True:
            packet = wire.decode(self._read_line(timeout))
            if packet["type"] == "log":
                self.logs.append(
                    f"[{packet.get('level', 'info')}] {packet.get('msg', '')}"
                )
                continue
            return packet

    def _read_line(self, timeout: float) -> str:
        self._conn.settimeout(timeout)
        while True:
            newline = self._buf.find(b"\n")
            if newline >= 0:
                line = self._buf[:newline]
                del self._buf[: newline + 1]
                return line.decode("utf-8", errors="replace").strip()
            try:
                chunk = self._conn.recv(_CHUNK)
            except socket.timeout as exc:
                raise ExternalAgentTimeout(
                    f"agent did not answer within {timeout:g}s"
                ) from exc
            if not chunk:
                raise ExternalAgentClosed("agent closed the connection")
            self._buf.extend(chunk)
