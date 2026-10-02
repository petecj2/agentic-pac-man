"""A stand-in for bridge.lua, so the Python half of step 3 can be validated now.

This speaks the exact wire protocol bridge.lua speaks and fakes just enough
Pac-Man to make the handshake meaningful: a position that moves in the held
direction, a BCD score that ticks up while moving, and a credit/lives model that
only responds once a coin and start have been pulsed.

What it proves: framing, packet decode, the exchange cadence, coin/start
sequencing, the change-tally report, and teardown.

What it cannot prove: that MAME's Lua API shims bind, that pause/resume behaves,
or that any RAM address is correct. Those need the real emulator - which is
precisely why the mock is honest about being a mock in its hello packet.
"""

from __future__ import annotations

import json
import socket
import threading
from dataclasses import dataclass, field

PROTOCOL = 1

#: Matches bridge.lua's PULSE_FRAMES, so sequencing bugs show up here too.
PULSE_FRAMES = 3


def _bcd(value: int) -> list[int]:
    """Three bytes of BCD, least significant first - the Pac-Man score layout."""
    out = []
    for _ in range(3):
        pair = value % 100
        out.append((pair // 10) * 16 + (pair % 10))
        value //= 100
    return out


@dataclass
class FakeGame:
    """Barely a game. Enough to make held input observable in the raw values."""

    frame: int = 0
    credits: int = 0
    lives: int = 0
    started: bool = False
    score: int = 0
    x: int = 112
    y: int = 128
    held: str = "NONE"
    pulses: list[str] = field(default_factory=list)

    def pulse(self, name: str) -> None:
        if name == "COIN":
            self.credits += 1
        elif name == "START" and self.credits > 0:
            self.credits -= 1
            self.started = True
            self.lives = 3
        self.pulses.append(name)

    def tick(self) -> None:
        self.frame += 1
        if not self.started:
            return
        # One pixel per frame in the held direction, wrapping at the tunnel.
        if self.held == "LEFT":
            self.x = (self.x - 1) % 224
        elif self.held == "RIGHT":
            self.x = (self.x + 1) % 224
        elif self.held == "UP":
            self.y = max(0, self.y - 1)
        elif self.held == "DOWN":
            self.y = min(255, self.y + 1)
        if self.held != "NONE" and self.frame % 12 == 0:
            self.score += 10

    def raw(self) -> dict[str, int]:
        s0, s1, s2 = _bcd(self.score)
        return {
            "score0": s0,
            "score1": s1,
            "score2": s2,
            "lives": self.lives,
            "level": 1 if self.started else 0,
            "mode": 3 if self.started else 1,
            "subcoin": self.credits,
            "pac_x": self.x,
            "pac_y": self.y,
            "pac_dir": {"UP": 0, "LEFT": 1, "DOWN": 2, "RIGHT": 3}.get(self.held, 0),
        }


class MockMame:
    """Connects to the bridge server and plays the role of bridge.lua."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8900) -> None:
        self.host = host
        self.port = port
        self.game = FakeGame()
        self._sock: socket.socket | None = None
        self._buf = bytearray()
        self.stopped = False

    def connect(self, timeout: float = 10.0) -> None:
        self._sock = socket.create_connection((self.host, self.port), timeout=timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def _send(self, packet: dict) -> None:
        assert self._sock is not None
        payload = (json.dumps(packet, separators=(",", ":")) + "\n").encode()
        try:
            self._sock.sendall(payload)
        except OSError:
            # The server hangs up immediately after sending `quit`, so the
            # farewell `bye` routinely races a closed socket. bridge.lua has the
            # same race and swallows it the same way: by this point the session
            # is over and there is nobody left to tell.
            self.stopped = True

    def _recv_line(self, timeout: float) -> str | None:
        assert self._sock is not None
        self._sock.settimeout(timeout)
        while True:
            newline = self._buf.find(b"\n")
            if newline >= 0:
                line = self._buf[:newline]
                del self._buf[: newline + 1]
                return line.decode().strip()
            try:
                chunk = self._sock.recv(65536)
            except socket.timeout:
                return None
            if not chunk:
                return None
            self._buf.extend(chunk)

    def hello(self) -> None:
        self._send(
            {
                "type": "hello",
                "protocol": PROTOCOL,
                "mame_version": "mock-0.0",
                "game": "pacman (mock)",
                "mechanism": "mock",
                "inputs": {
                    "UP": "P1 Up",
                    "DOWN": "P1 Down",
                    "LEFT": "P1 Left",
                    "RIGHT": "P1 Right",
                    "COIN": "Coin 1",
                    "START": "1 Player Start",
                },
                "api": {"machine": "mock", "frame": "mock", "periodic": "mock"},
            }
        )

    def run(self, max_exchanges: int = 10_000, timeout: float = 10.0) -> None:
        """Exchange state for actions until told to quit or the peer goes away."""
        self.hello()
        for _ in range(max_exchanges):
            if self.stopped:
                return
            self.game.tick()
            self._send(
                {
                    "type": "state",
                    "frame": self.game.frame,
                    "raw": self.game.raw(),
                    "held_dir": self.game.held,
                    "paused": False,
                }
            )
            line = self._recv_line(timeout)
            if line is None:
                return
            if not self._handle(line, timeout):
                return

    def _handle(self, line: str, timeout: float) -> bool:
        """Apply one action. Returns False when the session should end."""
        try:
            act = json.loads(line)
        except json.JSONDecodeError:
            self._send({"type": "log", "level": "error", "msg": f"bad JSON: {line[:80]}"})
            return True

        kind = act.get("type")
        if kind == "quit":
            self._send({"type": "bye", "reason": "quit requested"})
            self.stopped = True
            return False
        if kind == "read":
            # Answered inline, then keep waiting for the real action - same
            # contract as bridge.lua, so the server's expectations are tested.
            self._send(
                {
                    "type": "peek",
                    "frame": self.game.frame,
                    "values": {str(a): 0 for a in act.get("addrs", [])},
                }
            )
            follow_up = self._recv_line(timeout)
            return self._handle(follow_up, timeout) if follow_up else False
        if kind == "action":
            if act.get("pulse"):
                self.game.pulse(act["pulse"])
            elif act.get("dir"):
                self.game.held = act["dir"]
            return True
        self._send({"type": "log", "level": "warn", "msg": f"unknown action {kind!r}"})
        return True

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None


def spawn(host: str, port: int, **kwargs) -> threading.Thread:
    """Run a MockMame in a daemon thread. Used by the CLI and the tests."""

    def _target() -> None:
        mock = MockMame(host, port)
        try:
            mock.connect()
            mock.run(**kwargs)
        finally:
            mock.close()

    thread = threading.Thread(target=_target, name="mock-mame", daemon=True)
    thread.start()
    return thread
