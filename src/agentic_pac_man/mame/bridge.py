"""The Python half of the bridge: a one-client, line-oriented TCP server.

Python listens and MAME connects back, because MAME has to be started second -
bridge.lua needs a socket to be accepting by the time its autoboot fires.

The server is intentionally blocking and single-client. The whole point of the
design is that emulation advances only when a decision has been made, so there
is nothing to overlap and an event loop would only obscure the lockstep.
"""

from __future__ import annotations

import socket
from types import TracebackType
from typing import Any

from . import protocol
from .protocol import Hello, Inbound, Log, Peek, State

#: Read size for socket recv. One state packet is far smaller than this.
_CHUNK = 65536


class BridgeError(Exception):
    """Bridge could not be established or has desynchronised."""


class BridgeTimeout(BridgeError):
    """The far side went quiet for longer than the configured timeout."""


class BridgeClosed(BridgeError):
    """bridge.lua hung up."""


class BridgeServer:
    """Accepts one bridge.lua connection and exchanges packets with it.

    Usage::

        with BridgeServer(host, port) as server:
            launch_mame(...)                     # must come after listen()
            hello = server.wait_for_hello(timeout=30)
            state = server.recv_state()
            server.send(protocol.action(Direction.LEFT))
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 8900) -> None:
        self.host = host
        self.port = port
        self._listener: socket.socket | None = None
        self._conn: socket.socket | None = None
        self._buf = bytearray()
        #: Log packets from Lua, drained as they arrive so they never block a
        #: state read. Callers can print or assert on these.
        self.lua_logs: list[Log] = []

    # -- lifecycle ---------------------------------------------------------

    def listen(self) -> int:
        """Bind and start listening. Returns the bound port.

        Pass port 0 to let the OS choose, which is what the tests do to avoid
        colliding with a real run.
        """
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((self.host, self.port))
        listener.listen(1)
        self._listener = listener
        self.port = listener.getsockname()[1]
        return self.port

    def accept(self, timeout: float = 30.0) -> None:
        """Wait for bridge.lua to connect."""
        if self._listener is None:
            raise BridgeError("listen() must be called before accept()")
        self._listener.settimeout(timeout)
        try:
            conn, _addr = self._listener.accept()
        except socket.timeout as exc:
            raise BridgeTimeout(
                f"no connection from bridge.lua within {timeout:g}s on "
                f"{self.host}:{self.port}"
            ) from exc
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._conn = conn

    def close(self) -> None:
        for sock in (self._conn, self._listener):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        self._conn = None
        self._listener = None

    def __enter__(self) -> "BridgeServer":
        self.listen()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # -- receiving ---------------------------------------------------------

    def _read_line(self, timeout: float) -> str:
        """Block until one newline-terminated line is available."""
        if self._conn is None:
            raise BridgeError("not connected; call accept() first")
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
                raise BridgeTimeout(f"no packet from bridge.lua within {timeout:g}s") from exc
            if not chunk:
                raise BridgeClosed("bridge.lua closed the connection")
            self._buf.extend(chunk)

    def recv(self, timeout: float = 30.0) -> Inbound:
        """Receive the next packet of any type, including LOG."""
        return protocol.decode(self._read_line(timeout))

    def recv_state(self, timeout: float = 30.0) -> State:
        """Receive the next STATE packet.

        Log packets are out-of-band chatter and must not be mistaken for a
        missed exchange, so they are collected rather than returned.
        """
        packet = self._recv_ignoring_logs(timeout)
        if isinstance(packet, State):
            return packet
        raise BridgeError(f"expected a state packet, got {type(packet).__name__}")

    def recv_peek(self, timeout: float = 30.0) -> Peek:
        """Receive the reply to a READ request.

        A READ is answered inline and does not satisfy the action bridge.lua is
        waiting for, so the caller still owes it one after this returns.
        """
        packet = self._recv_ignoring_logs(timeout)
        if isinstance(packet, Peek):
            return packet
        raise BridgeError(f"expected a peek packet, got {type(packet).__name__}")

    def wait_for_hello(self, timeout: float = 30.0) -> Hello:
        """Receive the opening HELLO, absorbing any LOG packets ahead of it."""
        packet = self._recv_ignoring_logs(timeout)
        if isinstance(packet, Hello):
            return packet
        raise BridgeError(f"expected hello, got {type(packet).__name__}")

    def _recv_ignoring_logs(self, timeout: float) -> Inbound:
        """Next packet that is not a LOG; logs go to ``lua_logs``."""
        while True:
            packet = self.recv(timeout)
            if isinstance(packet, Log):
                self.lua_logs.append(packet)
                continue
            return packet

    # -- sending -----------------------------------------------------------

    def send(self, packet: dict[str, Any]) -> None:
        if self._conn is None:
            raise BridgeError("not connected; call accept() first")
        try:
            self._conn.sendall(protocol.encode(packet))
        except OSError as exc:
            raise BridgeClosed(f"send failed: {exc}") from exc

    def drain_logs(self) -> list[Log]:
        """Take and clear accumulated Lua log packets."""
        logs, self.lua_logs = self.lua_logs, []
        return logs
