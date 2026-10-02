"""Bridge server behaviour, driven by a raw socket and by the mock client.

Port 0 throughout, so these never collide with a real run.
"""

from __future__ import annotations

import json
import socket
import threading

import pytest

from agentic_pac_man.mame import mock, protocol
from agentic_pac_man.mame.bridge import (
    BridgeClosed,
    BridgeError,
    BridgeServer,
    BridgeTimeout,
)
from agentic_pac_man.mame.handshake import run_echo_session
from agentic_pac_man.mame.protocol import Direction


def _connect_later(host: str, port: int, box: dict) -> threading.Thread:
    """Connect from another thread, since accept() blocks."""

    def _target():
        box["sock"] = socket.create_connection((host, port), timeout=5)

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    return thread


def test_accept_times_out_when_nothing_connects():
    with BridgeServer("127.0.0.1", 0) as server:
        with pytest.raises(BridgeTimeout):
            server.accept(timeout=0.2)


def test_listen_before_accept_is_required():
    server = BridgeServer("127.0.0.1", 0)
    with pytest.raises(BridgeError):
        server.accept(timeout=0.1)


def test_hello_then_state():
    box: dict = {}
    with BridgeServer("127.0.0.1", 0) as server:
        _connect_later("127.0.0.1", server.port, box).join(5)
        server.accept(timeout=5)
        client = box["sock"]

        client.sendall(b'{"type":"hello","protocol":1,"mame_version":"0.279"}\n')
        hello = server.wait_for_hello(timeout=5)
        assert hello.mame_version == "0.279"

        client.sendall(b'{"type":"state","frame":7,"raw":{"lives":3}}\n')
        state = server.recv_state(timeout=5)
        assert state.frame == 7


def test_logs_are_absorbed_not_returned():
    """Lua chatter must not be mistaken for a missed exchange."""
    box: dict = {}
    with BridgeServer("127.0.0.1", 0) as server:
        _connect_later("127.0.0.1", server.port, box).join(5)
        server.accept(timeout=5)
        client = box["sock"]

        client.sendall(
            b'{"type":"log","level":"error","msg":"no field for START"}\n'
            b'{"type":"log","level":"warn","msg":"fell back to spin"}\n'
            b'{"type":"state","frame":3,"raw":{}}\n'
        )
        state = server.recv_state(timeout=5)
        assert state.frame == 3

        logs = server.drain_logs()
        assert [entry.level for entry in logs] == ["error", "warn"]
        assert server.drain_logs() == []


def test_packets_split_across_tcp_segments_are_reassembled():
    """A line can arrive in pieces; framing must not assume one packet per recv."""
    box: dict = {}
    with BridgeServer("127.0.0.1", 0) as server:
        _connect_later("127.0.0.1", server.port, box).join(5)
        server.accept(timeout=5)
        client = box["sock"]

        client.sendall(b'{"type":"state","fra')
        client.sendall(b'me":42,"raw":{"lives":1}}\n')
        assert server.recv_state(timeout=5).frame == 42


def test_two_packets_in_one_segment_are_both_read():
    box: dict = {}
    with BridgeServer("127.0.0.1", 0) as server:
        _connect_later("127.0.0.1", server.port, box).join(5)
        server.accept(timeout=5)
        box["sock"].sendall(
            b'{"type":"state","frame":1,"raw":{}}\n{"type":"state","frame":2,"raw":{}}\n'
        )
        assert server.recv_state(timeout=5).frame == 1
        assert server.recv_state(timeout=5).frame == 2


def test_closed_connection_raises():
    box: dict = {}
    with BridgeServer("127.0.0.1", 0) as server:
        _connect_later("127.0.0.1", server.port, box).join(5)
        server.accept(timeout=5)
        box["sock"].close()
        with pytest.raises(BridgeClosed):
            server.recv_state(timeout=5)


def test_send_reaches_the_client():
    box: dict = {}
    with BridgeServer("127.0.0.1", 0) as server:
        _connect_later("127.0.0.1", server.port, box).join(5)
        server.accept(timeout=5)
        server.send(protocol.action(Direction.RIGHT, hold_frames=2))
        received = box["sock"].recv(4096).decode()
        assert json.loads(received) == {
            "type": "action",
            "dir": "RIGHT",
            "hold_frames": 2,
        }


def test_wrong_packet_type_where_state_expected():
    box: dict = {}
    with BridgeServer("127.0.0.1", 0) as server:
        _connect_later("127.0.0.1", server.port, box).join(5)
        server.accept(timeout=5)
        box["sock"].sendall(b'{"type":"hello","protocol":1}\n')
        with pytest.raises(BridgeError):
            server.recv_state(timeout=5)


# ---------------------------------------------------------------------------
# The full step-3 driver, against the mock client
# ---------------------------------------------------------------------------


def test_echo_session_against_mock_passes():
    """The same driver the real handshake uses, end to end."""
    with BridgeServer("127.0.0.1", 0) as server:
        mock.spawn(server.host, server.port)
        server.accept(timeout=5)
        report = run_echo_session(
            server,
            direction=Direction.LEFT,
            exchanges=120,
            coin_at=10,
            start_at=20,
            step_timeout=5.0,
        )

    passed, problems = report.verdict()
    assert passed, problems
    assert report.exchanges == 120
    assert report.frames_advanced > 0
    assert report.hello is not None
    assert report.hello.missing_inputs == []


def test_echo_session_sees_movement_only_after_coin_and_start():
    """Coin then start then motion - sequencing, not just connectivity.

    The mock refuses to move until a coin has been pulsed and start pressed, so
    a driver that fired them in the wrong order would show a static pac_x.
    """
    with BridgeServer("127.0.0.1", 0) as server:
        mock.spawn(server.host, server.port)
        server.accept(timeout=5)
        report = run_echo_session(
            server, direction=Direction.LEFT, exchanges=200, coin_at=10, start_at=20,
            step_timeout=5.0,
        )

    assert "pac_x" in report.moved_fields, report.stats
    assert report.stats["lives"].last == 3
    assert report.stats["score0"].changes > 0


def test_echo_session_reports_rather_than_raises_on_early_hangup():
    """A dead emulator should produce a FAIL report, not a traceback."""
    with BridgeServer("127.0.0.1", 0) as server:
        mock.spawn(server.host, server.port, max_exchanges=5)
        server.accept(timeout=5)
        report = run_echo_session(
            server, exchanges=500, coin_at=1, start_at=2, step_timeout=5.0
        )

    passed, problems = report.verdict()
    assert not passed
    assert problems
    assert report.exchanges < 500
