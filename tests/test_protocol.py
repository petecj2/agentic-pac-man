"""Protocol decode/encode. No emulator, no sockets."""

from __future__ import annotations

import json

import pytest

from agentic_pac_man.mame import protocol
from agentic_pac_man.mame.protocol import (
    Bye,
    Direction,
    Hello,
    Log,
    Peek,
    ProtocolError,
    State,
)


def test_hello_round_trip():
    line = json.dumps(
        {
            "type": "hello",
            "protocol": 1,
            "mame_version": "0.279",
            "game": "pacman",
            "mechanism": "pause",
            "inputs": {"UP": "P1 Up", "COIN": "Coin 1"},
            "api": {"frame": "emu.add_machine_frame_notifier"},
        }
    )
    packet = protocol.decode(line)
    assert isinstance(packet, Hello)
    assert packet.protocol == 1
    assert packet.mame_version == "0.279"
    assert packet.inputs["UP"] == "P1 Up"
    assert packet.missing_inputs == []


def test_hello_reports_unbound_inputs():
    """An empty binding is how bridge.lua says it could not find the field."""
    packet = protocol.decode(
        json.dumps({"type": "hello", "inputs": {"UP": "P1 Up", "START": ""}})
    )
    assert isinstance(packet, Hello)
    assert packet.missing_inputs == ["START"]


def test_state_decode():
    packet = protocol.decode(
        json.dumps(
            {
                "type": "state",
                "frame": 1423,
                "raw": {"score0": 64, "lives": 2},
                "held_dir": "LEFT",
                "paused": False,
            }
        )
    )
    assert isinstance(packet, State)
    assert packet.frame == 1423
    assert packet.raw == {"score0": 64, "lives": 2}
    assert packet.held_dir is Direction.LEFT


def test_lua_emits_whole_numbers_as_floats():
    """Lua has one number type; 1423.0 must not become a float frame counter."""
    packet = protocol.decode('{"type":"state","frame":1423.0,"raw":{"lives":2.0}}')
    assert isinstance(packet, State)
    assert packet.frame == 1423
    assert isinstance(packet.frame, int)
    assert packet.raw["lives"] == 2


def test_unknown_fields_are_ignored():
    """Forward compatibility: a newer bridge.lua must not break an older Python."""
    packet = protocol.decode(
        '{"type":"state","frame":1,"raw":{},"ghosts":[{"x":1}],"future":"whatever"}'
    )
    assert isinstance(packet, State)
    assert packet.frame == 1


def test_missing_fields_fall_back():
    packet = protocol.decode('{"type":"state"}')
    assert isinstance(packet, State)
    assert packet.frame == 0
    assert packet.raw == {}
    assert packet.held_dir is Direction.NONE


def test_bad_direction_becomes_none():
    packet = protocol.decode('{"type":"state","held_dir":"SIDEWAYS"}')
    assert isinstance(packet, State)
    assert packet.held_dir is Direction.NONE


def test_peek_keys_are_integers():
    """JSON object keys are strings; the probe needs addresses back as ints."""
    packet = protocol.decode('{"type":"peek","frame":9,"values":{"20096":64,"0x4e81":1}}')
    assert isinstance(packet, Peek)
    assert packet.values[20096] == 64
    assert packet.values[0x4E81] == 1


def test_log_and_bye():
    assert protocol.decode('{"type":"log","level":"warn","msg":"hi"}') == Log("warn", "hi")
    assert protocol.decode('{"type":"bye","reason":"done"}') == Bye("done")


def test_non_json_raises():
    with pytest.raises(ProtocolError):
        protocol.decode("this is not json")


def test_non_object_raises():
    with pytest.raises(ProtocolError):
        protocol.decode("[1, 2, 3]")


def test_unknown_type_raises():
    with pytest.raises(ProtocolError):
        protocol.decode('{"type":"nonsense"}')


def test_encode_is_newline_terminated_and_compact():
    """bridge.lua's hand-rolled parser is not written to cope with whitespace."""
    raw = protocol.encode(protocol.action(Direction.LEFT))
    assert raw.endswith(b"\n")
    assert b" " not in raw
    assert json.loads(raw) == {"type": "action", "dir": "LEFT", "hold_frames": 1}


def test_action_constructors():
    assert protocol.coin()["pulse"] == "COIN"
    assert protocol.start()["pulse"] == "START"
    assert "dir" not in protocol.noop()
    assert protocol.read([0x4E80, 0x4E81])["addrs"] == [0x4E80, 0x4E81]
    assert protocol.quit_()["type"] == "quit"


def test_direction_opposites():
    assert Direction.UP.opposite is Direction.DOWN
    assert Direction.LEFT.opposite is Direction.RIGHT
    assert Direction.NONE.opposite is Direction.NONE
    for d in Direction:
        assert d.opposite.opposite is d
