"""Wire protocol between bridge.lua (client) and Python (server).

Newline-delimited JSON in both directions, one state/action exchange per
decision point. Lua is the client because MAME has to be started second; Python
owns the listening socket.

Decoding is deliberately tolerant - unknown fields are ignored and missing ones
fall back to defaults - so the two halves can be edited independently without a
lockstep upgrade. The division of labour is strict:

    Lua   does I/O only: reads raw bytes out of RAM, writes raw values to ports.
    Python does all interpretation: BCD, tile math, game mode, legality.

That is why a state packet carries a ``raw`` dict of integers rather than a
decoded score. Keeping the decode on this side means it can be fixed, and
unit-tested, without touching the emulator.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

PROTOCOL_VERSION = 1


class Direction(StrEnum):
    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    NONE = "NONE"

    @property
    def opposite(self) -> "Direction":
        return _OPPOSITE[self]


_OPPOSITE = {
    Direction.UP: Direction.DOWN,
    Direction.DOWN: Direction.UP,
    Direction.LEFT: Direction.RIGHT,
    Direction.RIGHT: Direction.LEFT,
    Direction.NONE: Direction.NONE,
}


class PacketType(StrEnum):
    # Lua -> Python
    HELLO = "hello"
    STATE = "state"
    PEEK = "peek"
    LOG = "log"
    BYE = "bye"
    # Python -> Lua
    ACTION = "action"
    READ = "read"
    QUIT = "quit"


# --------------------------------------------------------------------------
# Lua -> Python
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Hello:
    """First packet from bridge.lua: what it is and what it managed to resolve.

    ``inputs`` maps our logical names (UP, COIN, START, ...) to the MAME ioport
    field actually bound to them, so a missing binding is visible immediately
    rather than as a Pac-Man that mysteriously will not turn.
    """

    protocol: int = 0
    mame_version: str = "unknown"
    game: str = "unknown"
    mechanism: str = "unknown"
    inputs: dict[str, str] = field(default_factory=dict)
    api: dict[str, str] = field(default_factory=dict)

    @property
    def missing_inputs(self) -> list[str]:
        return [name for name, bound in self.inputs.items() if not bound]


@dataclass(slots=True)
class State:
    """One observation. ``raw`` holds unspecified-encoding integers from RAM."""

    frame: int = 0
    raw: dict[str, int] = field(default_factory=dict)
    held_dir: Direction = Direction.NONE
    paused: bool = False


@dataclass(slots=True)
class Peek:
    """Reply to a READ request: address -> byte. Used by the RAM probe.

    A range read comes back as ``base`` plus a ``hex`` blob rather than a JSON
    object with a thousand numeric keys - the probe samples 1 KB of work RAM tens
    of times per run, and the object form costs roughly ten times the bytes.
    """

    frame: int = 0
    values: dict[int, int] = field(default_factory=dict)

    @classmethod
    def from_hex(cls, frame: int, base: int, blob: str) -> "Peek":
        data = bytes.fromhex(blob)
        return cls(frame=frame, values={base + i: b for i, b in enumerate(data)})


@dataclass(slots=True)
class Log:
    """Diagnostics from the Lua side, routed over the socket.

    MAME's own stdout is noisy and easy to lose; sending Lua's complaints
    in-band means they land in the same place as everything else.
    """

    level: str = "info"
    msg: str = ""


@dataclass(slots=True)
class Bye:
    reason: str = ""


Inbound = Hello | State | Peek | Log | Bye


class ProtocolError(Exception):
    """A packet that cannot be understood at all."""


def decode(line: str) -> Inbound:
    """Parse one inbound JSON line into a packet object."""
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"not JSON: {line[:200]!r}") from exc
    if not isinstance(obj, dict):
        raise ProtocolError(f"expected a JSON object, got {type(obj).__name__}")

    kind = obj.get("type")
    match kind:
        case PacketType.HELLO:
            return Hello(
                protocol=_as_int(obj.get("protocol"), 0),
                mame_version=str(obj.get("mame_version", "unknown")),
                game=str(obj.get("game", "unknown")),
                mechanism=str(obj.get("mechanism", "unknown")),
                inputs={str(k): str(v) for k, v in _as_dict(obj.get("inputs")).items()},
                api={str(k): str(v) for k, v in _as_dict(obj.get("api")).items()},
            )
        case PacketType.STATE:
            return State(
                frame=_as_int(obj.get("frame"), 0),
                raw={str(k): _as_int(v, 0) for k, v in _as_dict(obj.get("raw")).items()},
                held_dir=_as_direction(obj.get("held_dir")),
                paused=bool(obj.get("paused", False)),
            )
        case PacketType.PEEK:
            blob = obj.get("hex")
            if isinstance(blob, str) and blob:
                return Peek.from_hex(
                    _as_int(obj.get("frame"), 0), _as_int(obj.get("base"), 0), blob
                )
            return Peek(
                frame=_as_int(obj.get("frame"), 0),
                values={
                    _as_int(k, -1): _as_int(v, 0)
                    for k, v in _as_dict(obj.get("values")).items()
                },
            )
        case PacketType.LOG:
            return Log(level=str(obj.get("level", "info")), msg=str(obj.get("msg", "")))
        case PacketType.BYE:
            return Bye(reason=str(obj.get("reason", "")))
        case _:
            raise ProtocolError(f"unknown packet type {kind!r}")


def _as_int(value: Any, default: int) -> int:
    """Coerce a JSON value to int. Lua emits whole numbers as floats."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            return default
    return default


def _as_dict(value: Any) -> dict[Any, Any]:
    return value if isinstance(value, dict) else {}


def _as_direction(value: Any) -> Direction:
    try:
        return Direction(str(value).upper())
    except ValueError:
        return Direction.NONE


# --------------------------------------------------------------------------
# Python -> Lua
# --------------------------------------------------------------------------


def encode(packet: dict[str, Any]) -> bytes:
    """Serialise one outbound packet, newline-terminated.

    ``separators`` is pinned so the hand-rolled Lua parser never has to cope
    with whitespace it was not written for.
    """
    return (json.dumps(packet, separators=(",", ":")) + "\n").encode("utf-8")


def action(direction: Direction, hold_frames: int = 1) -> dict[str, Any]:
    """Hold ``direction`` until the next exchange.

    Pac-Man buffers the desired heading and commits the turn when tile geometry
    allows, so a held direction is correct and a pulse would be wrong.
    """
    return {"type": PacketType.ACTION.value, "dir": direction.value, "hold_frames": hold_frames}


def coin() -> dict[str, Any]:
    """Pulse the coin slot. Pulsed, not held - the hardware edge-triggers."""
    return {"type": PacketType.ACTION.value, "pulse": "COIN"}


def start() -> dict[str, Any]:
    """Pulse 1-player start."""
    return {"type": PacketType.ACTION.value, "pulse": "START"}


def noop() -> dict[str, Any]:
    """Advance without changing the held direction."""
    return {"type": PacketType.ACTION.value}


def read(addrs: list[int]) -> dict[str, Any]:
    """Ask for raw bytes at ``addrs``. Answered with a PEEK packet."""
    return {"type": PacketType.READ.value, "addrs": list(addrs)}


def read_range(lo: int, hi: int) -> dict[str, Any]:
    """Ask for every byte in [lo, hi]. Answered with a hex-blob PEEK packet."""
    if hi < lo:
        raise ValueError(f"hi ({hi:#x}) must be >= lo ({lo:#x})")
    return {"type": PacketType.READ.value, "lo": lo, "hi": hi}


def quit_() -> dict[str, Any]:
    """Ask bridge.lua to close the socket and exit MAME."""
    return {"type": PacketType.QUIT.value}
