"""The out-of-process agent protocol: game state in, one instruction out.

An agent in any language connects over TCP and exchanges newline-delimited JSON.
This mirrors the MAME bridge deliberately - same framing, same reasoning - so the
codebase has one pattern for "another process drives part of the loop" rather than
two.

Shape of a session
------------------
::

    agent -> host   {"type":"hello","protocol":1,"name":"my-llm",
                     "trigger":"decision_point","requires":["position","maze"]}
    host  -> agent  {"type":"ready","protocol":1,"game":"puckman","view_version":1}

    host  -> agent  {"type":"state","view":{...}}
    agent -> host   {"type":"instruction","value":"LEFT"}
      ... repeated ...

    host  -> agent  {"type":"bye","reason":"episode complete"}

The agent may send ``{"type":"log","level":"info","msg":"..."}`` at any time; those
are surfaced in the episode report. Sending diagnostics in band rather than on
stdout is the point: an agent's own logging must not collide with the protocol.

Why TCP rather than stdio or HTTP
---------------------------------
Stdio is simpler but cannot reach an agent that is already running or remote, and
it puts the protocol on the same stream as whatever the agent prints - a classic
footgun. HTTP adds per-request machinery for a session that is inherently
stateful: an agent may keep memory across decisions.

Versioning
----------
``PROTOCOL`` covers the packet envelope; ``VIEW_VERSION`` covers the shape of the
serialised game state, which will keep growing as more of the game is decoded
(ghosts and game mode are not in it yet). Both are stamped in ``ready`` so an agent
can refuse a host it does not understand. Nothing outside this repository consumes
either yet, so the view is still being changed freely rather than migrated.
"""

from __future__ import annotations

import json
from typing import Any

PROTOCOL = 1
VIEW_VERSION = 1

#: Env vars the host sets when it spawns an agent, mirroring bridge.lua's config.
ENV_HOST = "PACMAN_AGENT_HOST"
ENV_PORT = "PACMAN_AGENT_PORT"


class WireError(Exception):
    """A packet that cannot be understood, or a protocol rule broken."""


def encode(packet: dict[str, Any]) -> bytes:
    """One packet, newline-terminated. Compact, so framing stays simple."""
    return (json.dumps(packet, separators=(",", ":")) + "\n").encode("utf-8")


def decode(line: str) -> dict[str, Any]:
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        raise WireError(f"not JSON: {line[:200]!r}") from exc
    if not isinstance(obj, dict):
        raise WireError(f"expected a JSON object, got {type(obj).__name__}")
    if "type" not in obj:
        raise WireError(f"packet has no type: {line[:200]!r}")
    return obj


# -- host -> agent ---------------------------------------------------------


def ready(game: str) -> dict[str, Any]:
    return {
        "type": "ready",
        "protocol": PROTOCOL,
        "view_version": VIEW_VERSION,
        "game": game,
    }


def state(view: dict[str, Any]) -> dict[str, Any]:
    return {"type": "state", "view": view}


def bye(reason: str) -> dict[str, Any]:
    return {"type": "bye", "reason": reason}


# -- agent -> host ---------------------------------------------------------


def hello(
    name: str,
    trigger: str = "decision_point",
    requires: list[str] | None = None,
    strict_moves: bool = False,
) -> dict[str, Any]:
    """What an agent sends first, declaring who it is and what it needs.

    ``requires`` uses the same capability names the in-process registry uses, so an
    external agent is gated exactly like a built-in one: a host that cannot supply
    a capability refuses the agent rather than quietly sending less than it asked
    for.
    """
    return {
        "type": "hello",
        "protocol": PROTOCOL,
        "name": name,
        "trigger": trigger,
        "requires": list(requires or []),
        "strict_moves": strict_moves,
    }


def instruction(value: str) -> dict[str, Any]:
    """The reply: one of UP, DOWN, LEFT, RIGHT, HOLD, RELEASE."""
    return {"type": "instruction", "value": value}


def log(msg: str, level: str = "info") -> dict[str, Any]:
    return {"type": "log", "level": level, "msg": msg}
