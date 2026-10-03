#!/usr/bin/env python3
"""A reference out-of-process agent, in about 40 lines of standard library.

It is the tier-1 policy - choose uniformly among the legal moves the host offers -
reimplemented as an external process, so its behaviour can be compared directly
against the built-in version.

Run it yourself against a host:

    pacman-agent play --agent-addr 127.0.0.1:8901 &
    PACMAN_AGENT_HOST=127.0.0.1 PACMAN_AGENT_PORT=8901 python examples/random_agent.py

or let the host start it for you:

    pacman-agent play --agent-cmd "python examples/random_agent.py"

Note what this agent does *not* do: it does not detect intersections, validate its
own moves, catch its own errors, or time itself. Declaring `trigger` as
"decision_point" makes the host do the first; the host's runner does the rest.
"""

import json
import os
import random
import socket
import sys

HOST = os.environ.get("PACMAN_AGENT_HOST", "127.0.0.1")
PORT = int(os.environ.get("PACMAN_AGENT_PORT", "8901"))


def main() -> int:
    rng = random.Random(1337)
    sock = socket.create_connection((HOST, PORT), timeout=30)
    stream = sock.makefile("rwb")

    def send(packet):
        stream.write((json.dumps(packet) + "\n").encode())
        stream.flush()

    send({
        "type": "hello",
        "protocol": 1,
        "name": "example-random",
        "trigger": "decision_point",   # the host asks only when it matters
        "requires": ["position", "maze"],
        "strict_moves": True,          # we claim to read the maze, so hold us to it
    })

    ready = json.loads(stream.readline())
    if ready.get("type") != "ready":
        print(f"handshake failed: {ready}", file=sys.stderr)
        return 1
    send({"type": "log", "level": "info",
          "msg": f"connected to {ready.get('game')}, view v{ready.get('view_version')}"})

    for line in stream:
        packet = json.loads(line)
        if packet["type"] == "bye":
            break
        if packet["type"] != "state":
            continue
        legal = packet["view"]["legal_moves"]
        send({"type": "instruction", "value": rng.choice(legal) if legal else "HOLD"})

    sock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
