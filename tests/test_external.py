"""The out-of-process agent protocol. Real sockets, no emulator.

A fake agent runs in a thread and speaks the wire protocol, the same way
mame/mock.py fakes bridge.lua. Everything a remote peer can do wrong is exercised
here, because a remote peer will eventually do all of it.
"""

from __future__ import annotations

import json
import socket
import threading
import time

import pytest

from agentic_pac_man.agents import wire
from agentic_pac_man.agents.base import Capability, Instruction, Trigger
from agentic_pac_man.agents.external import (
    ExternalAgentClosed,
    ExternalAgentError,
    ExternalAgentHost,
    ExternalAgentTimeout,
)
from agentic_pac_man.agents.runner import AgentRunner
from agentic_pac_man.agents.base import AgentSpec
from agentic_pac_man.game import maze, vram
from agentic_pac_man.game.state import GameView
from agentic_pac_man.mame.protocol import Direction

JUNCTION = next(t for t in maze.all_decision_points() if len(maze.open_directions(t)) > 2)


def _view(tile=JUNCTION, heading=Direction.NONE, frame=1000, **kw) -> GameView:
    col, row = tile
    pixel = ((col + vram.PIXEL_COL_OFFSET) * vram.TILE_PX, row * vram.TILE_PX)
    return GameView(frame=frame, heading=heading, pixel=pixel, tile=tile, **kw)


class FakeAgent:
    """Connects to a host and behaves however the test needs."""

    def __init__(self, port, hello=None, replies=None, logs_first=False,
                 stall=0.0, die_after=None, raw_reply=None):
        self.port = port
        self.hello = hello if hello is not None else wire.hello(
            "fake", trigger="decision_point", requires=["position", "maze"]
        )
        self.replies = list(replies or [])
        self.logs_first = logs_first
        self.stall = stall
        self.die_after = die_after
        self.raw_reply = raw_reply
        self.states_seen = []
        self.ready = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            self._session()
        except (OSError, ValueError):
            # The host hangs up on refused handshakes and after `bye`, so a dead
            # socket mid-session is expected rather than a failure. Swallowing it
            # here keeps the suite free of unhandled-thread warnings.
            pass

    def _session(self):
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        f = sock.makefile("rwb")

        def send(p):
            f.write(wire.encode(p))
            f.flush()

        send(self.hello)
        line = f.readline()
        if not line:
            return
        self.ready = json.loads(line)
        if self.logs_first:
            send(wire.log("hello from the fake agent", "warn"))

        handled = 0
        for line in f:
            packet = json.loads(line)
            if packet["type"] == "bye":
                break
            if packet["type"] != "state":
                continue
            self.states_seen.append(packet["view"])
            if self.die_after is not None and handled >= self.die_after:
                sock.close()
                return
            if self.stall:
                time.sleep(self.stall)
            if self.raw_reply is not None:
                send({"type": "instruction", "value": self.raw_reply})
            elif self.replies:
                send(wire.instruction(self.replies[handled % len(self.replies)]))
            else:
                send(wire.instruction("HOLD"))
            handled += 1
        sock.close()


# -- wire encoding ---------------------------------------------------------


def test_encode_is_newline_terminated_and_compact():
    raw = wire.encode(wire.instruction("LEFT"))
    assert raw.endswith(b"\n")
    assert b" " not in raw


def test_decode_rejects_non_json_and_non_objects_and_typeless():
    for bad in ("not json", "[1,2]", '{"no":"type"}'):
        with pytest.raises(wire.WireError):
            wire.decode(bad)


def test_ready_stamps_both_versions():
    packet = wire.ready("puckman")
    assert packet["protocol"] == wire.PROTOCOL
    assert packet["view_version"] == wire.VIEW_VERSION


# -- view serialisation ----------------------------------------------------


def test_view_to_dict_is_json_serialisable():
    """GameView itself is not: it holds frozensets."""
    view = _view(dots=frozenset({(1, 2), (3, 4)}), energizers=frozenset({(1, 4)}),
                 score=50, lives=3, level=1)
    json.dumps(view.to_dict())


def test_view_tile_sets_are_sorted_for_determinism():
    """An agent diffing frames should see game changes, not set iteration order."""
    dots = frozenset({(5, 5), (1, 1), (3, 3)})
    out = _view(dots=dots).to_dict()
    assert out["dots"] == [[1, 1], [3, 3], [5, 5]]


def test_view_gating_omits_undeclared_fields():
    """The declaration stops being a lie, and the payload stays small."""
    view = _view(dots=frozenset({(1, 2)}), score=50, lives=3, level=1)
    gated = view.to_dict(frozenset({"position"}))
    assert "tile" in gated
    assert "score" not in gated and "dots" not in gated


def test_view_always_includes_what_is_needed_to_act():
    """Legal moves must survive any gating; an agent cannot choose without them."""
    gated = _view().to_dict(frozenset())
    for key in ("frame", "heading", "in_play", "at_decision_point", "legal_moves"):
        assert key in gated


def test_view_includes_level_and_derived_fruit():
    out = _view(level=5).to_dict()
    assert out["level"] == 5
    assert out["fruit"] == {"name": "apple", "points": 700}


# -- handshake -------------------------------------------------------------


def test_handshake_reads_the_declaration():
    with ExternalAgentHost(port=0) as host:
        fake = FakeAgent(host.port)
        agent = host.accept(game="puckman")
        assert agent.name == "fake"
        assert agent.trigger is Trigger.DECISION_POINT
        assert agent.requires == frozenset({Capability.POSITION, Capability.MAZE})
        fake.thread.join(2)
        assert fake.ready["type"] == "ready"
        assert fake.ready["game"] == "puckman"
        agent.close()


def test_handshake_rejects_a_protocol_mismatch():
    with ExternalAgentHost(port=0) as host:
        bad = dict(wire.hello("old"), protocol=99)
        FakeAgent(host.port, hello=bad)
        with pytest.raises(ExternalAgentError, match="protocol mismatch"):
            host.accept(game="puckman")


def test_handshake_rejects_an_unknown_trigger():
    with ExternalAgentHost(port=0) as host:
        FakeAgent(host.port, hello=dict(wire.hello("x"), trigger="whenever"))
        with pytest.raises(ExternalAgentError, match="unknown trigger"):
            host.accept(game="puckman")


def test_handshake_rejects_an_unknown_capability():
    """Typos must fail loudly, or an agent silently gets less than it asked for."""
    with ExternalAgentHost(port=0) as host:
        FakeAgent(host.port, hello=dict(wire.hello("x"), requires=["telepathy"]))
        with pytest.raises(ExternalAgentError, match="unknown capability"):
            host.accept(game="puckman")


def test_handshake_rejects_a_non_hello_first_packet():
    with ExternalAgentHost(port=0) as host:
        FakeAgent(host.port, hello=wire.instruction("LEFT"))
        with pytest.raises(ExternalAgentError, match="expected hello"):
            host.accept(game="puckman")


def test_accept_times_out_when_nothing_connects():
    with ExternalAgentHost(port=0) as host:
        with pytest.raises(ExternalAgentTimeout):
            host.accept(game="puckman", timeout=0.2)


# -- deciding --------------------------------------------------------------


def test_decide_round_trips_an_instruction():
    with ExternalAgentHost(port=0) as host:
        legal = maze.open_directions(JUNCTION)[0]
        fake = FakeAgent(host.port, replies=[legal.value])
        agent = host.accept(game="puckman")
        assert agent.decide(_view()) is Instruction.of(legal)
        assert fake.states_seen[0]["tile"] == list(JUNCTION)
        agent.close()


def test_decide_only_sends_declared_fields():
    with ExternalAgentHost(port=0) as host:
        fake = FakeAgent(
            host.port,
            hello=wire.hello("narrow", requires=["position"]),
        )
        agent = host.accept(game="puckman")
        agent.decide(_view(score=10, lives=3, level=2, dots=frozenset({(1, 2)})))
        seen = fake.states_seen[0]
        assert "tile" in seen
        assert "score" not in seen and "dots" not in seen
        agent.close()


def test_an_unknown_instruction_name_comes_back_raw():
    """So the runner records a violation rather than the adapter raising.

    That keeps "the agent said something odd" distinguishable from "the agent
    broke", which matters when the agent is a language model.
    """
    with ExternalAgentHost(port=0) as host:
        FakeAgent(host.port, raw_reply="NORTH")
        agent = host.accept(game="puckman")
        assert agent.decide(_view()) == "NORTH"
        agent.close()


def test_log_packets_are_absorbed_not_mistaken_for_a_reply():
    with ExternalAgentHost(port=0) as host:
        legal = maze.open_directions(JUNCTION)[0]
        FakeAgent(host.port, replies=[legal.value], logs_first=True)
        agent = host.accept(game="puckman")
        assert agent.decide(_view()) is Instruction.of(legal)
        logs = agent.drain_logs()
        assert any("fake agent" in entry for entry in logs)
        assert agent.drain_logs() == []
        agent.close()


def test_a_stalled_agent_times_out():
    """Emulation is frozen while we wait, so a hang would stall silently forever."""
    with ExternalAgentHost(port=0, decide_timeout=0.2) as host:
        FakeAgent(host.port, stall=5.0)
        agent = host.accept(game="puckman")
        with pytest.raises(ExternalAgentTimeout):
            agent.decide(_view())


def test_an_agent_that_dies_mid_episode_raises_closed():
    with ExternalAgentHost(port=0) as host:
        FakeAgent(host.port, die_after=0)
        agent = host.accept(game="puckman")
        with pytest.raises(ExternalAgentClosed):
            agent.decide(_view())


# -- through the runner ----------------------------------------------------


def _spec_from(agent) -> AgentSpec:
    return AgentSpec(
        name=agent.name, tier=-1, summary="external",
        requires=agent.requires, trigger=agent.trigger,
        strict_moves=agent.strict_moves,
    )


def test_an_external_agent_works_through_the_runner():
    """The whole point: it is just another policy to everything downstream."""
    with ExternalAgentHost(port=0) as host:
        legal = maze.open_directions(JUNCTION)[0]
        FakeAgent(host.port, replies=[legal.value])
        agent = host.accept(game="puckman")
        runner = AgentRunner(agent, _spec_from(agent))
        step = runner.step(_view())
        assert step.invoked
        assert step.direction is legal
        assert step.violation is None
        assert step.latency > 0
        agent.close()


def test_the_runner_records_a_remote_timeout_as_a_violation():
    with ExternalAgentHost(port=0, decide_timeout=0.2) as host:
        FakeAgent(host.port, stall=5.0)
        agent = host.accept(game="puckman")
        runner = AgentRunner(agent, _spec_from(agent))
        step = runner.step(_view())
        assert step.violation is not None
        assert "Timeout" in step.violation
        assert step.instruction is Instruction.HOLD
        assert runner.stats.exceptions == 1


def test_the_runner_records_a_bad_remote_reply_as_a_violation():
    with ExternalAgentHost(port=0) as host:
        FakeAgent(host.port, raw_reply="NORTH")
        agent = host.accept(game="puckman")
        runner = AgentRunner(agent, _spec_from(agent))
        step = runner.step(_view())
        assert step.violation is not None
        assert "unparseable" in step.violation
        agent.close()


def test_the_runner_does_not_ask_a_decision_point_agent_in_a_corridor():
    """Triggering works identically for remote agents - they inherit it free."""
    corridor = next(
        t for t in maze.all_open_tiles()
        if not maze.is_decision_point(t) and len(maze.open_directions(t)) == 2
    )
    with ExternalAgentHost(port=0) as host:
        fake = FakeAgent(host.port)
        agent = host.accept(game="puckman")
        runner = AgentRunner(agent, _spec_from(agent))
        heading = maze.open_directions(corridor)[0]
        step = runner.step(_view(tile=corridor, heading=heading))
        assert not step.invoked
        assert fake.states_seen == [], "the agent should not have been contacted"
        agent.close()
