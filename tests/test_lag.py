"""The lagged-lockstep wrapper: asked on alternate frames, answering a frame late."""

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.base import Instruction
from agentic_pac_man.agents.lag import LagAgent
from agentic_pac_man.game.maze import Direction

from test_jev_planner import make_view
from test_preturn import Scripted


def test_the_answer_to_a_state_goes_out_on_the_next_frame():
    inner = Scripted(Direction.UP)
    a = LagAgent(inner, name="t", phase=0)
    assert a.decide(make_view(frame=1)) == Instruction.HOLD   # asked; answer held back
    assert inner.calls == 1
    assert a.decide(make_view(frame=2)) == Instruction.of(Direction.UP)   # sent, not asked
    assert inner.calls == 1
    assert a.decide(make_view(frame=3)) == Instruction.HOLD
    assert inner.calls == 2


def test_the_other_phase_asks_on_the_other_frames():
    inner = Scripted(Direction.UP)
    a = LagAgent(inner, name="t", phase=1)
    assert a.decide(make_view(frame=1)) == Instruction.HOLD and inner.calls == 0
    assert a.decide(make_view(frame=2)) == Instruction.HOLD and inner.calls == 1
    assert a.decide(make_view(frame=3)) == Instruction.of(Direction.UP)


def test_registered_in_lockstep_for_both_phases():
    for phase in (0, 1):
        spec = registry.get(f"code-pattern-apple-lag{phase}")
        assert spec.mechanism == "block" and spec.trigger.value == "every_frame"
        assert registry.create(spec.name, seed=1).phase == phase
