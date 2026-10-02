"""The agent registry and its capability gating. No emulator."""

from __future__ import annotations

import pytest

from agentic_pac_man.agents import registry
from agentic_pac_man.agents.base import AVAILABLE, BLOCKED_BY, Agent, AgentSpec, Capability


def test_random_walk_is_registered_and_runnable():
    spec = registry.get("random-walk")
    assert spec.tier == 0
    assert spec.requires == frozenset()
    assert spec.runnable


def test_create_returns_a_fresh_agent_each_time():
    """Agents must not carry state between episodes, or runs correlate."""
    a = registry.create("random-walk", seed=5)
    b = registry.create("random-walk", seed=5)
    assert a is not b
    assert isinstance(a, Agent)
    # Same seed, so the two independent agents agree step for step.
    from agentic_pac_man.mame.protocol import State

    state = State(frame=0, raw={})
    assert [a.decide(state) for _ in range(20)] == [b.decide(state) for _ in range(20)]


def test_seed_reaches_the_agent():
    a = registry.create("random-walk", seed=1)
    b = registry.create("random-walk", seed=2)
    from agentic_pac_man.mame.protocol import State

    state = State(frame=0, raw={})
    assert [a.decide(state) for _ in range(30)] != [b.decide(state) for _ in range(30)]


def test_unknown_agent_names_the_registered_ones():
    with pytest.raises(registry.UnknownAgent) as info:
        registry.get("no-such-agent")
    assert "random-walk" in str(info.value)


def test_planned_agents_are_listed_but_not_runnable():
    for name in ("random-intersection", "dot-seeker", "ghost-aware", "llm"):
        spec = registry.get(name)
        assert spec.planned
        assert not spec.runnable
        assert spec.summary


def test_creating_an_unavailable_agent_explains_why():
    with pytest.raises(registry.AgentUnavailable) as info:
        registry.create("random-intersection", seed=1)
    assert "random-intersection" in str(info.value)


def test_tiers_increase_with_capability_requirements():
    """The ladder should be monotone: a higher tier never needs less."""
    ranked = registry.specs()
    for earlier, later in zip(ranked, ranked[1:]):
        if earlier.tier < later.tier:
            assert len(earlier.requires) <= len(later.requires), (earlier, later)


def test_every_unavailable_capability_has_a_reason():
    for capability, available in AVAILABLE.items():
        if not available:
            assert capability in BLOCKED_BY, capability
            assert BLOCKED_BY[capability].strip()


def test_step_4_capabilities_are_marked_available():
    """Position and score were established by the probe, so they must be on."""
    assert AVAILABLE[Capability.POSITION]
    assert AVAILABLE[Capability.SCORE]


def test_missing_lists_only_unavailable_capabilities():
    spec = AgentSpec(
        name="probe-test",
        tier=9,
        summary="fixture",
        requires=frozenset({Capability.POSITION, Capability.MAZE}),
    )
    assert spec.missing == [Capability.MAZE]
    assert not spec.runnable
    assert "step 5" in spec.why_not()


def test_runnable_names_are_a_subset_of_all_names():
    names = {s.name for s in registry.specs()}
    assert set(registry.runnable_names()) <= names
    assert "random-walk" in registry.runnable_names()


def test_duplicate_registration_is_refused():
    with pytest.raises(ValueError):
        registry.register(AgentSpec(name="random-walk", tier=0, summary="dup"), lambda s: None)


def test_non_planned_agent_without_factory_is_refused():
    with pytest.raises(ValueError):
        registry.register(AgentSpec(name="needs-factory", tier=0, summary="x"))


def test_format_table_shows_status_and_blockers():
    table = registry.format_table()
    assert "random-walk" in table
    assert "ready" in table
    assert "unavailable" in table
    assert "step 5" in table
