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


def _rolls(agent, n: int = 30) -> list:
    """Decisions from a fixed-cadence agent, skipping its None frames."""
    from agentic_pac_man.game.state import GameView

    out, frame = [], 0
    while len(out) < n:
        frame += 1
        chosen = agent.decide(GameView(frame=frame))
        if chosen is not None:
            out.append(chosen)
    return out


def test_create_returns_a_fresh_agent_each_time():
    """Agents must not carry state between episodes, or runs correlate."""
    a = registry.create("random-walk", seed=5)
    b = registry.create("random-walk", seed=5)
    assert a is not b
    assert isinstance(a, Agent)
    # Same seed, so the two independent agents agree step for step.
    assert _rolls(a) == _rolls(b)


def test_seed_reaches_the_agent():
    assert _rolls(registry.create("random-walk", seed=1)) != _rolls(
        registry.create("random-walk", seed=2)
    )


def test_unknown_agent_names_the_registered_ones():
    with pytest.raises(registry.UnknownAgent) as info:
        registry.get("no-such-agent")
    assert "random-walk" in str(info.value)


def test_implemented_agents_are_runnable():
    """Steps 4 and 5 made position, score, maze and dots available."""
    for name in ("random-walk", "random-intersection"):
        spec = registry.get(name)
        assert not spec.planned
        assert spec.runnable, spec.why_not()


def test_planned_agents_are_listed_but_not_runnable():
    for name in ("dot-seeker", "ghost-aware", "llm"):
        spec = registry.get(name)
        assert spec.planned
        assert not spec.runnable
        assert spec.summary


def test_creating_an_unavailable_agent_explains_why():
    with pytest.raises(registry.AgentUnavailable) as info:
        registry.create("dot-seeker", seed=1)
    assert "dot-seeker" in str(info.value)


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


def test_delivered_capabilities_are_marked_available():
    """Steps 4, 5 and 6 between them deliver everything but ghosts."""
    for capability in (Capability.POSITION, Capability.SCORE, Capability.MAZE,
                       Capability.DOTS, Capability.MODE):
        assert AVAILABLE[capability], capability
    assert not AVAILABLE[Capability.GHOSTS]


def test_missing_lists_only_unavailable_capabilities():
    spec = AgentSpec(
        name="probe-test",
        tier=9,
        summary="fixture",
        requires=frozenset({Capability.POSITION, Capability.GHOSTS}),
    )
    assert spec.missing == [Capability.GHOSTS]
    assert not spec.runnable
    assert "Phase 2" in spec.why_not()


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
    assert "random-intersection" in table
    assert "ready" in table
    assert "unavailable" in table
    # The blocker text names the work that would unblock it.
    assert "Phase 2" in table
