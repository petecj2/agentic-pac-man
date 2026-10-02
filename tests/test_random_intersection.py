"""Tier 1: random choice among legal moves at decision points. No emulator.

Tiles here are real coordinates from the frozen maze, so these exercise the actual
geometry rather than a fixture maze.
"""

from __future__ import annotations

from collections import Counter

import pytest

from agentic_pac_man.agents.base import Agent
from agentic_pac_man.agents.random_intersection import RandomIntersectionAgent
from agentic_pac_man.game import maze, vram
from agentic_pac_man.game.state import GameView
from agentic_pac_man.mame.protocol import Direction


def _view(tile, heading=Direction.NONE, frame=1000) -> GameView:
    """A view standing on ``tile``, with the pixel position that implies."""
    col, row = tile
    pixel = ((col + vram.PIXEL_COL_OFFSET) * vram.TILE_PX, row * vram.TILE_PX)
    return GameView(frame=frame, heading=heading, pixel=pixel, tile=tile)


def _off_field(frame=1000) -> GameView:
    """What a death or level transition looks like: position reads 0."""
    return GameView(frame=frame, pixel=(0, 0), tile=None)


# A junction and a plain corridor tile, taken from the real maze.
JUNCTION = next(t for t in maze.all_decision_points() if len(maze.open_directions(t)) > 2)
CORRIDOR = next(
    t for t in maze.all_open_tiles()
    if not maze.is_decision_point(t) and len(maze.open_directions(t)) == 2
)


def test_satisfies_the_agent_protocol():
    assert isinstance(RandomIntersectionAgent(), Agent)


def test_decides_at_a_junction():
    agent = RandomIntersectionAgent(seed=1)
    chosen = agent.decide(_view(JUNCTION))
    assert chosen in maze.open_directions(JUNCTION)


def test_stays_quiet_in_a_corridor():
    """Nothing to decide on a straight stretch; the held direction carries on."""
    agent = RandomIntersectionAgent(seed=1)
    assert agent.decide(_view(CORRIDOR, heading=Direction.LEFT)) is None


def test_decides_once_per_tile():
    """Pac-Man sits on a junction for several frames; that is one decision."""
    agent = RandomIntersectionAgent(seed=1)
    first = agent.decide(_view(JUNCTION, frame=1000))
    assert first is not None
    for frame in range(1001, 1012):
        assert agent.decide(_view(JUNCTION, frame=frame)) is None, frame
    assert agent.decisions == 1


def test_decides_again_on_a_different_junction():
    agent = RandomIntersectionAgent(seed=1)
    others = [t for t in maze.all_decision_points() if t != JUNCTION]
    assert agent.decide(_view(JUNCTION)) is not None
    assert agent.decide(_view(others[0])) is not None
    assert agent.decisions == 2


def test_decides_again_on_returning_to_the_same_junction():
    """Pac-Man revisits junctions constantly - reversing out of a dead end brings
    him straight back to the one he just left. Suppressing that would have him
    sail through holding a stale direction."""
    agent = RandomIntersectionAgent(seed=1)
    assert agent.decide(_view(JUNCTION, frame=1000)) is not None
    # Travel away down a corridor, then come back.
    assert agent.decide(_view(CORRIDOR, frame=1010)) is None
    assert agent.decide(_view(JUNCTION, frame=1020)) is not None, "return suppressed"
    assert agent.decisions == 2


def test_oscillating_between_two_junctions_keeps_deciding():
    agent = RandomIntersectionAgent(seed=1)
    other = next(t for t in maze.all_decision_points() if t != JUNCTION)
    for i in range(6):
        tile = JUNCTION if i % 2 == 0 else other
        assert agent.decide(_view(tile, frame=1000 + i * 10)) is not None, i
    assert agent.decisions == 6


def test_decides_when_the_held_direction_is_blocked():
    """A heading into a wall stops Pac-Man dead; a corridor-silent policy would
    leave him there until a ghost arrived."""
    agent = RandomIntersectionAgent(seed=1)
    # Find a corridor tile and a heading that is a wall from it.
    tile, blocked_heading = next(
        (t, d)
        for t in maze.all_open_tiles()
        if not maze.is_decision_point(t)
        for d in (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT)
        if d not in maze.open_directions(t)
    )
    # Arrive, then be asked again on the same tile while blocked.
    agent.decide(_view(tile, heading=blocked_heading, frame=1000))
    chosen = agent.decide(_view(tile, heading=blocked_heading, frame=1001))
    assert chosen is not None, "stuck against a wall with nothing to say"
    assert chosen in maze.open_directions(tile)


def test_stays_quiet_in_a_corridor_when_not_blocked():
    """The safeguard must not fire on a perfectly fine corridor crossing."""
    agent = RandomIntersectionAgent(seed=1)
    tile = CORRIDOR
    heading = maze.open_directions(tile)[0]
    agent.decide(_view(tile, heading=heading, frame=1000))
    for frame in range(1001, 1010):
        assert agent.decide(_view(tile, heading=heading, frame=frame)) is None


def test_never_decides_off_the_playfield():
    """Position reads 0 during boot and death; acting on that is acting on noise."""
    agent = RandomIntersectionAgent(seed=1)
    for frame in range(1000, 1050):
        assert agent.decide(_off_field(frame)) is None
    assert agent.decisions == 0


def test_leaving_the_field_clears_the_last_tile():
    """After a death Pac-Man may respawn where we last decided; decide again."""
    agent = RandomIntersectionAgent(seed=1)
    assert agent.decide(_view(JUNCTION)) is not None
    agent.decide(_off_field())           # died
    assert agent.decide(_view(JUNCTION)) is not None, "suppressed after respawn"
    assert agent.decisions == 2


def test_every_choice_is_a_legal_move():
    """Across the whole maze, never choose a direction that is a wall."""
    agent = RandomIntersectionAgent(seed=7)
    for tile in maze.all_decision_points():
        for heading in (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT):
            agent.prev_tile = None
            chosen = agent.decide(_view(tile, heading=heading))
            if chosen is None:
                continue
            assert chosen in maze.legal_moves(tile, heading), (tile, heading, chosen)
            assert maze.step(tile, chosen) is not None


def test_does_not_reverse_unless_forced():
    agent = RandomIntersectionAgent(seed=3)
    for tile in maze.all_decision_points():
        ways = maze.open_directions(tile)
        if len(ways) < 2:
            continue
        for heading in ways:
            agent.prev_tile = None
            chosen = agent.decide(_view(tile, heading=heading))
            if chosen is not None:
                assert chosen is not heading.opposite, (tile, heading)


def test_reverses_when_it_is_the_only_option():
    dead_ends = [t for t in maze.all_open_tiles() if len(maze.open_directions(t)) == 1]
    if not dead_ends:
        pytest.skip("this maze has no dead ends")
    agent = RandomIntersectionAgent(seed=3)
    for tile in dead_ends:
        only = maze.open_directions(tile)[0]
        agent.prev_tile = None
        assert agent.decide(_view(tile, heading=only.opposite)) is only


def test_same_seed_is_reproducible():
    tiles = maze.all_decision_points()[:40]
    a = [RandomIntersectionAgent(seed=5).decide(_view(t)) for t in tiles]
    b = [RandomIntersectionAgent(seed=5).decide(_view(t)) for t in tiles]
    assert a == b


def test_choices_are_spread_across_the_legal_options():
    """At a 4-way junction, all legal moves should come up over many rolls."""
    four_way = [t for t in maze.all_open_tiles() if len(maze.open_directions(t)) == 4]
    if not four_way:
        pytest.skip("this maze has no 4-way junctions")
    tile = four_way[0]
    agent = RandomIntersectionAgent(seed=11)
    seen = Counter()
    for _ in range(400):
        agent.prev_tile = None
        seen[agent.decide(_view(tile, heading=Direction.NONE))] += 1
    assert set(seen) == set(maze.open_directions(tile)), seen
