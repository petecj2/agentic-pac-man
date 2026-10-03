"""Chase while blue, disengage while flashing. Pure logic, no emulator."""

from __future__ import annotations

from agentic_pac_man.agents.base import Agent
from agentic_pac_man.agents.ghost_aware import GhostAwareAgent
from agentic_pac_man.agents.ghost_aware_frightened import GhostAwareFrightenedAgent
from agentic_pac_man.game import ghosts, maze, vram
from agentic_pac_man.game.ghosts import Ghost
from agentic_pac_man.game.memory_map import GameMode
from agentic_pac_man.game.state import GameView
from agentic_pac_man.mame.protocol import Direction

JUNCTION = next(t for t in maze.all_decision_points() if len(maze.open_directions(t)) > 2)


def _ghost(name, tile) -> Ghost:
    col, row = tile
    return Ghost(name=name, tile=tile,
                 pixel=((col + vram.PIXEL_COL_OFFSET) * vram.TILE_PX, row * vram.TILE_PX))


def _view(tile=JUNCTION, dots=None, ghost_tiles=(), frightened=False, flashing=False):
    col, row = tile
    return GameView(
        frame=1000, mode=GameMode.PLAYING, tile=tile,
        pixel=((col + vram.PIXEL_COL_OFFSET) * vram.TILE_PX, row * vram.TILE_PX),
        dots=dots if dots is not None else frozenset(maze.INITIAL_DOTS),
        energizers=frozenset(), frightened=frightened, frightened_flashing=flashing,
        ghosts=tuple(_ghost(f"g{i}", t) for i, t in enumerate(ghost_tiles)),
    )


def test_satisfies_the_agent_protocol():
    assert isinstance(GhostAwareFrightenedAgent(), Agent)


def test_is_an_improvement_on_ghost_aware_not_a_rewrite():
    """The change is two judgements; the plumbing is inherited."""
    assert issubclass(GhostAwareFrightenedAgent, GhostAwareAgent)


def test_chases_while_the_ghosts_are_solidly_blue():
    agent = GhostAwareFrightenedAgent(seed=1)
    moves = maze.open_directions(JUNCTION)
    prey_dir, away = moves[0], moves[1]
    prey = maze.step(JUNCTION, prey_dir)
    view = _view(dots=frozenset({maze.step(JUNCTION, away)}),
                 ghost_tiles=(prey,), frightened=True, flashing=False)
    assert agent.decide(view).direction is prey_dir
    assert agent.chase_decisions == 1


def test_stops_chasing_once_the_flash_starts():
    """The window ends, and a ghost that un-freezes beside Pac-Man kills him."""
    agent = GhostAwareFrightenedAgent(seed=1)
    moves = maze.open_directions(JUNCTION)
    ghost_dir = moves[0]
    ghost_tile = maze.step(JUNCTION, ghost_dir)
    view = _view(dots=frozenset({ghost_tile}), ghost_tiles=(ghost_tile,),
                 frightened=True, flashing=True)
    assert agent.decide(view).direction is not ghost_dir
    assert agent.disengage_decisions == 1


def test_a_flashing_ghost_is_avoided_like_a_dangerous_one():
    """Reusing the inherited danger gradient, not a separate avoidance rule."""
    agent = GhostAwareFrightenedAgent(seed=1)
    moves = maze.open_directions(JUNCTION)
    guarded, safe = moves[0], moves[1]
    guarded_tile, safe_tile = maze.step(JUNCTION, guarded), maze.step(JUNCTION, safe)
    view = _view(dots=frozenset({guarded_tile, safe_tile}),
                 ghost_tiles=(guarded_tile,), frightened=True, flashing=True)
    assert agent.decide(view).direction is safe


# -- the latch -------------------------------------------------------------


def test_the_flash_latches_because_it_oscillates():
    """The colour blinks blue/white every ~14 frames; reading it raw would make
    the policy flip between chasing and fleeing several times a second."""
    agent = GhostAwareFrightenedAgent(seed=1)
    tile = maze.step(JUNCTION, maze.open_directions(JUNCTION)[0])
    agent.decide(_view(ghost_tiles=(tile,), frightened=True, flashing=True))
    assert agent.flashing
    # The flash blinks off, but the window is still nearly over.
    agent.decide(_view(ghost_tiles=(tile,), frightened=True, flashing=False))
    assert agent.flashing, "the latch must survive the blink"
    assert not agent._should_chase(
        _view(ghost_tiles=(tile,), frightened=True, flashing=False)
    )


def test_the_latch_resets_when_the_window_ends():
    agent = GhostAwareFrightenedAgent(seed=1)
    tile = maze.step(JUNCTION, maze.open_directions(JUNCTION)[0])
    agent.decide(_view(ghost_tiles=(tile,), frightened=True, flashing=True))
    assert agent.flashing
    agent.decide(_view(ghost_tiles=(tile,), frightened=False))
    assert not agent.flashing


def test_a_window_ended_by_eating_everything_never_flashes():
    """The good outcome: all four eaten before the timer runs down."""
    agent = GhostAwareFrightenedAgent(seed=1)
    tile = maze.step(JUNCTION, maze.open_directions(JUNCTION)[0])
    for _ in range(5):
        agent.decide(_view(ghost_tiles=(tile,), frightened=True, flashing=False))
    agent.decide(_view(ghost_tiles=(tile,), frightened=False))
    assert agent.windows_flashed == 0
    assert agent.chase_decisions == 5


def test_windows_flashed_counts_windows_not_frames():
    agent = GhostAwareFrightenedAgent(seed=1)
    tile = maze.step(JUNCTION, maze.open_directions(JUNCTION)[0])
    for _ in range(4):
        agent.decide(_view(ghost_tiles=(tile,), frightened=True, flashing=True))
    assert agent.windows_flashed == 1
    agent.decide(_view(ghost_tiles=(tile,), frightened=False))
    agent.decide(_view(ghost_tiles=(tile,), frightened=True, flashing=True))
    assert agent.windows_flashed == 2


# -- inherited behaviour still holds --------------------------------------


def test_still_seeks_dots_when_no_energizer_is_active():
    agent = GhostAwareFrightenedAgent(seed=1)
    move = maze.open_directions(JUNCTION)[0]
    target = maze.step(JUNCTION, move)
    assert agent.decide(_view(dots=frozenset({target}))).direction is move


def test_every_choice_is_legal_across_the_maze():
    agent = GhostAwareFrightenedAgent(seed=7)
    for tile in maze.all_decision_points():
        for flashing in (False, True):
            chosen = agent.decide(_view(tile=tile, ghost_tiles=((14, 12),),
                                        frightened=True, flashing=flashing))
            assert chosen.is_movement, (tile, flashing)
            assert chosen.direction in maze.legal_moves(tile, Direction.NONE)


def test_the_measured_flash_timing_is_recorded():
    """What makes this a strategy rather than a reflex: ~3 s of warning on level 1."""
    assert ghosts.FLASH_BEGINS_AFTER_FRAMES_LEVEL_1 < ghosts.FRIGHTENED_FRAMES_LEVEL_1
    warning = (
        ghosts.FRIGHTENED_FRAMES_LEVEL_1 - ghosts.FLASH_BEGINS_AFTER_FRAMES_LEVEL_1
    )
    assert warning / 60 > 2, "less than two seconds would not be actionable"


def test_the_policy_does_not_depend_on_the_timing_constants():
    """The frightened window shrinks with the level, non-monotonically, and
    reaches zero at high levels. A policy that timed frames from an energizer
    would be wrong everywhere past level 1; this one reads the live signal."""
    import inspect

    from agentic_pac_man.agents import ghost_aware_frightened as module

    source = inspect.getsource(module.GhostAwareFrightenedAgent)
    for constant in ("FRIGHTENED_FRAMES", "FLASH_BEGINS_AFTER"):
        assert constant not in source, f"the policy must not time {constant}"


def test_a_one_second_window_is_handled_like_an_eight_second_one():
    """High levels shorten the window to about a second. Same behaviour."""
    tile = maze.step(JUNCTION, maze.open_directions(JUNCTION)[0])
    for window in (60, 470):            # ~1 s and ~7.9 s
        agent = GhostAwareFrightenedAgent(seed=1)
        flash_at = int(window * 0.6)
        chased = disengaged = 0
        for frame in range(window):
            flashing = frame >= flash_at
            agent.decide(_view(ghost_tiles=(tile,), frightened=True, flashing=flashing))
            chased += agent._should_chase(
                _view(ghost_tiles=(tile,), frightened=True, flashing=flashing)
            )
        assert chased == flash_at, window
        assert agent.windows_flashed == 1


def test_a_zero_length_window_degrades_to_ghost_aware():
    """At high levels an energizer stops frightening the ghosts entirely."""
    agent = GhostAwareFrightenedAgent(seed=1)
    tile = maze.step(JUNCTION, maze.open_directions(JUNCTION)[0])
    view = _view(dots=frozenset({tile}), ghost_tiles=(tile,), frightened=False)
    chosen = agent.decide(view)
    assert agent.chase_decisions == 0
    assert agent.disengage_decisions == 0
    # Same judgement the parent would make, because nothing is frightened.
    assert chosen == GhostAwareAgent(seed=1).decide(view)
