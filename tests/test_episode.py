"""The episode state machine. Pure logic, no emulator."""

from __future__ import annotations

from agentic_pac_man.game.episode import Episode, EpisodeConfig, Phase, Signal
from agentic_pac_man.game.memory_map import GameMode as M
from agentic_pac_man.game.state import GameView


def _v(frame, mode=M.PLAYING, **kw) -> GameView:
    return GameView(frame=frame, mode=mode, **kw)


def _ignored(**kw):
    return kw


def _boot_to_play(game: Episode, frame=700, lives=3, level=1, score=0):
    """Walk the machine from BOOT to PLAYING, returning the signals seen."""
    seen = []
    seen += game.observe(_v(1, M.UNKNOWN))
    seen += game.observe(_v(100, M.ATTRACT))
    seen += game.observe(_v(300, M.ATTRACT))      # coin retry window
    seen += game.observe(_v(400, M.CREDIT))
    seen += game.observe(_v(600, M.CREDIT))       # start retry window
    seen += game.observe(_v(frame, M.PLAYING, lives=lives, level=level, score=score))
    return seen


# -- phases ----------------------------------------------------------------


def test_starts_in_boot_and_waits_for_a_recognised_mode():
    """The mode byte is junk during the self-test; waiting for a frame number
    was the old bug."""
    game = Episode()
    assert game.phase is Phase.BOOT
    assert game.observe(_v(1, M.UNKNOWN)) == []
    assert game.phase is Phase.BOOT


def test_reaches_playing_through_attract_and_credit():
    game = Episode()
    seen = _boot_to_play(game)
    assert game.phase is Phase.PLAYING
    assert Signal.INSERT_COIN in seen
    assert Signal.PRESS_START in seen
    assert Signal.PLAY_BEGAN in seen


def test_joins_a_game_already_in_progress():
    game = Episode()
    seen = game.observe(_v(1, M.PLAYING, lives=3))
    assert Signal.PLAY_BEGAN in seen
    assert game.phase is Phase.PLAYING


def test_game_over_when_mode_leaves_playing():
    game = Episode()
    _boot_to_play(game)
    seen = game.observe(_v(4000, M.ATTRACT))
    assert Signal.GAME_OVER in seen
    assert game.phase is Phase.OVER
    assert game.finished


def test_nothing_happens_after_the_episode_finishes():
    game = Episode()
    _boot_to_play(game)
    game.observe(_v(4000, M.ATTRACT))
    assert game.observe(_v(4100, M.PLAYING, lives=3)) == []


# -- coin and start retries ------------------------------------------------


def test_coin_is_retried_rather_than_timed():
    """A coin during the self-test is ignored, so one press is not enough."""
    game = Episode(config=EpisodeConfig(retry_after=100, max_attempts=5))
    game.observe(_v(10, M.ATTRACT))
    coins = 0
    for frame in range(100, 600, 100):
        if Signal.INSERT_COIN in game.observe(_v(frame, M.ATTRACT)):
            coins += 1
    assert coins >= 3


def test_coining_gives_up_rather_than_looping_forever():
    game = Episode(config=EpisodeConfig(retry_after=10, max_attempts=3))
    game.observe(_v(10, M.ATTRACT))
    signals = []
    for frame in range(20, 400, 20):
        signals += game.observe(_v(frame, M.ATTRACT))
    assert Signal.ABORTED in signals
    assert game.phase is Phase.ABORTED
    assert "coin not accepted" in game.abort_reason


def test_start_gives_up_rather_than_looping_forever():
    game = Episode(config=EpisodeConfig(retry_after=10, max_attempts=2))
    game.observe(_v(10, M.CREDIT))
    signals = []
    for frame in range(20, 400, 20):
        signals += game.observe(_v(frame, M.CREDIT))
    assert Signal.ABORTED in signals
    assert "start not accepted" in game.abort_reason


def test_a_lapsed_credit_goes_back_to_coining():
    game = Episode()
    game.observe(_v(10, M.CREDIT))
    assert game.phase is Phase.CREDIT
    game.observe(_v(200, M.ATTRACT))
    assert game.phase is Phase.ATTRACT


def test_the_backstop_aborts_a_runaway():
    game = Episode(config=EpisodeConfig(max_frames=1000))
    _boot_to_play(game)
    signals = game.observe(_v(1001, M.PLAYING, lives=3))
    assert Signal.ABORTED in signals
    assert "backstop" in game.abort_reason


def test_a_stalled_game_is_aborted():
    """No score, no death, no level change, no movement: pathological."""
    game = Episode(config=EpisodeConfig(stall_frames=100))
    _boot_to_play(game, frame=700, score=0)
    signals = []
    for frame in range(710, 1000, 10):
        signals += game.observe(_v(frame, lives=3, level=1, score=0, tile=None))
    assert Signal.ABORTED in signals
    assert "stalled" in game.abort_reason


def test_a_long_game_is_not_aborted():
    """A good agent's game is long by design; length must never end an episode.

    Pac-Man runs to the level-256 kill screen. Capping total frames would cut off
    exactly the agents worth measuring.
    """
    game = Episode(config=EpisodeConfig(stall_frames=600))
    _boot_to_play(game, frame=700, score=0)
    # 60,000 frames of steady progress - far past any fixed budget we ever used.
    for i, frame in enumerate(range(800, 60_800, 100)):
        game.observe(_v(frame, lives=3, level=1, score=i * 10, tile=(6, 2)))
    assert game.phase is Phase.PLAYING, game.abort_reason
    assert game.abort_reason is None


def test_movement_alone_counts_as_progress():
    """A scoreless stretch while crossing an eaten corridor is normal play."""
    game = Episode(config=EpisodeConfig(stall_frames=200))
    _boot_to_play(game, frame=700, score=100)
    tiles = [(6, 2), (5, 2), (4, 2), (3, 2)]
    for i, frame in enumerate(range(800, 2000, 50)):
        game.observe(_v(frame, lives=3, level=1, score=100, tile=tiles[i % 4]))
    assert game.phase is Phase.PLAYING, game.abort_reason


# -- deaths and lives ------------------------------------------------------


def test_death_is_a_within_episode_event():
    game = Episode()
    _boot_to_play(game, lives=3)
    seen = game.observe(_v(1000, lives=2, score=200))
    assert Signal.DIED in seen
    assert game.phase is Phase.PLAYING, "a death must not end the episode"
    assert game.deaths == 1
    assert len(game.lives) == 2


def test_three_deaths_then_game_over():
    game = Episode()
    _boot_to_play(game, lives=3)
    for frame, lives in ((1000, 2), (2000, 1), (3000, 0)):
        game.observe(_v(frame, lives=lives, score=frame))
    game.observe(_v(3500, M.ATTRACT))
    assert game.deaths == 3
    assert game.phase is Phase.OVER


def test_no_life_record_is_opened_after_the_last_death():
    """An extra record there is the game-over tail, not a life that was played."""
    game = Episode()
    _boot_to_play(game, lives=3)
    for frame, lives in ((1000, 2), (2000, 1), (3000, 0)):
        game.observe(_v(frame, lives=lives, score=frame))
    assert len(game.lives) == 3


def test_lives_are_recorded_not_assumed():
    """The starting count is the `Lives` DIP; 3 is a default, not a given."""
    game = Episode()
    _boot_to_play(game, lives=5)
    assert game.lives_at_start == 5


def test_a_bonus_life_is_counted_not_treated_as_an_anomaly():
    """Pac-Man awards one at the `Bonus Life` threshold, so lives can go up."""
    game = Episode()
    _boot_to_play(game, lives=3)
    seen = game.observe(_v(1000, lives=4, score=10000))
    assert Signal.EXTRA_LIFE in seen
    assert game.extra_lives == 1
    assert game.deaths == 0, "an increase is not a death"


def test_a_bonus_life_does_not_open_a_life_record():
    game = Episode()
    _boot_to_play(game, lives=3)
    game.observe(_v(1000, lives=4, score=10000))
    assert len(game.lives) == 1


def test_per_life_points_are_differences_not_totals():
    game = Episode()
    _boot_to_play(game, lives=3, score=0)
    game.observe(_v(1000, lives=2, score=500))
    game.observe(_v(2000, lives=1, score=800))
    points = [life.points for life in game.lives if life.points is not None]
    assert points == [500, 300]


def test_life_records_say_how_they_ended():
    game = Episode()
    _boot_to_play(game, lives=3)
    game.observe(_v(1000, lives=2, score=100))
    game.observe(_v(2000, M.ATTRACT))
    assert [life.ended_by for life in game.lives] == ["death", "game_over"]


# -- levels ----------------------------------------------------------------


def test_level_advance_is_signalled():
    game = Episode()
    _boot_to_play(game, level=1)
    seen = game.observe(_v(2000, lives=3, level=2, score=2400))
    assert Signal.LEVEL_CLEARED in seen
    assert game.level == 2


def test_no_level_signal_on_the_first_observation():
    game = Episode()
    seen = _boot_to_play(game, level=1)
    assert Signal.LEVEL_CLEARED not in seen


# -- reporting -------------------------------------------------------------


def test_to_json_is_serialisable_and_complete():
    import json

    game = Episode()
    _boot_to_play(game, lives=3)
    game.observe(_v(1000, lives=2, score=300))
    game.observe(_v(2000, M.ATTRACT))
    out = game.to_json()
    json.dumps(out)
    for key in ("phase", "score", "deaths", "lives_at_start", "extra_lives", "per_life"):
        assert key in out


def test_frames_measures_play_not_the_whole_run():
    game = Episode()
    _boot_to_play(game, frame=700)
    game.observe(_v(3700, M.ATTRACT))
    assert game.frames == 3000
