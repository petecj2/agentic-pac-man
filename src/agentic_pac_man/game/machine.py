"""The game state machine: one game, from coin-up to game over.

Build step 6. Everything here is driven by bytes verified in steps 4 and 6 -
`mode`, `lives` and `level` - rather than by frame counts. That is the whole point:
the previous version coined up at frame 700 and stopped at a frame budget of 8000,
and because the policies written so far finish in three to five thousand frames,
**every run was partly attract-mode demo after the game had already ended.**
Decisions were being recorded against Pac-Man's demo, which no agent controls.

The asymmetry is the lesson. A weak agent ends early and the surplus budget becomes
demo frames; a strong agent would have been cut off mid-game. Three to five thousand
frames is a fact about these policies, not about Pac-Man.

The machine::

    BOOT ──mode becomes attract──► ATTRACT ──insert coin──► CREDIT
                                      ▲                        │
                                      │                   press start
                                 game over                     │
                                      │                        ▼
                                   OVER ◄──lives exhausted── PLAYING
                                                               │ ▲
                                                        death  │ │ respawn
                                                               ▼ │
                                                            (same game)   

Death is a *within-game* event, as DESIGN section 6.1 specifies: it closes the
current life and the game continues on the next one. Only the mode leaving
`playing` ends the game.

**Lives are not monotone and do not always start at 3.** The starting count is the
`Lives` DIP and Pac-Man awards a bonus life at the `Bonus Life` score threshold, so
the counter can increase. Deaths are therefore counted from *decrements* rather
than inferred from the value, the starting count is recorded rather than assumed,
and an increase is reported as :attr:`Signal.EXTRA_LIFE` instead of being treated
as an anomaly.

A game is **not** bounded by a frame budget. A Pac-Man game lasts as long as
the player keeps lives, and a competent one runs to the level-256 kill screen -
hours of play. The watchdog therefore detects a game that has stopped *progressing*,
not one that is merely long. The policies written so far happen to finish in
three to five thousand frames because they are bad at Pac-Man; that is a fact about
them, not about the game.

Coin and start are **retried rather than timed**. A coin inserted during the
power-on self-test is silently ignored, and `mode` settles to `attract` well before
the machine will accept one, so a single press at a fixed frame is unreliable -
which is exactly how the old fixed schedule got away with being wrong for so long.
Retrying is self-correcting; a magic frame number is a constant waiting to break.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from . import maze
from .ghosts import DEATH_ANIMATION_FRAMES
from .memory_map import GameMode
from .state import GameView

Tile = tuple[int, int]


class Phase(StrEnum):
    """Where the game is. Distinct from :class:`GameMode`, which is the raw byte."""

    #: Power-on self-test; the mode byte is still junk.
    BOOT = "boot"
    ATTRACT = "attract"
    #: A coin is in; waiting for start to take.
    CREDIT = "credit"
    PLAYING = "playing"
    #: The game ended.
    OVER = "over"
    #: Something went wrong and the game was abandoned.
    ABORTED = "aborted"


class Signal(StrEnum):
    """Something worth reacting to, emitted as the machine advances."""

    INSERT_COIN = "insert_coin"
    PRESS_START = "press_start"
    #: The first frame of play.
    PLAY_BEGAN = "play_began"
    #: Pac-Man lost a life. Carries the new life index.
    DIED = "died"
    #: The lives counter went *up*: Pac-Man earned a bonus life at the score
    #: threshold set by the `Bonus Life` DIP. Lives are not monotone.
    EXTRA_LIFE = "extra_life"
    #: The level counter advanced; dot tracking must be re-baselined.
    LEVEL_CLEARED = "level_cleared"
    GAME_OVER = "game_over"
    ABORTED = "aborted"


@dataclass(slots=True)
class LifeRecord:
    """One life within a game."""

    index: int
    start_frame: int
    end_frame: int | None = None
    score_at_start: int = 0
    score_at_end: int | None = None
    decisions: int = 0
    #: "death" or "game_over". The last life ends by the game ending, not by
    #: dying, so a closed record is not evidence of a death.
    ended_by: str | None = None
    #: Which ghost caught Pac-Man, and where. Both come from the *collision*,
    #: which precedes the lives decrement by the death animation - by the time
    #: the counter drops, the ghosts have been reset to the house.
    killed_by: str | None = None
    death_tile: Tile | None = None
    death_frame: int | None = None
    #: "threat" when a ghost that could kill was seen next to Pac-Man;
    #: "uncertain" when only a nominally-edible one was, which happens because
    #: frightened mode is tracked globally rather than per ghost.
    attribution: str | None = None

    @property
    def points(self) -> int | None:
        if self.score_at_end is None:
            return None
        return self.score_at_end - self.score_at_start

    @property
    def frames(self) -> int | None:
        return None if self.end_frame is None else self.end_frame - self.start_frame


@dataclass(slots=True)
class GameConfig:
    #: Frames to wait before retrying a coin or start that did not take.
    retry_after: int = 180
    #: Give up coining or starting after this many attempts.
    max_attempts: int = 8

    #: Abort if nothing has changed for this long: no score, no death, no level
    #: change, no movement. **This, not a length cap, is the real watchdog.**
    #:
    #: A Pac-Man game is only as long as the player keeps lives, and a competent
    #: one runs until the level-256 kill screen - hours of play. Capping total
    #: frames would abort a good agent mid-game, so what gets detected is a game
    #: that has *stopped progressing*: a wedged Pac-Man, a desynced bridge, a mode
    #: byte that never leaves `playing`. One minute of absolutely no change is
    #: pathological; a long game is not.
    stall_frames: int = 3600

    #: Absolute backstop, deliberately absurd (~4.6 hours of emulated play). It
    #: exists so a runaway cannot loop forever, not as an expected length.
    max_frames: int = 1_000_000


@dataclass(slots=True)
class Game:
    """Tracks one game, advanced once per frame with :meth:`observe`."""

    config: GameConfig = field(default_factory=GameConfig)
    phase: Phase = Phase.BOOT
    lives: list[LifeRecord] = field(default_factory=list)

    final_score: int = 0
    level: int = 1
    #: What the lives counter read when play began. Set by a DIP, not assumed.
    lives_at_start: int | None = None
    #: Times the counter increased - bonus lives awarded.
    extra_lives: int = 0
    #: Counted from DIED signals. Inferring it from closed life records
    #: over-counts by one, because game over closes the final life too.
    death_count: int = 0
    #: Kills per ghost, and where Pac-Man died. The raw material for a death
    #: heatmap and for asking which ghost is actually the dangerous one.
    deaths_by_ghost: dict[str, int] = field(default_factory=dict)
    death_tiles: list[Tile] = field(default_factory=list)
    #: Deaths with no ghost near Pac-Man in the window at all. Should be zero;
    #: a non-zero count means the attribution window or the ghost addresses are
    #: wrong, so it is reported rather than hidden.
    unattributed_deaths: int = 0
    play_began_frame: int | None = None
    end_frame: int | None = None
    abort_reason: str | None = None

    _coin_attempts: int = 0
    _start_attempts: int = 0
    _last_action_frame: int = 0
    _prev_lives: int | None = None
    _prev_level: int | None = None
    _last_progress_frame: int = 0
    _progress_key: tuple | None = None
    #: (frame, ghost name, Pac-Man's tile, tile distance) for the closest a
    #: dangerous ghost has come. Remembered because a death is reported about 160
    #: frames later, by which point the ghosts have been reset.
    _pending_collision: tuple[int, str, Tile, int] | None = None
    #: The same, but ignoring whether the ghost was edible. Used only when no
    #: dangerous-ghost collision was seen, because frightened mode is tracked
    #: globally: a ghost Pac-Man has eaten respawns able to kill while the flag
    #: still reads frightened, and that death would otherwise go unattributed.
    _pending_any: tuple[int, str, Tile, int] | None = None

    # -- properties --------------------------------------------------------

    @property
    def finished(self) -> bool:
        return self.phase in (Phase.OVER, Phase.ABORTED)

    @property
    def in_play(self) -> bool:
        return self.phase is Phase.PLAYING

    @property
    def current_life(self) -> LifeRecord | None:
        return self.lives[-1] if self.lives and self.lives[-1].end_frame is None else None

    @property
    def deaths(self) -> int:
        return self.death_count

    @property
    def frames(self) -> int | None:
        if self.play_began_frame is None or self.end_frame is None:
            return None
        return self.end_frame - self.play_began_frame

    # -- the machine -------------------------------------------------------

    def observe(self, view: GameView) -> list[Signal]:
        """Advance one frame. Returns whatever happened, in order."""
        if self.finished:
            return []

        signals: list[Signal] = []
        frame = view.frame
        mode = view.mode

        if frame > self.config.max_frames:
            return self._abort(f"backstop: frame {frame} with no game over")

        if self.phase is Phase.BOOT:
            # The mode byte is junk until the self-test finishes, so wait for a
            # value we actually recognise rather than for a frame number.
            if mode is GameMode.ATTRACT:
                self.phase = Phase.ATTRACT
            elif mode is GameMode.CREDIT:
                self.phase = Phase.CREDIT
            elif mode is GameMode.PLAYING:
                # A game already running (a resumed machine); join it.
                signals.extend(self._begin_play(view))
            return signals

        if self.phase is Phase.ATTRACT:
            if mode is GameMode.CREDIT:
                self.phase = Phase.CREDIT
                return signals
            if mode is GameMode.PLAYING:
                return self._begin_play(view)
            if frame - self._last_action_frame >= self.config.retry_after:
                if self._coin_attempts >= self.config.max_attempts:
                    return self._abort(
                        f"coin not accepted after {self._coin_attempts} attempts"
                    )
                self._coin_attempts += 1
                self._last_action_frame = frame
                signals.append(Signal.INSERT_COIN)
            return signals

        if self.phase is Phase.CREDIT:
            if mode is GameMode.PLAYING:
                return self._begin_play(view)
            if mode is GameMode.ATTRACT:
                # The credit lapsed; go back to coining.
                self.phase = Phase.ATTRACT
                return signals
            if frame - self._last_action_frame >= self.config.retry_after:
                if self._start_attempts >= self.config.max_attempts:
                    return self._abort(
                        f"start not accepted after {self._start_attempts} attempts"
                    )
                self._start_attempts += 1
                self._last_action_frame = frame
                signals.append(Signal.PRESS_START)
            return signals

        # PLAYING
        if mode is not GameMode.PLAYING:
            return self._finish(view)

        # Stall detection, which is the watchdog that matters. Progress is any
        # change in score, lives, level or position - not elapsed time, because a
        # good agent's game is long by design.
        key = (view.score, view.lives, view.level, view.tile)
        if key != self._progress_key:
            self._progress_key = key
            self._last_progress_frame = frame
        elif frame - self._last_progress_frame > self.config.stall_frames:
            return self._abort(
                f"stalled: no score, death, level change or movement for "
                f"{frame - self._last_progress_frame} frames"
            )

        if view.score is not None:
            self.final_score = view.score

        if view.level is not None:
            if self._prev_level is not None and view.level > self._prev_level:
                self.level = view.level
                signals.append(Signal.LEVEL_CLEARED)
            self._prev_level = view.level
            self.level = view.level

        # Remember how close a ghost that can actually kill has come. A frightened
        # ghost sharing Pac-Man's tile is Pac-Man eating it, not a death.
        #
        # Adjacency counts, not just an exact tile match: Pac-Man and a ghost
        # approaching each other at a pixel or two per frame can swap tiles
        # between two samples without ever sharing one, which lost one death in
        # three when the test was equality.
        if view.tile is not None:
            closest_threat = None
            closest_any = None
            # Adjacency through the maze, not Manhattan distance: the side
            # tunnels wrap, so a ghost one step away across the wrap is 27
            # columns away arithmetically. That lost a death at the tunnel mouth.
            adjacent = set(maze.neighbours(view.tile))
            for ghost in view.ghosts:
                if ghost.tile is None:
                    continue
                if ghost.tile == view.tile:
                    distance = 0
                elif ghost.tile in adjacent:
                    distance = 1
                else:
                    continue
                candidate = (frame, ghost.name, view.tile, distance)
                if closest_any is None or distance < closest_any[3]:
                    closest_any = candidate
                if not view.frightened and (
                    closest_threat is None or distance < closest_threat[3]
                ):
                    closest_threat = candidate

            # Prefer a nearer encounter, but let a newer one of equal closeness
            # replace it: the last thing to touch Pac-Man is the likeliest killer.
            for candidate, attr in ((closest_threat, "_pending_collision"),
                                    (closest_any, "_pending_any")):
                if candidate is None:
                    continue
                previous = getattr(self, attr)
                if previous is None or candidate[3] <= previous[3]:
                    setattr(self, attr, candidate)

        if view.lives is not None:
            if self._prev_lives is not None and view.lives < self._prev_lives:
                self._attribute_death(view)
                self._close_life(view, "death")
                self.death_count += 1
                signals.append(Signal.DIED)
                # Only open another life if one remains. The counter reaching 0
                # means that was the last, and mode leaves `playing` shortly; an
                # extra record here would be a game-over tail masquerading as a
                # life that was played.
                if view.lives > 0:
                    self.lives.append(
                        LifeRecord(
                            index=len(self.lives) + 1,
                            start_frame=view.frame,
                            score_at_start=view.score or self.final_score,
                        )
                    )
            elif self._prev_lives is not None and view.lives > self._prev_lives:
                # A bonus life at the score threshold. Counted, not treated as an
                # anomaly: the counter is genuinely not monotone.
                self.extra_lives += view.lives - self._prev_lives
                signals.append(Signal.EXTRA_LIFE)
            self._prev_lives = view.lives

        return signals

    # -- transitions -------------------------------------------------------

    def _begin_play(self, view: GameView) -> list[Signal]:
        self.phase = Phase.PLAYING
        self.play_began_frame = view.frame
        self._prev_lives = view.lives
        self._prev_level = view.level
        self.lives_at_start = view.lives
        self._last_progress_frame = view.frame
        self._progress_key = (view.score, view.lives, view.level, view.tile)
        if view.level is not None:
            self.level = view.level
        self.lives.append(
            LifeRecord(index=1, start_frame=view.frame, score_at_start=view.score or 0)
        )
        return [Signal.PLAY_BEGAN]

    def _attribute_death(self, view: GameView) -> None:
        """Name the killer and the place, from the remembered collision.

        The window allows a little slack past the measured animation length
        rather than demanding an exact match; a collision far older than that is
        a different event and is better left unattributed than guessed at.
        """
        life = self.current_life
        window = DEATH_ANIMATION_FRAMES * 2

        def usable(pending):
            return pending is not None and view.frame - pending[0] <= window

        pending, certainty = self._pending_collision, "threat"
        if not usable(pending):
            pending, certainty = self._pending_any, "uncertain"
        self._pending_collision = self._pending_any = None

        if life is None or not usable(pending):
            self.unattributed_deaths += 1
            return
        frame, name, tile, _distance = pending
        life.killed_by = name
        life.death_tile = tile
        life.death_frame = frame
        life.attribution = certainty
        self.deaths_by_ghost[name] = self.deaths_by_ghost.get(name, 0) + 1
        self.death_tiles.append(tile)

    def _close_life(self, view: GameView, ended_by: str) -> None:
        life = self.current_life
        if life is not None:
            life.end_frame = view.frame
            life.score_at_end = view.score if view.score is not None else self.final_score
            life.ended_by = ended_by

    def _finish(self, view: GameView) -> list[Signal]:
        self._close_life(view, "game_over")
        self.phase = Phase.OVER
        self.end_frame = view.frame
        return [Signal.GAME_OVER]

    def _abort(self, reason: str) -> list[Signal]:
        self.phase = Phase.ABORTED
        self.abort_reason = reason
        return [Signal.ABORTED]

    # -- reporting ---------------------------------------------------------

    def to_json(self) -> dict:
        return {
            "phase": self.phase.value,
            "score": self.final_score,
            "level": self.level,
            "deaths": self.deaths,
            "deaths_by_ghost": dict(sorted(self.deaths_by_ghost.items())),
            "death_tiles": [list(t) for t in self.death_tiles],
            "unattributed_deaths": self.unattributed_deaths,
            "lives_used": len(self.lives),
            "lives_at_start": self.lives_at_start,
            "extra_lives": self.extra_lives,
            "play_began_frame": self.play_began_frame,
            "end_frame": self.end_frame,
            "frames": self.frames,
            "coin_attempts": self._coin_attempts,
            "start_attempts": self._start_attempts,
            "abort_reason": self.abort_reason,
            "per_life": [
                {
                    "life": life.index,
                    "start_frame": life.start_frame,
                    "end_frame": life.end_frame,
                    "frames": life.frames,
                    "points": life.points,
                    "decisions": life.decisions,
                    "ended_by": life.ended_by,
                    "killed_by": life.killed_by,
                    "death_tile": list(life.death_tile) if life.death_tile else None,
                    "death_frame": life.death_frame,
                    "attribution": life.attribution,
                }
                for life in self.lives
            ],
        }
