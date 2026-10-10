"""Play one game, from coin-up to game over, recorded.

Build step 6. The loop is now driven by the game's own state rather than by frame
numbers:

* **Coin and start** are issued when the mode byte says the machine is ready, and
  retried if they do not take. The old fixed schedule (coin at frame 700) worked by
  luck - a coin inserted during the power-on self-test is silently ignored.
* **The run ends at game over**, not at a frame budget. That matters more than
  it sounds: the policies here finish in three to five thousand frames and the old
  budget was 8000, so **every previous run spent its second half recording
  decisions against the attract-mode demo** - which no agent controls. Earlier
  decision counts and on-field percentages were partly measuring the demo.

  Note the asymmetry: a *bad* agent ends early and the surplus became demo frames.
  A good one would have been cut off mid-game. A length cap is wrong in both
  directions, which is why the watchdog now detects a stalled game instead.
* **Death is a within-game event.** It closes a life and the game continues.

Each decision is recorded with the outcome of the movement it caused, attached
retroactively; see :mod:`agentic_pac_man.recording`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .agents.base import Agent, AgentSpec, OnFailure
from .agents.runner import AgentRunner
from .game import maze, vram
from .game.machine import Game, GameConfig, Phase, Signal
from .game.state import GameView, view_of
from .mame import protocol
from .mame.bridge import BridgeServer
from .mame.protocol import Direction
from .recording import EndReason, Recorder


@dataclass(slots=True)
class PlayConfig:
    #: Sample the video-RAM tilemap every N frames, for policies needing dots.
    dots_every: int = 30
    #: Absolute backstop. **Not a game length** - a Pac-Man game lasts as long
    #: as the player keeps lives, so the real watchdog is the episode's stall
    #: detector (see :class:`EpisodeConfig`). This only stops a runaway loop.
    max_frames: int = 1_000_000
    #: Frames of play to keep retrying the maze check before failing.
    verify_within: int = 900
    #: Frames of play before the maze check is first attempted. The "READY!" banner is
    #: six character tiles in the corridor under the ghost house (row 18, columns
    #: 11-16) for the start of each life. A grid captured *with* the banner matches a
    #: dump taken during it, which is how a grid missing that corridor passed this
    #: check on every run until AGENT-LADDER 9.12; checking only once it has cleared
    #: means a match has to be the real maze. Measured: the banner was gone within
    #: ten 30-frame samples of play beginning.
    verify_after: int = 450
    step_timeout: float = 30.0
    machine: GameConfig = field(default_factory=GameConfig)


@dataclass(slots=True)
class GameResult:
    game: int
    agent: str
    seed: int
    frames: int = 0
    game_stats: dict = field(default_factory=dict)
    runner_stats: dict = field(default_factory=dict)
    recorder_stats: dict = field(default_factory=dict)
    #: Frames where the decoded tile was a real playfield tile, and where it was
    #: not, counted only while actually playing.
    frames_in_play: int = 0
    frames_off_field: int = 0
    decision_tiles_seen: int = 0
    #: Whatever the agent itself chose to report, via an optional `stats()` method.
    #: Model-backed agents keep counters the runner knows nothing about - plan
    #: adoption, discards, cost - and without this they were only ever readable by
    #: poking at the object in a REPL.
    agent_stats: dict = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def score(self) -> int:
        return int(self.game_stats.get("score", 0))

    @property
    def completed(self) -> bool:
        return self.game_stats.get("phase") == Phase.OVER.value

    def to_json(self) -> dict:
        return {
            "game": self.game,
            "agent": self.agent,
            "seed": self.seed,
            "frames": self.frames,
            "completed": self.completed,
            "result": self.game_stats,
            "runner": self.runner_stats,
            "recording": self.recorder_stats,
            "frames_in_play": self.frames_in_play,
            "frames_off_field": self.frames_off_field,
            "decision_tiles_seen": self.decision_tiles_seen,
            "agent_stats": self.agent_stats,
            "logs": self.logs,
            "error": self.error,
        }


def play_game(
    server: BridgeServer,
    agent: Agent,
    cfg: PlayConfig,
    game_index: int,
    jsonl_path: Path,
    spec: AgentSpec,
    wants_dots: bool = False,
    verify_maze: bool = False,
    on_failure: OnFailure = OnFailure.HOLD,
) -> GameResult:
    """Drive one complete game and record it."""
    seed = getattr(agent, "seed", -1)
    result = GameResult(game=game_index, agent=agent.name, seed=seed)

    try:
        hello = server.wait_for_hello(timeout=cfg.step_timeout)
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        return result
    if hello.missing_inputs:
        result.error = f"unbound inputs: {', '.join(sorted(hello.missing_inputs))}"
        return result

    runner = AgentRunner(agent, spec, on_failure=on_failure, seed=seed)
    game = Game(config=cfg.machine)
    recorder = Recorder(
        jsonl_path,
        header={
            "game": game_index,
            "agent": agent.name,
            "seed": seed,
            "tier": spec.tier,
            "trigger": spec.trigger.value,
            "requires": sorted(c.value for c in spec.requires),
            "mame_version": hello.mame_version,
            "rom": hello.game,
            "mechanism": hello.mechanism,
        },
    )

    held = Direction.NONE
    dots: frozenset[tuple[int, int]] | None = None
    energizers: frozenset[tuple[int, int]] | None = None
    verified = False
    verify_failures = 0
    seen_decision_tiles: set[tuple[int, int]] = set()
    end_reason = EndReason.GAME_ABORTED
    last_frame = 0

    try:
        while True:
            try:
                state = server.recv_state(timeout=cfg.step_timeout)
            except Exception as exc:
                result.error = f"{type(exc).__name__}: {exc}"
                break

            last_frame = state.frame
            if state.frame > cfg.max_frames:
                result.error = f"backstop: frame {state.frame} with no game over"
                break

            # The tilemap costs a round trip, so it is sampled on its own cadence
            # and only when a policy declared it, or once to check the maze.
            sampling_tick = state.frame % cfg.dots_every == 0
            settled = state.frame - (game.play_began_frame or state.frame) >= cfg.verify_after
            needs_field = game.in_play and sampling_tick and (
                wants_dots or (verify_maze and not verified and settled)
            )
            if needs_field:
                try:
                    server.send(protocol.read_range(vram.FIELD_LO, vram.FIELD_HI))
                    peek = server.recv_peek(timeout=cfg.step_timeout)
                    blob = bytes(
                        peek.values.get(a, 0)
                        for a in range(vram.FIELD_LO, vram.FIELD_HI + 1)
                    )
                    if verify_maze and not verified and settled:
                        try:
                            maze.verify_against_vram(blob)
                            verified = True
                        except maze.MazeMismatch as exc:
                            # Transient overlays - the level-clear flash, a later
                            # life's "READY!" banner under the ghost house - can
                            # differ from the frozen grid. Keep trying; only a
                            # mismatch that persists means the maze really changed.
                            elapsed = state.frame - (game.play_began_frame or 0)
                            if elapsed > cfg.verify_within:
                                result.error = (
                                    f"MazeMismatch after {elapsed} frames of play: {exc}"
                                )
                                break
                            verify_failures += 1
                    if wants_dots and not vram.playfield_is_blank(blob):
                        # A blank dump is the screen being wiped between lives, not
                        # an empty maze. Keeping the previous baseline is strictly
                        # better than believing it: see vram.playfield_is_blank.
                        dots = frozenset(vram.dots_remaining(blob))
                        energizers = frozenset(vram.energizers_remaining(blob))
                except Exception as exc:
                    result.error = f"{type(exc).__name__}: {exc}"
                    break

            view = view_of(state, heading=held, dots=dots, energizers=energizers)

            # Optional pre-play hook. The runner only asks an agent to decide while
            # `view.in_play`, so an agent that wants to prepare something before the
            # first life - `jev-planner` fetches its opening plan - has no way to do
            # it from `decide`. Cheap: nothing is moving, so there is nothing to
            # stall, and the agent's own guard makes repeats a no-op.
            if not game.in_play:
                prepare = getattr(agent, "prime", None)
                if callable(prepare):
                    try:
                        prepare(view)
                    except Exception as exc:  # pragma: no cover - never fatal
                        result.error = f"prime: {type(exc).__name__}: {exc}"
                        break

            signals = game.observe(view)

            packet, stop, signalled_reason = _handle_signals(signals, view, recorder)
            if signalled_reason is not None:
                end_reason = signalled_reason
            if Signal.LEVEL_CLEARED in signals:
                # A fresh maze: the old dot baseline is meaningless now.
                dots = energizers = None

            if game.in_play:
                if view.in_play:
                    result.frames_in_play += 1
                    if view.at_decision_point and view.tile is not None:
                        seen_decision_tiles.add(view.tile)
                else:
                    result.frames_off_field += 1

                if packet is None:
                    step = runner.step(view)
                    if step.changes_input:
                        held = step.direction or Direction.NONE
                        life = game.current_life
                        # Optional: the agent's own account of why it chose this.
                        # The records held the move and the outcome but nothing
                        # about the intent, so a planner's deaths could not be
                        # attributed to the plan that caused them without replaying
                        # its candidate goals offline.
                        note = None
                        teller = getattr(agent, "note", None)
                        if callable(teller):
                            try:
                                note = teller()
                            except Exception:  # pragma: no cover - diagnostics only
                                note = None
                        recorder.decision(
                            view, step, life.index if life else 0, note=note
                        )
                        if life is not None:
                            life.decisions += 1
                        packet = protocol.action(held)
                    else:
                        packet = protocol.noop()

                    if step.abort:
                        result.error = f"agent aborted: {step.violation}"
                        end_reason = EndReason.GAME_ABORTED
                        stop = True

                if not recorder.observe(view):
                    recorder.close(EndReason.STUCK, view.frame)

            try:
                server.send(packet or protocol.noop())
            except Exception as exc:
                result.error = f"{type(exc).__name__}: {exc}"
                break

            if stop:
                break
    finally:
        result.frames = last_frame
        result.decision_tiles_seen = len(seen_decision_tiles)
        result.game_stats = game.to_json()
        result.runner_stats = runner.stats.to_json()
        recorder.finish(end_reason, last_frame, summary=game.to_json())
        result.recorder_stats = recorder.stats.to_json()
        # Optional, and never allowed to break a finished game: a bad counter is
        # worth less than the result it would discard.
        reporter = getattr(agent, "stats", None)
        if callable(reporter):
            try:
                result.agent_stats = dict(reporter())
            except Exception as exc:  # pragma: no cover - diagnostics only
                result.agent_stats = {"error": f"{type(exc).__name__}: {exc}"}
        result.logs = [f"lua [{log.level}] {log.msg}" for log in server.drain_logs()]
        try:
            server.send(protocol.quit_())
        except Exception:
            pass  # MAME may already be gone; not a game failure

    return result


def _handle_signals(
    signals: list[Signal], view: GameView, recorder: Recorder
) -> tuple[dict | None, bool, EndReason | None]:
    """React to the state machine. Returns (packet, stop, end_reason)."""
    packet: dict | None = None
    stop = False
    end_reason: EndReason | None = None

    for signal in signals:
        if signal is Signal.INSERT_COIN:
            packet = protocol.coin()
        elif signal is Signal.PRESS_START:
            packet = protocol.start()
        elif signal is Signal.DIED:
            # The decision in flight ended by dying; that is its outcome.
            recorder.close(EndReason.DIED, view.frame)
        elif signal is Signal.LEVEL_CLEARED:
            recorder.close(EndReason.LEVEL_CLEARED, view.frame)
        elif signal is Signal.GAME_OVER:
            end_reason = EndReason.GAME_OVER
            stop = True
        elif signal is Signal.ABORTED:
            end_reason = EndReason.GAME_ABORTED
            stop = True
    return packet, stop, end_reason


def format_result(result: GameResult) -> str:
    game = result.game_stats
    rec = result.recorder_stats
    run = result.runner_stats

    lines = [
        f"game {result.game}   agent={result.agent} seed={result.seed}",
        f"  outcome    {game.get('phase', '?')}"
        + (f" ({game.get('abort_reason')})" if game.get("abort_reason") else ""),
        f"  score      {game.get('score', 0)}",
        f"  level      {game.get('level', '?')}",
        f"  lives      started {game.get('lives_at_start')}, "
        f"{game.get('deaths', 0)} deaths"
        + (f", {game.get('extra_lives')} bonus" if game.get("extra_lives") else ""),
        f"  frames     {game.get('frames')} playing (run ended at {result.frames})",
    ]

    per_life = game.get("per_life") or []
    if per_life:
        detail = "  ".join(
            f"L{life['life']}:{life['points']}pts/{life['frames']}f" for life in per_life
        )
        lines.append(f"  per life   {detail}")

    killers = game.get("deaths_by_ghost") or {}
    if killers:
        lines.append(
            "  killed by  " + ", ".join(f"{name} x{n}" for name, n in killers.items())
        )
    tiles = game.get("death_tiles") or []
    if tiles:
        lines.append(
            "  died at    " + ", ".join(f"({t[0]},{t[1]})" for t in tiles)
        )

    if rec:
        rate = rec.get("turn_accept_rate")
        lines.append(
            f"  decisions  {rec.get('decisions', 0)}"
            + (f", {rate:.0%} of turns taken" if rate is not None else "")
            + (f", {rec.get('dots_eaten')} dots eaten" if rec.get("dots_eaten") else "")
        )
        reasons = rec.get("end_reasons") or {}
        if reasons:
            lines.append(
                "  resolved   " + ", ".join(f"{k}:{v}" for k, v in sorted(reasons.items()))
            )

    total = result.frames_in_play + result.frames_off_field
    if total:
        lines.append(
            f"  on field   {result.frames_in_play}/{total} frames "
            f"({result.frames_in_play / total:.0%}), "
            f"{result.decision_tiles_seen} distinct decision tiles"
        )

    if run:
        p50, p95 = run["latency_s"]["p50"], run["latency_s"]["p95"]
        lines.append(
            f"  decide()   {run['invocations']} calls"
            + (f", p50 {p50 * 1000:.2f}ms, p95 {p95 * 1000:.2f}ms" if p50 is not None else "")
        )
        if run.get("illegal_moves"):
            lines.append(f"  wall moves {run['illegal_moves']}")
        if run.get("violations") or run.get("exceptions"):
            detail = ", ".join(f"{k}:{v}" for k, v in sorted(run["violations"].items()))
            lines.append(
                f"  violations {sum(run['violations'].values())} ({detail}), "
                f"{run['substitutions']} substituted"
            )

    if result.logs:
        lines.append("  reported   " + "; ".join(result.logs))
    if result.error:
        lines.append(f"  ERROR      {result.error}")
    return "\n".join(lines)
