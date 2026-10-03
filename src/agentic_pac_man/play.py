"""Coin up, press start, let a policy play, and record what happened.

Step 4 established the score, lives and position addresses, so those are decoded
from the verified map and reported.

One gap remains, and it is step 6's to close: **game state is not decoded.** Boot,
attract, playing, dying and game-over have no known encoding yet, so

  * the coin and start presses fire on a fixed frame schedule - Pac-Man's power-on
    self-test runs for roughly ten seconds, which is why the coin default is frame
    700 and not frame 1; and
  * an episode ends on a frame budget rather than on game over, with one MAME
    process per episode so each starts from a clean machine.

A run here therefore proves the agent is driving the game and scoring. It is not
yet an episode in the sense DESIGN.md means - three lives, death as a
within-episode event, score per life.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .agents.base import Agent, AgentSpec, Instruction, OnFailure
from .agents.runner import AgentRunner, Step
from .game import maze, vram
from .game.state import GameView, view_of
from .mame import protocol
from .mame.bridge import BridgeServer
from .mame.protocol import Direction


@dataclass(slots=True)
class PlayConfig:
    #: Frames of self-test to sit through before inserting a coin.
    coin_at_frame: int = 700
    #: Frames to wait after the coin before pressing start.
    start_at_frame: int = 800
    #: Frames after start before RAM readings are trusted. Immediately after
    #: start the game has not initialised its variables - lives read 2 rather
    #: than 3 at frame 801 - so readings before this are leftovers, not state.
    #: Matches the probe's settle window, so both agree about the start of play.
    settle_frames: int = 180
    #: Sample the video-RAM tilemap every N frames, for policies that need dot
    #: state. Costs a round trip, so it is only done when the agent asks for the
    #: DOTS capability and no more often than this.
    dots_every: int = 30
    #: Episode length. Stands in for game-over detection until step 6.
    max_frames: int = 12_000
    step_timeout: float = 30.0

    @property
    def trust_from(self) -> int:
        """First frame at which RAM readings reflect a started game."""
        return self.start_at_frame + self.settle_frames


@dataclass(slots=True)
class EpisodeResult:
    episode: int
    agent: str
    seed: int
    frames: int = 0
    decisions: int = 0
    score: int | None = None
    lives_start: int | None = None
    lives_end: int | None = None
    level: int | None = None
    fruit: str | None = None
    dots_left: int | None = None
    #: Frames where the decoded tile was a real playfield tile, and where it was
    #: not. A high off-field count after play starts means the position decode is
    #: wrong, which would otherwise look like a policy that rarely decides.
    frames_in_play: int = 0
    frames_off_field: int = 0
    #: Distinct decision-point tiles visited, as a sanity check on the geometry.
    decision_tiles_seen: int = 0
    #: Diagnostics sent in band by bridge.lua or by an external agent, each
    #: prefixed with its source. Surfaced because they are often the only
    #: explanation for a far-side shutdown - a wait timeout logs here and then
    #: closes the socket, which this side sees only as "connection closed".
    logs: list[str] = field(default_factory=list)
    #: Timing, violations and failure counts from the agent boundary.
    runner: dict = field(default_factory=dict)
    direction_counts: dict[str, int] = field(default_factory=dict)
    raw_changes: dict[str, int] = field(default_factory=dict)
    raw_final: dict[str, int] = field(default_factory=dict)
    error: str | None = None

    def to_json(self) -> dict:
        return {
            "episode": self.episode,
            "agent": self.agent,
            "seed": self.seed,
            "frames": self.frames,
            "decisions": self.decisions,
            "score": self.score,
            "lives_start": self.lives_start,
            "lives_end": self.lives_end,
            "level": self.level,
            "fruit": self.fruit,
            "dots_left": self.dots_left,
            "frames_in_play": self.frames_in_play,
            "frames_off_field": self.frames_off_field,
            "decision_tiles_seen": self.decision_tiles_seen,
            "logs": self.logs,
            "runner": self.runner,
            "direction_counts": self.direction_counts,
            "raw_changes": self.raw_changes,
            "raw_final": self.raw_final,
            "error": self.error,
            "caveat": (
                "Game state is not decoded yet: coin/start are on a fixed frame "
                "schedule and the episode ended on a frame budget, not game over. "
                "Score, lives and position come from step 4's verified map."
            ),
        }


def play_episode(
    server: BridgeServer,
    agent: Agent,
    cfg: PlayConfig,
    episode: int,
    jsonl_path: Path,
    spec: AgentSpec | None = None,
    wants_dots: bool = False,
    verify_maze: bool = False,
    on_failure: OnFailure = OnFailure.HOLD,
) -> EpisodeResult:
    """Drive one episode, writing one JSON line per decision.

    The loop is uniform across policies: every frame it builds a
    :class:`GameView`, asks the agent, and holds whatever it returns. A policy
    that has nothing to say returns None, which is how the fixed-cadence walk and
    the decision-point policy share this code.
    """
    seed = getattr(agent, "seed", -1)
    result = EpisodeResult(episode=episode, agent=agent.name, seed=seed)
    if spec is None:
        from .agents import registry

        spec = registry.get(agent.name)
    runner = AgentRunner(agent, spec, on_failure=on_failure, seed=seed)

    try:
        hello = server.wait_for_hello(timeout=cfg.step_timeout)
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        return result
    if hello.missing_inputs:
        result.error = f"unbound inputs: {', '.join(sorted(hello.missing_inputs))}"
        return result

    held = Direction.NONE
    prev_raw: dict[str, int] = {}
    dots: frozenset[tuple[int, int]] | None = None
    energizers: frozenset[tuple[int, int]] | None = None
    verified = False
    seen_decision_tiles: set[tuple[int, int]] = set()

    with jsonl_path.open("w", encoding="utf-8") as log:
        log.write(
            json.dumps(
                {
                    "record": "header",
                    "episode": episode,
                    "agent": agent.name,
                    "seed": seed,
                    "mame_version": hello.mame_version,
                    "game": hello.game,
                    "mechanism": hello.mechanism,
                }
            )
            + "\n"
        )

        while True:
            try:
                state = server.recv_state(timeout=cfg.step_timeout)
            except Exception as exc:
                result.error = f"{type(exc).__name__}: {exc}"
                break

            result.frames = state.frame
            _tally_changes(result.raw_changes, prev_raw, state.raw)
            prev_raw = dict(state.raw)

            # Sample the tilemap on its own cadence, for policies that need dots.
            # A READ is answered inline and does not satisfy the action we owe.
            needs_field = (wants_dots and state.frame % cfg.dots_every == 0) or (
                verify_maze and not verified and state.frame >= cfg.trust_from
            )
            if needs_field:
                try:
                    server.send(protocol.read_range(vram.FIELD_LO, vram.FIELD_HI))
                    peek = server.recv_peek(timeout=cfg.step_timeout)
                    blob = bytes(
                        peek.values.get(a, 0)
                        for a in range(vram.FIELD_LO, vram.FIELD_HI + 1)
                    )
                    if not verified and state.frame >= cfg.trust_from and verify_maze:
                        # Check the frozen maze against the live game once, so a
                        # MAME or romset change fails here rather than as a policy
                        # that walks into walls.
                        maze.verify_against_vram(blob)
                        verified = True
                    if wants_dots:
                        dots = frozenset(vram.dots_remaining(blob))
                        energizers = frozenset(vram.energizers_remaining(blob))
                except maze.MazeMismatch as exc:
                    result.error = f"MazeMismatch: {exc}"
                    break
                except Exception as exc:
                    result.error = f"{type(exc).__name__}: {exc}"
                    break

            view = view_of(state, heading=held, dots=dots, energizers=energizers)
            if view.score is not None:
                result.score = view.score
            if view.lives is not None and state.frame >= cfg.trust_from:
                result.lives_end = view.lives
                if result.lives_start is None:
                    result.lives_start = view.lives
            if view.level is not None and state.frame >= cfg.trust_from:
                result.level = view.level
                result.fruit = view.fruit.name if view.fruit else None
            if view.dots_left is not None:
                result.dots_left = view.dots_left
            if state.frame >= cfg.trust_from:
                if view.in_play:
                    result.frames_in_play += 1
                    if view.at_decision_point:
                        seen_decision_tiles.add(view.tile)
                else:
                    result.frames_off_field += 1

            if state.frame >= cfg.max_frames:
                break

            packet, step = _next_packet(view, runner, cfg)
            if step is not None and step.changes_input:
                held = step.direction or Direction.NONE
                result.decisions += 1
                result.direction_counts[held.value] = (
                    result.direction_counts.get(held.value, 0) + 1
                )
                log.write(json.dumps(_decision_record(result, view, step)) + "\n")

            try:
                server.send(packet)
            except Exception as exc:
                result.error = f"{type(exc).__name__}: {exc}"
                break

            if step is not None and step.abort:
                result.error = (
                    f"agent aborted: {step.violation} "
                    f"(after {runner.stats.total_violations} violations)"
                )
                break

    result.decision_tiles_seen = len(seen_decision_tiles)
    result.raw_final = dict(prev_raw)
    result.logs = [f"lua [{log.level}] {log.msg}" for log in server.drain_logs()]
    result.runner = runner.stats.to_json()
    try:
        server.send(protocol.quit_())
    except Exception:
        pass  # MAME may already be gone; not an episode failure
    return result


def _next_packet(
    view: GameView, runner: AgentRunner, cfg: PlayConfig
) -> tuple[dict, Step | None]:
    """Boot schedule first, then hand control to the runner.

    Returns the packet and the Step that produced it, so the caller can record
    latency and violations. The Step is None during the boot schedule, when no
    policy was consulted at all.
    """
    if view.frame == cfg.coin_at_frame:
        return protocol.coin(), None
    if view.frame == cfg.start_at_frame:
        return protocol.start(), None
    if view.frame <= cfg.start_at_frame:
        return protocol.noop(), None

    step = runner.step(view)
    direction = step.direction
    if direction is None:
        # HOLD. bridge.lua keeps holding the last direction, so a noop is
        # genuinely a no-op rather than a release.
        return protocol.noop(), step
    return protocol.action(direction), step


def _decision_record(result: EpisodeResult, view: GameView, step: Step) -> dict:
    """One decision, with the context that made it a choice.

    ``legal`` and ``at_decision_point`` are what distinguish a real decision from
    the tier-0 walk's blind re-roll, and are what make these records usable as
    eval data later.
    """
    return {
        "record": "decision",
        "decision": result.decisions,
        "frame": view.frame,
        "tile": list(view.tile) if view.tile else None,
        "pixel": list(view.pixel) if view.pixel else None,
        "heading_in": view.heading.value,
        "at_decision_point": view.at_decision_point,
        "legal": [d.value for d in view.legal_moves],
        "chosen": step.instruction.value,
        "policy": result.agent,
        "latency_s": round(step.latency, 6),
        "violation": step.violation,
        "substituted": step.substituted,
        "score": view.score,
        "lives": view.lives,
        "dots_left": view.dots_left,
    }


def _tally_changes(
    changes: dict[str, int], prev: dict[str, int], current: dict[str, int]
) -> None:
    for name, value in current.items():
        if name in prev and prev[name] != value:
            changes[name] = changes.get(name, 0) + 1


def format_result(result: EpisodeResult) -> str:
    lines = [
        f"episode {result.episode}   agent={result.agent} seed={result.seed}",
        f"  frames     {result.frames}",
        f"  decisions  {result.decisions}",
        f"  score      {result.score if result.score is not None else 'n/a'}",
        f"  lives      {result.lives_start} -> {result.lives_end}",
    ]
    if result.level is not None:
        lines.append(f"  level      {result.level} ({result.fruit})")
    if result.dots_left is not None:
        lines.append(f"  dots left  {result.dots_left} of 240")
    total = result.frames_in_play + result.frames_off_field
    if total:
        lines.append(
            f"  on field   {result.frames_in_play}/{total} frames "
            f"({result.frames_in_play / total:.0%}), "
            f"{result.decision_tiles_seen} distinct decision tiles visited"
        )
    if result.direction_counts:
        spread = "  ".join(
            f"{d}={result.direction_counts.get(d, 0)}"
            for d in ("UP", "DOWN", "LEFT", "RIGHT")
        )
        lines.append(f"  directions {spread}")
    if result.raw_changes:
        movers = sorted(result.raw_changes.items(), key=lambda kv: -kv[1])
        lines.append(
            "  RAM moved  " + ", ".join(f"{name}:{n}" for name, n in movers[:6])
        )
    runner = result.runner
    if runner:
        p50 = runner["latency_s"]["p50"]
        p95 = runner["latency_s"]["p95"]
        lines.append(
            f"  decide()   {runner['invocations']} calls"
            + (f", p50 {p50 * 1000:.2f}ms, p95 {p95 * 1000:.2f}ms" if p50 is not None else "")
        )
        if runner["illegal_moves"]:
            lines.append(
                f"  wall moves {runner['illegal_moves']} "
                f"(pre-turns, or misreads if the agent claims to read the maze)"
            )
        if runner["violations"] or runner["exceptions"]:
            detail = ", ".join(f"{k}:{v}" for k, v in sorted(runner["violations"].items()))
            lines.append(
                f"  violations {sum(runner['violations'].values())}"
                f" ({detail}), {runner['substitutions']} substituted"
            )
    if result.logs:
        lines.append("  reported   " + "; ".join(result.logs))
    if result.error:
        lines.append(f"  ERROR      {result.error}")
    return "\n".join(lines)
