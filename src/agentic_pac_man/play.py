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

from .agents.base import Agent
from .game import memory_map
from .mame import protocol
from .mame.bridge import BridgeServer
from .mame.protocol import Direction, State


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
    #: Re-roll the direction every N frames. A Pac-Man tile is 8px and Pac-Man
    #: covers roughly 0.8px per frame, so ~10 frames is about one tile - close to
    #: the cadence a real decision-point policy will run at.
    decide_every: int = 10
    #: Episode length. Stands in for game-over detection until step 4.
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
) -> EpisodeResult:
    """Drive one episode, writing one JSON line per decision."""
    seed = getattr(agent, "seed", -1)
    result = EpisodeResult(episode=episode, agent=agent.name, seed=seed)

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
                    "decide_every": cfg.decide_every,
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

            decoded_score = memory_map.score(_by_addr(state.raw))
            if decoded_score is not None:
                result.score = decoded_score
            decoded_lives = memory_map.lives(_by_addr(state.raw))
            if decoded_lives is not None and state.frame >= cfg.trust_from:
                result.lives_end = decoded_lives
                if result.lives_start is None:
                    result.lives_start = decoded_lives

            if state.frame >= cfg.max_frames:
                break

            packet = _next_packet(state, agent, cfg, held)
            if packet.get("dir"):
                held = Direction(packet["dir"])
                result.decisions += 1
                result.direction_counts[held.value] = (
                    result.direction_counts.get(held.value, 0) + 1
                )
                log.write(
                    json.dumps(
                        {
                            "record": "decision",
                            "decision": result.decisions,
                            "frame": state.frame,
                            "chosen": held.value,
                            "policy": agent.name,
                            "raw": state.raw,
                        }
                    )
                    + "\n"
                )

            try:
                server.send(packet)
            except Exception as exc:
                result.error = f"{type(exc).__name__}: {exc}"
                break

    result.raw_final = dict(prev_raw)
    try:
        server.send(protocol.quit_())
    except Exception:
        pass  # MAME may already be gone; not an episode failure
    return result


def _next_packet(state: State, agent: Agent, cfg: PlayConfig, held: Direction) -> dict:
    """Boot schedule first, then hand control to the agent."""
    if state.frame == cfg.coin_at_frame:
        return protocol.coin()
    if state.frame == cfg.start_at_frame:
        return protocol.start()
    if state.frame > cfg.start_at_frame and state.frame % cfg.decide_every == 0:
        return protocol.action(agent.decide(state))
    # Between decisions bridge.lua keeps holding the last direction, so a noop
    # is genuinely a no-op rather than a release.
    return protocol.noop()


def _by_addr(raw: dict[str, int]) -> dict[int, int]:
    """Re-key a state packet's named bytes by address, for memory_map decoding.

    bridge.lua reports by name because the names come from memory_map in the first
    place; the decoders take addresses so they also work on probe data.
    """
    watch = memory_map.watch_addresses()
    return {addr: raw[name] for name, addr in watch.items() if name in raw}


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
    if result.error:
        lines.append(f"  ERROR      {result.error}")
    return "\n".join(lines)
