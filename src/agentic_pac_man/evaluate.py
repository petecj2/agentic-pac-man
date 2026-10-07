"""Compare policies over enough games to actually tell them apart.

This exists because the ladder outran the measurement. `ghost-aware` and
`ghost-aware-frightened` differ by one point over ten games each, with a pooled
standard deviation near 1,500 - and every comparison before that was quoted from
four or five games. At that spread, five games cannot distinguish a 40% effect.

What makes a comparison possible:

**A shared seed set.** Every agent is given the *same* seeds, so the comparison is
paired and the difference between two agents is not a difference in which games they
happened to be dealt.

**Parallelism.** Games are independent, so they run in separate processes - which
also sidesteps the GIL, since a policy doing breadth-first searches every frame is
not I/O bound.

Results are appended as they finish, so a long run can be inspected while it runs
and resumed if it stops.

**What changed when the ladder moved to real time.** Two properties this harness was
built on are gone, and pretending otherwise would be worse than losing them:

*Games are no longer deterministic.* Under the "realtime" mechanism emulation keeps
advancing while the agent decides, so how many frames elapse during a decision
depends on wall clock and host load. The same policy and seed will not replay
identically. A seed is still a sample, but variance now includes the agent's own
latency - which is the point, since a policy that answers too slowly to make its turn
*should* score worse. Expect wider intervals and therefore larger samples.

*Games are no longer unthrottled.* Speed stays at 1.0, human speed. Unthrottled
emulation reaches ~1,285 fps here, which would make a 50 ms decision cost 64 emulated
frames instead of 3 - a penalty twenty times harsher than real play, and varying with
host load. So a game costs ~86 s of wall clock rather than ~4 s, and the sample size
that used to take six minutes takes hours. That is the price of measuring latency at
all.

Consequently the figures in AGENT-LADDER.md section 3 are a *lockstep* baseline and
are not comparable with anything measured here. The agents that matter need
re-running before any new rung is judged against them.
"""

from __future__ import annotations

import json
import random
import statistics as stats
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

#: Bootstrap resamples for an interval. Ten thousand is plenty for three
#: significant figures and still runs in well under a second.
BOOTSTRAP = 10_000


def _play_one(job: tuple) -> dict:
    """Play one game in a child process. Must stay importable at module level."""
    agent_name, seed, run_dir, speed, keep_records = job

    # Imported here so the parent does not pay for them, and so a worker gets a
    # clean module state.
    from .agents import registry
    from .agents.base import Capability, OnFailure
    from .config import BridgeConfig
    from .mame.bridge import BridgeServer
    from .mame.launcher import MameProcess
    from os import devnull

    from .play import PlayConfig, play_game

    path = Path(run_dir)
    spec = registry.get(agent_name)
    agent = registry.create(agent_name, seed=seed)
    cfg = BridgeConfig(port=0, window=False, sound=False, speed=speed,
                       mechanism=spec.mechanism)
    play_cfg = PlayConfig(step_timeout=cfg.step_timeout)

    with BridgeServer(cfg.host, 0) as server:
        cfg.port = server.port
        with MameProcess(cfg, path) as mame:
            try:
                server.accept(timeout=cfg.connect_timeout)
            except Exception as exc:
                return {
                    "agent": agent_name, "seed": seed, "error": f"bridge: {exc}",
                    "game": {"score": 0}, "completed": False,
                }
            # Decision records are the valuable artefact of a *play* run, but an
            # eval never reads them and 1100 games of them cost 170 MB. Written
            # only on request.
            records = path / "decisions.jsonl" if keep_records else Path(devnull)
            result = play_game(
                server, agent, play_cfg, seed, records,
                spec=spec,
                wants_dots=Capability.DOTS in spec.requires,
                verify_maze=Capability.MAZE in spec.requires,
                on_failure=OnFailure.HOLD,
            )
    out = result.to_json()
    out["agent"] = agent_name
    out["seed"] = seed
    return out


@dataclass(slots=True)
class AgentStats:
    agent: str
    scores: list[int] = field(default_factory=list)
    levels: list[int] = field(default_factory=list)
    deaths: list[int] = field(default_factory=list)
    errors: int = 0

    @property
    def n(self) -> int:
        return len(self.scores)

    @property
    def mean(self) -> float:
        return stats.mean(self.scores) if self.scores else 0.0

    @property
    def sd(self) -> float:
        return stats.stdev(self.scores) if len(self.scores) > 1 else 0.0

    @property
    def median(self) -> float:
        return stats.median(self.scores) if self.scores else 0.0

    def ci(self, rng: random.Random, level: float = 0.95) -> tuple[float, float]:
        """Bootstrap interval for the mean.

        Bootstrapped rather than assuming normality: these score distributions are
        visibly skewed and sometimes bimodal, because whether a policy clears
        level 1 splits the outcome in two.
        """
        if len(self.scores) < 2:
            return (self.mean, self.mean)
        means = sorted(
            stats.mean(rng.choices(self.scores, k=len(self.scores)))
            for _ in range(BOOTSTRAP)
        )
        lo = means[int((1 - level) / 2 * BOOTSTRAP)]
        hi = means[int((1 + level) / 2 * BOOTSTRAP) - 1]
        return (lo, hi)


def games_needed(sd: float, effect: float) -> int:
    """Games per agent to resolve ``effect`` points at 80% power, alpha 0.05.

    The usual 16 * sd^2 / d^2. Reported so the sample size is a decision rather
    than a guess - and so a null result can say how null it is.
    """
    if effect <= 0:
        return 0
    return max(2, round(16 * sd**2 / effect**2))


@dataclass(slots=True)
class Comparison:
    a: str
    b: str
    difference: float
    ci: tuple[float, float]

    @property
    def significant(self) -> bool:
        """Whether the interval excludes zero."""
        return self.ci[0] > 0 or self.ci[1] < 0

    def to_json(self) -> dict:
        return {
            "a": self.a, "b": self.b, "difference": self.difference,
            "ci_low": self.ci[0], "ci_high": self.ci[1],
            "significant": self.significant,
        }


def compare(
    left: AgentStats, right: AgentStats, rng: random.Random, level: float = 0.95
) -> Comparison:
    """Bootstrap interval for the difference in means, right minus left."""
    if len(left.scores) < 2 or len(right.scores) < 2:
        return Comparison(left.agent, right.agent, 0.0, (0.0, 0.0))
    diffs = sorted(
        stats.mean(rng.choices(right.scores, k=len(right.scores)))
        - stats.mean(rng.choices(left.scores, k=len(left.scores)))
        for _ in range(BOOTSTRAP)
    )
    lo = diffs[int((1 - level) / 2 * BOOTSTRAP)]
    hi = diffs[int((1 + level) / 2 * BOOTSTRAP) - 1]
    return Comparison(
        left.agent, right.agent, right.mean - left.mean, (lo, hi)
    )


def tally(records: list[dict]) -> dict[str, AgentStats]:
    """Fold raw game records into per-agent statistics."""
    out: dict[str, AgentStats] = {}
    for record in records:
        agent = record.get("agent", "?")
        entry = out.setdefault(agent, AgentStats(agent=agent))
        if record.get("error") and not record.get("completed"):
            entry.errors += 1
            continue
        game = record.get("result") or record.get("game") or {}
        entry.scores.append(int(game.get("score", 0)))
        entry.levels.append(int(game.get("level", 1)))
        entry.deaths.append(int(game.get("deaths", 0)))
    return out


def load(path: Path) -> list[dict]:
    """Read an incremental results file, skipping anything unparseable."""
    if not path.is_file():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def pending(records: list[dict], agents: list[str], seeds: list[int]) -> list[tuple]:
    """Which (agent, seed) pairs still need playing.

    Lets a long run resume instead of starting over, which matters when a proper
    sample size is hundreds of games.
    """
    done = {(r.get("agent"), r.get("seed")) for r in records}
    return [(a, s) for a in agents for s in seeds if (a, s) not in done]


def run(
    agents: list[str],
    seeds: list[int],
    run_dir: Path,
    workers: int = 4,
    speed: float = 0.0,
    keep_records: bool = False,
    on_result=None,
) -> list[dict]:
    """Play every (agent, seed) pair, appending results as they finish."""
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.jsonl"
    records = load(results_path)

    jobs = [
        (agent, seed, str(run_dir / f"{agent}-{seed}"), speed, keep_records)
        for agent, seed in pending(records, agents, seeds)
    ]
    if not jobs:
        return records

    with results_path.open("a", encoding="utf-8") as sink:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_play_one, job): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    record = future.result()
                except Exception as exc:  # a worker died; record it and continue
                    record = {
                        "agent": job[0], "seed": job[1], "completed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "result": {"score": 0},
                    }
                records.append(record)
                sink.write(json.dumps(record) + "\n")
                sink.flush()
                if on_result is not None:
                    on_result(record, len(records), len(records) + len(jobs) - len(records))
    return records


def format_report(
    by_agent: dict[str, AgentStats], rng: random.Random, effect: float = 0.10
) -> str:
    """Per-agent statistics, then every pairwise comparison."""
    if not by_agent:
        return "no results"

    ordered = sorted(by_agent.values(), key=lambda s: -s.mean)
    lines = [
        f"{'agent':<24} {'n':>4} {'mean':>7} {'median':>7} {'sd':>7} "
        f"{'95% CI':>17} {'best':>6} {'deaths':>7} {'level':>6}",
        "-" * 104,
    ]
    for entry in ordered:
        lo, hi = entry.ci(rng)
        ci = f"{lo:.0f}-{hi:.0f}"
        lines.append(
            f"{entry.agent:<24} {entry.n:>4} {entry.mean:>7.0f} {entry.median:>7.0f} "
            f"{entry.sd:>7.0f} {ci:>17} {max(entry.scores, default=0):>6} "
            f"{stats.mean(entry.deaths) if entry.deaths else 0:>7.1f} "
            f"{max(entry.levels, default=1):>6}"
        )
        if entry.errors:
            lines.append(f"{'':<24} {entry.errors} game(s) failed to run")

    lines.append("")
    lines.append("pairwise, later minus earlier (95% bootstrap interval):")
    for i, left in enumerate(ordered):
        for right in ordered[i + 1:]:
            result = compare(right, left, rng)
            verdict = "distinguishable" if result.significant else "not distinguishable"
            lines.append(
                f"  {left.agent} vs {right.agent}: "
                f"{result.difference:+.0f} [{result.ci[0]:+.0f}, {result.ci[1]:+.0f}] "
                f"{verdict}"
            )

    pooled = [e.sd for e in ordered if e.sd > 0]
    if pooled:
        sd = stats.mean(pooled)
        best = ordered[0].mean
        target = effect * best
        lines.append("")
        lines.append(
            f"pooled sd {sd:.0f}; resolving a {effect:.0%} effect "
            f"({target:.0f} points) needs about {games_needed(sd, target)} games per agent"
        )
    return "\n".join(lines)
