"""Command line entry point.

Build steps 1-3 only, deliberately. argparse rather than typer so that bridge
validation has no third-party dependency: if `doctor` or `handshake` fails, the
failure is the bridge and not an install.

    pacman-agent doctor           # step 1: is MAME here, is the ROM here
    pacman-agent mock-handshake   # step 3, no emulator: validate the Python half
    pacman-agent handshake        # step 3: the real thing
    pacman-agent play             # coin up, press start, let a policy play
    pacman-agent probe            # step 4: find the RAM addresses empirically
    pacman-agent agents           # the capability ladder: what can run, what cannot
    pacman-agent clean            # prune old run directories
    pacman-agent deaths           # where Pac-Man dies, and which ghost does it
    pacman-agent eval             # compare policies over enough games to tell them apart
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import (
    BRIDGE_LUA,
    MECHANISMS,
    ROM_DIR,
    ROM_SETS,
    RUNS_DIR,
    BridgeConfig,
    find_mame,
    find_rom,
)
from .mame import mock
from .mame.bridge import BridgeServer
from .mame.handshake import format_report, run_echo_session
from .mame.launcher import (
    INSTALL_HINT,
    MameNotFound,
    MameProcess,
    RomNotFound,
    build_argv,
    check_prerequisites,
)
from .agents import registry
from .agents.base import AVAILABLE, BLOCKED_BY, AgentSpec, Capability, OnFailure
from .agents.external import ExternalAgentError, ExternalAgentHost
from .mame.protocol import Direction
from .play import PlayConfig, format_result, play_game
from . import evaluate
from .deaths import collect as collect_deaths
from .deaths import format_report as format_deaths
from .runs import (
    KEEP_MARKER,
    delete,
    discover,
    format_table,
    human_size,
    new_run_dir,
    select,
)
from .probe import (
    WRAM_HI,
    WRAM_LO,
    ProbeConfig,
    analyse,
    collect,
    combine,
    format_run,
    format_verified,
)


def _run_dir(tag: str) -> Path:
    return new_run_dir(tag)


def cmd_doctor(args: argparse.Namespace) -> int:
    """Report on everything the bridge needs before it is worth starting."""
    cfg = BridgeConfig()
    ok = True

    print("agentic-pac-man doctor\n")

    mame = find_mame()
    if mame is None:
        ok = False
        print("  MAME          NOT FOUND")
    else:
        print(f"  MAME          {mame}")

    found = find_rom(cfg.rom_dir)
    if found is not None:
        size = cfg.rom_zip_path.stat().st_size
        print(f"  ROM           {cfg.rom_zip_path} ({size:,} bytes)  set={found}")
    else:
        ok = False
        print(f"  ROM           NOT FOUND in {cfg.rom_dir}")
        print(f"                expected one of: {', '.join(f'{s}.zip' for s in ROM_SETS)}")

    print(f"  bridge.lua    {BRIDGE_LUA}{'' if BRIDGE_LUA.is_file() else '  MISSING'}")
    if not BRIDGE_LUA.is_file():
        ok = False
    print(f"  python        {sys.version.split()[0]}")
    print(f"  bridge        {cfg.host}:{cfg.port}  mechanism={cfg.mechanism}")

    if mame is not None and found is not None:
        print("\n  Verify the ROM contents MAME's way:")
        print(f"    {mame} -rompath {cfg.rom_dir} -verifyroms {cfg.rom}")

    if mame is None:
        print("\n" + INSTALL_HINT)
    if found is None:
        print(
            f"\nPac-Man's ROM is copyrighted and is not distributed with this project.\n"
            f"Place your own in {cfg.rom_dir}. Supported sets, all genuine\n"
            f"Namco/Midway hardware: {', '.join(ROM_SETS)}.\n"
            f"A Pac-Man-themed name is not enough - check with:\n"
            f"    mame -listsource <setname>   # must be pacman/pacman.cpp"
        )

    print("\nready" if ok else "\nnot ready: see above")
    return 0 if ok else 1


def cmd_mock_handshake(args: argparse.Namespace) -> int:
    """Step 3 without an emulator: validate framing, cadence and teardown.

    Runs the same driver the real handshake runs, against a fake client. Proves
    everything except the MAME Lua shims and the RAM addresses.
    """
    cfg = BridgeConfig(port=args.port)
    with BridgeServer(cfg.host, cfg.port) as server:
        mock.spawn(cfg.host, server.port)
        server.accept(timeout=10.0)
        report = run_echo_session(
            server,
            direction=Direction(args.dir.upper()),
            exchanges=args.exchanges,
            coin_at=args.coin_at,
            start_at=args.start_at,
            step_timeout=10.0,
        )

    print(format_report(report))
    print("\n(mock run: proves the Python half only - no MAME, no real RAM)")
    return 0 if report.verdict()[0] else 1


def cmd_handshake(args: argparse.Namespace) -> int:
    """Step 3 for real: start MAME, coin up, hold a direction, report movement."""
    cfg = BridgeConfig(
        port=args.port,
        mechanism=args.mechanism,
        frame_skip=args.frame_skip,
        speed=args.speed,
        sound=args.sound,
        window=not args.headless,
        rom=args.rom,
        rom_dir=Path(args.rom_dir).expanduser().resolve() if args.rom_dir else ROM_DIR,
    )
    if not cfg.is_pacman_hardware:
        print(
            f"NOTE: {cfg.rom} is not Pac-Man hardware. This exercises the bridge "
            f"(Lua API, socket, pause/resume) only;\n"
            f"      RAM addresses and input bindings are meaningless on other hardware.\n"
        )
    try:
        check_prerequisites(cfg)
    except (MameNotFound, RomNotFound) as exc:
        print(f"{exc}", file=sys.stderr)
        return 1

    run_dir = _run_dir("handshake")
    print(f"run dir      {run_dir}")

    # The server must be listening before MAME starts: bridge.lua connects out,
    # and its autoboot fires about a second after launch.
    with BridgeServer(cfg.host, cfg.port) as server:
        cfg.port = server.port
        mame = MameProcess(cfg, run_dir)
        print(f"launching    {' '.join(build_argv(cfg, run_dir))}\n")
        with mame:
            try:
                server.accept(timeout=cfg.connect_timeout)
            except Exception as exc:
                print(f"bridge never connected: {exc}\n", file=sys.stderr)
                print(f"MAME exit code: {mame.poll()}", file=sys.stderr)
                print(f"MAME log tail ({mame.log_path}):\n{mame.tail_log()}", file=sys.stderr)
                return 1

            report = run_echo_session(
                server,
                direction=Direction(args.dir.upper()),
                exchanges=args.exchanges,
                coin_at=args.coin_at,
                start_at=args.start_at,
                step_timeout=cfg.step_timeout,
                bridge_only=not cfg.is_pacman_hardware,
            )

    print(format_report(report))
    passed = report.verdict()[0]
    if not passed:
        print(f"\nMAME log tail ({mame.log_path}):\n{mame.tail_log()}")
    return 0 if passed else 1


def cmd_play(args: argparse.Namespace) -> int:
    """Coin up, press start, and let a policy play complete games.

    One MAME process per game, so each starts from a clean machine.
    """
    cfg = BridgeConfig(
        port=args.port,
        mechanism=args.mechanism,
        speed=args.speed,
        sound=args.sound,
        window=not args.headless,
    )
    try:
        check_prerequisites(cfg)
    except (MameNotFound, RomNotFound) as exc:
        print(f"{exc}", file=sys.stderr)
        return 1

    play_cfg = PlayConfig(max_frames=args.max_frames, step_timeout=cfg.step_timeout)

    external = bool(args.agent_cmd or args.agent_addr)
    spec: AgentSpec | None = None
    if not external:
        try:
            spec = registry.get(args.agent)
        except registry.UnknownAgent as exc:
            print(f"{exc}", file=sys.stderr)
            print(f"\nrunnable now: {', '.join(registry.runnable_names())}", file=sys.stderr)
            return 1
        if not spec.runnable:
            print(f"agent {spec.name!r} cannot run: {spec.why_not()}", file=sys.stderr)
            print(f"\nrunnable now: {', '.join(registry.runnable_names())}", file=sys.stderr)
            return 1

    run_dir = _run_dir("play")
    print(f"run dir      {run_dir}")
    if external:
        where = args.agent_cmd or f"connect {args.agent_addr}"
        print(f"agent        external: {where}")
    else:
        print(f"agent        {spec.name} (seed {args.seed})")
    print(
        f"each game    coin up, play every life, stop at game over\n"
        f"watchdog     abort after {play_cfg.machine.stall_frames} frames with no "
        f"progress (backstop {play_cfg.max_frames})\n"
    )

    results = []
    for game_no in range(1, args.games + 1):
        agent_host: ExternalAgentHost | None = None
        if external:
            agent_host = ExternalAgentHost(decide_timeout=args.decide_timeout)
            port = agent_host.listen()
            if args.agent_addr:
                print(f"             waiting for an agent on {cfg.host}:{port}")
            else:
                agent_host.spawn(args.agent_cmd, run_dir / f"game_{game_no:03d}")
            try:
                agent = agent_host.accept(game=cfg.rom)
            except ExternalAgentError as exc:
                print(f"external agent failed: {exc}", file=sys.stderr)
                print(f"agent log tail:\n{agent_host.tail_log()}", file=sys.stderr)
                agent_host.close()
                return 1
            # The agent declared its own name, trigger, requirements and
            # strictness in the handshake, so build its spec from that rather
            # than from the registry.
            spec = AgentSpec(
                name=agent.name,
                tier=-1,
                summary="external agent",
                requires=agent.requires,
                trigger=agent.trigger,
                strict_moves=agent.strict_moves,
            )
            missing = spec.missing
            if missing:
                print(
                    f"external agent {agent.name!r} requires "
                    f"{', '.join(c.value for c in missing)}, which this host cannot "
                    f"supply: {spec.why_not()}",
                    file=sys.stderr,
                )
                agent.close("unsupported requirements")
                agent_host.close()
                return 1
            print(
                f"             {agent.name} trigger={agent.trigger.value} "
                f"requires={sorted(c.value for c in agent.requires) or ['nothing']}"
            )
        else:
            agent = registry.create(spec.name, seed=args.seed + game_no - 1)

        with BridgeServer(cfg.host, cfg.port) as server:
            cfg.port = server.port
            mame = MameProcess(cfg, run_dir / f"game_{game_no:03d}")
            with mame:
                try:
                    server.accept(timeout=cfg.connect_timeout)
                except Exception as exc:
                    print(f"bridge never connected: {exc}", file=sys.stderr)
                    print(f"MAME log tail:\n{mame.tail_log()}", file=sys.stderr)
                    return 1
                result = play_game(
                    server,
                    agent,
                    play_cfg,
                    game_no,
                    run_dir / f"game_{game_no:03d}.jsonl",
                    spec=spec,
                    wants_dots=Capability.DOTS in spec.requires,
                    verify_maze=Capability.MAZE in spec.requires,
                    on_failure=OnFailure(args.on_failure),
                )
        if agent_host is not None:
            for entry in agent.drain_logs():
                result.logs.append(f"agent {entry}")
            agent.close()
            agent_host.close()
        print(format_result(result))
        results.append(result)

    summary = run_dir / "summary.json"
    summary.write_text(
        json.dumps(
            {
                "agent": spec.name,
                "tier": spec.tier,
                "external": external,
                "games": [r.to_json() for r in results],
            },
            indent=2,
        )
    )
    print(f"\nrecords      {run_dir}/game_*.jsonl")
    print(f"summary      {summary}")
    return 0 if all(r.error is None for r in results) else 1


def cmd_probe(args: argparse.Namespace) -> int:
    """Step 4: identify RAM addresses by behaviour, verified by cross-run agreement.

    Each repeat is an independent MAME session with a different walk seed. A
    finding is only `verified` if every run agrees, because a single run cannot
    distinguish a real address from a counter that happened to behave plausibly.
    """
    cfg = BridgeConfig(
        port=args.port, speed=args.speed, window=not args.headless, sound=False
    )
    try:
        check_prerequisites(cfg)
    except (MameNotFound, RomNotFound) as exc:
        print(f"{exc}", file=sys.stderr)
        return 1

    run_dir = _run_dir("probe")
    print(f"run dir      {run_dir}")
    print(
        f"driving      LEFT/RIGHT/UP/DOWN {args.segment_frames} frames each "
        f"x{args.cycles}, then random walk\n"
        f"sampling     {WRAM_LO:#06x}-{WRAM_HI:#06x} every {args.sample_every} frames\n"
        f"repeats      {args.repeats} independent runs, seeds "
        f"{', '.join(str(args.seed + i) for i in range(args.repeats))}\n"
    )

    reports = []
    for run in range(args.repeats):
        seed = args.seed + run
        probe_cfg = ProbeConfig(
            segment_frames=args.segment_frames,
            cycles=args.cycles,
            sample_every=args.sample_every,
            walk_frames=args.walk_frames,
            walk_seed=seed,
            step_timeout=cfg.step_timeout,
        )
        print(f"run {run + 1}/{args.repeats} (seed {seed})")
        with BridgeServer(cfg.host, cfg.port) as server:
            cfg.port = server.port
            mame = MameProcess(cfg, run_dir / f"run_{run + 1}")
            with mame:
                try:
                    server.accept(timeout=cfg.connect_timeout)
                except Exception as exc:
                    print(f"bridge never connected: {exc}", file=sys.stderr)
                    print(f"MAME log tail:\n{mame.tail_log()}", file=sys.stderr)
                    return 1
                samples, error = collect(server, probe_cfg)
        report = analyse(samples, seed=seed)
        if error and not report.error:
            report.error = error
        print(format_run(report))
        reports.append(report)

    print()
    result = combine(reports)
    print(format_verified(result))

    out = run_dir / "memory_map.json"
    out.write_text(
        json.dumps(
            {
                "mame_version": "0.289",
                "rom": cfg.rom,
                "runs": result.runs,
                "findings": [
                    {
                        "name": f.name, "addr": f.addr, "size": f.size,
                        "encoding": f.encoding, "confidence": f.confidence,
                        "evidence": f.evidence,
                    }
                    for f in result.findings
                ],
                "unresolved": result.notes,
                "mode_candidates": [
                    {"addr": f.addr, "evidence": f.evidence}
                    for f in (reports[0].mode_candidates if reports else [])
                ],
            },
            indent=2,
        )
    )
    print(f"\nmemory map   {out}")
    return 0 if result.by_name() else 1


def cmd_agents(args: argparse.Namespace) -> int:
    """List the capability ladder: which policies can run, and what blocks the rest."""
    print("Capabilities the project can currently supply:\n")
    for capability, available in AVAILABLE.items():
        mark = "yes" if available else "no "
        note = "" if available else f"   ({BLOCKED_BY.get(capability, '')})"
        print(f"  {mark}  {capability.value}{note}")
    print()
    print(registry.format_table())
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    """Prune old run directories.

    Dry run unless --yes is passed: this deletes data irreversibly, and the
    default for an irreversible action should be to show its work.
    """
    runs = discover()
    if not runs:
        print(f"no run directories in {RUNS_DIR}")
        return 0

    doomed = select(
        runs,
        keep=args.keep,
        older_than_days=args.older_than,
        everything=args.all,
    )
    doomed_names = {r.name for r in doomed}

    print(format_table(runs, doomed_names))
    print()

    total = sum(r.size for r in runs)
    freeable = sum(r.size for r in doomed)
    pinned = sum(1 for r in runs if r.kept)
    print(
        f"{len(runs)} runs, {human_size(total)} total"
        + (f", {pinned} pinned" if pinned else "")
    )

    if not doomed:
        print("nothing to remove")
        return 0

    if not args.yes:
        print(
            f"\nwould remove {len(doomed)} runs, freeing {human_size(freeable)}"
            f"\nre-run with --yes to do it"
        )
        return 0

    removed, freed = delete(doomed)
    print(f"\nremoved {removed} runs, freed {human_size(freed)}")
    return 0


def cmd_deaths(args: argparse.Namespace) -> int:
    """Aggregate death records into a per-ghost tally and a maze heatmap."""
    paths = [Path(p) for p in (args.runs or [str(RUNS_DIR)])]
    missing = [p for p in paths if not p.exists()]
    if missing:
        print(f"no such path: {', '.join(str(p) for p in missing)}", file=sys.stderr)
        return 1
    print(format_deaths(collect_deaths(paths)))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Play every agent over the same seed set and compare them properly."""
    import random as _random

    names = [n.strip() for n in args.agents.split(",") if n.strip()] if args.agents \
        else registry.runnable_names()
    for name in names:
        try:
            spec = registry.get(name)
        except registry.UnknownAgent as exc:
            print(f"{exc}", file=sys.stderr)
            return 1
        if not spec.runnable:
            print(f"agent {name!r} cannot run: {spec.why_not()}", file=sys.stderr)
            return 1

    seeds = list(range(args.seed, args.seed + args.games))
    run_dir = Path(args.out) if args.out else _run_dir("eval")
    print(f"run dir      {run_dir}")
    print(f"agents       {', '.join(names)}")
    print(
        f"games        {args.games} per agent, seeds {seeds[0]}-{seeds[-1]} "
        f"(the same set for every agent)"
    )
    print(f"workers      {args.workers}, "
          f"{'unthrottled' if args.speed <= 0 else f'speed {args.speed:g}'}\n")

    done = len(evaluate.load(run_dir / "results.jsonl"))
    total = len(names) * len(seeds)
    if done:
        print(f"resuming: {done} of {total} games already recorded\n")

    state = {"finished": done}

    def progress(record, _done, _left):
        state["finished"] += 1
        game = record.get("result") or {}
        flag = "" if record.get("completed") else "  (did not finish)"
        print(
            f"  [{state['finished']}/{total}] {record['agent']} seed "
            f"{record['seed']}: {game.get('score', 0)}{flag}"
        )

    records = evaluate.run(
        names, seeds, run_dir,
        workers=args.workers, speed=args.speed,
        keep_records=args.records, on_result=progress,
    )

    rng = _random.Random(12345)   # fixed, so the same data gives the same intervals
    by_agent = evaluate.tally(records)
    print()
    print(evaluate.format_report(by_agent, rng, effect=args.effect))

    summary = run_dir / "report.json"
    summary.write_text(json.dumps({
        "agents": names,
        "seeds": seeds,
        "per_agent": {
            name: {
                "n": e.n, "mean": e.mean, "median": e.median, "sd": e.sd,
                "ci": list(e.ci(rng)), "scores": e.scores,
                "best": max(e.scores, default=0), "errors": e.errors,
            }
            for name, e in by_agent.items()
        },
        "comparisons": [
            evaluate.compare(b, a, rng).to_json()
            for i, a in enumerate(by_agent.values())
            for b in list(by_agent.values())[i + 1:]
        ],
    }, indent=2))
    print(f"\nreport       {summary}")
    return 0


def cmd_memory(args: argparse.Namespace) -> int:
    """Ingest played games into MongoDB, or build a prior snapshot from them."""
    from .memory import priors, store

    try:
        db = store.connect()
    except Exception as exc:  # pymongo raises ServerSelectionTimeoutError
        print(f"cannot reach MongoDB ({exc.__class__.__name__}); is mongod running? "
              f"Set PACMAN_MONGO_URI to point elsewhere.", file=sys.stderr)
        return 1
    store.ensure_indexes(db)

    if args.action == "ingest":
        for run in args.runs:
            report = store.ingest_run(db, Path(run))
            print(f"{run}: {report.games} games, {report.decisions:,} decisions "
                  f"({report.with_occupancy:,} with an occupancy sample), "
                  f"{report.skipped} skipped")
        return 0

    agents = [a.strip() for a in args.agents.split(",") if a.strip()]
    snapshot, path = priors.build(db, agents, args.name, min_n=args.min_n)
    live = sum(src == "live"
               for table in snapshot["sources"].values()
               for phase in table.values() for src in phase.values())
    print(f"{path}: from {snapshot['games']} games of {', '.join(agents)}; "
          f"{live} of 24 cells self-measured, the rest frozen (min n {args.min_n})")
    for table in priors.TABLES:
        print(f"\n{table}")
        for phase in priors.PHASES:
            row = "  ".join(
                f"{q} {snapshot[table][phase][q]:.0%}"
                f"{'' if snapshot['sources'][table][phase][q] == 'live' else '*'}"
                f" (n={snapshot['n'][table][phase][q]})"
                for q in snapshot["quadrants"])
            print(f"  {phase:<6} {row}")
    print("\n* frozen ghost-aware value: too few samples to replace it")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pacman-agent", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="check MAME, ROM and bridge prerequisites").set_defaults(
        func=cmd_doctor
    )

    def add_session_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--port", type=int, default=8900, help="0 picks a free port")
        p.add_argument("--dir", default="LEFT", choices=[d.value for d in Direction])
        p.add_argument("--exchanges", type=int, default=900, help="state/action pairs to run")
        p.add_argument("--coin-at", type=int, default=120, help="exchange at which to insert a coin")
        p.add_argument("--start-at", type=int, default=180, help="exchange at which to press start")

    mock_p = sub.add_parser("mock-handshake", help="step 3 against a fake client (no MAME)")
    add_session_args(mock_p)
    mock_p.set_defaults(func=cmd_mock_handshake)

    real_p = sub.add_parser("handshake", help="step 3: validate the bridge against MAME")
    add_session_args(real_p)
    real_p.add_argument(
        "--rom",
        default=None,
        help=(
            f"MAME set to launch (default: whichever of {'/'.join(ROM_SETS)} is "
            f"present). A set outside that list smoke-tests the bridge only."
        ),
    )
    real_p.add_argument("--rom-dir", default=None, help=f"ROM search path (default {ROM_DIR})")
    real_p.add_argument("--mechanism", default="realtime", choices=list(MECHANISMS))
    real_p.add_argument("--frame-skip", type=int, default=1)
    real_p.add_argument("--speed", type=float, default=1.0)
    real_p.add_argument("--sound", action="store_true", help="enable sound (off by default)")
    real_p.add_argument("--headless", action="store_true", help="hide the window")
    real_p.set_defaults(func=cmd_handshake)

    play_p = sub.add_parser("play", help="coin up, press start, let a policy play")
    play_p.add_argument("--port", type=int, default=8900, help="0 picks a free port")
    play_p.add_argument(
        "--agent", default="random-walk",
        help="built-in policy to run; see `pacman-agent agents`",
    )
    play_p.add_argument(
        "--agent-cmd", default=None, metavar="CMD",
        help="run an out-of-process agent: the command is spawned and told where "
             "to connect via PACMAN_AGENT_HOST/PORT",
    )
    play_p.add_argument(
        "--agent-addr", default=None, metavar="HOST:PORT",
        help="wait for an already-running external agent to connect instead of "
             "spawning one (the port is chosen by the host and printed)",
    )
    play_p.add_argument(
        "--decide-timeout", type=float, default=30.0,
        help="seconds to wait for an external agent's instruction (default 30)",
    )
    play_p.add_argument("--games", type=int, default=1,
                        help="number of complete games to play")
    play_p.add_argument("--seed", type=int, default=1337)
    play_p.add_argument(
        "--max-frames", type=int, default=1_000_000,
        help=(
            "absolute backstop, not an episode length. A game lasts as long as the "
            "player keeps lives; a stalled game is caught by the stall detector"
        ),
    )
    play_p.add_argument(
        "--on-failure", default=OnFailure.HOLD.value,
        choices=[f.value for f in OnFailure],
        help="what to do when the agent raises or answers unusably (default hold)",
    )
    play_p.add_argument("--mechanism", default="realtime", choices=list(MECHANISMS))
    play_p.add_argument("--speed", type=float, default=1.0)
    play_p.add_argument("--sound", action="store_true")
    play_p.add_argument("--headless", action="store_true")
    play_p.set_defaults(func=cmd_play)

    probe_p = sub.add_parser("probe", help="step 4: identify RAM addresses empirically")
    probe_p.add_argument("--port", type=int, default=8900, help="0 picks a free port")
    probe_p.add_argument("--segment-frames", type=int, default=120,
                         help="frames to hold each direction")
    probe_p.add_argument("--cycles", type=int, default=4,
                         help="times to cycle through all four directions")
    probe_p.add_argument("--sample-every", type=int, default=4,
                         help="sample work RAM every N frames")
    probe_p.add_argument("--walk-frames", type=int, default=2400,
                         help="frames of random walk after the scripted phase")
    probe_p.add_argument("--repeats", type=int, default=3,
                         help="independent runs; a finding must hold in all of them")
    probe_p.add_argument("--seed", type=int, default=1337)
    probe_p.add_argument("--speed", type=float, default=1.0)
    probe_p.add_argument("--headless", action="store_true")
    probe_p.set_defaults(func=cmd_probe)

    sub.add_parser(
        "agents", help="list policies and what each one needs"
    ).set_defaults(func=cmd_agents)

    deaths_p = sub.add_parser(
        "deaths", help="per-ghost death tally and a maze heatmap"
    )
    deaths_p.add_argument(
        "runs", nargs="*",
        help=f"run directories or summary.json files (default: all of {RUNS_DIR})",
    )
    deaths_p.set_defaults(func=cmd_deaths)

    eval_p = sub.add_parser(
        "eval", help="compare policies over many games with confidence intervals"
    )
    eval_p.add_argument(
        "--agents", default=None,
        help="comma-separated policy names (default: every runnable one)",
    )
    eval_p.add_argument("--games", type=int, default=3,
                        help="games per agent (default 3, a functional check only; "
                             "~114 is the measured threshold for a 10%% effect)")
    eval_p.add_argument("--seed", type=int, default=1000,
                        help="first seed; every agent gets the same set")
    eval_p.add_argument("--workers", type=int, default=4,
                        help="games to run in parallel")
    eval_p.add_argument(
        "--speed", type=float, default=1.0,
        help="emulation speed; 1.0 is human speed, which is what the realtime "
             "mechanism needs. 0 means unthrottled and is only valid in lockstep",
    )
    eval_p.add_argument(
        "--effect", type=float, default=0.10,
        help="effect size to report a required sample size for (default 0.10)",
    )
    eval_p.add_argument(
        "--records", action="store_true",
        help="keep per-game decision records; an eval does not read them and "
             "1100 games of them cost about 170 MB",
    )
    eval_p.add_argument("--out", default=None,
                        help="reuse a run directory to resume an interrupted eval")
    eval_p.set_defaults(func=cmd_eval)

    memory_p = sub.add_parser(
        "memory", help="the third loop: ingest games into MongoDB, build priors")
    memory_p.add_argument("action", choices=("ingest", "priors"))
    memory_p.add_argument("runs", nargs="*", help="run directories to ingest")
    memory_p.add_argument("--agents", default="jev-planner",
                          help="comma-separated agents whose games the prior is built from")
    memory_p.add_argument("--name", default="jev-planner-live",
                          help="snapshot name; the agent of that name loads it")
    memory_p.add_argument("--min-n", type=int, default=200,
                          help="samples a cell needs to replace its frozen value")
    memory_p.set_defaults(func=cmd_memory)

    clean_p = sub.add_parser("clean", help="prune old run directories")
    clean_p.add_argument(
        "--keep", type=int, default=5,
        help="keep the N most recent runs (default 5)",
    )
    clean_p.add_argument(
        "--older-than", type=float, default=None, metavar="DAYS",
        help="only remove runs older than this, combined with --keep",
    )
    clean_p.add_argument(
        "--all", action="store_true",
        help=f"remove every run except those pinned with a {KEEP_MARKER} file",
    )
    clean_p.add_argument(
        "--yes", action="store_true",
        help="actually delete; without it this is a dry run",
    )
    clean_p.set_defaults(func=cmd_clean)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
