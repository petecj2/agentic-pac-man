# agentic-pac-man

An agent that plays Pac-Man on a local MAME install, driven by a local LLM.

**Status:** build steps 1–5 done. The bridge drives real Pac-Man, the RAM map and
maze are verified empirically, and two policies play — a blind random walk (~713
points) and the maze-aware `random-intersection` policy (~1940). Next is step 6:
the recorder and real game boundaries, which needs game state decoded.

| Document | |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | How MAME is driven, how we know where game elements live, cadence, movement |
| [AGENT-LADDER.md](AGENT-LADDER.md) | The policy ladder, the capability system, how to add an agent |
| [DESIGN.md](DESIGN.md) | The plan, the decisions and their alternatives, the build order |

---

## Prerequisites

| Requirement | Why | Check |
|---|---|---|
| **macOS or Linux** | Developed on macOS 15 / Apple Silicon. Nothing is platform-specific beyond MAME discovery paths. | — |
| **MAME 0.289 or newer** | The bridge needs `emu.wait_next_frame()`, which older builds lack. `bridge.lua` refuses to start without it. | `mame -help \| head -1` |
| **A genuine Pac-Man romset** | `puckman` or `pacman`, supplied by you. | `pacman-agent doctor` |
| **Python 3.13+ and [uv](https://docs.astral.sh/uv/)** | Project is uv-managed. | `uv --version` |

There are **no third-party Python dependencies.** That is deliberate: a failing
handshake should be unambiguously a bridge problem rather than an install problem.
`langchain-ollama` arrives with Phase 2.

### Installing MAME

```bash
brew install mame          # macOS
sudo apt install mame      # Debian/Ubuntu — check the version, distro packages lag
```

If MAME lands somewhere unusual, point at it:

```bash
export MAME_BIN=/path/to/mame
```

### The ROM — it has to be the right set

Pac-Man's ROM is copyrighted and is **not** distributed with this project. Supply your
own at `mame/roms/puckman.zip` (or `pacman.zip`); that directory is gitignored.

The set matters. This project targets Namco/Midway Pac-Man hardware, and the RAM map,
maze grid and scoring all assume it:

| Set | Works? | What it is |
|---|---|---|
| `puckman` | ✅ | "Puck Man (Japan, set 1)" — the Namco original |
| `pacman` | ✅ | "Pac-Man (Midway)" |
| `cmpacman` | ❌ | "Super Pacman + Cherry Master (Corsica)" — an IGS **gambling** board (`igs/goldstar.cpp`). Different memory map, no joystick. |

A Pac-Man-themed name is not enough. Check what a set actually is — `-listsource` must
say `pacman/pacman.cpp`:

```bash
mame -listfull   <setname>   # what it claims to be
mame -listsource <setname>   # which driver, i.e. what hardware
```

Then verify the contents and confirm it plays by hand:

```bash
mame -rompath mame/roms -verifyroms puckman
mame puckman -rompath mame/roms -window
```

---

## Setup

```bash
uv sync
uv run pytest                 # 289 tests, no MAME or ROM needed
uv run pacman-agent doctor    # confirms MAME, the ROM and bridge.lua
```

`doctor` prints `ready` when everything is in place.

## Running

| Command | What it does |
|---|---|
| `pacman-agent doctor` | Checks MAME, the ROM, `bridge.lua`. Start here. |
| `pacman-agent agents` | The policy ladder: which agents can run, what blocks the rest. |
| `pacman-agent play` | Coins up, presses start, runs a policy, records every decision. |
| `pacman-agent probe` | Identifies RAM addresses by behaviour, verified across runs. |
| `pacman-agent handshake` | Proves the bridge round-trips and input reaches the game. |
| `pacman-agent mock-handshake` | The same driver against a fake client — **no MAME needed.** |
| `pacman-agent clean` | Prunes old run directories. Dry run unless `--yes`. |
| `pacman-agent deaths` | Per-ghost death tally and a maze heatmap, across runs. |
| `pacman-agent eval` | Compares policies over many games, with confidence intervals. |

Pass `--port 0` to pick a free port and avoid colliding with another run. Artifacts —
MAME's own log, decision records, findings — land in `runs/<timestamp>-<command>/`.

### Watch it play

```bash
uv run pacman-agent play --agent dot-seeker --port 0
```

```
game 1   agent=dot-seeker seed=1337
  outcome    over
  score      5470
  level      2
  lives      started 3, 3 deaths
  frames     6071 playing (run ended at 6234)
  per life   L1:720pts/1001f  L2:3540pts/3560f  L3:1210pts/1552f
  decisions  160, 100% of turns taken, 381 dots eaten
  resolved   died:3, level_cleared:1, next_decision:156
  on field   6071/6234 frames (97%), 58 distinct decision tiles
  decide()   160 calls, p50 0.54ms, p95 1.07ms
```

Flags: `--agent`, `--games N`, `--seed`, `--max-frames`, `--mechanism`, `--speed`
(0 = unthrottled, ~3× faster), `--sound`, `--headless`.

A game is **one full game**: coin up, play every life, stop at game over. There
is no frame budget — a Pac-Man game lasts as long as the player keeps lives, and a
competent one runs to the level-256 kill screen. What is watched for instead is a
game that has stopped *progressing* (no score, death, level change or movement for a
minute). Each game launches its own MAME so it starts from a clean machine.

### Choose an agent

```bash
uv run pacman-agent agents
uv run pacman-agent play --agent random-walk --games 3 --headless --speed 5
```

Agents can also be **written in any language** and run out of process, speaking
newline-delimited JSON over a socket:

```bash
uv run pacman-agent play --agent-cmd "python3 examples/random_agent.py"
uv run pacman-agent play --agent-cmd "node examples/random_agent.js"
uv run pacman-agent play --agent-addr 127.0.0.1:8901   # already running
```

See [AGENT-LADDER.md](AGENT-LADDER.md) for the protocol, what each policy sees, and
how to add one.

### Re-verify the RAM map

```bash
uv run pacman-agent probe --port 0 --repeats 3 --headless --speed 5.0
```

Writes `runs/<id>/memory_map.json`. A finding counts only if every run agrees; see
[ARCHITECTURE.md §4](ARCHITECTURE.md#4-how-we-know-where-things-are).

### Check the bridge

```bash
uv run pacman-agent handshake --port 0
```

Coins up, holds one direction, and reports which RAM addresses moved. `--rom <set>`
smoke-tests the transport against any romset you happen to have; game-level checks are
reported but do not fail the run, since they are meaningless on other hardware.

### Compare policies properly

```bash
uv run pacman-agent eval --games 220 --workers 12
```

Plays every runnable policy over the **same seed set** and reports means with
bootstrap confidence intervals, every pairwise comparison, and the sample size the
variance actually demands:

```
agent                       n    mean  median      sd            95% CI   best
ghost-aware               220    4316    4010    1727         4093-4548  10860
dot-seeker                220    3401    3080    1165         3248-3555   7140

pairwise, later minus earlier (95% bootstrap interval):
  ghost-aware vs dot-seeker: +916 [+645, +1187] distinguishable

pooled sd 1151; resolving a 10% effect (432 points) needs about 114 games per agent
```

It earns its keep immediately: it overturned two conclusions this project had drawn
from five-game samples, one of which had already been shipped as a configuration
change. See [AGENT-LADDER.md §3](AGENT-LADDER.md).

Three things make this possible. A policy and a seed produce the **same game every
time**, so a sample is a seed and variance comes only from the seed. `--speed 0`
runs MAME **unthrottled**, which takes a game from 13 s to 4 s, since a throttled
game is mostly MAME asleep. And games are independent, so they run in **parallel
processes**.

Results append as they finish, so `--out <dir>` on an existing directory **resumes**
rather than restarting — which matters when a proper sample is hundreds of games.

### Where Pac-Man dies

```bash
uv run pacman-agent deaths
```

Aggregates death records across runs into a per-ghost tally and a heatmap drawn on
the maze. Over 36 games: **Blinky 41%, Inky 32%, Pinky 22%, Clyde 5%.**

### Prune old runs

Run artifacts accumulate quickly — a day's work left 28 directories — and nothing
reads them back automatically.

```bash
uv run pacman-agent clean                      # dry run: keeps the 5 newest
uv run pacman-agent clean --keep 10 --yes      # actually delete
uv run pacman-agent clean --older-than 7 --yes # only runs over a week old
uv run pacman-agent clean --all --yes          # everything unpinned
```

It is a **dry run unless you pass `--yes`**, since deleting is irreversible.
`--keep` and `--older-than` compose as an intersection, so adding a filter can only
ever delete less.

To keep a run as a reference baseline, drop a `.keep` file in it — pinned runs
survive every filter, including `--all`:

```bash
touch runs/2026-10-02T17-55-29-play/.keep
```

### Without a ROM

```bash
uv run pacman-agent mock-handshake --port 0
```

Runs the real driver against a fake client speaking the same wire protocol. Proves
framing, packet decode, exchange cadence, coin/start sequencing and teardown. It cannot
prove the MAME Lua shims or any RAM address.

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| `bridge never connected` | `bridge.lua` failed early. Read `runs/<id>/mame.log` — Lua errors land there. |
| `this MAME has no emu.wait_next_frame()` | MAME is older than 0.289. The bridge cannot work without a yielding wait. |
| `unbound inputs: START` | Field-name guesses do not match this driver. The MAME log lists what it actually offers. |
| `no watched RAM address ever changed` | Every address is wrong, or input is not reaching the game. Check `pac_x` moves when you play by hand. |
| Frames advance but no RAM changes | Emulation is frozen while the loop spins. Normal for a short run (boot self-test); otherwise see [ARCHITECTURE §3.3](ARCHITECTURE.md#33-the-trap-worth-knowing). |
| Window stops redrawing during long waits | Expected under `block`. Use `--mechanism pause`. |
| `no action from Python within 60s` | The Python side died or wedged. `bridge.lua` shuts down rather than leaving MAME unkillable. |
| `score` reads `n/a`, or `lives` looks wrong | Readings before `start_at_frame + settle_frames` are uninitialised leftovers. |
| `agent 'x' cannot run` | Its capabilities are not available yet. `pacman-agent agents` names the blocking build step. |
| `MazeMismatch` | The frozen grid disagrees with the live game — a MAME upgrade or different romset. Regenerate from a fresh video RAM dump. |
| Long gaps between decisions, low score | Pac-Man is stalling against a wall. Check `maze.STEPS` has not been "tidied" to the intuitive horizontal signs — see [ARCHITECTURE §6.3](ARCHITECTURE.md#63-the-inverted-horizontal-axis). |

**Do not trust the frame counter on its own.** It counts loop iterations, and an early
design advanced it at 60 Hz while emulation sat frozen — a convincing false pass. The
RAM change tallies are what prove the emulator is running.
