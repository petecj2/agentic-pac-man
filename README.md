# agentic-pac-man

Agents that play Pac-Man in MAME, built to find out where a language model earns its
place in a real-time task and where plain code does better.

It is one of three projects behind the white paper *Research code where it's fast.
Models where it's uncertain. Memory where it's repeatable.* Pac-Man is the paper's
question-asker: is it strategic or tactical? The other two are
[agentic-activision-enduro](https://github.com/petecj2/agentic-activision-enduro)
(a pure reaction-time task) and
[agentic-intellivision-utopia](https://github.com/petecj2/agentic-intellivision-utopia)
(a strategy game against an opponent, with agent memory).

A small Lua bridge inside MAME reads the machine's RAM, so an agent sees the maze, the
ghosts and the score exactly as a player could, and nothing more. Games are seeded, so
two agents can face identical situations and be compared with confidence intervals.

## What it found

All figures are means over 100 matched games, with 95% intervals; the canonical table is
the appendix of [samples/white-paper-draft.md](samples/white-paper-draft.md).

- **Latency, not judgement, limits Pac-Man.** A fast typed model beat a slower text model
  by 1,002 points a game. Throttled to the slower model's response time it lost 1,108 and
  became indistinguishable from it.
- **One rule in the fast loop beat the model.** A corridor race check, which stops the
  agent entering a corridor a ghost can reach first, was worth +1,928 points, more than
  any change to the model. The best hand-written planner averages 6,565.
- **Replaying a human route nearly tripled that.** `code-pattern-apple`, which replays a
  published pattern and then hands over to the planner, averages 18,293 (15,580 to
  21,332), with a best game of 90,390. The author's documented best on an original
  cabinet is 174,710; that figure is an anecdote, not a controlled baseline.
- **The AI researcher missed the patterns.** Claude Code built these agents from the
  records of more than 6,400 games and recorded the game's determinism several times,
  but never connected it to the documented patterns. The author introduced them.

## The architecture in one paragraph

Two loops. A slow **goal loop** asks a model (or a hand-written ranking, as the control)
every 20 to 40 decisions to pick among a small menu of goals, such as clearing a quadrant
or finishing the level. A fast **tactical loop** in pure code carries out the current goal
in about a millisecond and owns every fact that arithmetic can settle. Plans tolerate
staleness; directions do not.

| Document | |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | How MAME is driven, how we know where game elements live, cadence, movement |
| [AGENT-LADDER.md](AGENT-LADDER.md) | The policy ladder, the capability system, the measurements, how to add an agent |
| [DESIGN.md](DESIGN.md) | The plan, the decisions and their alternatives, the build order |
| [MEMORY.md](MEMORY.md) | Designs for giving the planner memory, and how each would be tested |
| [samples/white-paper-draft.md](samples/white-paper-draft.md) | The write-up of the results |

---

## Prerequisites

| Requirement | Why | Check |
|---|---|---|
| **macOS or Linux** | Developed on macOS 15 / Apple Silicon. Nothing is platform-specific beyond MAME discovery paths. | none |
| **MAME 0.289 or newer** | The bridge needs `emu.wait_next_frame()`, which older builds lack. `bridge.lua` refuses to start without it. | `mame -help \| head -1` |
| **A genuine Pac-Man romset** | `puckman` or `pacman`, supplied by you. | `pacman-agent doctor` |
| **Python 3.13+ and [uv](https://docs.astral.sh/uv/)** | Project is uv-managed. | `uv --version` |

The code-only agents need nothing else. The model agents need credentials, kept in a
git-ignored `.env`:

| Agents | What they need |
|---|---|
| `jev-*` (the typed model in the paper) | `OPENROUTER_API_KEY` |
| `haiku-planner`, `llm-stateless-*` | `ANTHROPIC_API_KEY`, or a local [Ollama](https://ollama.com) model |

The bridge itself has no third-party dependencies, so a failing handshake is
unambiguously a bridge problem and not an install problem. The model agents bring
`langchain-anthropic` and `langchain-ollama`, and the memory store uses `pymongo`.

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
uv run pytest                 # about 1,000 tests; no MAME, ROM or API key needed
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
