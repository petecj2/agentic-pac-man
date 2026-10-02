# agentic-pac-man

An agent that plays Pac-Man on a local MAME install, driven by a local LLM.

See [DESIGN.md](DESIGN.md) for the architecture, the reasoning behind it, and the
full build order.

**Status:** build steps 1–4 done.

- The Python↔MAME bridge is validated end to end against MAME 0.289 and the
  `puckman` romset: all six inputs bound, 3000 exchanges, Pac-Man moving and
  losing lives under Python's control.
- The RAM map is verified empirically — score, lives and position. Dots and game
  state are deliberately still unidentified; see [below](#step-4--the-verified-ram-map).
- A naive random walk plays and scores (570 points, 3 → 1 lives in a typical run).

Next: step 5, the maze grid and reading dots from video RAM, which is what unlocks
the random-at-intersections policy the design actually calls for.

---

## Prerequisites

| Requirement | Why | Check |
|---|---|---|
| **macOS or Linux** | Developed on macOS 15 / Apple Silicon. Nothing is platform-specific beyond MAME discovery paths. | — |
| **MAME 0.289 or newer** | The bridge needs `emu.wait_next_frame()`, which older builds lack. `bridge.lua` fails loudly rather than misbehaving. | `mame -help \| head -1` |
| **A genuine Pac-Man romset** | `puckman` or `pacman`. Not distributed here — see [The ROM](#the-rom--it-has-to-be-the-right-set). | `pacman-agent doctor` |
| **Python 3.13+ and [uv](https://docs.astral.sh/uv/)** | Project is uv-managed. | `uv --version` |

There are **no third-party Python dependencies.** That is deliberate: a failing
handshake should be unambiguously a bridge problem rather than an install problem.
`langchain-ollama` arrives with Phase 2.

### Installing MAME

```bash
# macOS
brew install mame

# Debian/Ubuntu — check the version, distro packages are often old
sudo apt install mame
```

If MAME lands somewhere unusual, point at it:

```bash
export MAME_BIN=/path/to/mame
```

### The ROM — it has to be the right set

Pac-Man's ROM is copyrighted and is **not** distributed with this project. Supply
your own at `mame/roms/puckman.zip` (or `pacman.zip`); that directory is
gitignored.

The set matters. This project targets Namco/Midway Pac-Man hardware, and the RAM
map, maze grid and scoring all assume it:

| Set | Works? | What it is |
|---|---|---|
| `puckman` | ✅ | "Puck Man (Japan, set 1)" — the Namco original |
| `pacman` | ✅ | "Pac-Man (Midway)" |
| `cmpacman` | ❌ | "Super Pacman + Cherry Master (Corsica)" — an IGS **gambling** board (`igs/goldstar.cpp`). Different memory map, no joystick. |

A Pac-Man-themed name is not enough. Check what a set actually is before trusting
it — `-listsource` must say `pacman/pacman.cpp`:

```bash
mame -listfull   <setname>   # what it claims to be
mame -listsource <setname>   # which driver, i.e. what hardware
```

Then verify the contents and confirm it plays by hand:

```bash
mame -rompath mame/roms -verifyroms puckman
mame puckman -rompath mame/roms -window
```

## Setup

```bash
uv sync
uv run pytest                 # 65 tests, no MAME or ROM needed
uv run pacman-agent doctor    # confirms MAME, the ROM and bridge.lua
```

`doctor` prints `ready` when everything is in place.

## Commands

Every command takes `--port 0` to pick a free port, which avoids colliding with
another run.

| Command | What it does |
|---|---|
| `pacman-agent doctor` | Checks MAME, the ROM, `bridge.lua`. Start here. |
| `pacman-agent agents` | The policy ladder: which agents can run, and what blocks the rest. |
| `pacman-agent play` | Coins up, presses start, runs a policy, records every decision. |
| `pacman-agent probe` | Step 4: identifies RAM addresses by behaviour, verified across runs. |
| `pacman-agent handshake` | Step 3: proves the bridge round-trips and input reaches the game. |
| `pacman-agent mock-handshake` | The same driver against a fake client — **no MAME needed.** |

Run artifacts — MAME's own log, decision records, findings — land in
`runs/<timestamp>-<command>/`.

### Watching it play

```bash
uv run pacman-agent play --agent random-walk --port 0 --max-frames 8000
```

```
episode 1   agent=random-walk seed=1337
  frames     8000
  decisions  719
  score      570
  lives      3 -> 1
  directions UP=160  DOWN=192  LEFT=161  RIGHT=206
  RAM moved  pac_x:3150, pac_y:1211, score0:71, score1:19, lives:18
```

Flags: `--agent`, `--episodes N`, `--seed`, `--decide-every N`, `--max-frames`,
`--mechanism`, `--speed`, `--sound`, `--headless`.

One JSON line per decision lands in `runs/<id>/episode_001.jsonl`, with the raw
RAM snapshot attached:

```json
{"record": "decision", "decision": 519, "frame": 5990, "chosen": "RIGHT",
 "policy": "random-walk",
 "raw": {"lives": 1, "score0": 112, "score1": 5, "pac_x": 92, "pac_y": 145}}
```

### Without a ROM

The Python half of the bridge is testable with no emulator at all, against a mock
client that speaks the same wire protocol:

```bash
uv run pacman-agent mock-handshake --port 0
```

That proves framing, packet decode, exchange cadence, coin/start sequencing and
teardown. It cannot prove the MAME Lua shims or any RAM address.

## The agent ladder

Policies differ mostly in *how much they can see*, so each declares the
capabilities it needs. The runtime refuses to launch one whose requirements are
unmet, naming the missing piece and the build step that supplies it — better than
an agent silently reading an unverified address and playing badly for reasons
nobody can see.

```
agent                tier  status        requires
random-walk           0    ready         nothing
random-intersection   1    unavailable   maze, position
dot-seeker            2    unavailable   dots, maze, position
ghost-aware           3    unavailable   dots, ghosts, maze, position
llm                   4    unavailable   dots, ghosts, maze, mode, position, score
```

Planned policies are registered too, so the ladder lives in `pacman-agent agents`
rather than only in a design document. `position` and `score` went green with
step 4; `maze` and `dots` need step 5.

### `random-walk` is a stopgap, not the design's agent

It is **not** the random-at-intersections policy DESIGN.md specifies. Choosing
among *legal* moves at an *intersection* needs the maze wall grid (step 5), which
does not exist yet, so this agent picks a random direction on a fixed frame
cadence instead.

That still produces real movement, because Pac-Man buffers the desired heading and
commits a turn only when geometry allows — an impossible direction is simply
ignored. But the walk has no idea where walls, dots or ghosts are, and will hold a
direction into a corner until a ghost arrives.

## Step 4 — the verified RAM map

```bash
uv run pacman-agent probe --port 0 --repeats 3 --headless --speed 5.0
```

Addresses are identified by **behaviour**, not read from a disassembly. The probe
holds each direction in turn (which exposes the coordinate bytes), then
random-walks (which makes the score move), sampling all 1 KB of work RAM
throughout. A finding counts only if three independent runs with different seeds
all agree.

| Field | Address | Enc | Status |
|---|---|---|---|
| `score` | `0x4E80` | bcd-le ×3 | chosen |
| `lives` | `0x4E00` | u8 | **verified** |
| `pac_y` | `0x4D08` | u8 | chosen |
| `pac_x` | `0x4D09` | u8 | chosen |
| dots | — | — | **unidentified** |
| mode | — | — | **unidentified** |

`verified` means uniquely identified. `chosen` means several addresses qualified in
every run and are indistinguishable in one-player play; `memory_map.py` records
which was picked, the rivals, and why. Pac-Man keeps three sign-inverted copies of
its position, because the screen is rotated 90° in hardware.

**Dots are deliberately unidentified.** Cross-run agreement had promoted `0x4E02`
as verified — then the score proved 47 dots eaten while that byte read 35.
Cross-checking dot counts against `score / 10` rejected it and every rival. Dots
are not a counter at all: they live in the video-RAM tilemap (`0x4000`–`0x43FF`)
and eating one writes a blank tile, so step 5 must read them from there.

`memory_map.py` is the single source of truth — the watch list reaches `bridge.lua`
through `PACMAN_BRIDGE_WATCH`, so a corrected address changes in one place.

## Layout

```
mame/bridge.lua                  MAME-side half: coroutine loop, RAM reads, input
src/agentic_pac_man/
  config.py                      paths, ports, MAME and ROM discovery
  cli.py                         pacman-agent
  play.py                        coin up, press start, run a policy, record
  probe.py                       step 4: identify RAM addresses by behaviour
  mame/protocol.py               newline-JSON wire format
  mame/bridge.py                 one-client TCP server (Python listens)
  mame/launcher.py               MAME subprocess + prerequisite checks
  mame/handshake.py              the step-3 driver and its report
  mame/mock.py                   fake bridge.lua, for testing without MAME
  agents/base.py                 Agent protocol + capability declarations
  agents/registry.py             the policy ladder and its gating
  agents/random_walk.py          tier 0: naive random walk
  game/memory_map.py             verified RAM addresses + decoders
tests/                           65 tests, no emulator required
```

Nothing in `game/` or `agents/` imports from `mame/`, so the logic layers are
testable without an emulator — which is where most of the test value lives.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `bridge never connected` | `bridge.lua` failed early. Read `runs/<id>/mame.log` — Lua errors land there. |
| `this MAME has no emu.wait_next_frame()` | MAME is older than 0.289. The bridge cannot work without a yielding wait; see DESIGN §4.3. |
| `unbound inputs: START` | Field-name guesses in `INPUT_CANDIDATES` do not match this driver. The log lists what MAME actually offers. |
| `no watched RAM address ever changed` | Every address is wrong, or input is not reaching the game. Check whether `pac_x` moves when you play by hand. |
| Frames advance but no RAM changes | Emulation is frozen while the loop spins. Normal for a short run (boot self-test); otherwise it is the DESIGN §4.3 bug class. Compare against `--mechanism realtime`. |
| Window stops redrawing during long waits | Expected under `block`. Use `--mechanism pause`, which pauses and yields once a wait passes 100 ms. |
| `no action from Python within 60s` | The Python side died or wedged. `bridge.lua` shuts down rather than leaving MAME unkillable. |
| `score` reads `n/a`, or `lives` looks wrong | Readings before `start_at_frame + settle_frames` are uninitialised leftovers — `lives` genuinely reads 2 at frame 801 and 3 once play begins. |
| `agent 'x' cannot run` | Its capabilities are not available yet. `pacman-agent agents` names the blocking build step. |

**Do not trust the frame counter on its own.** It counts loop iterations, and an
earlier design advanced it at 60 Hz while emulation sat frozen — a convincing false
pass. The RAM change tallies are what actually prove the emulator is running, which
is why they are in every report.
