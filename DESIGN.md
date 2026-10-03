# Agentic Pac-Man — Design

An agent that plays Pac-Man on a local MAME install, driven by a local LLM.

This document covers the full arc but specifies **Phase 1** in detail: get MAME
driveable from Python, and play real games with a policy that picks a random
direction at every intersection, recording each movement, its outcome, and the
score.

> **Which document to read.** This one is the *plan and the reasoning* — the
> decisions, the alternatives considered and rejected, and the build order, kept as
> a record of why the system looks the way it does. For how the system actually
> works as built, read [ARCHITECTURE.md](ARCHITECTURE.md); for the policies on top
> of it, [AGENT-LADDER.md](AGENT-LADDER.md). Where they overlap, those two are the
> current truth and this one is the trail that led there — sections marked done in
> §8 have been superseded by them.

---

## 1. Goals and non-goals

### Phase 1 (this document)

- MAME launched and controlled from Python, frame-exact and reproducible.
- Ground-truth game state (score, lives, position, dots) read from emulated RAM
  — never from pixels.
- A random-at-intersections policy that plays complete games.
- Every decision recorded with its outcome and the running score.
- Unattended runs: N games, then a summary.

### Phase 2

Swap the policy for a LangChain agent over a local Ollama model. No changes to
the emulator bridge, the environment, or the recorder.

### Phase 3

Use the recorded games as an eval set and as prompt/few-shot material.
Compare policies on the same seeds.

### Explicit non-goals

- No reinforcement learning, no training loop.
- No computer vision. Pixels are for humans watching, not for the agent.
- No support for arcade games other than Pac-Man.

---

## 2. Key decisions

| Decision | Choice | Why |
|---|---|---|
| MAME control | Lua autoboot script ↔ Python over TCP | Only option that is frame-exact, reads RAM, injects input, *and* can stall emulation while a slow model thinks |
| Game state source | Emulated RAM | Exact and cheap; pixels are lossy and slow |
| Maze geometry | Hardcoded static grid | Pac-Man's maze is identical on every level; decoding video RAM buys nothing and costs real complexity |
| Game boundary | One full game: coin → game over, all 3 lives | Matches how the game is actually scored; death is a within-game event |
| Window | Always visible, normal speed | Watchability is worth more than throughput at this stage |
| LangChain in Phase 1 | No | A uniform random choice wrapped in an agent framework is ceremony; the seam is designed in, the dependency is not |

### 2.1 Why the Lua bridge

Four approaches were considered:

- **Screen-scrape + synthetic keystrokes.** No frame synchronisation, no
  ground-truth score, breaks when a window moves. Rejected.
- **MAME `gdbstub` debugger.** Reads memory acceptably; injecting controller
  input through it is awkward. Rejected.
- **Lua writes state to files, Python tails them.** Works, but adds latency and
  file-race handling for no benefit over a socket. Rejected.
- **Lua autoboot script, socket to Python.** ✅ Chosen.

MAME's Lua engine can open `socket.127.0.0.1:8900` as an `emu.file`, so **Lua is
the client and Python is the server**. Lua owns the frame loop and all emulator
access; Python owns the policy and the records. The emulator advances only when
Python has answered, which is what makes a 4-second LLM call survivable in
Phase 2.

---

## 3. Architecture

```
┌─────────────────────────────┐          ┌──────────────────────────────┐
│ MAME (subprocess)           │          │ Python                       │
│                             │          │                              │
│  pacman ROM  ──┐            │          │   PacManEnv                  │
│                │            │  JSON    │     ├─ decision-point logic  │
│  bridge.lua ───┼─ coroutine │◄────────►│     ├─ maze.py (static grid) │
│    read RAM    │            │  lines   │     └─ Recorder → JSONL      │
│    apply input │            │  over    │                              │
│    block/wait  │            │  TCP     │   Agent.decide(state)        │
│                │            │          │     ├─ RandomAgent  (P1)     │
│  window: shown │            │          │     └─ LlmAgent     (P2)     │
└─────────────────────────────┘          └──────────────────────────────┘
```

Python is the server and starts first; `launcher.py` then spawns MAME, which
connects back. If the bridge never connects within a timeout, the launcher kills
MAME and reports a clear error rather than hanging.

### 3.1 Layout

```
agentic-pac-man/
├── pyproject.toml              # uv; pydantic, typer; (P2) langchain-ollama
├── README.md
├── DESIGN.md
├── mame/
│   ├── bridge.lua              # autoboot: coroutine loop, RAM reads, input
│   └── roms/                   # pacman.zip — user-supplied, gitignored
├── src/agentic_pac_man/
│   ├── config.py               # paths, port, frame-skip, speed, model name
│   ├── mame/
│   │   ├── launcher.py         # build argv, spawn + teardown subprocess
│   │   ├── protocol.py         # JSON-lines framing, packet models
│   │   └── bridge.py           # TCP server, blocking step() handshake
│   ├── game/
│   │   ├── memory_map.py       # RAM addresses, each tagged verified/unverified
│   │   ├── maze.py             # 28×31 wall grid, decision points, tunnel wrap
│   │   ├── state.py            # GameState decoded from a raw packet
│   │   └── actions.py          # Direction enum, legal_moves(tile, heading)
│   ├── env.py                  # reset() / step(action) / observe()
│   ├── agents/
│   │   ├── base.py             # Agent protocol
│   │   ├── random_agent.py     # Phase 1
│   │   └── llm_agent.py        # Phase 2 stub
│   ├── recording/
│   │   ├── schema.py           # Decision, Outcome, LifeSummary, GameRecord
│   │   └── recorder.py         # JSONL writer + run summary
│   └── cli.py
├── tools/
│   └── ram_probe.py            # empirically confirm the RAM map
└── tests/
    ├── test_maze.py
    ├── test_protocol.py
    └── test_random_agent.py    # against a fake env; no MAME required
```

Nothing in `game/`, `agents/`, or `recording/` imports from `mame/`. Those
layers are testable without an emulator, which is where most of the test value
lives.

---

## 4. The MAME bridge

### 4.1 Launch

```
mame pacman \
  -rompath mame/roms \
  -autoboot_script mame/bridge.lua \
  -autoboot_delay 1 \
  -window -nomaximize \
  -sound none \
  -speed 1.0 \
  -nvram_directory <run_dir>/nvram \
  -cfg_directory   <run_dir>/cfg
```

The window is always shown and the emulator runs at normal speed, per decision.
`--speed` on the CLI passes through to MAME's `-speed` for the rare case you
want to fast-forward a batch; sound is off by default because ten consecutive
games of the Pac-Man siren is a lot. `-nvram_directory` and `-cfg_directory`
are redirected per run so high-score NVRAM and control remapping can't leak
state between runs.

### 4.2 Protocol

Newline-delimited JSON, one exchange per decision point.

**Lua → Python** (state):

```json
{
  "type": "state",
  "frame": 1423,
  "mode": "playing",
  "score": 2340,
  "lives": 2,
  "level": 1,
  "dots_left": 187,
  "pacman": {"x": 112, "y": 128, "tile": [14, 17], "dir": "LEFT", "at_center": true},
  "ghosts": [
    {"name": "blinky", "tile": [13, 14], "dir": "UP", "mode": "chase"},
    {"name": "pinky",  "tile": [14, 14], "dir": "DOWN", "mode": "scatter"}
  ]
}
```

`mode` is one of `attract`, `ready`, `playing`, `dying`, `level_clear`,
`game_over`. It is the single field the environment's state machine runs on.

**Python → Lua** (action):

```json
{"type": "action", "dir": "LEFT", "hold_frames": 1}
```

Other action types: `{"type": "coin"}`, `{"type": "start"}`,
`{"type": "reset"}`, `{"type": "noop"}`, `{"type": "quit"}`.

Lua holds the last direction autonomously between exchanges — Pac-Man's input
model expects a held direction, not a pulse. `hold_frames` lets Python ask for a
fixed-length hold without a round trip per frame.

### 4.3 Frame loop and the blocking problem

Lua drives. The script runs as an `-autoboot_script`, which MAME executes inside
a **coroutine**, so it can yield with `emu.wait*`. The whole loop is:

```
while running:
    emu.wait_next_frame()          -- exactly one emulated frame elapses
    frame += 1
    if exchange_frame:
        send(state)
        block until an action arrives   -- WITHOUT yielding
        apply it
    apply_held_input()             -- in place for the frame about to run
```

The subtle part is "without yielding", and it took three attempts and a set of
measurements on MAME 0.289 to get right. All of the following were measured, not
assumed:

| Question | Measured answer |
|---|---|
| Does `emu.wait_next_frame()` advance emulation? | Yes — 60 calls = 0.99 s of emulated time at 60 Hz |
| Does the frame notifier fire while paused? | **Yes** — 120 UI updates while paused produced 120 notifications and zero RAM change |
| Does a non-yielding Lua spin stall emulation? | **Yes** — 250 ms of spinning advanced emulated time by 0.000000 s, work RAM bit-identical |
| Is `machine.paused` a reliable indicator? | **No** — it read `false` during a pause that demonstrably froze RAM |

Two designs were tried and discarded:

1. **Poll inside a frame callback.** Rejected because MAME's socket reads do not
   block — they return zero bytes when nothing has arrived — so a frame callback
   cannot wait for Python.
2. **Pause in the frame callback, poll from a periodic callback.** This *looks*
   like it works and does not. The frame notifier keeps firing while the machine
   is paused, so pausing on every notification re-pauses before the CPU can run.
   Emulation stops dead while the frame counter races ahead at 60 Hz. The
   handshake reported 900 advanced frames and a `PASS`-shaped frame count while
   Pac-Man's RAM sat frozen on its boot self-test pattern for the entire run —
   the most convincing wrong answer in this whole exercise, and the reason the
   step-3 report tallies RAM changes instead of trusting the frame counter.

The fix is that **no pause is needed**. MAME is single-threaded, so while the
coroutine runs without yielding, emulation simply does not advance. A plain
non-yielding read loop gives exactly the property the design wanted from
`emu.pause()`, with nothing to go wrong.

Three mechanisms, selected with `--mechanism`:

| Mechanism | Behaviour | Use |
|---|---|---|
| `block` (default) | Never yields while waiting. Emulation frozen. | Phase 1. Correct and simplest. |
| `pause` | As `block`, but after 100 ms also pauses and yields so the window keeps redrawing. | Phase 2, where inference takes seconds. |
| `realtime` | Yields while waiting; emulation keeps running. | Watching the game play at true speed. |

`pause` engages only past the 100 ms threshold, which is precisely what keeps it
away from the per-frame cycling that broke design #2. Two safety properties
matter for the non-yielding loop: a hard `WAIT_TIMEOUT_S` (default 60 s), because
a non-yielding loop with a dead peer would wedge MAME into a window the user
cannot close; and feature detection that degrades `pause` to `block` rather than
failing, since both are correct.

**Verified on MAME 0.289** via `pacman-agent handshake` against `puckman`: all
six inputs bound, 3000 exchanges, 2999 frames advanced, `pac_x` changing 139
times, lives decrementing. The API surface was probed rather than assumed,
because the first guess was wrong:

| Need | Works on 0.289 | Does not |
|---|---|---|
| Frame step | `emu.wait_next_frame()` | — |
| Yield while paused | `emu.wait_next_update()` | — |
| Pause / resume | `emu.pause()`, `emu.unpause()` | `machine:pause()` is nil |
| Paused state | nothing trustworthy | `machine.paused` lies |
| Machine object | `manager.machine` (userdata, not iterable) | — |
| CPU memory | `machine.devices[":maincpu"].spaces["program"]:read_u8()` | — |

`bridge.lua` feature-detects each of these and reports what it bound in the hello
packet, so a MAME upgrade surfaces as a loud startup error rather than silently
misread memory.

### 4.4 Input injection

Pac-Man's joystick is on `:IN0`. Lua sets the relevant `ioport` field values
directly rather than synthesising key events — no window focus required, and it
works with the window visible.

Important: Pac-Man **buffers** the desired direction and commits the turn when
tile geometry allows it. Holding `LEFT` into a wall is harmless and is in fact
how pre-turning works. The policy exploits this rather than fighting it.

---

## 5. Game model

### 5.1 Memory map

Established empirically by `pacman-agent probe` on MAME 0.289 / `puckman`, not
taken from a disassembly. Addresses are identified by *behaviour*, and verified by
**cross-run agreement**: three independent runs with different walk seeds, and an
address counts only if it qualifies in every one.

| Field | Address | Enc | Status | Identified by |
|---|---|---|---|---|
| `score` | `0x4E80` | bcd-le ×3 | chosen | 0 → 470, 47 increments, every one exactly 10 |
| `lives` | `0x4E00` | u8 | **verified** | reads 3 at game start, counts down only |
| `pac_y` | `0x4D08` | u8 | chosen | UP −2.18/sample, DOWN +1.96, perpendicular ~0 |
| `pac_x` | `0x4D09` | u8 | chosen | LEFT +1.27/sample, RIGHT −2.66, perpendicular ~0 |
| dots | — | — | **unidentified** | see below |
| mode | — | — | **unidentified** | needs a deliberate test per state |

`verified` means uniquely identified. `chosen` means several addresses qualified
in every run and are behaviourally indistinguishable in one-player play; one is
selected and the alternatives and reasoning are recorded in `memory_map.py`. For
position, three sign-inverted pixel copies exist (Pac-Man's screen is rotated 90°
in hardware); `0x4D08/0x4D09` is chosen because it uses conventional screen
orientation. Step 5 validates that choice properly by asserting every derived tile
is an open maze cell.

Two methodological lessons, both learned by getting it wrong:

**Never break a tie by address order.** An early version returned the
lowest-addressed match and called it verified; two runs then disagreed about
`lives` purely because of the tie-break. Pac-Man keeps working *and* display
copies of several values, so every candidate is reported and ambiguity is stated
rather than resolved by guessing.

**A loose predicate finds nonsense.** "Monotone non-decreasing valid BCD" matched
a triple reaching 65000, which a random walk cannot score. Score detection now
also requires starting at zero, increments that are multiples of 10, and a
plausible ceiling.

**Game mode and lives.** `0x4E00` was recorded as `lives` for two build steps and is
the game mode; the real counter is `0x4E14`. See §5.4 - it is the most instructive
mistake in this project.

**Dots are not in work RAM.** Several bytes rise monotonically from zero, and
cross-run agreement promoted `0x4E02` as verified — but the score proved 47 dots
had been eaten while that byte read 35. Cross-checking the dot count against
`score / 10` rejected it and every rival. The reason is structural: Pac-Man's dots
*are* the video-RAM tilemap (`0x4000`–`0x43FF`), and eating one writes a blank
tile. Dot state must be read from there, which is step 5's job and needs the
probe's sampling window widened past work RAM.

### 5.2 Video RAM and the maze (step 5)

The grid is **28 columns × 32 rows**, frozen as a constant because Pac-Man's maze
is identical on every level. It was not hand-transcribed: it is generated from a
live video RAM dump, and `maze.verify_against_vram` re-checks it against a running
game once per run so a MAME upgrade or a different romset fails loudly instead of
producing a policy that walks into walls.

**Layout.** Video RAM is `0x4000`–`0x43FF`. The playfield is 28 × 36 = 1008 tiles,
which does not divide the 1 KB evenly, so the hardware splits it: the main field
is `0x4040`–`0x43BF` (28 × 32), with the top/bottom screen rows and the score text
in the leftover 64-byte blocks. The main field is **column-major** — consecutive
addresses walk *down* a column, and one tile sideways on screen moves the address
by 32. That is the 90° hardware rotation showing through; holding one direction
produced dot-eaten addresses exactly 32 bytes apart.

**Tile codes**, identified by census of a fresh maze rather than assumed: dot
`0x10` (appears exactly 240 times), energizer `0x14` (exactly 4), open floor
`0x40`. Everything else is a wall glyph (`0xD0`–`0xFD`) or text. The ghost-house
interior is wall glyphs, which is correct — Pac-Man cannot enter it.

**The mapping**, fitted from data: every dot that vanished was correlated with
Pac-Man's pixel position at that moment, giving

    col = pac_x // 8 - 2        row = pac_y // 8
    addr = 0x4040 + col * 32 + row

34 of 34 in-play dot-eaten events matched with zero mismatches, and rendering the
field under it produces Pac-Man's maze with 240 dots and 4 energizers in the right
corners.

**Validation at generation**, re-asserted by the tests: 294 walkable tiles, 240
dots, 4 energizers at symmetric corners, and every walkable tile reachable from
every other — zero orphans.

**Dots are read, not counted.** Eating a dot writes a blank tile, so dot state
comes from the tilemap. Sampling is on its own cadence and only for policies that
declare the `dots` capability, because it costs a round trip.

#### The inverted horizontal axis

`maze.STEPS` records what pressing each direction does to `(col, row)`, and the
horizontal entries are **inverted from what their names suggest**: `LEFT` moves
Pac-Man to a *higher* column, `RIGHT` to a lower one. Pac-Man's monitor is rotated
90° in hardware and MAME's ioport names are hardware labels, so "P1 Left" does not
mean "towards lower video RAM columns".

This is not cosmetic. With the intuitive signs, `legal_moves` reports a wall as
open, Pac-Man stalls against it, and because a stalled Pac-Man never reaches a new
tile a decision-point policy has nothing further to say — he stands there until a
ghost arrives. It showed up as 1800-frame gaps between decisions and a score of
170; fixing the axis took the same seed to 1530.

The column axis stays aligned with the video RAM column index rather than the
screen, so `vram.address_of` stays a straight index calculation and
`verify_against_vram` stays a direct comparison. Policies never need to know which
way is visually left; they choose among legal moves.

### 5.4 The misidentification worth remembering

A predicate of "reads exactly 3 at game start, never increases, stays small"
identified the **game mode** as `lives`, and three independent probe runs agreed.

The mode byte reads 3 while playing and 1 in attract, and the game ends every run,
so "starts at 3 and counts down" is true of it. Agreement across runs did not help,
because the confounder is systematic:

> Cross-run agreement protects against noise, not against a predicate that is
> systematically wrong.

What caught it: watching a *death* specifically - the real counter steps
3 → 2 → 1 → 0 while the mode jumps 3 → 1, skipping 2 - and then *using* the byte
rather than correlating with it, by driving coin-up and start off it with no frame
delays. A merely-correlated byte could not have done that.

The probe's predicate now requires several decrements of one, and permits increases,
because lives genuinely are not monotone: the starting count is a DIP and a bonus
life is awarded at a score threshold.

### 5.3 Decision points

Python, not Lua, decides when the agent is consulted — and the *policy*, not the
play loop, decides whether it has anything to say. `Agent.decide` is called every
frame and returns `None` to leave the held direction alone, which is what lets a
fixed-cadence policy and a decision-point policy share one loop.

A tile is a decision point when it is a junction (more than two ways out), a
corner (exactly two ways out that are not opposite, so carrying straight on is
impossible), **or a dead end** (one way out). Dead ends matter: Pac-Man's two
ghost-house alcoves at `(10, 18)` and `(17, 18)` are single-tile pockets, and a
policy never consulted there holds its direction into the wall. That gives 66
decision points.

"Opposite" is compared on *directions*, not coordinates. Across the tunnel wrap,
leaving column 0 lands on column 27, so a coordinate test reads the two tunnel
mouths as corners and over-counts by two.

Two conditions trigger a decision, and both are needed:

- **Arrival** at a decision tile, tracked against the *previous frame's* tile.
  Tracking "the last tile we decided on" instead silently suppresses every return
  visit, and Pac-Man revisits junctions constantly — reversing out of a dead end
  brings him straight back to the one he just left.
- **A blocked heading**, wherever it happens. Pac-Man can leave a junction on a
  heading that later runs into a wall, stop dead on a corridor tile, and wait
  there forever for a policy that only speaks at junctions.

`legal_moves(tile, heading)` returns open directions excluding a straight reversal,
unless reversing is the only option — dead ends, where refusing it would wedge
Pac-Man against a wall.

---

## 6. Phase 1 policy

```python
class RandomAgent:
    def decide(self, state: GameState) -> Direction:
        return self.rng.choice(legal_moves(state.pacman.tile, state.pacman.dir))
```

Uniform over legal moves, from a seeded `random.Random` so a run is exactly
reproducible. The seed is recorded in the game header.

No ghost awareness, no pellet seeking, no lookahead. The point is a correct,
honest baseline and a working data pipeline — not a good score.

### 6.1 Game state machine

A game is one full game, all three lives.

```
attract ──coin──► ready ──► playing ──┬── dots_left == 0 ──► level_clear ──► ready
                                      │
                                      └── ghost collision ──► dying
                                                                │
                                           lives > 0 ────────────┤──► ready
                                           lives == 0 ───────────┴──► game_over ─► END
```

The environment drives the transitions by watching `mode` and `lives`. Death is
a within-game event: it closes the open decision record with
`end_reason: "died"`, closes the current life, and the game continues on the
next life. Only `game_over` ends the game.

Level clears are handled too. The random policy is very unlikely to clear
level 1, but the path exists so a lucky run doesn't crash the harness.

---

## 7. Recording

### 7.1 The retroactive-outcome problem

The requirement is to record each movement *and its outcome* — but an outcome is
not knowable at the moment the decision is made. The recorder therefore writes
in two stages: **open** a decision record when the agent chooses, **close** it
at the next terminating event (next decision point, death, level clear, or game
over), then flush. At most one record is ever open; the writer flushes on close,
so a crash loses one decision, not a game.

### 7.2 Decision record

```json
{
  "game": 3,
  "life": 2,
  "decision": 47,
  "frame_start": 1423,
  "frame_end": 1468,
  "tile": [14, 17],
  "heading_in": "UP",
  "legal": ["UP", "LEFT", "RIGHT"],
  "chosen": "LEFT",
  "policy": "random_uniform",
  "outcome": {
    "turn_accepted": true,
    "tiles_traveled": 5,
    "frames": 45,
    "dots_eaten": 4,
    "pellet_eaten": false,
    "ghosts_eaten": 0,
    "score_delta": 40,
    "died": false,
    "end_reason": "reached_decision_point"
  },
  "score_total": 2380,
  "lives_remaining": 2,
  "level": 1
}
```

`end_reason` ∈ `reached_decision_point`, `died`, `level_clear`, `game_over`,
`stuck`. `turn_accepted: false` means the chosen direction was never committed —
the agent asked for something the geometry refused. That is a real signal and
worth keeping rather than silently dropping.

`stuck` covers a watchdog: if no decision resolves within N frames, the game
is aborted and marked. It catches both bridge desyncs and genuine policy
deadlock.

### 7.3 Files

```
runs/2026-10-02T14-52-11/
├── config.json           # resolved config, MAME version, ROM hash, seed
├── game_001.jsonl     # one decision per line, header line first
├── game_002.jsonl
└── summary.json
```

`summary.json` carries, per game and aggregated: final score, score per life,
lives lost, levels reached, total decisions, frames survived, dots eaten,
`turn_accepted` rate, and score distribution across games. That is the
Phase 3 eval baseline, so it is written even if a run aborts partway.

---

## 8. Build order

Each step is independently verifiable. Nothing is built on an unvalidated
assumption.

1. ~~Install MAME.~~ 0.289 via Homebrew, `puckman` romset verified good.
2. ~~`bridge.lua` reads RAM and reports frames.~~ Done.
3. ~~**Validate the pause/resume handshake.**~~ Done for the transport: socket
   round-trips, `emu.pause`/`emu.unpause` drive the emulator, 200 clean
   exchanges, zero Lua errors. Verified against a foreign ROM set, so the
   Pac-Man-specific half — input bindings landing, RAM addresses moving — is
   still owed and arrives with step 4.
   A naive random walk (`pacman-agent play`) exists ahead of schedule as a
   stopgap: it picks a random direction every N frames rather than choosing among
   legal moves at intersections, because that needs steps 4 and 5. It confirms
   end-to-end control and produces decision records to shake out the format.
   Early evidence from it: `lives` reads exactly 3 at game start, and
   score0/score1 read as BCD `0570` after a run — so `0x4E14` and `0x4E80` look
   right, pending step 4.
4. ~~Confirm the RAM map.~~ Done, as `pacman-agent probe`. Verification is
   cross-run agreement over three independent runs with different seeds; see §5.1.
   `score` 0x4E80 (bcd-le), `lives` 0x4E00, `pac_y`/`pac_x` 0x4D08/0x4D09.
   **Still open:** dots and game mode - see §5.1 for why, and note that dots need
   the video-RAM tilemap rather than a work-RAM counter.
5. ~~`maze.py` + tests.~~ Done; see §5.2. The grid is generated from video RAM
   rather than hand-written, and checked against the live game at runtime. The
   `random-intersection` policy — the one this document specifies — landed
   with it and averages ~1940 points against the blind walk's ~713 over four
   seeds.
6. ~~`Recorder` and the real game state machine.~~ Done. Game mode is `0x4E00`
   (1 attract / 2 credit / 3 playing) and the real lives counter is `0x4E14` - see
   §5.4. Games now run coin-up to game over, death is a within-game event,
   and every decision carries the outcome of its movement.

   **This fixed the measurements, not just the features.** The policies written so
   far finish in three to five thousand frames and the old budget was 8000, so every
   previous run spent its second half recording decisions against the
   attract-mode demo. For `random-intersection` at seed 1337 that was 118 of 188 "decisions" - 63%
   - made against a demo no agent controls. Final scores were always right; the
   decision data was mostly fiction.

   Note the asymmetry, which is the real lesson: a *weak* agent ends early and the
   surplus budget becomes demo frames, while a *strong* one would have been cut off
   mid-game. A Pac-Man game lasts as long as the player keeps lives - a competent
   one runs to the level-256 kill screen - so three to five thousand frames is a
   fact about these policies, not about the game. The watchdog therefore detects a
   game that has stopped *progressing* (no score, death, level change or movement
   for a minute) rather than one that is merely long.
7. ~~`summary.json` and a short look at the numbers.~~ Done. Three policies play
   complete games, measured over four seeds each: `random-walk` ~845,
   `random-intersection` ~1,943, `dot-seeker` ~4,105. Each rung roughly doubles the
   one below, and `dot-seeker` is the first to clear a level.

   Phase 1 is complete. Ghosts have since been probed too (ARCHITECTURE §4.5), so
   `ghost-aware` exists and **every capability the `llm` policy needs is available**.

   One finding from that rung is worth carrying into Phase 2: `ghost-aware` scores
   no better than `dot-seeker` when asked only at decision points, and 15% better
   when asked every frame. A goal barely moves; a threat moves every frame. Since a
   local model cannot be asked 60 times a second, an LLM policy will be working with
   the sparse trigger - the one that was *not* enough for danger.

Phase 2 begins only after step 7 produces clean records.

---

## 9. Phase 2 seam

`env.py` exposes a deliberately small surface, which `RandomAgent` calls
directly and `LlmAgent` will wrap as LangChain tools over `ChatOllama`:

- `get_game_state()` → compact, token-efficient view (nearby maze, ghost
  distances and modes, dots, score, lives)
- `get_legal_moves()` → list of directions
- `move(direction)` → commit the decision

Both agents satisfy the same `Agent` protocol and are selected with `--agent`.
`qwen3-coder:30b` is the likely first model to try — small enough to respond
quickly, and the pause-based bridge means latency costs wall-clock time but
never correctness.

---

## 10. Open items

- **ROMs.** `pacman.zip` is user-supplied and gitignored. Not distributed here.
  The set must be `pacman` ("Pac-Man (Midway)") or `puckman` (the Namco
  original). Pac-Man-themed sets on other hardware will not work: `cmpacman`,
  for instance, is "Super Pacman + Cherry Master (Corsica)" on an IGS gambling
  board (`igs/goldstar.cpp`), with an unrelated memory map and no joystick.
  `--rom` accepts such a set deliberately, but only as a bridge smoke test.
- **MAME Lua API drift.** Resolved for 0.289 (see §4.3) and feature-detected
  rather than pinned, so a MAME upgrade degrades to a loud startup error or a
  `spin` fallback instead of silently misread memory. The hello packet records
  which variant bound; `config.json` records the MAME version per run.
- **Frame-skip value.** Unknown until step 3 measures round-trip cost. State on
  every frame at 60 Hz over loopback is probably fine; a `mode`-change trigger
  plus a modest skip is the starting point.
- **Ghost mode decoding.** `chase`/`scatter`/`frightened`/`eaten` live in RAM
  but the encoding needs the same probe treatment as everything else. Phase 1
  does not need it; Phase 2 does.

---

## 11. CLI

```
pacman-agent doctor                 # prerequisites
pacman-agent agents                 # the capability ladder
pacman-agent play --agent random-intersection --games 3 --seed 1337
pacman-agent probe --repeats 3      # identify RAM addresses by behaviour
pacman-agent handshake              # bridge smoke test
pacman-agent mock-handshake         # the same, with no emulator
pacman-agent clean --keep 5 --yes   # prune run directories
```


---

## 12. The agent boundary

The goal this section serves: **any agent, plugged in, speaking one protocol —
game state in, one of six instructions out.** The loop and the decoded view already
work; what follows is the plumbing still missing between here and there.

### 12.1 The contract

Six instructions, and no more:

| Instruction | Meaning |
|---|---|
| `UP` / `DOWN` / `LEFT` / `RIGHT` | hold that direction |
| `HOLD` | change nothing; keep travelling as before |
| `RELEASE` | let go of all inputs |

Today that is expressed as `decide(view) -> Direction | None`, where `None` means
hold and `Direction.NONE` means release. Two problems with it as a *protocol*:
the meaning of "hold" is encoded in the absence of a return value, which does not
survive serialisation to a wire or a text completion; and `Direction.NONE` has
never actually been returned by any policy, so the release path is untested.

So the contract becomes a single `Instruction` enum. The validation layer below
still accepts `None` and a bare `Direction` and coerces them, because a Python
policy should be allowed to be lazy — but the *protocol* is the enum.

### 12.2 What is missing

| # | Gap | Why it matters |
|---|---|---|
| A | Six instructions live in two type channels | A plugin contract should not encode meaning in "returned `None`" |
| B | No validation of agent output | Hand-written policies read `legal_moves` and are safe. A model will return a wall direction, or `"NORTH"`. Illegal-move *rate* is also a real quality metric |
| C | No error isolation — `decide()` is unguarded | A model-backed agent raises routinely: timeouts, resets, parse failures. One exception currently kills the game |
| D | No timing | Latency is the number that decides whether a model is usable at all |
| E | State is not serialisable (`frozenset`, no `to_dict`) | Any out-of-process agent needs a wire format; any model needs a text rendering |
| F | Factories take only a seed | A model-backed agent needs model name, temperature, timeout, prompt variant |
| G | `decide()` is called every frame — 8000 times for ~185 real decisions | Free in-process. But an expensive agent would have to implement decision-point detection *itself* purely to avoid being asked |
| H | Capability gating is only partly enforced | `dots` is genuinely gated by `requires`; `score`, `lives` and `position` are populated regardless, which makes the declaration a lie |
| I | ~~No eval harness~~ | **Done.** `pacman-agent eval` plays every policy over the same seed set in parallel processes, unthrottled, and reports bootstrap intervals, pairwise comparisons and the sample size the variance demands. Built because the top two policies differed by one point over ten games each, which no amount of eyeballing could resolve |
| J | Games are fake; outcomes unrecorded | §7's substrate. Without it there is nothing to measure against |

### 12.3 Order of work

**First, harden the boundary: A, B, C, D, G.** ~~Planned~~ — **done.** One coherent
change in the play loop and the agent base, because they all belong at the same
seam. An `AgentRunner` sits between the loop and the policy and owns:

- **coercion and validation** — `None`/`Direction`/`Instruction` all accepted; an
  illegal or unparseable reply is recorded as a violation rather than sent
- **a failure policy** — `hold`, `random-legal`, or `abort`, with a consecutive
  failure limit so a permanently broken agent ends the game instead of
  producing thousands of junk frames
- **timing** — per-decision latency, with percentiles in the summary
- **invocation triggers** — `every_frame` or `decision_point`

That last one carried most of the value. Arrival-and-blocked detection used to live
*inside* `random-intersection`, where it was three separate bugs (§5.3). As a
trigger it is a framework service every agent gets for free, and a plugged-in agent
implements only "state in, instruction out". `random-intersection` is now two
lines, and both tiers reproduced their previous scores exactly — 570/719 and
1530/188 — which is how the refactor was verified.

#### A lesson the refactor taught

Validation was initially written to **refuse** any movement into a wall. That is
wrong, and the way it was wrong is worth keeping: holding a direction into a wall is
legitimate play, because Pac-Man buffers the desired heading and commits the turn the
instant geometry allows. Pre-turning *is* holding into a wall.

Refusing it silently removed the technique from the `random-walk` baseline and improved its
score from 570 to 1120 — a control that got better because the harness started
playing for it. Wall moves are now **counted but passed through**, and only refused
when a spec sets `strict_moves`, which a policy that claims to read the maze opts
into. Tier 0's wall-move rate (35%) turns out to be a decent measure of how blind it
actually is.

**Then settle one question before E and F:** are agents always in-process Python,
or language-agnostic? If in-process, entry points plus a config mapping is enough
and `to_dict` is a convenience. If out-of-process, the instruction enum and the
serialised view *become* the contract rather than implementation details, and both
need versioning plus a second socket protocol. The answer changes how formal E has
to be, so it is not worth guessing.

**Then I and J**, which make the whole exercise measurable.

### 12.4 Deliberately not yet

- **A multi-game abstraction.** Nothing here is reusable until there is a second
  game, and guessing at the seam would shape it wrongly.
- **Plugin discovery.** Speculative until there is an agent written by someone
  other than this project.
