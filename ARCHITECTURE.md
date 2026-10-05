# Architecture

How this project drives MAME, how it knows where things are in Pac-Man's memory,
and how movement actually happens.

This describes the system **as built**. [DESIGN.md](DESIGN.md) covers why these
choices were made and what the alternatives were; [AGENT-LADDER.md](AGENT-LADDER.md)
covers the policies that sit on top.

---

## 1. The shape of it

Two processes, talking newline-delimited JSON over a loopback TCP socket.

```
┌───────────────────────────────────┐        ┌──────────────────────────────────┐
│ MAME (subprocess)                 │        │ Python                           │
│                                   │        │                                  │
│  puckman ROM                      │        │  BridgeServer   (listens)        │
│                                   │ state  │       │                          │
│  bridge.lua  ─ coroutine loop ────┼───────►│  GameView       (decode)         │
│    read RAM                       │        │       │                          │
│    apply input          ◄─────────┼────────┤  Agent.decide() (policy)         │
│    block without yielding         │ action │       │                          │
│                                   │        │  Recorder       (JSONL)          │
│  window: visible                  │        │                                  │
└───────────────────────────────────┘        └──────────────────────────────────┘
```

**Lua is the client, Python is the server.** MAME has to start second — its
autoboot script needs a socket already accepting — so Python listens first and
MAME connects back.

**The division of labour is strict.** Lua does I/O only: it reads raw bytes out of
RAM and writes raw values to input ports. Every interpretation — BCD decoding, tile
arithmetic, legality, policy — happens in Python. That is why a state packet
carries a `raw` dict of integers rather than a decoded score: keeping the decode on
the Python side means it can be fixed and unit-tested without touching the
emulator.

### Why a Lua bridge

MAME embeds a Lua engine, and `-autoboot_script` runs a script inside it with
access to the emulated machine. That script can open `socket.127.0.0.1:8900` as an
`emu.file`, which is the whole trick. The alternatives were worse: screen-scraping
plus synthetic keystrokes has no frame synchronisation and no ground-truth score;
the `gdbstub` debugger reads memory but injects input awkwardly. See DESIGN §2.1.

---

## 2. Startup sequence

```
1. pacman-agent resolves config          (MAME binary, ROM set, port)
2. BridgeServer.listen()                 ← must happen before MAME starts
3. MameProcess.start()                   spawns MAME with -autoboot_script
4. (~1s later) bridge.lua runs           -autoboot_delay 1
5.   feature-detects the Lua API         fails loudly on an unexpected MAME
6.   binds input ports by name           reports what it bound
7.   connects to the socket
8.   sends `hello`                       MAME version, mechanism, bindings
9. BridgeServer.accept() returns
10. the frame loop begins
```

The MAME command line:

```
mame puckman
  -rompath mame/roms
  -autoboot_script mame/bridge.lua
  -autoboot_delay 1
  -window -nomaximize            # or -video none with --headless
  -sound none                    # ten games of the siren is a lot
  -speed 1.0                     # --speed to fast-forward a batch
  -nvram_directory <run>/nvram   # redirected per run so high scores
  -cfg_directory   <run>/cfg     # and control remapping cannot leak
  -diff_directory  <run>/diff    # between runs
  -skip_gameinfo
```

Configuration reaches Lua through the **environment**, because `-autoboot_script`
takes no arguments: `PACMAN_BRIDGE_HOST`, `_PORT`, `_MECHANISM`, `_FRAME_SKIP`, and
`_WATCH` (the address list — see §4.4).

If `bridge.lua` never connects, the launcher kills MAME and prints the tail of
`runs/<id>/mame.log`, which is where Lua errors land.

---

## 3. The frame loop and blocking

This is the part that took three attempts, and the part most worth understanding.

### 3.1 The loop

`-autoboot_script` runs inside a **coroutine**, so it can yield with `emu.wait*`:

```lua
while not stopped do
  next_frame()                      -- emu.wait_next_frame(): one emulated frame
  frame_count = frame_count + 1
  if frame_count % FRAME_SKIP == 0 then
    send_state()                    -- read watched RAM, ship it
    await_action()                  -- block until Python answers
  end
  apply_inputs()                    -- in place for the frame about to run
end
```

### 3.2 Why blocking works without pausing

MAME is single-threaded. **While the coroutine runs without yielding, emulation
does not advance at all.** Measured on 0.289: a 250 ms non-yielding spin advanced
emulated time by `0.000000 s` and left work RAM bit-identical.

So a plain non-yielding read loop gives exactly what the design wanted from
`emu.pause()`, with nothing to go wrong. The only cost is window redraws, which
only matters once waits get long.

### 3.3 The trap worth knowing

The obvious design — pause inside `emu.add_machine_frame_notifier` and poll
elsewhere — is broken, and *looks like it works*. **The frame notifier keeps firing
while the machine is paused**: 120 UI updates while paused produced 120
notifications and zero change in work RAM. So pausing on every notification
re-pauses before the CPU can run. Emulation stops dead while the frame counter
races ahead at 60 Hz.

That produced a handshake reporting "900 exchanges, 899 frames advanced" with
Pac-Man's RAM frozen on its boot self-test pattern for the entire run. **Do not
trust a frame counter on its own** — it counts loop iterations. The RAM change
tallies in every report exist because they are what actually prove the emulator is
running.

### 3.4 Measured facts about MAME 0.289's Lua API

| Question | Answer |
|---|---|
| Does `emu.wait_next_frame()` advance emulation? | Yes — 60 calls = 0.99 s at 60 Hz |
| Does a non-yielding spin stall emulation? | Yes — 250 ms → `0.000000 s` elapsed |
| Does the frame notifier fire while paused? | **Yes** — and RAM stays frozen |
| Is `machine.paused` trustworthy? | **No** — read `false` during a pause that froze RAM |
| Pause / resume | `emu.pause()` / `emu.unpause()` — `machine:pause()` is nil |
| Machine object | `manager.machine` (userdata, not iterable) |
| CPU memory | `machine.devices[":maincpu"].spaces["program"]:read_u8()` |

Everything version-sensitive is feature-detected and reported in the `hello`
packet, so a MAME upgrade surfaces as a loud startup error rather than silently
misread memory. `emu.wait_next_frame()` is required; older builds are refused.

### 3.5 The three waiting mechanisms

`--mechanism` selects how `await_action` waits:

| Mechanism | Behaviour | Use |
|---|---|---|
| `block` (default) | Never yields. Emulation frozen. | Normal operation. Correct and simplest. |
| `pause` | As `block`, but after 100 ms also pauses and yields so the window keeps redrawing. | Phase 2, where LLM inference takes seconds. |
| `realtime` | Yields while waiting, so emulation keeps running. | Watching the game at true speed. |

`pause` engages only past the 100 ms threshold, which keeps it away from the
per-frame cycling that broke §3.3.

**Safety valve:** a non-yielding loop with a dead peer would wedge MAME into a
window the user cannot close, so `WAIT_TIMEOUT_S` (60 s) shuts the bridge down and
logs why.

---

## 4. How we know where things are

Nothing here came from a disassembly. Every address was identified by **behaviour**
and verified, because a plausible-looking wrong address is worse than no address.

### 4.1 Work RAM — `pacman-agent probe`

Pac-Man's work RAM is `0x4C00`–`0x4FFF` (1 KB). The probe drives the game through a
scripted pattern, samples all of it, and identifies bytes by how they move:

- **Coordinates** — hold LEFT, RIGHT, UP, DOWN in turn. A coordinate byte responds
  oppositely to an opposing input pair and barely moves under the perpendicular
  pair.
- **Score** — three consecutive bytes that are always valid BCD, start at zero,
  never decrease, and move only in multiples of 10 (every Pac-Man award is).
- **Lives** — reads exactly 3 at the start of play, never increases, stays small.

Verification is **cross-run agreement**: three independent sessions with different
seeds, and an address counts only if it qualifies in every one.

| Field | Address | Encoding | Status |
|---|---|---|---|
| `score` | `0x4E80` | 3-byte BCD, little-endian | chosen |
| `mode` | `0x4E00` | u8: 1 attract, 2 credit, 3 playing | **verified** |
| `lives` | `0x4E14` | u8, not monotone | **verified** |
| `pac_y` | `0x4D08` | u8 (pixels) | chosen |
| `pac_x` | `0x4D09` | u8 (pixels) | chosen |
| `level` | `0x4E13` | u8, **zero-based** | **verified** |

`verified` = uniquely identified. `chosen` = several addresses qualified in every
run and are indistinguishable in one-player play; `memory_map.py` records which was
picked, the rivals, and why. Pac-Man keeps three sign-inverted copies of its
position because the screen is rotated 90°; `0x4D08`/`0x4D09` is the pair using
conventional screen orientation.

Two methodological lessons are baked into the probe:

- **Never break a tie by address order.** An early version returned the
  lowest-addressed match and called it verified; two runs then disagreed about
  `lives` purely because of the tie-break.
- **A loose predicate finds nonsense.** "Monotone non-decreasing valid BCD" matched
  a triple reaching 65000, which a random walk cannot score.

### 4.2 Video RAM — the maze and the dots

Video RAM is `0x4000`–`0x43FF`. The playfield is 28 × 36 = 1008 tiles, which does
not divide 1 KB evenly, so the hardware splits it:

```
0x4000-0x403F    64 bytes   top/bottom screen rows
0x4040-0x43BF   896 bytes   the main field: 28 columns x 32 rows
0x43C0-0x43FF    64 bytes   score and credit text
```

The main field is **column-major** — consecutive addresses walk *down* a column, so
one tile sideways on screen moves the address by 32. That is the 90° hardware
rotation showing through; holding one direction produced dot-eaten addresses
exactly 32 bytes apart.

**Tile codes**, identified by census of a fresh maze rather than assumed:

| Code | Meaning | Count on a fresh maze |
|---|---|---|
| `0x10` | dot | exactly 240 |
| `0x14` | energizer | exactly 4 |
| `0x40` | open floor | 50 |
| `0xD0`–`0xFD` | wall glyphs and text | the rest |

The ghost-house interior is wall glyphs, which is correct — Pac-Man cannot enter it.

**The address mapping** was fitted from data, by correlating every dot that vanished
with Pac-Man's pixel position at that moment:

```
col  = pac_x // 8 - 2          row = pac_y // 8
addr = 0x4040 + col * 32 + row
```

34 of 34 in-play dot-eaten events matched with zero mismatches, and rendering the
field under it produces Pac-Man's maze with 240 dots and 4 energizers in the right
corners.

**Dots are read, not counted.** Eating a dot writes a blank tile over it, so there
is no dot counter in work RAM — the probe looked, found candidates, and correctly
rejected all of them when the score proved 47 dots eaten while the best candidate
read 35. Dot state comes from the tilemap.

### 4.2a Level, and why fruit is not an address

`level` could not be found by playing: verifying a level counter means *reaching*
level 2, and a random policy never eats 240 dots. The way in is the
**`Rack Test (Cheat)`** input on `:IN0`, which completes each level instantly.

Across 19 advances, `0x4E13` rose 0 → 18 strictly monotonically **while `lives`
stayed at 3 and `score` stayed at 0**. Those two controls are what make it
evidence: without them, "levels advanced" is indistinguishable from "Pac-Man sat
still, died three times, and the attract demo restarted" — which is exactly what an
un-applied cheat looks like, and exactly what happened on the first attempt.

**Fruit has no address.** Pac-Man derives the bonus item from the level through a
ROM table and draws it directly, so `GameView.fruit` is computed, not read. The
bottom-row fruit indicator *is* in video RAM (`0x4000`–`0x4011`), but it accumulates
the fruit reached so far as a shifting row of icons, so reading "the current fruit"
out of it would be far more fragile than a lookup. What that indicator did provide
is corroboration: twelve of its bytes change only at one-based levels 3, 5, 7, 9, 11
and 13 — exactly the canonical fruit boundaries. The names and point values in
`game/fruit.py` are published behaviour and are labelled as not measured here.

#### Inputs must be re-applied every frame

Setting an `ioport` field once and then waiting is **unreliable** — it silently
failed three times during this probe, each time looking like "the cheat does not
work" or "the game did not start". `bridge.lua` has always re-applied inputs every
frame in `apply_inputs()`, which is why the bridge never hit this. Any probe or
tool that pokes inputs directly must do the same.

### 4.3 The maze grid

The 28 × 32 wall grid is **frozen as a constant** because Pac-Man's maze is
identical on every level — but it is *generated* from a live video RAM dump, not
hand-written. Validated at generation and re-asserted by the tests:

- 294 walkable tiles, 240 dots, 4 energizers at symmetric corners
- every walkable tile reachable from every other — zero orphans
- 66 decision points

`maze.verify_against_vram()` re-checks the constant against the running game once
per run, so a MAME upgrade or a different romset raises `MazeMismatch` rather than
producing a policy that walks into walls.

### 4.4 One source of truth

`game/memory_map.py` owns the address list. It is passed to Lua as
`PACMAN_BRIDGE_WATCH` (`name:hexaddr,...`), so `bridge.lua` does not duplicate it
and a corrected address changes in one place. The Lua defaults match, for standalone
use.

### 4.4a A wrong answer that survived three agreeing runs

`0x4E00` was recorded as **`lives`** for two build steps. It is the **game mode**.

The predicate that found it — "reads exactly 3 at game start, never increases,
stays small" — is also satisfied by a mode byte whose *playing* state happens to be
3, because the game leaves `playing` (3) for `attract` (1) at the end of every run.
Three independent probe runs agreed on it. That felt like verification and was not:

> **Cross-run agreement protects against noise, not against a predicate that is
> systematically wrong.** The confounder was present in every run.

Two things would have caught it sooner. Watching a *death* specifically — the real
counter steps 3 → 2 → 1 → 0 while `0x4E00` jumps 3 → 1, skipping 2 entirely. And
*using* the value rather than correlating with it: the test that settled it was
driving coin-up and start off the byte with no frame delays at all, which a
merely-correlated byte could not do.

The real lives counter is `0x4E14`, the one address in work RAM that decrements
*repeatedly* inside a single playing stretch. `probe.py`'s predicate now requires
several decrements of one, which is what separates a life counter from a mode byte.

**Lives are not monotone and not always 3.** The starting count is the `:DSW1 Lives`
switch, and Pac-Man awards a bonus life at the `:DSW1 Bonus Life` threshold, so the
counter can go *up*. Nothing downstream may assume otherwise.

### 4.5 Ghosts, and attributing deaths

The actor table runs from `0x4D00`, two bytes per actor as (y, x), with Pac-Man last
at `0x4D08/09`. The four before him are the ghosts:

| address | identity | evidence |
|---|---|---|
| `0x4D00/01` | **Blinky** | the only ghost that starts outside the house, at (14, 12) |
| `0x4D02/03` | Pinky | starts inside at (14, 15); 25% of frames in the house |
| `0x4D04/05` | Inky | starts inside at (16, 15); 36% in the house |
| `0x4D06/07` | Clyde | starts inside at (12, 15); 57% in the house |

Three independent lines agree: starting positions, time-in-house matching release
order, and death attribution. *Blinky is measured* — it is the one outside. The other
three names follow canonical release order rather than direct measurement, and that
caveat is kept visible in `game/ghosts.py`.

**Frightened** is read from the sprite colour bytes `0x4FF5/7/9/B`, which move
together to `0x11` (blue) and alternate with `0x12` (the white flash as the timer
expires). Measured on level 1, a window runs ~470 frames (7.9 s) with the flash
beginning ~294 frames in, so there is about 3 s of warning. The flash *oscillates*,
so a policy wanting "the window is nearly over" must latch it rather than read it
per frame. It is exposed as a single global flag, because an energizer frightens all
four at once. Per-ghost edibility is *not* resolved: a ghost Pac-Man eats returns
dangerous while the flag still reads frightened, and one sprite slot shows a colour
belonging to no ghost for about a third of a game — unexplained, so not claimed.

#### The death animation hides the killer

`lives` decrements about **160 frames** after the collision, and by then the ghosts
have been reset to the house. Reading ghost positions at the death signal therefore
finds nothing, which is exactly what the first attempt found. The killer has to be
identified at the *collision* and remembered until the death resolves.

Three details were each worth a bug:

- **Adjacency, not equality.** Two actors closing at a pixel or two per frame can
  swap tiles between samples without ever sharing one.
- **Adjacency through the maze, not Manhattan distance.** The tunnels wrap, so a
  ghost one step away across the wrap is 27 columns away arithmetically.
- **A ghost in the house still counts.** The house is wall in the maze grid, so such
  a ghost has `on_playfield` False — and can still kill Pac-Man in the corridor
  above it. Filtering those out lost one death in three.

Attribution carries a certainty: `threat` when a ghost that could kill was beside
Pac-Man, `uncertain` when only a nominally-edible one was — the global-frightened
case above. Deaths with no ghost nearby at all are counted in
`unattributed_deaths` rather than hidden; it currently runs about one in nine.

### 4.6 What we still don't know

**Ghost targeting.** Each ghost has its own rule for choosing a direction, and none
of them is decoded. Positions are enough for a policy to avoid danger; predicting
where a ghost will *go* would need them.

**Chase/scatter phases.** Ghosts alternate between pursuing and retreating on a
level-dependent schedule. Not probed.

---

### 4.6 Where the ghosts actually go

Ghost positions arrive in every 60 Hz state packet, and for most of this project
nothing wrote them down - the decision records carry Pac-Man's tile and nothing
about the ghosts, so 101 recorded games held zero ghost tracks.
`tools/capture_ghost_traces.py` fixes that by hooking `view_of`, which runs once per
frame, rather than the agent, which is only asked at junctions and would miss most
of the movement. A hundred `ghost-aware` games unthrottled took **91 seconds** and
produced **108,662 samples**; `tools/analyse_ghost_traces.py` aggregates them into
`samples/ghost-occupancy.json`.

**There is strong spatial structure, and it is strongest early.** Fraction of
samples with at least one live ghost in each quadrant (raw 28x32 coordinates):

| phase (dots left) | top-left | top-right | bottom-left | bottom-right |
|---|---|---|---|---|
| early (>180) | 34% | **94%** | **3%** | 13% |
| mid (90-180) | 45% | 78% | 15% | 22% |
| late (<90) | 46% | 65% | 23% | 29% |

Per ghost in the early phase, blinky sits in the top-right 78% of the time and in
the bottom-left **0%**; pinky is 80% top-right. The spread (max share minus min)
runs 78% early and decays to 33% late, so whatever a plan wants to exploit, it
should exploit in the opening.

**Two ghosts are usually not even out.** Fraction of samples in the house or off
field: blinky 16%, pinky 32%, inky 50%, **clyde 74%**. For much of a game there are
effectively two active ghosts, which makes the early board safer than it looks.

#### The occupancy is conditional on the driver, not a property of the game

Ghosts partly respond to where Pac-Man is, so numbers measured from one policy's
games describe *that policy's* world. Conditioning blinky's quadrant on Pac-Man's
shows how much:

| Pac-Man in | blinky top-l | top-r | bot-l | bot-r |
|---|---|---|---|---|
| top-left | 51% | 40% | 4% | 4% |
| top-right | 27% | 65% | 3% | 5% |
| **bottom-left** | 39% | 37% | **20%** | 4% |
| bottom-right | 17% | 72% | 3% | 8% |

So "the bottom-left is empty" is partly *because nobody goes there*: committing to
it raises blinky's presence from 3-4% to 20%. The asymmetry is still real - even
then he is there only a fifth of the time and more often top-right - but a policy
cannot treat 3% as the figure it will face once it acts on it. The honest form of
the prior is conditional: **3% now, historically ~20% once you commit.**

#### What it says about the agents we have

`ghost-aware`, at a mean of 4,083 over these hundred games, spends its early game
**58% in the bottom-right and 14% in the bottom-left** - the one quadrant that is
97% clear. The project's strongest policy is ignoring free dots, which is the first
concrete evidence that a forward-looking plan has something to win.

## 5. How often we check

The loop is lockstep: the emulator advances only when Python has answered, so
nothing races and there is no polling.

| What | Cadence | Why |
|---|---|---|
| State exchange | every frame (`frame_skip` = 1), 60 Hz | Cheap over loopback, and the policy needs to see tile transitions |
| `Agent.decide` | every frame | Returns `None` to hold the current direction; cadence lives in the policy |
| Tilemap sample (dots) | every 30 frames, and only for policies declaring `dots` | Costs a round trip for 896 bytes |
| Maze verification | once per run | A constant only needs checking against reality once |
| Probe sampling | every 4 frames | Pac-Man moves ~0.8 px/frame, so ~3 px per sample |

### Latency is part of the policy

`bridge.lua` can wait three ways, and the choice decides whether a slow agent is
penalised. `block` and `pause` freeze emulation while Python thinks - measured, a 250 ms
non-yielding spin advances emulated time by 0.000000 s - so wall-clock and emulated time
decouple entirely and a slow policy never walks into a ghost while deciding.

**`realtime` is the default, and it does not do that.** Emulation keeps advancing, so a
decision that takes too long arrives too late: Pac-Man continues in the direction he is
already holding and may coast past the junction being decided, and the ghosts keep
moving. Pac-Man covers ~0.101 tiles/frame, so one tile is ~10 frames (165 ms) and a
50 ms decision slips ~0.3 tiles.

This is deliberate. Lockstep measures a policy with latency removed, which flatters a
slow one; real play does not wait. The cost is that two properties are gone - games are
no longer reproducible from a seed, and emulated time no longer runs faster than wall
clock - so measurement is slower and noisier. See AGENT-LADDER.md section 9.2.

**Keep `--speed 1.0` under `realtime`.** Unthrottled emulation reaches ~1,285 fps here,
which would make a 50 ms decision cost 64 emulated frames rather than 3 - a penalty
twenty times harsher than real play, and one that varies with host load. **`--speed 0`
means unthrottled** and is only coherent in lockstep, where emulated time does not pass
during a decision at all; there it takes a game from 13 s to 4 s with an identical
result.

---

## 6. Movement

### 6.1 Injecting input

Lua sets `ioport` field values directly rather than synthesising key events, so no
window focus is needed and it works with the window visible:

```lua
machine.ioport.ports[tag].fields["P1 Left"]:set_value(1)
```

Field names are resolved by searching every port at startup against a candidate
list, and the result is reported in `hello` — so a missing binding shows up
immediately rather than as a Pac-Man that mysteriously will not turn.

| Logical | Bound on puckman |
|---|---|
| UP / DOWN / LEFT / RIGHT | `P1 Up` / `P1 Down` / `P1 Left` / `P1 Right` |
| COIN | `Coin 1` |
| START | `1 Player Start` |

**Directions are held; coin and start are pulsed** (3 frames). The hardware
edge-triggers the latter, so holding one reads as a stuck switch. Between exchanges
Lua keeps holding the last direction, which is why a `noop` is genuinely a no-op
rather than a release.

### 6.2 Pac-Man buffers the turn

Pac-Man does not turn on command. He **buffers the desired heading and commits the
turn when tile geometry allows**. Two consequences:

- Holding a direction into a wall is harmless, and is in fact how pre-turning works.
  A policy can choose a direction slightly early and the hardware applies it at the
  right moment — nothing needs to be frame-perfect.
- An impossible direction is simply ignored. That is why `random-walk`
  produces real movement despite knowing nothing about walls.

### 6.3 The inverted horizontal axis

`maze.STEPS` records what pressing each direction does to `(col, row)`. **The
horizontal entries are inverted from what their names suggest:**

| Press | `(dcol, drow)` | Measured |
|---|---|---|
| `LEFT` | `(+1, 0)` | d_col `+0.047` |
| `RIGHT` | `(-1, 0)` | d_col `-0.101` |
| `UP` | `(0, -1)` | d_row `-0.107` |
| `DOWN` | `(0, +1)` | UP's opposite |

Pac-Man's monitor is rotated 90° in hardware and MAME's ioport names are hardware
labels, so "P1 Left" does not mean "towards lower video RAM columns".

**This is not cosmetic.** With the intuitive signs, `legal_moves` reports a wall as
open, Pac-Man stalls against it, and because a stalled Pac-Man never reaches a new
tile a decision-point policy has nothing further to say — he stands there until a
ghost arrives. It showed up as 1800-frame gaps between decisions and a score of 170;
fixing the axis took the same seed to 1530. There is a test pinning it.

The column axis stays aligned with the video RAM column index rather than the screen,
so `vram.address_of` stays a straight index calculation and `verify_against_vram`
stays a direct comparison. Policies never need to know which way is visually left;
they choose among legal moves.

### 6.4 Tiles, pixels and speed

A tile is 8 px. Pac-Man covers roughly 0.8 px per frame, so **~10 frames per tile**
— which is why `random-walk` re-rolls every 10 frames, approximating one decision
per tile.

`tile_of_pixel` returns `None` rather than a clamped guess when the position is off
the playfield. Position reads 0 during the boot self-test, death and level
transitions, and a policy acting on tile `(-2, 0)` would be acting on noise. The
`on field` line in every game report exists to make this visible: a low
percentage after play starts means the position decode is wrong, which would
otherwise look like a policy that rarely decides.

### 6.5 Decision points

A tile is a decision point when it is a **junction** (more than two ways out), a
**corner** (exactly two ways out that are not opposite, so carrying straight on is
impossible), or a **dead end** (one way out). That gives 66.

Dead ends matter: Pac-Man's two ghost-house alcoves at `(10, 18)` and `(17, 18)` are
single-tile pockets, and a policy never consulted there holds its direction into the
wall.

"Opposite" is compared on *directions*, not coordinates. Across the tunnel wrap,
leaving column 0 lands on column 27, so a coordinate test reads the two tunnel
mouths as corners and over-counts by two.

The side tunnels on row 15 **wrap** left↔right. Every neighbour lookup honours it, so
no policy special-cases it.

---

## 7. One frame, end to end

```
 1. Lua   emu.wait_next_frame()                 one emulated frame elapses
 2. Lua   read the PACMAN_BRIDGE_WATCH bytes
 3. Lua   send {"type":"state","frame":N,"raw":{...},"held_dir":"LEFT"}
 4. Lua   block without yielding                emulation frozen here
 5. Py    BridgeServer.recv_state()
 6. Py    [every 30 frames, if the policy needs dots]
             send read_range(0x4040, 0x43BF) → recv_peek → dots set
 7. Py    view_of(state) → GameView             pixels → tile, BCD → score,
                                                tile → decision point, legal moves
 8. Py    AgentRunner.step(view)                trigger? → Agent.decide(view)
                                                coerce, validate, time, handle failure
                                                → one of six Instructions
 9. Py    send {"type":"action","dir":"UP"}     or a noop for HOLD
10. Py    append a decision record to game_NNN.jsonl   (if a direction was chosen)
11. Lua   parse, set held_dir, unblock
12. Lua   apply_inputs()                        in place for the next frame
```

---

## 8. Failure modes and safety valves

| Guard | Protects against |
|---|---|
| Feature detection + loud startup error | A MAME upgrade silently misreading memory |
| `hello` reports every input binding | A Pac-Man that mysteriously will not turn |
| RAM change tallies in every report | A frozen emulator masquerading as a passing run |
| `WAIT_TIMEOUT_S` (60 s) | A non-yielding loop wedging MAME unkillably |
| `maze.verify_against_vram()` | A frozen grid drifting from the live game |
| `tile_of_pixel` returns `None` off-field | Policies acting on position noise |
| `score` returns `None` on non-BCD bytes | A mangled score indistinguishable from a real one |
| Capability gating | An agent reading an unverified address and playing badly invisibly |
| Per-run `nvram`/`cfg`/`diff` directories | High scores and remapping leaking between runs |
| Lua log packets surfaced in reports | A Lua-side shutdown appearing only as "connection closed" |

---

## 9. File map

```
mame/bridge.lua                  the MAME half: coroutine loop, RAM reads, input
src/agentic_pac_man/
  config.py                      paths, ports, MAME and ROM discovery
  cli.py                         pacman-agent
  play.py                        the play loop
  recording.py                   decision records with retroactive outcomes
  deaths.py                      per-ghost death tally and maze heatmap
  evaluate.py                    parallel multi-game comparison with intervals
  probe.py                       RAM address identification (step 4)
  runs.py                        run-directory naming, discovery and pruning
  mame/
    protocol.py                  newline-JSON wire format
    bridge.py                    one-client TCP server (Python listens)
    launcher.py                  MAME subprocess + prerequisite checks
    handshake.py                 the bridge smoke test and its report
    mock.py                      fake bridge.lua, for testing without MAME
  game/
    memory_map.py                verified RAM addresses + decoders
    game.py                   the game state machine (coin -> game over)
    vram.py                      video RAM layout, tile codes, dot reading
    maze.py                      frozen maze grid + geometry
    pathing.py                   multi-source BFS: distance to the nearest dot
    ghosts.py                    ghost positions, frightened state, death timing
    machine.py                   the game state machine (coin -> game over)
    state.py                     GameView: the decoded view policies see
  agents/
    base.py                      Instruction, Trigger, Capability, AgentSpec
    runner.py                    the agent boundary: triggers, validation, timing
    wire.py                      the out-of-process agent protocol
    external.py                  adapter making a remote agent look like a policy
    ...                          see AGENT-LADDER.md
examples/                        reference external agents (Python, Node)
tests/                           404 tests, no emulator required
```

Nothing in `game/` or `agents/` imports from `mame/`. Those layers are testable
without an emulator, which is where most of the test value lives.
