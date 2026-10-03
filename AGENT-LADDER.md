# The agent ladder

Policies in this project differ mostly in **how much they can see**. The ladder runs
from an agent that knows nothing about the game to one that reasons about the whole
board, and each rung is a deliberate comparison against the one below it.

For how the emulator is driven and where the game state comes from, see
[ARCHITECTURE.md](ARCHITECTURE.md).

---

## 1. Capabilities

A capability is a fact about the game that has to be established before a policy
depending on it can work. Each agent declares what it requires, and the runtime
**refuses to launch one whose requirements are unmet**, naming the missing piece and
the build step that supplies it.

That beats the alternative, which is an agent silently reading an unverified address
and playing badly for reasons nobody can see.

| Capability | What it is | Status |
|---|---|---|
| `position` | Pac-Man's pixel position, and the tile it falls in | ✅ step 4 |
| `score` | Score and lives, decoded from verified addresses | ✅ step 4 |
| `maze` | The static wall grid, decision points, legal moves | ✅ step 5 |
| `dots` | Which tiles still hold dots, read from the video-RAM tilemap | ✅ step 5 |
| `level` | One-based level, and the fruit derived from it | ✅ verified |
| `mode` | Game state: attract / ready / playing / dying / game over | ❌ step 6 |
| `ghosts` | Ghost positions and chase/scatter/frightened modes | ❌ Phase 2 |

```bash
uv run pacman-agent agents    # the live version of this table
```

`AVAILABLE` and `BLOCKED_BY` in `agents/base.py` are the source of truth; flipping a
capability on is how a build step unlocks the policies waiting for it.

---

## 2. The protocol

**Game state in, one of six instructions out.** That is the whole contract.

```python
class Agent(Protocol):
    name: str
    def decide(self, view: GameView) -> Instruction: ...
```

| Instruction | Meaning |
|---|---|
| `UP` `DOWN` `LEFT` `RIGHT` | hold that direction |
| `HOLD` | change nothing; keep travelling as before |
| `RELEASE` | let go of all inputs |

`HOLD` is a named member rather than a returned `None` because the contract has to
survive serialisation — to a socket, or to a model's text completion. A bare
`Direction` or `None` is still accepted and coerced, since a Python policy is allowed
to be lazy, but the protocol is the enum.

### What a policy does *not* have to do

An `AgentRunner` sits between the play loop and the policy and owns everything that
should not be every agent's problem:

| The runner handles | So a policy never has to |
|---|---|
| **When to ask** — `Trigger.EVERY_FRAME` or `DECISION_POINT` | implement arrival detection just to avoid being asked 8000 times |
| **Coercion** — `None`, `Direction`, `Instruction`, or an exact string | normalise its own output |
| **Validation** — unparseable replies, wrong types, wall moves | check its own legality |
| **Failures** — exceptions caught, `hold` / `random-legal` / `abort`, with a consecutive-failure limit | survive its own timeouts |
| **Timing** — per-call latency, percentiles in the summary | instrument itself |

`Trigger.DECISION_POINT` is the one that matters most. It fires on **arrival** at a
junction, corner or dead end, and whenever the **held heading is blocked**. That logic
was three separate bugs when it lived inside `random-intersection` (see §5); as a
trigger it is written once and every agent inherits it — including a model-backed one,
which gets asked ~185 times per run instead of 8000.

### Wall moves are counted, not refused

Holding a direction into a wall is **legitimate play**: Pac-Man buffers the desired
heading and commits the turn the instant geometry allows, so pre-turning into a wall
is how a corner gets taken cleanly. The runner therefore counts wall moves but passes
them through.

Refusing them by default was a mistake worth recording: it silently removed
pre-turning from the `random-walk` baseline and *improved* its score from 570 to 1120, which
is the opposite of what a control should do.

A policy that claims to read the maze can set `strict_moves=True` and have the runner
correct it instead — for such an agent, choosing a wall at a junction is a genuine
misread. `random-intersection` opts in; `random-walk` does not, and its wall-move rate (249 of 719 moves,
35%) is a useful measure of exactly how blind it is.

### What a policy is given

Agents never see the raw state packet — that is named bytes. They get a `GameView`:

| Field | |
|---|---|
| `frame` | emulated frame number |
| `heading` | the direction currently held |
| `pixel`, `tile` | position; `tile` is `None` when off the playfield |
| `in_play` | whether position means anything this frame |
| `at_decision_point` | junction, corner or dead end |
| `legal_moves` | open directions, reversal excluded unless forced |
| `open_directions` | every non-wall direction, reversal included |
| `score`, `lives` | decoded, or `None` if the bytes are not yet valid |
| `level` | one-based; drives ghost speed and frightened duration |
| `fruit` | the level's bonus item (name, points), derived from `level` not read |
| `dots`, `energizers`, `dots_left` | remaining, or `None` if not sampled this frame |
| `raw` | escape hatch for anything not decoded yet |

`legal_moves` excludes a straight reversal, because reversing undoes the previous
decision and leaves a policy oscillating — unless reversing is the only way out, which
happens in the two dead ends, where refusing it would wedge Pac-Man against a wall.

---

## 3. The ladder

```
agent                   status       asked           requires
random-walk             ready        every_frame     nothing
random-intersection     ready        decision_point  maze, position
dot-seeker              ready        decision_point  dots, maze, position
ghost-aware             ready        every_frame     dots, ghosts, maze, position
ghost-aware-frightened  ready        every_frame     dots, ghosts, maze, position
llm                     unavailable  decision_point  dots, ghosts, maze, mode, position, score
```

Planned policies are registered too, with `planned=True` and no factory, so the
intended ladder is visible in `pacman-agent agents` rather than living only in a
design document — and each build step has a concrete definition of done.

### Results

Four seeds each, complete games, coin-up to game over:

| | `random-walk` | `random-intersection` | `dot-seeker` | `ghost-aware` | `+frightened` |
|---|---|---|---|---|---|
| Sees | nothing | the maze | + the dots | + the ghosts | + the flash |
| Asked | every frame | at junctions | at junctions | every frame | every frame |
| Mean score | 845 | 1,943 | 3,860 | **3,977** | **3,976** |
| Games measured | 4 | 4 | 5 | 10 | 10 |

The first three rungs each roughly double the one below. **The last two are
indistinguishable** — 3,977 against 3,976 over ten games each, a one-point
difference. See §8.

Knowing the maze stops moves being wasted; having a goal stops the walk being a
walk; knowing the ghosts helps only once the policy is asked often enough to react.
Beyond that, the measurement runs out before the ladder does.

`dot-seeker` is the only policy to have cleared a level more than once, which is
worth noting against its lower mean: it is bimodal, scoring either ~2,800 or ~5,470
depending on whether it survives level 1. Two of its games scored identically,
because a greedy policy is close to deterministic — its seed mostly breaks ties, and
the remaining variance comes from the ghosts rather than the agent.

---

## 4. `random-walk`

Uniform random direction, re-rolled every 10 frames, avoiding immediate reversals.
**Sees nothing at all** — no walls, dots or ghosts.

It still produces real movement, because Pac-Man buffers the desired heading and
commits a turn only when geometry allows, so an impossible direction is simply
ignored. But it has no idea where anything is, and will hold a direction into a corner
until a ghost arrives.

`avoid_reversal` is the one piece of structure worth keeping without maze knowledge:
reversing immediately undoes the previous decision, so a pure uniform walk spends most
of its time oscillating in place rather than covering the maze.

**Why it exists.** It is the control. `random-intersection`'s score only means something against a
baseline, and this is the cheapest honest one. It also shook out the decision-record
format and proved end-to-end control before the maze existed.

Its records are not useful as training data — a blind re-roll is not a decision.

---

## 5. `random-intersection`

The policy [DESIGN.md](DESIGN.md) specifies: at genuine decision points, choose
uniformly among legal moves. The first rung that knows the maze exists. Still blind to
dots and ghosts — it is a baseline, not an attempt to play well — but every move is a
real choice between real options, which makes its records meaningful as eval data.

The policy itself is now two lines — pick uniformly from `view.legal_moves` — because
the hard part was never the choice. It was deciding **when** to decide, and that is
three rules, each of which was a bug first, now living in the runner where every agent
gets them:

**Decide once per *arrival*, not once per tile.** Pac-Man sits on a decision tile for
several consecutive frames, so answering every frame would log a dozen decisions for
one junction. But the guard has to compare against the **previous frame's** tile, not
"the last tile we decided on" — the latter silently suppresses every *return* visit,
and Pac-Man revisits junctions constantly. Reversing out of a dead end brings him
straight back to the one he just left.

**Never decide off the playfield.** During the boot self-test, death and level
transitions, position reads 0 and there is no meaningful tile. Acting on it is acting
on noise, and leaving the field has to reset arrival tracking so the first decision
after respawning is not suppressed.

**Speak up when the held direction is blocked.** Pac-Man can leave a junction on a
heading that later runs into a wall, stop dead on a corridor tile, and wait there for
a policy that only speaks at junctions. Without this, one run showed 1806-frame gaps
between decisions.

---

## 6. `dot-seeker`

The first policy with an **objective** rather than a distribution. `random-walk`
samples uniformly; `random-intersection` samples uniformly among legal moves; this
one actually wants something.

### How it chooses

At each decision point it scores every legal move by how far the resulting tile is
from the nearest remaining dot, and takes the smallest. The distances come from a
single **multi-source breadth-first search** seeded with every dot at once
(`game/pathing.py`), so a choice is four dictionary lookups rather than four
searches. The field is rebuilt only when the dot set changes — and since dots only
ever disappear, that is a few dozen rebuilds a game rather than one per decision.

Scoring the *destination* tile rather than pathing from Pac-Man is what keeps the
choice legal for free: reversal is already excluded from `legal_moves` unless it is
the only way out, so whatever it picks is a move the maze permits. Ties break
randomly from the seeded RNG, so the policy has no directional bias and runs stay
reproducible.

Energizers count as targets. They are edible and worth more than a dot, and without
ghost awareness there is nothing else to say about them — deciding when an energizer
is worth a detour requires knowing where the ghosts are.

### What it still cannot do

**Ghosts.** It will path straight through Blinky to reach a dot two tiles beyond him.
That is deliberate: keeping "having a goal" and "avoiding danger" on separate rungs
is what makes the contribution of each measurable.

It also reports `blind_decisions` — choices made before the tilemap had been sampled,
which fall back to a random legal move. A high count means the sampling cadence is
too slow for the policy, not that the policy is bad.

---

## 7. `ghost-aware`

Keeps the greedy dot objective and adds two things: a **danger penalty** on moves
near a ghost that can kill, and an **appetite** - while the ghosts are frightened it
chases the nearest one instead of avoiding it, because a ghost is worth 200–1600
points against a dot's 10. Both are distance fields, so a decision stays a handful
of lookups.

### The trigger mattered more than the policy

This is the first policy to declare `every_frame`, and that was measured rather than
assumed:

| asked | mean over 5 games |
|---|---|
| at decision points | 4,058 — indistinguishable from `dot-seeker`'s 3,860 |
| **every frame** | **4,688**, best 7,140 |

The principle generalises: **a goal barely moves, a threat moves every frame.** A dot
stays where it is, so the sparse trigger costs `dot-seeker` nothing. Danger sampled
two or three times a second is too coarse to act on. What a policy reasons about
should determine how often it is asked.

The cost is visible in the records — re-deciding mid-corridor means about one request
in ten is refused by the hardware, so `turn_accepted` falls from 100% to ~92%. That
is the price of reacting, not a defect.

### What it still does not do

Note that it does **not** die less: still three deaths in every game. The gain is
that it eats more before dying, not that it survives longer.

**Energizer timing.** A good player saves an energizer until ghosts converge, then
eats it. Here energizers are just dots worth more, so the policy sometimes spends
one while perfectly safe. Doing better needs to reason about where ghosts *will* be.

**Ghost personalities.** Blinky chases, Pinky aims ahead, Inky is erratic, Clyde
gives up at close range. All four are treated identically: their positions and
release order are known, their targeting rules are not decoded, and guessing them
would be guessing.

---

## 8. `ghost-aware-frightened`

`ghost-aware` treats the whole frightened window as open season. It is not: the
window ends, and a ghost that un-freezes beside Pac-Man kills him. Pac-Man warns you
— the ghosts flash white for the last stretch — so this rung commits early and
disengages late.

Measured on level 1: a frightened window runs **~470 frames (7.9 s)** and the flash
begins **~294 frames in**, leaving roughly **3 seconds** of warning. That is a long
time at Pac-Man's speed, which is what makes it a strategy rather than a reflex.

The whole change is two overridden judgements, with all the plumbing inherited:

- `_should_chase` becomes "frightened **and not yet flashing**"
- `_killers` adds the flashing ghosts, so the inherited danger gradient pushes
  Pac-Man away from them exactly as it does from a normal ghost

**The flash has to be latched.** `view.frightened_flashing` is instantaneous and the
colour oscillates blue/white roughly every 14 frames, so reading it directly makes
the policy flip between chasing and fleeing several times a second. Once a flash is
seen the agent stays disengaged until the window ends — which also handles the good
case where Pac-Man eats all four and the window ends early without ever flashing.

### It does not score better, and that is the finding

| | mean | median | sd | range |
|---|---|---|---|---|
| `ghost-aware` | 3,977 | 4,015 | 1,561 | 1,640–7,140 |
| `ghost-aware-frightened` | 3,976 | 3,680 | 1,385 | 2,360–7,490 |

Ten games each. **A one-point difference.** The behaviour change is real — its own
counters confirm it disengages, and the tests pin the latch — but the score effect
is not detectable.

Three plausible reasons, none of them tested: being caught by an un-freezing ghost
may simply be rare; disengaging forgoes ghost kills worth 200–1,600 each, offsetting
any safety gained; and score variance is dominated by whether level 1 gets cleared,
which swamps a tactical difference.

The useful conclusion is about method rather than policy. With a pooled sd of ~1,476,
resolving even a 10% effect would take roughly **220 games per agent**. Comparing
policies by eye at n=10 cannot answer this question, and no further rung will change
that. What the project needs next is the eval harness in DESIGN §12.2 item I, not
another agent.

---

## 9. Planned rungs

### `llm`

*Requires everything, including `mode`.* A LangChain agent over a local Ollama model,
given a compact board view and the legal moves, asked for a direction.

The emulator work already makes this viable: because emulation is frozen while Python
thinks, a multi-second inference costs wall-clock time but never game state. The
`pause` mechanism exists specifically so the window keeps redrawing during those waits.

`qwen3-coder:30b` is the likely first model — small enough to answer quickly. The seam
is a small tool surface over `GameView`: `get_game_state()`, `get_legal_moves()`,
`move(direction)`.

---

## 10. Out-of-process agents

**Agents are language-agnostic.** The protocol leaves the process: newline-delimited
JSON over a TCP socket, mirroring the MAME bridge so the codebase has one pattern
for "another process drives part of the loop".

```bash
# the host spawns it, and tells it where to connect via the environment
uv run pacman-agent play --agent-cmd "python3 examples/random_agent.py"
uv run pacman-agent play --agent-cmd "node examples/random_agent.js"

# or wait for something already running, possibly on another machine
uv run pacman-agent play --agent-addr 127.0.0.1:8901
```

Both examples in `examples/` are the `random-intersection` policy reimplemented externally. The
Python one, given the same seed, produces **byte-identical results to the built-in**
— 188 decisions, 1530 points — which is how the wire path was verified. The Node one
scores differently only because `Math.random` is unseeded.

### A session

```
agent → host   {"type":"hello","protocol":1,"name":"my-llm",
                "trigger":"decision_point","requires":["position","maze"],
                "strict_moves":true}
host  → agent  {"type":"ready","protocol":1,"view_version":1,"game":"puckman"}

host  → agent  {"type":"state","view":{...}}
agent → host   {"type":"instruction","value":"LEFT"}
   ... repeated ...

host  → agent  {"type":"bye","reason":"game complete"}
```

An agent may send `{"type":"log","level":"info","msg":"..."}` at any time; those are
surfaced in the game report. Sending diagnostics **in band** rather than on stdout
is deliberate — an agent's own logging must not collide with the protocol, and its
stdout is redirected to `runs/<id>/game_NNN/agent.log` for exactly that reason.

### The handshake is the gate

An external agent declares its own `name`, `trigger`, `requires` and `strict_moves`,
and the host builds its spec from that. So it is gated exactly like a built-in: a
host that cannot supply a declared capability **refuses the agent** rather than
quietly sending less than it asked for. A typo in `requires` fails loudly.

The declaration also drives serialisation — only declared capabilities are sent, so
the payload stays small (the dot set alone is 240 pairs) and the declaration cannot
be a lie.

### Everything that can go wrong is already handled

`ExternalAgent` satisfies the same `Agent` protocol as a built-in, so the runner's
triggers, validation, failure policy, timing and records all apply unchanged. Remote
failures map onto what the runner already understands:

| Remote failure | Becomes |
|---|---|
| unknown instruction name, or garbage | a recorded violation |
| hangs | `--decide-timeout` (default 30s) → exception → failure policy |
| dies mid-game | exception, not a crash |

The timeout is the one genuinely new risk: an in-process policy cannot hang
indefinitely, and because **emulation is frozen while we wait**, a hang would stall
the run silently rather than noisily.

### Versioning

`protocol` covers the packet envelope; `view_version` covers the shape of the
serialised state, which will keep growing as more of the game is decoded — ghosts
and game mode are not in it yet. Both are stamped in `ready` so an agent can refuse
a host it does not understand. Nothing outside this repository consumes either yet,
so the view is still being **changed freely rather than migrated**.

---

## 11. Adding an agent

1. Write the policy. It needs a `name`, and `decide(view) -> Direction | None`.
2. Register it in `agents/registry.py` with an `AgentSpec` and a **factory**, not an
   instance:

```python
register(
    AgentSpec(
        name="my-policy",
        tier=2,   # ordering only; never displayed
        summary="What it sees and how it chooses.",
        requires=frozenset({Capability.POSITION, Capability.MAZE, Capability.DOTS}),
        trigger=Trigger.DECISION_POINT,   # expensive? declare this
        strict_moves=True,                # reads the maze? let the runner check
    ),
    lambda seed: MyPolicy(seed=seed),
)
```

3. `uv run pacman-agent play --agent my-policy`

The factory matters: each game gets a fresh agent with its own seed. A policy
carrying state between games would quietly correlate runs that are supposed to be
independent.

Declare `requires` honestly. It is what stops the policy running before the data it
depends on is trustworthy, and `pacman-agent agents` reads it to explain what is
blocking what.

### Conventions worth keeping

- **Seeded RNG, stored on the agent.** Runs have to be replayable; the seed goes into
  every game record.
- **Return `Instruction.HOLD` liberally.** Better still, declare
  `Trigger.DECISION_POINT` and stop being asked at all.
- **Do not validate your own output.** The runner records and, under
  `strict_moves`, corrects. Duplicating that hides the quality signal.
- **Do not catch your own exceptions.** The runner counts them and applies the
  configured failure policy; swallowing them makes a broken agent look healthy.
- **Check `view.in_play` before touching `view.tile`.** It is `None` more often than
  you would think — about 16% of frames in a typical run, which is death and respawn.
- **Test against the real maze.** `maze.all_decision_points()` and friends are
  importable with no emulator, so a policy's geometry can be exercised exhaustively in
  unit tests.

---

## 12. Game records

One JSON line per decision, in `runs/<id>/game_NNN.jsonl`:

```json
{"record": "decision", "decision": 3, "frame": 1114, "tile": [9, 24],
 "pixel": [95, 196], "heading_in": "RIGHT", "at_decision_point": true,
 "legal": ["DOWN", "RIGHT"], "chosen": "DOWN", "policy": "random-intersection",
 "latency_s": 2.2e-05, "violation": null, "substituted": false,
 "score": 50, "lives": 3, "dots_left": null}
```

Every record carries the **outcome** of the movement it caused, attached
retroactively, and a life that ended in a death records **which ghost** and
**where**:

```json
"killed_by": "blinky", "death_tile": [24, 30], "attribution": "threat"
```

`pacman-agent deaths` aggregates those across runs into a per-ghost tally and a
maze heatmap. Over 36 games: **Blinky 41%, Inky 32%, Pinky 22%, Clyde 5%** — Blinky
is far and away the most dangerous, Clyde barely a threat.

`legal` and `at_decision_point` are what distinguish a real decision from a blind
re-roll. `latency_s`, `violation` and `substituted` come from the runner and are what
will make a model-backed agent diagnosable.

`summary.json` carries the aggregate per game:

```json
"runner": {"invocations": 188, "instructions": {"UP": 52, "DOWN": 34, ...},
           "violations": {}, "substitutions": 0, "exceptions": 0,
           "illegal_moves": 0,
           "latency_s": {"p50": 1.7e-05, "p95": 2.6e-05, "max": 3.6e-05,
                         "total": 0.0032}}
```

**Not yet recorded: the outcome of each movement.** DESIGN §7 specifies a two-stage
record — open a decision, close it at the next terminating event with what happened
(tiles travelled, dots eaten, score delta, died). That needs game-state decoding to
know when a life ended, so it arrives with step 6, along with real game boundaries:
three lives, death as a within-game event, score per life.
