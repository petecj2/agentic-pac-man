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
ghost-aware             ready        decision_point  dots, ghosts, maze, position
ghost-aware-dense       ready        every_frame     dots, ghosts, maze, position
ghost-aware-frightened  ready        decision_point  dots, ghosts, maze, position
llm                     unavailable  decision_point  dots, ghosts, maze, mode, position, score
```

`ghost-aware-dense` is an **ablation**, not a rung: `ghost-aware` asked every frame
instead of at junctions. It is kept because it documents a real finding — see §7.

Planned policies are registered too, with `planned=True` and no factory, so the
intended ladder is visible in `pacman-agent agents` rather than living only in a
design document — and each build step has a concrete definition of done.

### Results

> [!IMPORTANT]
> **These are a lockstep baseline and are no longer comparable with new measurements.**
> They were taken with `mechanism=block`, which freezes emulation while the agent
> decides — so they measure policy quality with latency removed. The ladder now runs
> `mechanism=realtime` at human speed, where a slow decision arrives late and can miss
> its turn (§9.2). Any rung judged against these numbers has to be compared against a
> re-run, not against the table below.

**220 games per agent, one seed per game, the same seed set for every agent.** Means
with 95% bootstrap intervals, from `pacman-agent eval`:

| agent | mean | 95% CI | sd | best |
|---|---|---|---|---|
| `ghost-aware` | **4,316** | 4,093–4,548 | 1,727 | 10,860 |
| `ghost-aware-frightened` | 4,019 | 3,808–4,232 | 1,599 | 10,210 |
| `ghost-aware-dense` *(ablation)* | 3,752 | 3,555–3,964 | 1,519 | 12,980 |
| `dot-seeker` | 3,401 | 3,248–3,555 | 1,165 | 7,140 |
| `random-intersection` | 1,886 | 1,800–1,973 | 651 | 4,130 |
| `random-walk` | 745 | 713–779 | 244 | 2,470 |

Every step of the ladder proper is distinguishable:

```
random-walk  →  random-intersection   +1,142 [+1,050, +1,233]
             →  dot-seeker            +1,514 [+1,340, +1,691]
             →  ghost-aware             +916 [  +645, +1,187]
```

Each rung earns its place for a different reason: knowing the maze stops moves being
wasted, having a goal stops the walk being a walk, and knowing the ghosts lets the
goal be pursued without walking into one.

`ghost-aware-frightened` is **not** distinguishable from `ghost-aware` — +298 with
an interval of [−8, +603] that only just includes zero. See §8.

### Everything above was measured; the earlier numbers were not

This table replaces figures quoted earlier in this project from four to ten games
each. Those were all wrong, and wrong in ways that mattered:

| claim | from | actual |
|---|---|---|
| `ghost-aware` 4,688 | 5 games | 4,316 |
| `dot-seeker` 3,860 | 5 games | 3,401 |
| "`every_frame` beats `decision_point` by 15%" | 5 games | **backwards**: sparse is +564 better |
| "`ghost-aware` is no better than `dot-seeker`" | 10 games | **wrong**: +916, clearly better |

Two were ordinary noise. Two were sign errors — conclusions pointing the wrong way —
and one of them had been shipped as a configuration change. That is what motivated
§3.1.

### 3.1 Measuring properly

```bash
uv run pacman-agent eval --games 220 --workers 12
```

Three facts make this cheap enough to be routine:

- **A policy and a seed give the same game every time.** MAME is deterministic and a
  policy's only randomness is its seed, so a sample *is* a seed and re-running costs
  nothing in validity.
- **Unthrottled emulation.** A throttled game spends almost all of its 13 seconds
  with MAME asleep; unthrottled it takes 4.
- **Games are independent**, so they run in parallel processes — 1,320 games in about
  six minutes on this machine.

The report states the sample size the variance demands, which is how 220 was chosen:
pooled sd ~1,151 means resolving a 10% effect takes ~114 games per agent. Anything
less and the answer is noise, as the table above demonstrates.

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

### The trigger mattered, in the opposite direction to what I first measured

This policy originally shipped asking **every frame**, on the strength of five games
that put it 15% ahead of the sparse trigger. At 220 games per arm the result reverses:

| asked | mean | 95% CI |
|---|---|---|
| **at decision points** | **4,262** | 4,019–4,518 |
| every frame | 3,571 | 3,390–3,756 |

A gap of **+691 [+383, +998]** in favour of the *sparse* trigger. The configuration
has been changed back, and the dense variant is kept as `ghost-aware-dense` so the
finding stays visible rather than becoming folklore.

The mechanism is dithering. Asked 60 times a second, the policy changes its mind
faster than Pac-Man can act: a direction requested at one tile is superseded before
the hardware commits the turn. The symptom was there in the records all along —
`turn_accepted` falls from 100% to about 92% — and I read it as an acceptable cost of
reacting rather than as evidence of thrash.

The appealing generalisation I drew at the time — "a goal barely moves, a threat
moves every frame, so a threat needs a dense trigger" — sounds right and is wrong
here. What a reactive policy needs is not more frequent decisions but *stable* ones.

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

### It still does not score better

| | mean | 95% CI | sd |
|---|---|---|---|
| `ghost-aware` | 4,316 | 4,093–4,548 | 1,727 |
| `ghost-aware-frightened` | 4,019 | 3,808–4,232 | 1,599 |

220 games each. The difference is **+298 in favour of plain `ghost-aware`**, with an
interval of [−8, +603] that only just includes zero — so if anything, disengaging
during the flash costs a little rather than gaining.

That is now a measured result rather than the n=10 coin-flip it was before, and it
is believable: disengaging forgoes ghost kills worth 200–1,600 each, while the death
it avoids — being caught by a ghost that un-freezes — is evidently not a common way
to die. The death records support that: the killers are spread across all four
ghosts and the tiles cluster in ordinary corridors, not beside energizers.

The behaviour change is real and the tests pin it. The hypothesis it embodies simply
is not worth points in this game.

---

## 9. Planned: three LLM rungs

Three policies, built in order, each adding one thing to the one before. **Not yet
implemented** — this section is the design, written down before any of it is built so
the open questions are visible first.

These rungs are an experiment as much as a ladder. The question is not only whether a
model can play Pac-Man but **whether memory helps it, and up to what point** — see
§9.4.1, which is the hypothesis the three rungs exist to test.

| rung | adds | via |
|---|---|---|
| `llm-stateless` | a model in the loop | `init_chat_model`, no persistence |
| `llm-st` | short-term memory — this game | `MongoDBSaver` checkpointer, thread per game |
| `llm-st-lt` | long-term memory — earlier games | `MongoDBStore`, namespaced across threads |

**These are LangGraph's own memory constructs, both MongoDB-backed, so the work is
configuring them rather than building them** (§9.1).

The expectation is that each rung plays better than the last. Worth saying plainly
that this is a hypothesis, not a plan: `ghost-aware-frightened` was also expected to
beat `ghost-aware` and does not (§8). The eval harness exists so the answer comes
from 114+ games rather than from a hunch, and the result may well be that memory buys
nothing.

The registry currently holds a single `llm` placeholder at tier 5 (§3). These three
rungs replace it, so `pacman-agent agents` will list three planned entries rather than
one once the first is built.

### 9.1 Everything here is configuration, not construction

All three rungs are a LangGraph agent. The parts this project would otherwise have
invented are already integration points:

| what we need | what provides it | package |
|---|---|---|
| swap the model | `init_chat_model("ollama:qwen3-coder:30b")` | `langchain-ollama` |
| short-term memory | `MongoDBSaver` checkpointer, thread-scoped | `langgraph-checkpoint-mongodb` |
| long-term memory | `MongoDBStore`, namespaced across threads | `langgraph-store-mongodb` |
| prune the thread *once it is shown to be needed* (§9.4.1) | `trim_messages` in a `pre_model_hook`, or a summarisation node | `langchain` |

So the three rungs differ by **which of those two MongoDB components is wired in**:

| rung | checkpointer | store |
|---|---|---|
| `llm-stateless` | none | none |
| `llm-st` | `MongoDBSaver` | none |
| `llm-st-lt` | `MongoDBSaver` | `MongoDBStore` |

Switching the model is a flag: `--model qwen3-coder:30b` into `init_chat_model`. Seven
models are installed locally; **`qwen3-coder:30b` is the first brain**, measured and
argued for in §9.2. The first real experiment is a model sweep on the cheapest rung
rather than a jump to the largest, because whether a model *reasons before answering*
turns out to dominate its cost by two to three orders of magnitude while changing its
answer not at all (§9.2). Being able to swap a model in is worth more than picking the
right one up front.

**What this project still owns** is the part LangChain has no opinion about: turning a
`GameView` into a prompt, parsing a direction back out, and the `Agent` protocol seam
(`decide(view) -> Instruction`) that lets a LangGraph agent sit in the ladder next to
`ghost-aware` and be evaluated by the same harness. That is the adapter, and it is all
three rungs share.

### 9.2 `llm-stateless` — the model in the loop

No checkpointer, so every decision starts from an empty thread.

**The prompt lives in [`prompts/llm-stateless.md`](prompts/llm-stateless.md).** The
whole file is the prompt — no commentary, nothing to strip — so it can be read by a
human and loaded verbatim by the agent, and changes to it show up in `git log` as
changes to the policy, which is what they are.

#### The model: `qwen3-coder:30b`, plain text, temperature 0

Chosen by measurement, not reputation. Seven models are installed locally; the split
that matters is not size but **whether the model reasons before answering**, and
`qwen3-coder:30b` is the only one with no `thinking` capability at all.

Timed on the real prompt and a real serialised state, warm, on an M5 Max / 128 GB:

| model | config | warm latency | per game (~112 decisions) |
|---|---|---|---|
| **`qwen3-coder:30b`** | **plain text** | **~0.13 s** | **~15 s** |
| `gpt-oss:120b` | reasoning `low` | ~0.77 s | ~86 s |
| `qwen3.6:35b-a3b` | `think:true` | **~12 s** | ~22 min |
| `gpt-oss:120b` | reasoning `high` | **~78 s** | ~2.4 h |

> [!WARNING]
> **An earlier version of this table said 0.05 s, and that measurement was wrong.**
> It was taken by sending the *same* payload repeatedly, so Ollama's prefix cache was
> serving the entire prompt, user message included, and what got timed was a cache hit
> rather than a decision. Re-timed with a payload that varies the way a game does:
> **121 ms**, which matches the 120–140 ms floor observed in live play. The identical
> payload still returns in 27 ms, which is what makes the mistake easy to miss.
>
> The lesson generalises past this table: a benchmark that repeats one input measures
> caching, not work. The same trap caught `qwen3.6:35b-a3b` with `think:false` and the
> structured-enum variant, whose numbers are withdrawn rather than restated.

Where the 121 ms goes is worth knowing, because it says what to optimise. The system
prompt is ~1,120 tokens but *identical every call*, so it is a prefix-cache hit and
effectively free. The ~170-token user message is new every time and must be evaluated
from scratch, and that evaluation is the bulk of the latency. **Shrinking the state
payload is therefore the lever; shrinking the system prompt buys nothing.**

**Reasoning is roughly 100× to 600× more expensive and bought nothing here.**
`qwen3.6:35b-a3b` spent 1,252 tokens and 4,505 characters of thinking to reach the same
one-word answer it gives in 2 tokens with thinking off; `gpt-oss:120b` at high effort
spent 5,571 tokens and 78 seconds to reach that same answer. One sample each, so not a
measurement — but the mechanism is plain, because there is nothing to deliberate over
for 20,000 characters when the reply is one of two legal moves.

So §9.5's original 1–3 s estimate was pessimistic, but only by about an order of
magnitude rather than the 20–60× the bad benchmark suggested. Latency remains the
limiting factor on *play quality* — see the slip table below — rather than on
evaluation cost.

Also settled, and both are behavioural rather than cosmetic:

- **Plain text, not a structured enum schema.** Constrained decoding guarantees a
  parseable answer and costs only ~40 ms, which is tempting. But on an identical state
  it *changed the chosen move* — `DOWN` plain, `RIGHT` constrained — so the output
  format is part of the policy, not packaging. Plain text is the baseline; switching
  later invalidates earlier results rather than refactoring them.
- **`temperature: 0`.** The eval harness rests on "a policy and a seed produce the same
  game every time", which is what makes a seed a sample (§3.1). A sampling model breaks
  that property. Temperature 0 gave byte-identical replies across 8 consecutive calls,
  but MoE routing and GPU float ordering mean it is not a *guarantee*, so one seed
  replaying identically is worth verifying before trusting a resumed eval.
- **Pin `num_ctx` explicitly.** Unset, Ollama 0.32.15 chose **262,144** on this
  machine, which pushed the model's footprint from 19 GB to **45 GB** of KV cache. See
  §9.4.1 — the window is an experimental variable, not a default to inherit.

#### The game does not wait: `realtime` at human speed

An earlier draft of the prompt told the model to take as long as it needed, because
emulation is frozen while it thinks. That was true of the *default* and wrong about the
intent, and the two have now been reconciled in favour of the intent.

`bridge.lua` has three waiting mechanisms. `block` (the old default) and `pause` both
freeze emulation — measured on 0.289, a 250 ms non-yielding spin advanced emulated time
by 0.000000 s. `realtime` yields without pausing, so the game keeps running while Python
decides. **`realtime` is now the default** (`BridgeConfig.mechanism`), at
`speed=1.0` — human speed.

That makes latency a score penalty rather than a free parameter, which is the honest
thing to measure: an agent that cannot answer in time should miss its turn. Pac-Man
covers ~0.101 tiles per frame, so one tile is ~10 frames (165 ms):

| decision latency | frames lost at 1x | tiles of slip |
|---|---|---|
| **0.13 s — `qwen3-coder`, no thinking** | **~8** | **~0.8** |
| 0.77 s — `gpt-oss:120b` low | 46 | 4.7 |
| 12 s — a 30B with thinking on | 720 | 73 |
| 78 s — `gpt-oss:120b` high | 4,680 | 473 |

**Nearly a full tile of slip is enough to miss turns, and it does.** In live play
`llm-stateless` gets 71–75% of its turns accepted: roughly a quarter of its decisions
arrive after Pac-Man has already passed the tile they applied to. Every refused turn in
the records resolved in a single frame, which is the signature — he overshoots the
junction and is immediately asked again.

That matters more than it sounds, because the *judgement* is clean: across two games
there were zero unparseable replies, zero illegal moves and zero substitutions. The
model picks a legal, sensible direction essentially every time. **What limits this rung
today is latency, not reasoning** — which makes the payload-shrinking lever above the
first thing to try, ahead of any prompt or model change.

It also promotes the no-thinking decision from an optimisation to a **correctness
requirement**: 73 tiles of travel per decision is not slow play, it is no play at all.
The prompt says so — answer on sight, do not deliberate — which is unusual advice to
give a model and exactly right here.

Two consequences, both paid willingly:

- **Throttle has to stay at 1.0.** Unthrottled emulation reaches ~1,285 fps here, so
  the same 50 ms decision would cost **64 frames instead of 3** — a penalty twenty
  times harsher than real play, varying with host load. So an eval game costs ~86 s
  instead of ~4 s. Evaluation gets much slower; this is a deliberate trade.
- **Determinism is gone.** §3.1 rested on "a policy and a seed produce the same game
  every time", which is what made a seed a sample and a resumed eval valid. Under
  `realtime` the frames elapsed during a decision depend on wall clock, so a seed will
  not replay. Intervals widen and samples need to be larger. `temperature: 0` still
  fixes the model's answer to a *given* state, but the states will no longer repeat.

**During development, 3 games per agent is the working sample** — enough to see whether
the functionality works and whether missed turns are happening, and explicitly *not* a
measurement. `pacman-agent eval --games` now defaults to 3 for that reason. ~114 remains
the threshold for resolving a 10% effect, and no score claim should be made below it.

#### The coordinate frame has to be flipped before the model sees it

`maze.STEPS` is measured, and its horizontal axis is **inverted**: pressing `LEFT`
*increases* the column index, because the monitor is rotated 90° in hardware and the
column axis stays aligned with video RAM rather than with the screen.

Hand-written policies never notice. They choose among `legal_moves` and reason over BFS
distance fields, so no code ever asserts "left means a smaller column" — `maze.py` says
as much.

**An LLM notices, because it reasons about the numbers.** Shown a raw tile and raw ghost
tiles, it would conclude that a ghost at a larger column is to its right, and be wrong
every time — so every avoidance would steer *into* the threat. The adapter therefore
presents `column' = 27 - column` for Pac-Man and every ghost, giving a screen-aligned
frame where `LEFT` decreases the column, which is what the prompt declares. This is the
first real consequence of the inversion outside `maze.py` and worth stating loudly,
since nothing fails loudly if it is forgotten — play just gets quietly worse.

#### Two prompts: mechanics, and mechanics plus strategy

`prompts/llm-stateless.md` states the rules and stops — no "seek dots", no "keep your
distance". `prompts/llm-stateless-strategy.md` is **the same file with a strategy
section appended**, registered as `llm-stateless-strategy`: ghost avoidance by
Manhattan distance, the tunnel as an escape route, energizers as a weapon rather than a
snack, hunting while blue, disengaging on the flash, and not dithering. A test asserts
the second file starts with the first verbatim, so the pair stays a clean A/B rather
than drifting into two unrelated prompts.

Keeping the mechanics-only version as the baseline is what makes the comparison worth
anything: it asks **whether a model derives Pac-Man strategy from the rules, or has to
be told**. Had strategy been in the prompt from the start, beating `ghost-aware` would
only have shown that `ghost-aware` can be transcribed into English.

The experiment is nearly free. The system prompt is identical on every call, so it is a
prefix-cache hit: tripling it from ~1,450 to ~2,540 tokens cost **+7 ms** against a
~109 ms decision. Only the state payload is re-evaluated per call.

**On isolated probes, strategy clearly helps.** Forty two-way choices with one ghost on
one side, where fleeing correctly is a 50% coin flip:

| prompt | fled the ghost |
|---|---|
| mechanics | 62% |
| strategy | **75%** |

**In live play, it did not.** Three games each, against the four mechanics runs:

| | mechanics | strategy |
|---|---|---|
| mean score | **752** | 667 |
| scores | 920, 620, 790, 680 | 640, 700, 660 |
| p50 latency | 109 ms | 117 ms |

Both sit inside the noise — the same seed on the same code produced 920 and 620 — so
the honest statement is that strategy did not measurably help, not that it hurt.

#### Why strategy cannot close the gap: the payload has no dots in it

Chasing the discrepancy turned up something more useful than the A/B. On neutral states
with no ghosts at all, the model answers **`RIGHT` about 90% of the time**, and it is
not list position — reordering `legal` does not move it:

| `legal` order | answers | picked first |
|---|---|---|
| `["LEFT","RIGHT"]` | RIGHT 25/30 | 17% |
| `["RIGHT","LEFT"]` | RIGHT 30/30 | 100% |

That is an intrinsic preference for the token, and it only surfaces because **there is
nothing in the state to break the tie with.** The payload carries `dots_left`, a single
scalar, and no spatial dot information whatever (§9.2, `MODEL_FIELDS` — the dot set
costs ~715 tokens, more than everything else combined). So on every decision where no
ghost is near, the model is choosing blind and falls back to its prior.

This is the reason the strategy prompt's dot advice changed nothing *at the time*:
"head where the dots are" is unactionable when the model is never told where they are.

> [!WARNING]
> **The conclusion originally drawn here was wrong, and the overreach is instructive.**
> This section went on to claim that dot-seeking "cannot be written into a prompt,
> because it is a property of data the prompt has no access to — prompting can convey
> judgement; it cannot convey the board."
>
> Both halves are false. The board *can* be conveyed: the whole 28x32 grid renders as
> ASCII in ~265 tokens, which is **cheaper** than the 573 tokens the same dots cost as
> JSON coordinate pairs — the encoding I had priced and then treated as the only one.
> And a model *can* act on it: `qwen3.6:35b-a3b` with reasoning enabled chose the
> dot-rich direction on **20 of 20** paired trials (§9.2 below).
>
> The error was generalising from one model. `qwen3-coder:30b` has no thinking mode at
> all, so "the model cannot use a board" was only ever tested on a model that cannot
> deliberate — and then restated as a limit on prompting itself.

The next lever is therefore the payload again, not the prompt: a compact per-direction
summary — the distance to the nearest uneaten dot for each legal move, four small
numbers — would be the first information the model could actually act on away from the
ghosts. That does cross the "nothing derived" line §9.2 set, but that line existed to
keep this A/B clean, and the A/B has now been run.

#### The model sweep: board comprehension and real-time latency are mutually exclusive

Five configurations across four local models, with the **representation held fixed** -
same board, same prompt, same payload - so a difference is a difference in the model.
Paired probe: every position asked twice, dots left then dots right, so a model that
ignores the board and answers constantly scores exactly 50% by construction.

| config | reads the board | p50 | frames lost | tiles of slip |
|---|---|---|---|---|
| `qwen3-coder:30b` direct | 55% | 191 ms | 11 | 1 |
| `qwen3.6:35b-a3b` direct | 65% | 511 ms | 31 | 3 |
| `qwen3.6:35b-a3b` **reasoning** | **100%** | 11,119 ms | 667 | **67** |
| `gpt-oss:120b` **reasoning low** | **100%** | 11,180 ms | 671 | **68** |
| `muse-glimmer:30b` direct | **100%** *(17/17 answered, 3 empty)* | 25,842 ms | 1,551 | **157** |

**The board is readable.** Three of five configurations chose the dot-rich direction
*perfectly* - `LRLRLRLRLRLRLRLRLRLR`, matching the alternation at every position. The
ASCII render is a working representation and the earlier conclusion that it was not was
drawn from a single model that cannot deliberate at all.

**And the separation is total.** Every configuration that reads the board takes **over
11 seconds**; both that fail answer in **under a second**. There is no overlap. The
maze is 28 tiles wide, so 67 tiles of slip is Pac-Man crossing it twice over before his
instruction lands, and 157 tiles is most of a life. None of the three competent
configurations can play at human speed; the two that can play cannot see.

Two sub-results worth separating, because each kills an explanation of mine:

- **Reasoning flips it within one model.** `qwen3.6:35b-a3b` scores 65% with reasoning
  off and 100% with it on - same weights, same board. So for that model deliberation is
  what makes the grid legible.
- **But deliberation is not required.** `muse-glimmer:30b` reads it perfectly with
  reasoning *off* and a median of **one** output token - no visible working at all. So
  "the board needs step-by-step counting" was also wrong. Board comprehension is a
  capability some models simply have; `qwen3-coder:30b` does not have it, and no budget
  conjures it.

What the probe does **not** establish: it is synthetic (dots entirely on one side of a
corridor, a starker contrast than any real junction), n=20, and it tests one competence
- choosing the dot-rich direction - not play. A model could read the board and still
play badly, and the three competent configurations are too slow to find out under
`realtime`.

So for `llm-stateless` as specified - full board, real time, human speed - the answer
on these four models is **no**, and the reason is latency rather than comprehension.
That is the data point, not a problem to engineer around: making the task easier by
pre-digesting the board into derived features would answer a different question and
would have hidden this result entirely, since the fast model that fails the probe would
have started succeeding for reasons that have nothing to do with reading a board.

#### Lockstep: reasoning decides better, and is still too slow to finish a game

The sweep above measures whether a model can *read* the board, not whether it can
*play*. Those were confounded under `realtime`, where a slow model loses turns it
would otherwise have made. So the board rung was run in **lockstep** -
`--mechanism pause --speed 0`, emulation frozen while the model thinks - with
`qwen3.6:35b-a3b` and reasoning enabled. Two attempts, each given about half an hour.

**Neither finished a game.** Both were still on the *first of three lives* when
stopped:

| run | decisions | score | turns accepted | latency |
|---|---|---|---|---|
| attempt 1 (`block`) | 21 | 1,720 | **17/17** | mean 30.0 s, max 63.6 s |
| attempt 2 (`pause`) | 9 | 220 | **5/5** | mean 24.5 s, max 36.8 s |

**Reasoning clearly decides better**, on three independent signs:

- **Turn acceptance is perfect** - 22 of 22 real turns across both runs, against ~60%
  under `realtime`. So the refused turns of §9.2 were purely latency, not misjudgement.
- **The directional bias is gone.** Choices were `RRUURDLULDRRULDLULLDR` and
  `RRRRULLDR` - genuinely varied, where every non-reasoning configuration answered
  `RIGHT` about 90% of the time on neutral states. Reasoning changes *what* is chosen,
  not merely how long it takes.
- **Zero violations and zero substitutions** across both runs: every reply parsed to a
  legal move.

**And it is nowhere near fast enough.** A game is 69-189 decisions (§9.5); at ~29 s
each that is 35-90 minutes of pure inference, and neither attempt cleared its first
life in half an hour. `lives 3/3` after 21 decisions is not a score, it is an
unfinished game. **So the honest scoreboard entry for the reasoning rung is: no
completed game, and therefore no score.** 1,720 in 21 decisions is a pace, not a
result, and the second run's 220 in 9 shows how little a pace is worth here - the two
runs diverged sharply from the same seed.

##### An unresolved loose end

Wall-clock time ran about 2.5x the summed decision latencies - roughly 40-48 s per
decision unaccounted for. That is **not** explained, and the obvious candidates were
ruled out:

- Not the mechanism: `ghost-aware` completes a full 4,123-frame game through the same
  `pause` path, unthrottled, in **5 seconds**, with `decide()` at 1.33 ms.
- Not extra model calls: instrumented with a stub, `agent.calls` equals the number of
  recorded decisions exactly, with zero short-circuits.
- Not buffered records: `recording.py` flushes on each record close.
- Not MAME spinning: `block` burns a full core on its non-yielding wait and `pause`
  does not (1.4% against 100%), yet efficiency barely moved - 35% to 40%.

**This matters before chasing a lighter model.** If ~40 s per decision is not the
model, a model ten times faster does not make a game ten times quicker, and the
arithmetic for any smaller-model plan is wrong until this is understood.

##### A smaller reasoning model is worse, not better

The obvious next move was a small reasoning model - the one quadrant nothing local
occupied, every installed reasoning model being 28B or larger. `qwen3:4b` was pulled
and put through the same paired board probe. **The hypothesis was wrong, and wrong in
the opposite direction from the guess.**

| model | params | thinking tokens | s/decision | reads the board |
|---|---|---|---|---|
| `qwen3-coder:30b` | 30B MoE, 3B active | none | **0.19** | 11/20 = 55% *(chance)* |
| `qwen3.6:35b-a3b` | 35B MoE, 3B active | 1,982 | 32 | **20/20 = 100%** |
| `qwen3:4b` | **4B dense** | **4,783** | **70** | 9/9 answered = **100%** |

Two findings, pulling opposite ways:

**Board comprehension survives scaling down completely.** `qwen3:4b` chose the
dot-rich direction correctly on every one of the 9 calls it managed to answer. A 4B
model reads a 28x32 ASCII maze and gets it right - which is a genuinely surprising
result and worth keeping.

**But it is twice as slow as a model nine times its size.** Dropping from 35B to 4B
*increased* thinking from 1,982 to 4,783 tokens - 2.4x more - while decode improved
only from 61 to 76 tokens/sec, because 4B dense computes more per token than 3B-active
MoE. The token count dominates and the two effects do not cancel.

**And it became unreliable.** 11 of 20 calls (55%) produced no usable answer at all,
having spent the whole 6,000-token budget thinking. The calls that failed used *more*
thinking than the ones that succeeded - mean 5,046 against 4,610 - so these are
budget overruns, not refusals. The 35B had zero.

So the bottleneck is **reasoning tokens, and they are a property of the task rather
than of the model**. A smaller model does not think less; it thinks less efficiently.
At any local decode rate (60-200 tok/s), two to five thousand tokens is 10-80 seconds,
and no amount of shrinking reaches the sub-second budget that real-time play needs.
That closes the lighter-model line of attack.

> [!NOTE]
> `qwen3:4b` with reasoning *off* scored 0/20, and that figure is **invalid** - it is
> a configuration artifact, not a result. Every reply was non-empty but contained no
> direction: with thinking nominally disabled the model still deliberates, inside the
> visible content, and the 8-token cap truncated it before any answer. This was the
> fourth appearance of the same trap (empty at 8 tokens, empty at 400, empty at
> 2,000 on a real board, and now non-empty-but-useless at 8), so the agent now reports
> an unparseable reply that *fills* the cap as truncated thinking rather than as a
> model that cannot play.

##### Where that leaves the local models

Across five local models this line of attack is finished, and the result is a clean
frontier rather than a failure:

- **Models fast enough to play cannot read the board.** `qwen3-coder:30b` answers in
  191 ms and scores 55% where chance is 50%.
- **Models that read the board cannot play fast enough.** Every competent
  configuration exceeds 11 s per decision - 67+ tiles of slip under `realtime`, and an
  hour-plus per game in lockstep.
- **And the frontier does not move by changing model size.** Scaling from 35B to 4B
  kept comprehension at 100% and made latency *worse*, because reasoning tokens went
  up 2.4x.

What would move it is **fewer reasoning tokens per decision**, not a different model.
Three directions are open, in rough order of how much they would prove:

1. **Ask the model less often.** Let `ghost-aware` drive and consult the LLM only at
   genuinely hard junctions - a ghost within N tiles, or three-plus exits. A game of
   112 decisions might need 20 LLM calls, which at 32 s is manageable in lockstep. It
   also changes the claim: a consultant, not a driver.
2. **Give the board in a form needing less deliberation.** Not pre-digested features -
   that answers a different question (§9.2) - but the same information laid out so
   counting is cheaper. Untested, and the ASCII/hex result says encoding matters less
   than expected.
3. **Accept lockstep as the honest setting for this rung.** It cannot answer "can an
   LLM play Pac-Man at human speed" - the answer there is already no - but it can
   answer "can an LLM play Pac-Man well", which is unresolved and still interesting.
   Needs a model fast enough to finish a game, which on these numbers means ~10 s a
   decision at most.

Worth stating plainly: on local models of this class, **real-time LLM Pac-Man from a
raw board is out of reach**, and that is a finding rather than a gap to close.

#### A hosted model crosses into playable: Claude Haiku 4.5

Every model above is local, which was the original goal. `claude-haiku-4-5` was added
as a **control rather than a rung** - it answers the question the local sweep could
not: is the fast-XOR-comprehends frontier a property of the task, or of local models
at this scale? It is the latter.

**The first LLM to finish a game in real time at human speed**, `--mechanism realtime
--speed 1.0`, seed 20001, window visible:

| | |
|---|---|
| score | **2,000** (770 / 0 / 1,230 over three lives) |
| decisions | 66, zero violations, zero substitutions |
| latency | p50 **558 ms**, min 470, max 3,140 |
| real turns accepted | 28/60 = 47% |
| cost | **$0.108** per game |

Against the other real-time LLM runs - the only valid comparison, since §3's ladder is
a lockstep baseline:

| agent | score |
|---|---|
| `llm-stateless` (lean payload) | 752 |
| `llm-stateless-strategy` | 667 |
| `llm-stateless-board`, `qwen3-coder:30b` | 830 |
| **`llm-stateless-board`, Haiku 4.5** | **2,000** |

One game, on a seed that has produced 620 and 920 from identical code, so 2,000 is a
sample and not a mean. But it is the first LLM agent that looks like it is *playing*
rather than wandering.

##### Prompt caching is a latency fix, not a cost optimisation

This is the finding worth carrying forward, because it was wired for the wrong reason.

| | output tok | latency | cost/game |
|---|---|---|---|
| uncached | ~220 | 3,100 ms | $0.386 |
| **cached** | ~140 | **558 ms** | **$0.108** |

3.6x cheaper, as expected - and **5.6x faster**, which was not. A cached 4,800-token
prefix skips reprocessing entirely, and that latency win is the whole reason a
real-time game became possible. It had been filed as a cost lever in this document's
own cost table.

##### The 4,096-token cache minimum, and why the prompt is longer on purpose

Anthropic **declines to cache a prompt below 4,096 tokens, silently** - no error, the
cache counters simply stay zero. Verified three ways: through LangChain, through the
raw SDK (ruling out a dropped `cache_control` block), and by padding past the
threshold, which made it engage immediately. Then bisected: 3,646 not cached, 4,196
cached.

The board prompt was 2,986 tokens - about 1,100 short - so it could not be cached at
all. Hence `prompts/llm-stateless-board-examples.md` at 4,551 tokens, which carries
four worked examples. **A 40% longer prompt is 3.6x cheaper and 5.6x faster**, because
crossing the threshold moves 97% of the input from $1.00/Mtok to $0.10. That is
counterintuitive enough to be worth stating plainly: do not "optimise" this prompt by
shortening it, or the agent silently loses both.

##### Two things about those examples that are not what was intended

- **They do not make it terse.** They were added to stop Haiku writing prose, and it
  still writes ~140 tokens. The terseness problem is unsolved; the examples earn their
  place by clearing the cache threshold instead. The prompt already demands one-word
  answers about as forcefully as prose allows and is ignored on most calls, so the
  lever is an API-level constraint, not wording.
- **They teach `ghost-aware`'s choices.** Three of the four show a real board with
  ghost-aware's actual move as the correct answer, so this rung now carries a mild
  distillation element the earlier ones did not. It weakens any claim that the model
  reasoned its way there unaided, and is recorded here rather than left implicit.

##### Sonnet 5.5: better behaved, equally accurate, and the worse agent

Run through the identical cached probe. Both hosted models read the board perfectly,
so the whole difference is latency and cost:

| model | board | p50 | slip | out tok | per game | 114 games |
|---|---|---|---|---|---|---|
| **Haiku 4.5** | 20/20 | **558 ms** | **3.4 tiles** | 140 | $0.218 | $24.82 |
| Sonnet 5.5 | 20/20 | 1,232 ms | 7.5 tiles | **6** | $0.311 | $35.48 |

**Sonnet is twice the per-token price but only 1.43x the per-game cost**, because it
answers in 6 output tokens where Haiku writes 140, and output bills at 5x the input
rate. Its token discipline claws back most of the premium.

**It also solved the terseness problem that a prompt rewrite could not.** All 20
replies were a single word. Haiku ignores the same instruction on most calls, so
terseness is a model property here, not a prompting one - which retires the idea that
the few-shot examples were the lever for it.

**And it is still the worse choice**, which the price would not predict. 1,232 ms is
7.5 tiles of slip against 3.4, and slip is what costs turns. More obedient, equally
accurate, cheaper per output token, worse agent - because in this task **latency is
the score**.

##### Playing it confirms latency is the score

The probe says both models read the board perfectly, so a head-to-head game isolates
latency. Same seed, same prompt, same board, real time at human speed:

| model | score | decisions | p50 | slip | playing frames | real turns | dots |
|---|---|---|---|---|---|---|---|
| **Haiku 4.5** | **2,000** | 66 | 558 ms | 3.4 tiles | 992 | 28/60 | 113 |
| Sonnet 5.5 | 470 | 31 | 1,165 ms | 7.1 tiles | 502 | 13/24 | 28 |

**2.1x the latency, 4.3x less score, and half the game length.** Sonnet is the more
capable model, obeys the output format where Haiku does not, and is equally accurate
on the board - and it plays far worse, because every decision lands two tiles later.
It died three times in 502 frames where Haiku lasted 992.

One sample each, and Sonnet cannot be replayed (it refuses `temperature=0`), so this
is one game against one game. But it matches the slip arithmetic, and the mechanism is
not in doubt: **in real time, latency is not a cost of playing, it is the score.**

A detail worth not over-reading: Sonnet's *turn acceptance* was higher (13/24 against
28/60). It died early, so it never reached the crowded junctions where turns are hardest
to make - a shorter game flatters that statistic.

##### Jev: latency stops mattering below ~200 ms, and then judgement is the gap

`jev-board` is a decision model rather than a language model - a typed `Choice` over
the six instructions, with probabilities and a confidence, instead of prose a regex
has to mine. Same seed, same board, same real-time mechanism as the two Claude runs:

| model | score | decisions | p50 | slip | playing frames | turns taken |
|---|---|---|---|---|---|---|
| Haiku 4.5 | **2,000** | 66 | 558 ms | 3.4 t | 992 | 28/60 = 47% |
| Sonnet 5.5 | 470 | 31 | 1,165 ms | 7.1 t | 502 | 13/24 = 54% |
| **Jev 1.13** | 1,420 | 74 | **179 ms** | **1.1 t** | **1,458** | **30/37 = 91%** |

**Turn acceptance jumps to 91%, from Haiku's 47%.** That is the latency hypothesis
confirmed as cleanly as this project can: at 1.1 tiles of slip the instruction lands
while Pac-Man is still on the tile it applied to. Jev also survived 1,458 playing
frames against 992 - about 50% longer alive.

**And it scored less.** That is the finding. Jev executes nearly every turn it picks
and still collects fewer points, so it is *choosing* worse rather than being prevented
from acting. Which is what a System One model with no deliberation should look like:
reflexes without depth. Its own confidence said so - 0.16-0.28 on real boards against
0.59-0.68 on a trivial state, i.e. "these are close calls".

So the three games together bound the problem: **latency dominates until roughly
200 ms and then stops mattering.** Jev crossed that line, which retires latency as the
binding constraint for the first time and replaces it with a different question -
whether a model that answers instantly can be made to choose better. The confidence
value is the handle on that, since it marks which decisions were hard.

Caveats: one game each, and this seed has produced 620, 920, 1,420 and 2,000 across
configurations, so the spread swamps a 580-point difference. The numbers separate
latency from judgement; they do not rank the models.

**Cost, for the record: one cent.** That covers the schema probing, the live checks and
the full game - 74 decisions at ~$0.000065 each. Jev is ~30x cheaper than Haiku and
~1/40th of a cent per decision, which means cost has stopped being a consideration for
this rung entirely.

##### Improving the Jev question: structure helps, over-specifying hurts

TypeSafe's docs turned out to document forms the first implementation was not using.
`instructions` accepts a **string, object, or array** - "use an object when a
description needs several kinds of guidance, such as what an option covers, what it
doesn't cover, and some examples" - and each `criteria` value accepts a **string, an
object, or null**, where the model sees your field names as well as their values. Up
to 255 options, and the advice is to write descriptions that clearly separate options
from one another.

So `prompts/jev-question.json` now holds the whole question in the API's own shape:
an `instructions` object (task, objective, board legend, how to measure distance,
the frightened flags, a priority order) and per-option `criteria` objects with
`what` / `when` / `not_for` / `examples`.

**The dot-following probe could not measure the change** - both versions scored 20/20,
because that probe is saturated. The scenarios that matter are the ones that killed
Jev in play: it died three times while accepting 91% of its turns, so the weakness is
survival, not execution. Four paired families, 20 trials each, constant answer = 50%:

| scenario | flat question | structured question | conf flat → structured |
|---|---|---|---|
| flee a lethal `G` | 19/20 | **20/20** | 0.40 → **0.55** |
| chase a blue `B` | 20/20 | 20/20 | 0.64 → **0.71** |
| disengage from `W` | 19/20 | 19/20 | 0.37 → **0.53** |
| follow the dots | 20/20 | 20/20 | 0.51 → **0.57** |
| **overall** | 78/80 | **79/80** | |

Accuracy is a tie at the ceiling - 79 against 78 is one call - so **the measurable
gain is confidence, up on all four families.** Whether that converts into better play
is untested; it is the signal Jev gives and no text model does, so it is worth having
either way.

**The first structured attempt was worse, and the reason is the lesson.** It scored
**12/20 on disengage** against the flat version's 19/20, because its `when` and
`not_for` fields said "a lethal `G`" - and a flashing ghost renders as `W`. Adding
structure added a false specific, and the vaguer strings it replaced had simply
deferred to the instructions' flag table, which covered all three ghost states.
Precision about the wrong thing is worse than vagueness about the right one. The
criteria now name every glyph they mean, and a test asserts `W` appears in all four
directional criteria.

##### `jev-composite`: following TypeSafe's own advice, with a caveat

The research said we were using Jev the way its documentation singles out as wrong.
*"This is probably the most important concept in this guide. Broad questions hide
several judgments behind one answer."* `jev-board` asks one: *here is a maze, pick a
direction* - which hides where the food is, where the threats are, which flag applies,
how far each is around walls, and how to trade those off. And Jev had been saying so:
**every decision it has made for this project came back under 0.6 confidence**, the
floor at which TypeSafe's confidence-routing pattern says not to act automatically.

`jev-composite` follows their composite-scoring pattern instead - "break the judgment
into atomic scores, combine with weights you control in code." Two Score questions per
*legal* direction, how dangerous and how much food, combined in Python.

**Decomposition is free here, which is the surprising part:**

| request | p50 | cost per call |
|---|---|---|
| 1 broad Choice | 185 ms | $0.000097 |
| 4 atomic Scores | 267 ms | $0.000048 |
| **8 atomic Scores** | **164 ms** | **$0.000068** |

Eight questions cost no more wall clock than one, because Jev answers a request in a
single parallel pass, and they are cheaper because each question's instructions are
shorter than the one big question object.

**It is a hybrid and should not be read as the model improving.** The weights encode
`ghost-aware`'s *ordering* - safety clearly ahead of food, 3:1 - though not its
constants, which are in maze steps and do not transfer to a 0-4 score. Jev contributes
perception; the arithmetic is ours. The claim on offer is narrow: that moving the
arithmetic out of the model helps, if it does.

###### Two reasons to doubt it before playing it

Live on three real boards it chose legally in 177-320 ms, and the utilities
discriminated. But:

- **Confidence collapsed to 0.05-0.09**, against the Choice version's 0.39-0.55, and
  all three decisions fell under the floor. This is partly expected - the docs note
  Score questions are "naturally more prone to ambiguity than Choices" because they
  measure distance from a peak level - but an order of magnitude lower is more than
  that explains.
- **The scores cluster.** Danger came back in 0.33-0.56 and food in 0.20-0.32 across
  every direction, on boards where the ghosts are in specific places. Narrow bands
  mean the decision turns on small differences, and small differences with near-zero
  confidence are hard to distinguish from noise.

So the pattern is the documented one and the plumbing is measured, but the early
signals do not say it will play better. Both Jev rungs are registered so the question
can be settled rather than argued - and at roughly a cent a game, this is the one
place in the project where ~114 games is affordable twice over.

##### `jev-offense`: the half of the game the questions had left out

`jev-composite` could only flee or graze, and the reason was in its question set
rather than its weights. It folded the `O` energizer and edible `B` ghosts into the
single `food` dimension, so **a 1,600-point ghost competed with a 10-point dot on one
0-4 scale**, and nothing anywhere asked whether taking an energizer was worth it.

Four dimensions per legal direction now, and `prey` and `energizer` are their own:

| dimension | what it scores |
|---|---|
| `danger` | lethal threats - `G`, and `W` because its window is ending. A `B` is explicitly not one |
| `food` | uneaten `.` only; `O` and `B` are scored separately, so dots stop being conflated with weapons and prey |
| `prey` | how catchable an edible `B` is that way - the dimension that lets it hunt |
| `energizer` | how close an uneaten `O` is that way |

**The mode comes from RAM, not from the model.** `frightened` and
`frightened_flashing` are read from verified addresses, so they are exact; asking a
model to infer a readable fact only adds a chance to be wrong. The weights switch on
them: *hunting* puts `prey` at 6.0 against food's 0.5, because the scoreboard says 200
to 1,600 points against 10; *disengaging* drops `prey` to zero and raises `danger` to
4.0; *normal* ignores prey and weights `energizer` at 2.0.

**The energizer term is multiplied by how much danger is about**, so an energizer is a
weapon when ghosts are closing and a wasted 50 points when they are not. That is the
judgement `ghost-aware` explicitly declines to make - its docstring files energizer
timing under "deliberately left out", treating them as dots worth more - so it is the
one dimension here not imported from a hand-written policy.

Live, the switch does what it should. On one board, asked in all three modes:

| mode | chose | prey of winner | danger of winner | utility |
|---|---|---|---|---|
| normal | `DOWN` | 0.06 *(ignored)* | 0.48 | −0.88 |
| hunting | `RIGHT` | **0.41** | 0.26 | **+2.22** |
| disengaging | `RIGHT` | 0.38 *(ignored)* | 0.36 | −1.36 |

Jev's own perception adapts too: it scored danger at 0.26-0.27 while hunting against
0.48-0.54 in normal mode on the identical board, so it understands that an edible
ghost is not a threat.

Sixteen questions measured 211 ms against eight at 174 ms - about $0.026 a game.

**The doubts from `jev-composite` are not resolved.** Confidence is 0.15-0.34, still
under the 0.6 floor on every decision, and the scores remain narrow: prey spans
0.28-0.41 even in hunting mode, where a clearly catchable ghost ought to stand out.
Narrow bands with low confidence are what made the composite version dither - 101
decisions over 19 distinct tiles, 5.3 revisits each - so the mechanism being correct
does not mean the play will be.

##### What the prompt does to Haiku: scores say nothing, latency says plenty

Four prompts on Haiku, same seed, real time, one game each:

| prompt | score | decisions | p50 | p95 | narrated | frames |
|---|---|---|---|---|---|---|
| board + examples, run 1 | 2,000 | 66 | 558 ms | 742 ms | 2/66 | 992 |
| board + examples, **run 2** | **1,060** | 54 | 586 ms | 715 ms | 0/54 | 981 |
| strategy, no board | 870 | 43 | 538 ms | 734 ms | 2/43 | 861 |
| board + procedure (terse) | 770 | 25 | 588 ms | **4,434 ms** | 6/25 | 451 |
| board + procedure (archived) | 290 | 11 | 4,547 ms | 6,467 ms | — | 221 |

> [!WARNING]
> **An earlier version of this section claimed "Haiku needs the board: 2,000 with it
> against 870 without — the maze is worth roughly 1,100 points." That is withdrawn.**
>
> Run 2 is the *same prompt, same model, same seed* as run 1 and scored 1,060. The
> board-examples spread alone (1,060–2,000) swallows both the no-board 870 and the
> procedure 770. **None of these prompts is distinguishable from any other on this
> evidence.**
>
> The error was one game against one game presented as a result — exactly what §3.1
> exists to prevent, and exactly the mistake that produced two backwards conclusions
> earlier in this project. This seed has now returned 290, 470, 770, 870, 1,060, 1,420
> and 2,000 across configurations; a 1,100-point "effect" is inside that.

**What does survive is the latency behaviour**, because it is measured per decision
rather than per game:

- `board-examples` narrates on **0–3%** of decisions. p95 stays near the median.
- `board-terse` narrates on **24%**, at 2.7–4.8 s each, consuming **66% of all
  thinking time in the game**. The median looks healthy at 588 ms and the tail eats
  the game: one 4.4 s decision is 27 tiles of slip.
- `board-procedure` narrates on essentially all of them — 417 output tokens, 4,547 ms.

That gradient tracks how much arithmetic the prompt invites, and it is repeatable in a
way the scores are not. Writing an algorithm into a prompt buys a licence to perform it
out loud, and partially closing that licence only moves the problem into the tail.

**Separating these prompts on play quality needs the sample size the variance demands**
- ~114 games each, about $25 per prompt on Haiku - or lockstep, which restores
determinism so that a seed is a sample again. Until one of those happens, the right
statement is that four prompts exist and their relative merit is unmeasured.

**And writing out an algorithm backfires, for a reason worth keeping.** Spelling out
`ghost-aware`'s procedure made Haiku *narrate* it - 417 output tokens against 4 - so it
computes step counts and costs in prose on every decision. Caching was working
(`cache_read` 4,243); the cost was purely generation. 4,547 ms is 27.6 tiles of slip,
hence 11 decisions, 7 wall moves and 290 points.

The mechanism is specific: **worked examples teach response shape.** The examples
prompt shows four one-word answers and gets a one-word answer; the procedure prompt
shows arithmetic tables and gets arithmetic. Which also retires an earlier conclusion
here - the four worked examples were added to force terseness, judged to have failed,
and credited only with crossing the cache threshold. They were doing the terseness job
the whole time; there was simply no contrast to see it against until a prompt without
them produced 417 tokens.

**A prediction that was wrong, usefully.** The strategy prompt was expected to run at
~3.1 s because it sits under the 4,096-token cache minimum. It ran at 538 ms. "Uncached"
had been conflated with "slow": the 3.1 s figure came from the uncached *4,800-token*
prompt, and a 2,400-token prompt simply prefills quickly. Caching matters for large
prompts; a small prompt does not need it. That accident is what produced the matched
latency above.

##### A flaw still live in the best-scoring prompt

`board-examples` tells the model to judge ghost distance by adding the column
difference to the row difference. **That is measured to be wrong** - two ghosts at
Manhattan 6 and 17 from Pac-Man were both exactly 12 steps away through the maze - and
now that a board is supplied, counting along the open path is possible. It is left in
place rather than edited because the 2,000 above was measured with it, and the fix
belongs in a successor prompt where it can be measured rather than assumed.

##### Two corrections to figures used earlier in this document

- **The payload is 717 tokens, not ~310.** Measured from API token counts. ASCII art
  tokenises at roughly 1.5 chars/token rather than 3.5, because the maze is mostly
  single-character tokens. Every cost estimate above that predates this was
  understated by about 2.3x - Haiku's game was ~$0.22, not the $0.108 first reported.
  Relative comparisons hold; absolute figures were low.
- **`claude-sonnet-5-5` refuses `temperature=0`**, raising rather than ignoring it.
  That is not cosmetic: temperature 0 is what keeps "a seed is a sample" true (§3.1),
  so a model that refuses it cannot be replayed and its scores carry extra variance.
  The agent now tries the requested temperature, falls back without it, and records
  the outcome in `agent.deterministic` so a run says which it got.

##### What is still in the way

47% of real turns are refused. At 558 ms Pac-Man slips ~3.4 tiles per decision, so
**half the decisions still arrive after the junction they applied to**. That is the
remaining gap, and it is latency rather than judgement - the model produced zero
violations and zero substitutions across 66 decisions.

### 9.8 The shift: from reacting to planning

Every rung up to here is **purely reactive**. Each answers "which way now?" from the
current frame and keeps no notion of what it is trying to do - including the LLM
rungs, which are stateless by definition, and `ghost-aware`, which recomputes from
scratch at every junction. Nothing in this project has ever had a plan.

That shows up in the measurements. The composite Jev rungs took **2.5-3.5 decisions
per distinct tile** and accepted only **56% of their turns**, at latency identical to
the agents that did neither - they were re-deciding and abandoning, not acting late.

And it shows up as money left on the table. Measured over 100 games (§4.6 of
ARCHITECTURE.md), early in a level at least one ghost is in the top-right **94%** of
the time and the bottom-left **3%** - while `ghost-aware`, the project's strongest
policy at a mean of 4,083, spends its early game **58% in the bottom-right and 14% in
the bottom-left**. It ignores the one quadrant that is nearly empty. That is the first
concrete evidence a plan has something to win rather than just something to try.

#### `jev-planner`: the division of labour the data supports

| owner | responsibility |
|---|---|
| **code** | the arithmetic and the priors - exact dot counts per region, exact BFS distances, ghost positions, frightened flags, 199 attributed deaths, measured occupancy |
| **Jev** | the judgement arithmetic cannot settle: given those numbers, which plan is worth committing to |
| **code** | execution - `ghost-aware`'s BFS routing and danger penalty, aimed at the goal |

#### The four goals

Every goal carries **exact facts**, computed in code and never asked of the model.
Jev sees the facts and the names; it does not estimate any of them. Goals are offered
only when they exist, so the option set changes shape as the board does.

**1. `clear_<region>` - eat the dots in one quadrant.** The maze is split in four on
`row < 16` and `col < 14`, offered once a region holds at least `REGION_FLOOR = 4`
dots so a nearly-finished quadrant stops being a plan. Facts: `dots` remaining,
breadth-first `distance` to the nearest of them, `ghosts_now`, `ghosts_if_committed`
and the `deaths` attributed to that region across the 100 recorded games. This is the
only goal that encodes the ghost-occupancy work, and the only one that is really a
*plan* rather than a reaction.

Shown for the opening board, which is where the facts are most legible:

| goal | dots | distance | ghosts now | if committed | deaths |
|---|---|---|---|---|---|
| `clear_top-l` | 74 | 15 | 34% | 82% | 43 |
| `clear_top-r` | 74 | 12 | **94%** | 78% | **63** |
| `clear_bot-l` | 73 | 2 | **3%** | 10% | 57 |
| `clear_bot-r` | 73 | 0 | 13% | 15% | 60 |

**2. `energizer_<col>_<row>` - take a specific power pellet.** One goal per uneaten
energizer, four at the start. Facts: its `tile`, the `distance` to it, and
`ghost_distance`, the distance to the nearest *lethal* ghost on the playfield. The
judgement being asked for is the one `ghost-aware` explicitly declines to make - its
docstring files energizer timing under "deliberately left out" - namely that a pellet
is a weapon when ghosts are closing and 50 wasted points when they are not.

**3. `hunt` - chase the edible ghosts.** Offered only while `frightened` is set and
the flash latch is clear, with the live edible ghosts as targets. Facts: `distance` to
the nearest. Worth 200/400/800/1,600 for successive ghosts in one window, against 10
for a dot, which is why the scoring section of the question states those numbers.

**4. `escape` - break contact.** Offered whenever any lethal ghost is on the
playfield. Its targets are every open tile on the tunnel row, which ghosts traverse at
reduced speed, so "escape" means *reach the ground where you are faster than they
are* rather than simply "move away". Facts: `ghost_distance`.

`hunt` and `escape` are reactions with a goal's interface; `clear_region` and
`energizer` are the two that genuinely commit to something.

**Deliberation becomes affordable because it is no longer per junction.** A goal is
held until achieved, invalidated by a mode change, or stale after 240 frames. Replaying
those triggers against the 100 recorded games gives **22 replans per game** (range
12-44), which is about a quarter of all junction decisions - and `stale` dominates at
15.2 against 6.0 for mode changes, so the timer does most of the consulting rather than
the game. A shorter LLM-length game sees `stale` fire ~6 times instead, so expect
10-15. (An earlier version of this section said "roughly ten plans"; that was measured
on nothing.)

It is also the dithering fix, structurally: between replans there is nothing to
re-decide.

**The opening plan is chosen before play begins.** The coin-and-start sequence is dead
time with the real starting board on screen and nothing moving, so the first plan is
requested there. That keeps Jev the only thing choosing goals - a code-chosen default
would have been simpler but would have put a fixed rule inside the agent, confounding
the control the next section asks for.

**A lost plan request costs one plan, not the game.** The request times out at 2 s with
one retry, and a failure is absorbed by carrying on with the plan already in hand -
routing re-runs from the current tile every decision, so a held goal stays coherent.
Both were defects: `JevClient`'s 20 s default with three retries could spend **80
seconds** on one lost packet, around 4,800 frames under `realtime`, and a failure used
to re-raise - which the runner turned into a substituted HOLD, and with no goal yet
would retry and fail on every subsequent decision until the consecutive-failure limit
aborted the run.

**The previous Jev rungs had it backwards.** They asked Jev to *estimate distances
off an ASCII grid* - perception, on quantities we read exactly from RAM and compute
exactly by BFS. That is why their scores came back in narrow mid-scale bands with
0.05-0.34 confidence. Perception is the one thing not to outsource.

#### The prior is observational, and that took three corrections to state honestly

The useful number is not "how occupied is this region" but "how occupied will it be
once I go there", because ghosts follow. Getting that comparable took three passes,
each of which would have fed the model a quietly wrong figure:

1. Averaging the four ghosts' individual conditionals against an *any-ghost* live
   figure reported the top-right as 94% now and **56% committed** - i.e. that
   committing made it safer.
2. Fixing the units but blending phases still gave 94% against **74%**, because the
   top-right's decay from early to late was masquerading as the same thing.
3. Matching units *and* phase gives 94% against **78%** - still lower, and this time
   the data is telling us something real.

That residue is **selection bias, and it is not fixable from this dataset.** The
driver avoids danger, so the moments it spent in a region are disproportionately the
moments that region was clear - it went there *because* it was safe. So
`ghosts_if_committed` is a **floor, not a forecast**, and both the question and a
test say so. A causal version would need a policy that commits to regions regardless
of danger and measures what happens, which is a different experiment.

What survives is the comparison that matters: early, the bottom halves sit at **10%
and 15% committed against 82% and 78% for the top halves**. The bottom stays roughly
three times safer even after the ghosts follow, so "clear the bottom first" holds up
under the conditional rather than being an artefact of nobody going there.

#### First game: 3,810

One game, seed 20001, real time at human speed:

| agent | score | decisions | p50 | real turns | dots | tiles | frames |
|---|---|---|---|---|---|---|---|
| jev-board flat | 1,420 | 74 | 179 ms | 81% | −167 | 38 | 1,458 |
| jev-board structured | 1,680 | 66 | 183 ms | 76% | 130 | 35 | 1,416 |
| jev-composite | 760 | 101 | 175 ms | 56% | 74 | 29 | 1,333 |
| jev-offense | 950 | 96 | 184 ms | 57% | 82 | 39 | 1,440 |
| haiku board-examples | 2,000 | 66 | 558 ms | 47% | 113 | 50 | 992 |
| **jev-planner** | **3,810** | 103 | **1 ms** | **89%** | **174** | **65** | **2,101** |

Several things moved together, which is what makes it more than a lucky seed.
`decide()` has a **1 ms median** - most junctions are pure breadth-first search with
no network call, and only the p95 of 248 ms shows the replans - which is a flaw, not a
feature, and is fixed below. **89% of real turns
accepted**, against 47-81% before: latency has stopped costing turns. It survived
**2,101 playing frames** against Haiku's 992, ate **174 dots** against a previous best
of 130, and visited **65 distinct decision tiles** - the measurable signature of
covering the board rather than orbiting a corner. Life one alone scored 2,440, more
than any complete game by any other LLM agent.

It lands between `dot-seeker` (3,401) and `ghost-aware` (4,316), though those are
220-game lockstep means against one realtime game, so that is orientation and not a
ranking.

**Jev was consulted 24 times** - 23 at junctions plus the priming call - on 22% of
decisions, for 5.2 s of a 42 s game. That matches the 22 predicted from replaying the
triggers offline.

**All three deaths were Pinky**, at (21,15), (14,12) and (15,6): all in the top half,
two of them beside the ghost house. So it dies where the occupancy data says it is
most dangerous, which suggests plans are sending it north before the safe south is
cleared.

#### A replan storm, and a bug this project already fixed once

The plan calls arrive in bursts - frames 818, 830, 841, 842, 843, 855, then 1095,
1108, 1109, 1110, 1118 - some on consecutive frames, and life 1 took 18 of the 23.

`frightened_flashing` is instantaneous and **oscillates roughly every 14 frames**;
`ghosts.py` says so, and `ghost-aware-frightened` latches it for exactly this reason.
The planner used the raw flag as part of its mode signal, so every flicker counted as
a mode change and bought a plan request. Latched now, which should cut the call count
and stop the agent re-deciding its whole strategy several times a second during a
frightened window.

#### Two loops, and two hooks that never ran

Both planners stalled on something, and the 248 ms p95 above is the visible half.

**The planner blocked the executor.** `decide()` called Jev inline, so every replan
froze input for the whole round trip - about fifteen frames of Pac-Man coasting, 23
times a game. Both loops now run at their own speed: the executor answers every state
packet by routing to the plan it currently holds and never waits for anything, while
the planner runs on its own thread, one request at a time, leaving its answer to be
swapped in by the next decision.

What makes that sound is a property of **goals** rather than of the model: a
*direction* chosen twelve frames ago is wrong, because Pac-Man has left the tile, but
"clear the bottom-left" is just as true twelve frames later. Latency stopped being a
constraint on model choice precisely because the slow half of the agent was made
coarse. The cost of a slow model is now paid in plan freshness, which is recorded as
`plan_lag` - measured **p50 of 12-16 frames**, i.e. the round trip itself - instead of
in frames of lost control.

Two guards keep staleness from becoming incoherence: a plan older than 150 frames is
discarded, and so is one whose frightened mode has passed, since a plan to hunt is
worthless once the window has closed. One request in flight at a time, because `stale`
fires on a timer and would otherwise queue a fresh request every decision behind a
slow reply.

**And priming never once fired.** The agent was supposed to fetch its opening plan
while the game was firing up. That code lived inside `decide()`, and the runner only
asks an agent to decide while `view.in_play` - so in every game ever run, `decide()`
was called *only* at playing junctions, the priming branch was unreachable, and the
first decision of each game blocked on a plan it was meant to already have. The
counters reported `primed: false` the whole time and nothing failed.

Two separate guards had to go for this to work, and the second is the instructive one:

- `if not view.dots: return` - the tilemap is only sampled once play has begun
  (`needs_field` is gated on `game.in_play`), so the dot set is *always* empty
  before the first life. Waiting for it was waiting for something that cannot
  arrive. The pre-play board needs no sampling anyway: every dot is still there,
  so the full maze is exact rather than approximate.
- the hook's location. Priming now runs from an explicit `prime(view)` lifecycle
  hook that the play loop calls on pre-play frames.

**A test asserted the wrong behaviour and passed for that reason.** It said "no dot
set means the tilemap has not been sampled yet; planning off that would be planning
off nothing" - premise right, conclusion wrong - so it defended the bug. That is the
second time this project has had a green test encoding my own mistaken assumption,
after the Sonnet temperature fake that raised in `__init__` where the real client
raises at invoke. Both times the test was the reason the bug survived.

| | before | after |
|---|---|---|
| `decide()` p95 | 248 ms | **5.8 ms** |
| `decide()` max | 314 ms | **7.6 ms** |
| real turns accepted | 89% | **100%** |
| opening plan | blocking first decision | **primed, 0 stalls** |

Agent-reported counters now reach `summary.json` through an optional `stats()` method,
which is how `primed: false` became visible at all. Before that, plan adoption,
discards and lag were only readable by poking at the object in a REPL.

#### Four faults found by watching it play

Observed live, then traced. Each one was invisible in the summary statistics - the
scores were 2,820-4,840 throughout and nothing errored.

**1. `clear_region` barely steers, and the tie goes to UP.** Watched behaviour: almost
every game opened left-then-up and lost life 1 to Pinky. The plan is not at fault -
asked for the opening board six times, Jev returns `clear_bot-r` every time at
**0.72-0.75 confidence**, the highest recorded anywhere in this project, and the
bottom is exactly where it should start. The *routing* is at fault:

```
goal clear_bot-r, Pac-Man at raw (15,24), 73 target dots
  UP     -> raw(15,23)  cost=0
  LEFT   -> raw(16,24)  cost=0
  RIGHT  -> raw(14,24)  cost=0
chosen: UP
```

`_route` scores a move by breadth-first distance to the *nearest remaining target*.
Standing inside the region being cleared - the normal case for this goal - every
neighbouring tile holds a dot, so every move costs 0 and the goal exerts **no
gradient whatsoever**. The tie then falls through to `next(m for c, m in scored if c
== best)`, i.e. the first entry of `view.legal_moves`, which is `UP`. Pac-Man walks
out of the safe bottom toward the ghost house because of list order.

This is measurable in the opening moves. The four games where priming was broken
opened `UP LEFT DOWN RIGHT DOWN...` into rows 24-27-30 and life 1 was worth
1,770-2,650 over 918-1,447 frames. The two games where priming worked opened `UP LEFT
LEFT UP UP` to raw (21,15) - which is `top-r`, the 94%-occupied quadrant with 63
recorded deaths - and threw life 1 away for **160 points in ~250 frames**, to Pinky,
both times. **Fixing priming made the opening worse**, because it handed a correct
plan to a router that could not express it.

**2. Ghosts are ignored until three steps away.** Same root cause. The danger penalty
only engages inside `DANGER_RADIUS = 4`, and those constants were tuned for
`ghost-aware`, where the dot term is a real board-wide gradient and danger is a
*modifier* on it. Here the goal term is flat 0 inside the region, so danger is the
**only** discriminator - and outside three steps there is no discriminator at all.
Roughly half a second of warning at Pac-Man's speed.

**3. Energizers are spent before the house empties.** At level 1 inky leaves at 30
dots and clyde at 60, so all four ghosts are loose only after 60. Ghost-eat events
(+200 and up, which require a pellet shortly before) land at **40, 47, 47 and 55
dots** across four games, and usually buy exactly one ghost - the signature of a
wasted window. The `energizer` goal's only threat fact is `ghost_distance`, the
distance to the nearest ghost *on the playfield*; a ghost in the house is simply
absent from it, so a board with two ghosts still housed looks identical to a safe
one. At prime time it is `-1` for "no ghosts at all", which reads as maximum safety
rather than "the level has not started". Nothing anywhere tells the planner how many
ghosts are still in the house, although `samples/ghost-occupancy.json` measured it:
clyde is housed 74% of the time and inky 50%.

**4. The region names are mirrored against the board Jev sees.** `region_of` splits on
raw `col < 14` for "l", but the board is rendered to the model as `FLIP_COLUMN -
column` because of the cabinet's 90° rotation. So every region named `-l` is the
screen's **right** half, and the question's own prose - "the bottom-left reads 3% now
and 10% committed", "at least one ghost is in the top-right 94% of the time" - labels
the opposite half of the picture Jev is looking at. The attached numbers are all
computed in raw coordinates and are internally consistent, so this corrupts the
*label*, not the facts; but Jev sees both the board and the name, and this is the
third time this project has been bitten by that rotation after `maze.STEPS` and the
model-facing tile coordinates. The vertical axis is unaffected - rows are not
flipped - so it does not explain fault 1.

Faults 1 and 2 are one defect wearing two hats: **a `clear_region` goal needs a cost
that still has a slope once you are inside the region.** Distance to the nearest dot
cannot provide one. Dots remaining in the direction of travel, or distance to the
region's uncleared centre of mass, both would.

#### What the four fixes did

**1. `clear_region` gained a gradient.** The cost keeps `ghost-aware`'s distance to
the nearest remaining target and adds `REGION_PULL = 0.5` times the steps to the
region's uncleared centre of mass - a real tile near the centroid, not the centroid
itself, which can land in a wall. Both terms are in maze steps, which is what lets
them be added and what lets the danger constants keep their meaning. At 0.5 the pull
decides ties and biases without overriding a genuine step of progress.

```
goal clear_bot-left, Pac-Man at raw (15,24), core raw (20,24)
  UP     nearest=0  core=6  cost=3.0
  LEFT   nearest=0  core=4  cost=2.0     <- chosen
  RIGHT  nearest=0  core=6  cost=3.0
```

**2. The danger ramp reaches eight steps at the same peak.** `PLAN_DANGER_RADIUS = 8`
with `PLAN_DANGER_PEAK` pinned to `ghost-aware`'s one-step penalty, so the reach
changes and the strength does not. A ghost four steps along the dot-rich direction now
diverts Pac-Man, where before it was outside the radius and contributed nothing.
`DANGER_OCCUPIED` is still imported, so what standing on a killer costs has one
definition.

**3. Energizer goals now see the house.** `ghosts_housed`, `ghosts_loose` and the
names of the caged ghosts are attached as facts, and the question says that a pellet
taken while ghosts are housed throws away that share of the window, that inky leaves
at 30 dots and clyde at 60, and that `ghost_distance: -1` is the *least* urgent case
rather than the safest moment. `code-planner` gets the same fact as an explicit
`HOUSED_GHOST_DISCOUNT`, because a control that cannot see what the treatment sees is
not a control.

**4. Labels now match the board.** `SCREEN_REGION` translates the raw region key to
the half of the screen it actually is, applied to goal names and the `region` fact
only; energizer names and tiles go through the existing `flip_tile`, imported rather
than restated. The measured data keeps its raw keys, because
`samples/ghost-occupancy.json` and `tools/analyse_ghost_traces.py` are written that
way and re-labelling data to match a view is how the two drift apart. The question's
prose was rewritten into the same frame, and a `frame_of_reference` instruction now
states that the labels and the picture agree.

**Jev's confidence on the opening board rose from 0.72-0.75 to 0.79-0.85** across six
asks each, which is the clearest evidence that the mirrored labels were costing real
certainty rather than being a cosmetic defect. It is also the only confidence this
project has recorded above TypeSafe's 0.6 action floor by a clear margin.

**The opening is now a deterministic bottom sweep.** `LEFT LEFT DOWN LEFT UP LEFT`
through rows 24-27, identical in all four games played afterwards and identical for
both planners:

| | life 1 points | life 1 frames |
|---|---|---|
| primed, before the fixes | 160, 160 | ~250, ~250 |
| after the fixes | 2,760 / 2,200 / 3,710 | 1,479 / 1,170 / 1,579 |

Three games is this project's functional check, not a sample - the full games came in
at 4,440 / 4,160 / 3,960 with the control at 3,620, and the within-agent spread
already measured is wider than that. What the three games *do* establish is
behavioural and visible in the move trace: Pac-Man clears the bottom first and life 1
stops being thrown away.

Ghost-eats now arrive in **pairs** - 200 then 400 within one window - where before
each pellet bought a single ghost.

**Fix 3 is correct and insufficient, and the trace says why.** Energizers are still
being eaten at 17-28 dots, with inky and clyde still housed. But no `energizer` goal
chose them: raw `(26,24)` and `(1,24)` sit on **row 24, Pac-Man's own starting row**,
in the bottom corners, so the bottom sweep walks straight over them. `(26,24)` appears
in the first eight tiles of every post-fix game. Energizers are not members of
`view.dots`, so they are never *targets* of a `clear_region` goal - they are simply
collateral on the path to one.

So the remaining half of this fault is a routing question rather than a planning one:
a `clear_region` route should probably treat an uneaten energizer as a tile to step
around unless an `energizer` or `hunt` goal is live. That is not done.

#### Energizers as collateral, and the no-reversal maze

Fix 3 gave the planner the facts and changed nothing, because no `energizer` goal was
choosing the pellets. Three attempts were needed, and the first two failed for
reasons worth keeping.

**Attempt 1 - toll the route.** `pathing.distance_field` gained an optional per-tile
`toll`, which turns the multi-source BFS into a uniform-cost search. A toll is a
price, not a veto: the maze has corridors with no alternative, and a goal that cannot
be reached is worse than a pellet spent early. `ENERGIZER_TOLL = 20` for any uneaten
energizer the current goal is not trying to eat - `clear_region` pays, while
`energizer`, `hunt` and `escape` do not, since eating a pellet while running from a
ghost is the opposite of wasting it.

It did not work, and a fixture was why: the tests set `dots = all_open_tiles()`, which
*includes* the energizer tiles, so every region goal legitimately targeted them and
the toll could never apply. In the game they are disjoint - `vram.dots_remaining`
matches `TILE_DOT`, `energizers_remaining` matches `TILE_ENERGIZER`. The second
fixture in two commits to hide the behaviour under test, after the one that hard-coded
`heading=RIGHT` and so dropped the reversal from `legal_moves`.

**Attempt 2 - charge for momentum.** With the fixture corrected the toll applied and
the pellet was *still* eaten at ~10 dots, under a `clear_bot-left` goal - which the
new plan notes said outright. Raw `(26,24)` is not a chokepoint; nothing in the maze
is reachable only through it. The mechanism is that **decisions only happen at
junctions and corners, so entering a corridor commits to traversing it**. `(26,24)`
is itself a corner, so the first decision taken on it is the one after it has been
swallowed, and the junction before sees a perfectly good dot one step in that needs
no crossing of the pellet. So `forced_run` walks forward from each candidate
destination and the move is charged for anything it commits to crossing.

Still not enough, and the reason is the most interesting thing here.

**Attempt 3 - a junction is not a decision if there is only one way out.**
`forced_run` was stopping at `maze.is_decision_point`, and the trace showed decision 6
of a real game at raw `(24,24)` with `legal=['LEFT']` - **one legal move.** Pac-Man
cannot reverse, so a tile the maze calls a junction can still offer no choice at all:
entered from below, `(24,24)`'s only exit is towards the energizer corner two tiles
on. The no-reversal rule makes the maze effectively a *directed* graph, while every
distance field in this project is computed on the undirected tile graph. Dropping the
`is_decision_point` test and walking while there is exactly one onward neighbour
captures it.

| | incidental windows | chosen windows | score |
|---|---|---|---|
| route toll only | 2 | 1 | 3,180 |
| + momentum, stopping at junctions | 3 | 3 | 6,940 |
| + walking through one-exit junctions | **0** | 1 | 2,310 |
| same, again | **0** | 1 | 2,030 |
| same, again | **0** | 1 | 2,030 |

**It works, and it cost points.** Incidental consumption is gone - zero across three
games, against two or three per game before. But total windows fell from four to six
down to **one**, and a window is where the large numbers live: 200, 400, 800, 1,600
against a dot's 10. The pellets that used to be wasted were at least being *used*.

So the routing fix has exposed a planning deficiency it did not cause: the agent
chooses an `energizer` goal about once a game, and now that nothing eats pellets by
accident, that is how many windows it gets. The next move is to make the planner
choose them deliberately and often, not to loosen the toll - though `ENERGIZER_TOLL`
being too high for the detours it causes is untested either way, and three games at
~2,100 against earlier games of 6,940 and 4,840 settles nothing about score.

#### Capturing the plan, so a death can be attributed to it

Decision records held the move and its outcome but **nothing about the intent**, which
is why the opening fault had to be found by replaying `candidates()` offline against a
synthetic board. `JevPlannerAgent.note()` now writes the active goal - name, kind,
`held_frames`, the facts behind it, and whether a replacement plan was in flight -
into every decision record, via an optional `note()` hook the play loop calls. Agents
without one are unaffected and their records keep their old shape.

`tools/analyse_plans.py` reads it back. The question it answers that nothing else
could is **whether a frightened window was chosen or stumbled into**: a `hunt` goal
can only exist while `frightened` is set, so a pellet was eaten moments before, and
the goal running in the preceding decisions says which. Counting decisions taken
standing on a pellet tile cannot measure this - momentum carries Pac-Man across a
tile without any decision being taken on it, which is exactly how I first mismeasured
it as "zero pellets eaten" in a game that had plainly hunted ghosts.

It also reports which plans get Pac-Man killed and how long they had been held. In the
first game analysed, all three deaths came under `clear_bot-right`, held 233, 145 and
12 frames.

#### Ten games, and the finding that reframed the agent

Ten games at human speed, seeds 1337-1346, for 2.5 cents: **3,690 / 1,270 / 4,780 /
5,080 / 3,970 / 2,720 / 3,410 / 2,830 / 5,640 / 6,130.** Mean 3,952, median 3,830,
stdev 1,486. **No game reached level 2**; the best ate 229 of 243 consumables, ten
dots short.

One number explains most of the rest:

> **The top half of the board was the plan for 13 of 775 `clear_region` decisions -
> 1.7% - and it holds 110 of the 239 dots.** Twenty-one of thirty deaths happened up
> there.

Pac-Man is in the top constantly, but always under `escape`, `hunt` or `energizer` -
never *on purpose*. Nearly half the board was reachable only by accident, which is
why no board ever finished.

The cause is the ghost-occupancy prior working exactly as designed. The top regions
present as 46-65% occupied with 53-76 recorded deaths; the bottom as 3-13%. Jev
correctly refuses the top every time, and nothing on the other side of the scale ever
said what refusing it costs. **The prior describes where the ghosts are, not where the
points are** - and it was measured from `ghost-aware`, which never cleared a level
either. The measurement that made the planner work is also what stopped it finishing.

What else the records said, with the plan notes now attached to every decision:

- **Median longest barren run: 22 consecutive decisions eating nothing**, and 44-75%
  of all playing frames ate nothing. One game spent 37 straight decisions under
  `hunt`, another 39 under `escape`.
- **`achieved` fired seven times across ten games** against `stale`'s 101. Goals
  essentially never completed; they timed out.
- **Twenty of thirty deaths ate zero dots in their final segment**, and those
  segments ran 112-198 frames. Not greed - travel.
- **Eight of thirty deaths happened under an `energizer` goal**, several in the top
  corners, with pellets chosen from up to 29 steps away.
- **Seven of twenty-six frightened windows scored no ghost points at all**, while
  windows are 39% of everything scored (15,450 of 39,520).
- `escape` took 215 decisions (14.8%), killed Pac-Man five times, and **two games
  ended in sustained escape** with 31 and 41 dots still on the board.
- Mid-game confidence ran 0.45-0.63, well below the 0.79-0.85 the opening board gets.

#### Eight changes

| # | change | what it answers |
|---|---|---|
| 1 | **`finish_level` goal** - every remaining dot, no floor, offered below `FINISH_DOTS = 60` *or* whenever no region clears the floor | nothing owned the board; the remnant belonged to nobody |
| 2 | **`share_of_remaining_dots`** on every region, in the same `%` units as the occupancy figures | the prior had no counterweight |
| 3 | **the `REGION_FLOOR` hole and the `or targets` fallback** - a cleared region now routes to real remaining dots, not remembered ones | 22-decision barren runs; patrolling cleared ground |
| 4 | **`route_danger` and `route_crosses`** on region, energizer and finish goals - the closest the shortest path comes to a live ghost, and which halves it crosses | eight deaths in transit; every fact described the destination |
| 5 | **`ghosts_closing`** - which killers' gap to Pac-Man actually shrank since the last decision, plus `PLAN_DANGER_CLOSING` weighting them in the router | the ramp was distance alone; a receding ghost scored like one closing head-on |
| 6 | **ghost gaps and pursuit in `note()`** | whether a death was under pursuit could not be told apart afterwards |
| 7 | **`escape` is achieved at `ESCAPE_CLEAR = 8` steps**, and prefers tunnel stretches that still hold dots | a sink: 215 decisions, five deaths, two games ended inside it |
| 8 | **`window_age_frames`, `prey_distances`, `edible_ghosts`** on `hunt` | seven windows scored nothing; nothing said whether a ghost was catchable |

Three of these needed care rather than code:

**`finish_level` must not toll the energizers.** They are not dots, so they are never
its targets - and tolling them would leave four pellets uneaten and the level
permanently unfinished, which is precisely the opposite of the goal's purpose.

**The window's age is tracked, not read.** There is no frightened timer at any
verified address, so `_window_age` counts frames since `frightened` went true. It is
deliberately an *age* and not a remaining time: the window shortens with the level,
and converting one to the other would be inventing a number and presenting it as
measured.

**`route_danger` of -1 means no killer is on the playfield**, which is the *safest*
case. Read as "zero steps away" it would invert the fact completely, so both the
question and `code-planner`'s `_route_factor` say so explicitly.

`code-planner` received the same facts - `SHARE_WEIGHT`, `FINISH_VALUE`,
`ROUTE_RISK_RADIUS`, a closing requirement on escape - because a control that cannot
see what the treatment sees is not a control.

#### The same ten seeds again

Seeds 1337-1346, identical conditions: **1,760 / 5,780 / 3,540 / 2,790 / 2,790 /
5,780 / 2,110 / 2,790 / 9,700 / 3,670.**

**A level got cleared.** Three of the ten games reached level 2, where none of ten
had before, and game 9 ate **441 dots** - nearly two full boards - for **9,700**,
58% above the project's previous best of 6,130.

**The score did not measurably change.** Mean 3,952 to 4,071, which is +3%, while the
standard deviation went 1,486 to 2,406 - a standard error of about 760 on ten games.
A 119-point difference is noise. The **median fell**, 3,830 to 3,165. What changed is
the shape of the distribution: a much higher ceiling, a slightly worse floor, and a
capability that was previously absent.

Every behaviour the eight changes targeted moved the intended way:

| | before | after |
|---|---|---|
| games reaching level 2 | **0/10** | **3/10** |
| top half chosen as a plan | 13 decisions (1.7%) | **125 (13.5%)** |
| `achieved` replans (goals completed) | 7 | **38** |
| `escape` decisions | 215 (14.8%) | **69 (4.4%)** |
| deaths under `escape` | 5 | 2 |
| frightened windows scoring nothing | 7 of 26 | **1 of 26** |
| deaths in transit to a pellet | 8 | 5 |
| median longest barren run | 22 decisions | 19 |
| best score / most dots | 6,130 / 229 | **9,700 / 441** |

What it cost: confidence fell from 0.55 to **0.46** - more live options make for harder
choices, and it is further below TypeSafe's 0.6 floor than before. Plan calls rose
with the extra `achieved` triggers, so cost went $0.025 to $0.041 for ten games.
`decide()` p95 went from ~5 ms to 11.8 ms, since `candidates()` now runs a
`path_to_nearest` per goal for `route_danger`; turn acceptance stayed at **100% in all
ten games**, so none of that reached the controls.

#### The new dominant failure, and it announces itself

Games 4, 5 and 8 scored **exactly 2,790** on three different seeds, with near-identical
per-life splits of 900 / 1,640 / 250. The frame counts differ (3,322 / 3,159 / 3,202)
so these are not the same game - they are three different games converging on the same
failure. All three spent their **final twenty decisions entirely under
`clear_bot-right`**, and ended with 60, 71 and 69 dots still on the board.
`clear_bot-right` now accounts for **12 of 26 attributed deaths**, the single largest
cause.

So the agent has traded one over-commitment for another: it no longer refuses the top
half, but it now over-commits to the screen bottom-right and dies there. `stale` at
240 frames is still the dominant replan trigger (110 against `achieved`'s 38), which
means a bad plan gets four seconds of Pac-Man's life before anything reconsiders it.
That is the next thing to look at, and three identical scores is an unusually clean
signal to start from.

#### Four more fixes, and asking the right question first

`clear_bot-right` was the obvious suspect - 12 of 26 attributed deaths - and it was
innocent. Deaths **per 100 decisions** said so: 2.8 for `clear_bot-right` against 6.2
for `energizer_1_24`, 3.8 for `energizer_26_4` and 2.9 for `escape`. It also had the
highest dots-per-decision of all eleven goals (1.81). Its deaths were **exposure**: it
had 428 decisions, more than anything else. Neither "tactical work" nor "refine when
it is chosen" was the answer, and the per-100 normalisation is what separated the two.

What the ghost gaps in the records actually showed:

**The threat detector had a blind spot I had built in.** Blinky's gap before game 4's
life-1 death ran **9, 9, 9, 9, 9, 3, 3, 3, 4, 4 -> dead.** A one-step derivative
flagged it for a single decision on the 9->3 step and then went silent for four more
while the ghost held station three steps away. Five of the ten games died with that
signature. A pursuer *keeping pace* is the most dangerous state in the game and a
derivative cannot see it. So threat is now `gap <= HOLDING_GAP` **or** the gap
shrinking over `TREND_WINDOW = 4` decisions, and the fact was renamed
`ghosts_threatening` because the meaning genuinely changed.

**Pursuit was invisible after a frightened window.** `_track_ghosts` wiped the gap
history while frightened, so the first decisions after a window had nothing to compare
against - every ghost read as harmless at the moment they became dangerous again.
Seven of eight "nothing closing" deaths were exactly there. Gaps are now tracked for
every ghost on the playfield whatever its state; only whether it *threatens* depends
on edibility.

**The death was settled before the fatal decision.** At gap 3 in a corridor every
legal move carries the same penalty, so the choice is already irrelevant - Pac-Man is
trapped, and what killed him was entering the corridor. `forced_run` already knew how
far a move commits him with no say; it was being used for energizers and not for
ghosts. Danger is now scored over the **whole committed stretch**, plus
`COMMIT_WEIGHT` per committed tile while a killer is within `COMMIT_GAP`.

**`finish_level` had the flat-gradient fault all over again** - 0.26 dots per decision,
four times worse than any other goal, because its targets span the board so
distance-to-nearest is ~0 everywhere. `dense_core` picks the fullest quadrant first,
then its centre: `region_core` of a board-wide set lands near the ghost house, in no
cluster at all.

#### Three runs of the same ten seeds

| | baseline | eight changes | four fixes |
|---|---|---|---|
| mean | 3,952 | 4,071 | **4,277** |
| **median** | 3,830 | 3,165 | **4,345** |
| stdev | 1,486 | 2,406 | 1,718 |
| games reaching level 2 | 0/10 | **3/10** | **3/10** |
| best score | 6,130 | **9,700** | 6,790 |
| `clear_bot-right` deaths / per 100 | 7 / 1.8 | 12 / 2.8 | **3 / 0.5** |
| `achieved` replans | 7 | 38 | **116** |

The third run is the first that is good rather than merely capable. **The median rose
1,180 points over the eight-change run and 515 over the baseline**, variance came back
down from 2,406 to 1,718, and the three level clears were kept. `clear_bot-right` went
from the single largest cause of death to the **safest goal with real volume** - 0.5
deaths per 100 decisions across 580 decisions - which is the clean confirmation that
the problem was commitment and perception, not the goal.

`achieved` now rivals `stale` (116 against 119), where it fired seven times in ten
games originally. Goals complete instead of timing out, which is what the whole
two-tier design was for.

Honest about the score: at stdev ~1,700 the standard error on ten games is ~540, so
the 325-point mean gain is inside noise. The *median* shift and the per-goal death
rates are the load-bearing numbers, and the identical-score cluster - three games at
exactly 2,790 - simply disappeared.

#### Two regressions this introduced

**`escape` is churning.** 254 decisions (12.8%), back up from 69 (4.4%), with a
**median hold of zero frames**: chosen, found already satisfied on the very next
decision, replanned, chosen again. `ESCAPE_CLEAR = 8` is close enough to
`HOLDING_GAP = 5` that the condition for wanting escape and the condition for having
achieved it nearly overlap, and the wider threat detection made escape attractive far
more often. **The two thresholds need hysteresis** - the gap that makes Pac-Man want
to run has to be clearly smaller than the gap that counts as having got away. It is
also the least productive goal with volume (0.48 dots per decision) and five of the
thirty deaths. Most of the plan-call growth - 243 to 329, $0.041 to $0.057 - is this
churn.

**`finish_level` is still barely used:** 35 decisions (1.8%). The pull more than
doubled its productivity (0.26 to 0.57 dots per decision) but it is rarely the plan,
and windows scoring nothing went back from 1 of 26 to 6 of 29 with incidental pellets
up from 5 to 8. The energizer goals remain the most lethal per decision in the agent
(`energizer_26_4` at 5.1 per 100).

#### Tried and reverted: escape hysteresis and removing the finish pull

Reverted in `197659a`, kept here because both halves are measurements worth having.
The code is in `d150b7a` if either is picked up again.

**Escape hysteresis worked on its own terms.** `ESCAPE_TRIGGER = 6` to be worth
choosing, `ESCAPE_CLEAR = 12` to count as escaped, and no longer offered merely
because a killer exists somewhere:

| escape | before | after |
|---|---|---|
| median hold | **0 frames** | 48 frames |
| dots per decision | 0.48 | **0.79** |
| share of all dots eaten there | 5.3% | **8.1%** |
| frames spent in it | 12.3% | 12.1% |
| deaths / per 100 decisions | 5 / 2.0 | 7 / **3.4** |

The churn is genuinely gone and productivity nearly doubled at no extra time cost. It
also got more lethal, which is the price of persisting in a goal rather than
abandoning it instantly. `ESCAPE_CLEAR = 12` is probably too far; 9 would keep the
hysteresis without holding Pac-Man in flight for a quarter of a life.

**Removing `finish_level`'s pull was wrong, and the way it was wrong is the lesson.**
An offline harness tested a centre-of-mass pull at weights 0.15-2.0, committing to the
local clump, and a two-step tour lookahead, all against a greedy nearest-dot tour on
random and clustered remnants. All three changed nothing, and allowed to reverse the
router matched the tour to within 0-6% - so the whole 34-70% overhead is the
no-reversal rule, the game's and not the agent's.

**The harness had no ghosts in it, and that is exactly the variable that mattered.**
With a flat goal gradient - and distance-to-nearest-dot *is* flat inside a dot field -
the danger term is the only thing left to decide a move, so the pull's real job was
breaking ties the danger penalty otherwise dominates. An empty board cannot show that.
In the game, `finish_level` went **0.57 to 0.07 dots per decision**, an eightfold
collapse invisible to the measurement that was trusted. The same mistake as the
benchmark early in this project that timed one identical payload repeatedly and so
measured prompt caching instead of work: isolating a thing whose entire function is
interaction.

Raising `FINISH_DOTS` from 60 to 100 did nothing at all - usage went 1.8% to 1.7% - so
that goal's scarcity was never about availability.

**The combined run:** mean 3,354, median 3,270, **stdev 623**, and the level clears
gone (0/10 against 3/10). Variance collapsing like that is the signature of a
systematic block rather than bad luck. Escape was not the cause - same frame share,
more dots eaten there - and `finish_level` is only 1.7% of decisions, too small to
carry a 923-point drop alone. One ten-game run could not attribute the rest, which is
the reason for reverting rather than iterating again.

#### Where this line stops, and why

Four ten-game runs of the same seeds: **3,952 / 4,071 / 4,277 / 3,354**, with standard
deviations of 1,486 / 2,406 / 1,718 / 623. At those spreads the standard error on ten
games is roughly 200-760 points, so differences under about 1,500 are not resolvable
at this sample size. Three of the four runs sit inside that band of each other.

What ten games *did* resolve reliably was never the score:

- **categorical capability** - 0/10 games reaching level 2 against 3/10;
- **per-goal death rates per 100 decisions**, which is what cleared `clear_bot-right`
  of being the problem (2.8 per 100 against `energizer_1_24`'s 6.2) and found the real
  fault in threat perception;
- **mechanism counters** - `achieved` replans going 7 to 116, escape's median hold
  going 0 to 48 frames, windows scoring nothing going 7-of-26 to 1-of-26.

Further tuning of this rung needs ~50-100 games per variant to separate score effects
from noise. At human speed that is two to four hours of wall clock per variant, and the
tuning knobs left are the ones already measured as marginal.

The planner line delivered its finding: **planning rather than the model is what moved
the score.** Every reactive LLM agent topped out at 2,000 and both planners sit near
4,000 with level clears. That claim does not need another decimal place.

What it cannot do is **learn**. Every game starts from the same frozen priors - the
occupancy table measured from `ghost-aware` and the 199 attributed deaths - and the
selection bias in that prior was flagged three times in this document and is
unfixable from that dataset, because it was measured under a policy that avoided
danger. An agent with memory would build its prior **under its own policy**, which is
the one thing that makes the conditional occupancy honest. That is a better reason to
move to §9.3 than a change of subject.

#### 300 games: the control wins, and the model's contribution is negative

100 games per arm on identical seeds 1337-1436, human speed, 5 workers, for $0.49 of
Jev credit. This is the measurement the whole planner line was built to make, and it
reverses the reading the earlier ten-game runs supported.

| agent | n | mean | median | sd | 95% CI | best | level 2+ | level 3+ | dots/game |
|---|---|---|---|---|---|---|---|---|---|
| **`code-planner`** | 100 | **5,100** | 4,825 | 2,905 | 4,560-5,682 | **15,640** | **51/100** | **6/100** | **298** |
| `jev-planner` | 100 | 4,029 | 3,945 | 1,680 | 3,699-4,372 | 8,140 | 16/100 | 0 | 214 |
| `ghost-aware` | 100 | 3,757 | 3,515 | 1,397 | 3,495-4,040 | 9,910 | 8/100 | 0 | 194 |

Pairwise, 95% bootstrap intervals:

| comparison | difference | verdict |
|---|---|---|
| `code-planner` - `jev-planner` | **+1,071 [+418, +1,725]** | **distinguishable** |
| `code-planner` - `ghost-aware` | **+1,343 [+725, +1,981]** | **distinguishable** |
| `jev-planner` - `ghost-aware` | +272 [-155, +701] | not distinguishable |

**Jev's goal choices are measurably worse than a hand-written ranking over the same
goals, the same facts and the same executor.** That is the control doing exactly what a
control is for. The §9 claim has to be stated the hard way round: planning is worth a
great deal, and the model choosing the plans is worth *less than nothing* - about 1,000
points of negative contribution against arithmetic that costs nothing to run.

**The LLM planner is not distinguishable from `ghost-aware`.** Every reactive LLM agent
topped out at 2,000, so the two-loop architecture roughly doubles that - but it lands at
parity with the hand-written heuristic it borrows its executor from, not ahead of it.

**The code planner is the first policy in this project to play well.** 51 of 100 games
clear level 1 against `ghost-aware`'s 8, six games reach level 3 where nothing else has
ever reached it, and the best game scored 15,640 - 58% above the previous project best.
It eats 298 dots a game against 194.

**And it is the first agent that regularly earns a bonus life.** Pac-Man awards one at
10,000 points, which takes clearing level 1 and making real progress into level 2.
Across **3,002 recorded games** in this project that had happened six times in total,
and `code-planner` accounts for four of them in 102 games:

| agent | games | bonus lives earned | rate |
|---|---|---|---|
| **`code-planner`** | 102 | **4** | **1 in 25** |
| `ghost-aware-sparse` | 220 | 3 | 1 in 73 |
| `ghost-aware-dense` | 220 | 1 | 1 in 220 |
| `ghost-aware-frightened` | 440 | 1 | 1 in 440 |
| `ghost-aware` | 767 | 1 | 1 in 767 |
| `dot-seeker` | 669 | 0 | - |
| `jev-planner` | 102 | 0 | - |

It is **not** the first to earn one - a handful of heuristic games had crossed 10,000,
and claiming a clean "first" here would have been the third unverified "never happened
before" in this document. What is true is that it stopped being a freak result: thirty
times `ghost-aware`'s rate, and nearly three times any previous agent's. Scores were
11,210, 12,870, 13,520 and 15,640. **No agent on the LLM line has earned one.**

A bonus life is the cleanest single statement of what planning bought, because it cannot
be accumulated by playing one life well - it requires surviving a board, and then
another.

#### Two things this corrects

**`ghost-aware` does clear levels.** §9 said no policy in this project ever had. That
came from the prompt-sample capture, where nothing got below 60 dots remaining, and it
was wrong as a general claim: over 100 games `ghost-aware` reaches level 2 eight times.
Its mean here (3,757) is also below the 220-game figure of 4,316 recorded earlier,
across a different seed set - worth noting rather than explaining away.

**The confidence signal was accurate, and it was ignored on purpose.** Jev reported a
mean confidence of **0.454** across these 100 games, below TypeSafe's documented 0.6
floor for acting automatically. The confidence-gating pattern was deliberately *counted
rather than implemented*, on the grounds that deferring the hard decisions to a
hand-written fallback would make the score unattributable. The 300-game result says the
fallback was simply better, and the model had been reporting as much all along. Counting
the signal instead of acting on it was the right call for attribution and the wrong call
for score, and both halves of that are worth keeping.

#### The confound that turned out not to be one

Five parallel workers held only **0.73x realtime per worker**, so emulation ran 27%
slow. That is asymmetric: `code-planner` and `ghost-aware` are frame-synchronous and
unaffected at any speed, while `jev-planner`'s plan requests complete on a wall clock
and would land ~27% fresher in game frames - flattering the arm that lost.

Measured, it did not: **`plan_lag` p50 came out at 20 frames, identical to the solo
ten-game runs.** Jev's own latency scaled with five concurrent callers and cancelled the
emulation slowdown. The comparison stands without correction, and the direction of the
bias means the result would only strengthen if it were removed.

#### What 100 games does and does not settle

Pooled sd is **1,994**, so resolving a 10% effect (510 points) needs about **245 games
per arm**. The +1,071 gap is 21% and is resolved; the +272 between `jev-planner` and
`ghost-aware` is not, and would need that larger sample.

The ten-game runs had `jev-planner` at 4,277 and single `code-planner` games at
3,250-3,620 - the opposite order. At n=10 with sd ~1,700 the standard error is ~540 and
the true ~1,071 gap was invisible. **Four consecutive ten-game runs supported a
conclusion that 100 games reverses**, which is the most useful methodological result in
this document.

#### Correction: the prompt asymmetry was worth 470 points, and it flips the verdict

Building `haiku-planner` required ~1,754 tokens of extra context - a scoring and timing
table, seven worked goal choices, and a weighing order - purely to clear Anthropic's
cache-prefix floor. `jev-planner`'s 100 games had been played **without any of it.**
That content moved into the shared question document and Jev's 100 games were re-run on
identical seeds.

Paired bootstrap on the same 100 seeds, which is the right test here because the seed
fixes the ghosts:

| comparison | difference | verdict |
|---|---|---|
| jev thin prompt -> jev enriched | **+470 [+43, +895]** | **distinguishable** |
| code-planner - jev **thin** (as reported) | +1,071 [+448, +1,702] | distinguishable |
| code-planner - jev **enriched** | **+601 [-54, +1,264]** | **NOT distinguishable** |
| jev enriched - ghost-aware | **+743 [+314, +1,179]** | **distinguishable** |

| arm | mean | median | sd | best | level 2+ | level 3+ | dots | cost |
|---|---|---|---|---|---|---|---|---|
| `code-planner` | **5,100** | 4,825 | 2,905 | **15,640** | **51/100** | **6** | **298** | $0 |
| `jev-planner` enriched | 4,499 | 4,265 | 1,670 | 9,480 | 27/100 | 0 | 237 | $0.73 |
| `jev-planner` thin | 4,029 | 3,945 | 1,680 | 8,140 | 16/100 | 0 | 214 | $0.49 |
| `ghost-aware` | 3,757 | 3,515 | 1,397 | 9,910 | 8/100 | 0 | 194 | $0 |

**The claim that the model's contribution is negative is withdrawn.** It was published
one commit after the 300-game run and it was wrong, for a reason that was knowable: the
two arms had not been shown the same thing. The gap is still positive at +601, but the
interval includes zero, and at this spread separating it would need ~220 games an arm.

Two findings survive the correction and one is new:

- **`code-planner` still categorically dominates at finishing boards**: 51 level clears
  against 27 and 8, and six games reaching level 3 where neither other arm reached it
  once. That is not a noisy measurement and it is the clearest thing in the comparison.
- **The LLM planner now clearly beats the best heuristic**, +743 [+314, +1,179], where
  on the thin prompt it was not distinguishable from it. Planning with a model is worth
  something over `ghost-aware` after all; it is the *code* planner it cannot clearly
  beat.
- **The mechanism is legible.** The enriched prompt changed which plans Jev picks:
  energizer goals **+46%** (368 to 536), hunt **+26%** (328 to 412), `finish_level`
  **+127%** (22 to 50), with region and escape goals slightly down. The scoring table
  and the worked examples taught it to use frightened windows and to mop up, which is
  exactly where the points were. Latency was unaffected - `plan_lag` p50 20 to 21
  frames, plans per game 28 to 30.

**And in-game confidence barely moved: 0.454 to 0.476.** On the opening board the
enriched prompt took Jev from 0.72-0.75 to 0.94-0.95, which looked like a strong signal
and was not representative of anything - a reminder that one hand-made state is not a
measurement, which this project has now learned at least three times.

#### `haiku-planner`: a second model in the Goal Loop

The 300-game result cannot separate two explanations: **Jev specifically** chose badly,
or **goal selection on this board is simply arithmetic** and any model loses to it. This
rung is the second data point - the same agent with Haiku 4.5 choosing goals, so
`jev-planner` stands for typed-decision models and this stands for ordinary text models.
A test enforces that only `_choose` is overridden (plus `stats`, which is instrumentation
and cannot change a move), so everything else is shared by inheritance.

Three bring-up findings, two of which sharpen lessons already in this document.

**The 4,096-token cache floor applies to the cached *prefix*, not the request.** This was
written up as "Anthropic declines to cache a prompt below 4,096 tokens", which is true
and insufficient. The first working version sent **7,321 input tokens and cached
nothing**, because the system block alone measured ~3,300. Padding the *request* does
nothing; the cacheable block itself has to clear the floor. Measured precisely at 3.82
chars per token for this prose, so the system block is now 16,932 chars = **4,436
tokens**, 340 over.

What went in to get there was deliberately not filler, following the precedent that four
worked examples once made a Haiku prompt cheaper, faster *and* better at the same time:
stable Pac-Man domain knowledge (the scoring table, ghost-house exit timings, the
frightened window shrinking by level, tunnel slowdown, the no-reversal rule), seven
worked goal choices each encoding a conclusion that cost a ten-game run to find, and a
section on how the facts relate to one another.

**Anthropic's cache prefix is tools, then system, then messages - so a varying tool
schema invalidates the system block behind it.** The first schema built its `goal` enum
from the goals *currently on offer*, which changes with the board. Measured: two calls
sharing the same eight goals cached, and every call with nine did not, at about a second
each. The enum is now the **full universe of eleven goal names**, which is stable, and
the offered subset is named in the user message instead.

**The enum is advisory, not enforced.** Haiku returned `clear_bot_left` for the enum
value `clear_bot-left` and the API accepted it - one answer in five on the first probe.
Left alone that measures the model's string formatting rather than its judgement, which
is the one thing this comparison exists to isolate, so separators and case are normalised
before matching and anything still unresolved is counted in `unmatched_answers` rather
than guessed at. It has been zero since.

#### Three bring-up games

Functional checks, not a score - three games never is in this project.

| | game 1 | game 2 | game 3 |
|---|---|---|---|
| score | 2,990 | 4,320 | 2,930 |
| plans requested | 15 | 24 | 14 |
| cache reads / uncached | 14/0 | 23/0 | 14/0 |
| unmatched answers | 0 | 0 | 0 |
| plan failures / errors | 0/0 | 0/0 | 0/0 |
| `plan_lag` p50 / max | 41 / 63 | 38 / 98 | 42 / 76 |
| `decide()` p95 | 11.0 ms | 8.9 ms | 9.2 ms |
| real turns accepted | 100% | 100% | 100% |
| cost | $0.065 | $0.087 | $0.060 |

**The architecture absorbs the slower model, which was the thing in doubt.** Haiku's plan
calls run ~900 ms against Jev's ~200, so `plan_lag` is **38-42 frames instead of 20** -
comfortably inside the 150-frame staleness guard, and `decide()` stays near 10 ms with
100% of turns accepted in all three games. The cost of a slower model really is paid in
plan freshness rather than in frames of lost control.

Two things to watch when this is measured properly:

- **Haiku reports confidence of 0.76 where Jev reported 0.45.** Jev's figure turned out
  to be accurate - it was right that arithmetic would beat it. Haiku's is self-reported
  and there is no reason to think it is calibrated, so the interesting question is
  whether high confidence predicts anything at all.
- **A slower model makes fewer plans**: 14-24 a game against Jev's ~24-33, because only
  one request is in flight and triggers firing during one are skipped. Commitment has
  helped everywhere else in this project, so that may not be a cost.

At roughly **$0.075 a game**, 100 games is about **$7.50**.

#### Five arms, 500 matched games

100 games each on identical seeds 1337-1436, human speed. **Superseded:** this was the
canonical table until the directed-routing fix (§9.8.1), and every planner number in it
predates that fix. It stands as a record of what the agents did then. The current table
is in §9.8.1, *"The rerun: 300 games on directed routing"*.

| agent | n | mean | median | sd | best | cleared L1 | reached L3 | dots/game | bonus | cost |
|---|---|---|---|---|---|---|---|---|---|---|
| `code-planner` | 100 | **5,100** | 4,825 | 2,905 | **15,640** | **51%** | **6** | **298** | **4** | $0 |
| `jev-planner` | 100 | 4,499 | 4,265 | 1,670 | 9,480 | 27% | 0 | 237 | 0 | $0.73 |
| `ghost-aware` | 100 | 3,757 | 3,515 | 1,397 | 9,910 | 8% | 0 | 194 | 0 | $0 |
| `haiku-planner` | 100 | 3,406 | 3,200 | 1,653 | 9,090 | 10% | 1 | 198 | 0 | $6.32 |
| `dot-seeker` | 100 | 3,102 | 2,840 | 1,071 | 6,870 | **33%** | 1 | **240** | 0 | $0 |

| comparison | difference | verdict |
|---|---|---|
| `code-planner` - `jev-planner` | +601 [-54, +1,264] | not distinguishable |
| `code-planner` - `haiku-planner` | **+1,694 [+1,107, +2,299]** | **distinguishable** |
| `jev-planner` - `haiku-planner` | **+1,093 [+578, +1,597]** | **distinguishable** |
| `jev-planner` - `ghost-aware` | **+743 [+314, +1,180]** | **distinguishable** |
| `haiku-planner` - `ghost-aware` | -350 [-788, +93] | not distinguishable |
| `haiku-planner` - `dot-seeker` | +304 [-59, +682] | not distinguishable |

Pooled sd 1,362; resolving a 10% effect needs ~250 games an arm.

**It is not just Jev.** `haiku-planner` is 1,093 points below the typed-decision model
on the same shared prompt, the same facts, the same executor and the same seeds, with
the interval clear of zero. Two model families, both behind a hand-written ranking over
the same goals - which is much stronger support for "goal selection here is arithmetic"
than one model could give. It also **cost 8.7x more to be worse**: $6.32 against $0.73.

**But the typed model is not merely tracking the heuristics, and the text model is.**
Jev beats `ghost-aware` by 743 and `dot-seeker` by ~1,400. Haiku is indistinguishable
from both. So a model in the Goal Loop *can* add real value over forty lines of
heuristic - one of two did - and neither clearly beats the arithmetic distilled from
watching them fail.

#### Score and coverage are nearly orthogonal, and that corrects §9

The free control arm earned its place. **`dot-seeker` clears level 1 in 33% of games -
more often than `jev-planner`'s 27% and four times `ghost-aware`'s 8% - and eats 240
dots a game, more than `jev-planner`'s 237. On the lowest mean of any competent agent.**

So "clearing boards is what planning bought" was wrong, and it was asserted twice in
this document before a free 100-game arm contradicted it.

| | board coverage | score |
|---|---|---|
| `dot-seeker` | good (33%, 240 dots) | **worst** (3,102) |
| `ghost-aware` | **poor** (8%, 194 dots) | solid (3,757) |
| `code-planner` | **best** (51%, 298 dots) | **best** (5,100) |

`dot-seeker` eats the board and dies doing it; `ghost-aware` survives and eats ghosts
while leaving a third of the board. They optimise different things and each is good at
its own. **What is distinctive about the planner is being good at both at once, and only
the code-driven one manages it** - the only arm to reach level 3 more than once and the
only one to earn a bonus life.

#### The confound that remains, and how to kill it

`haiku-planner` makes **16.1 plans a game against `jev-planner`'s 30**, with `plan_lag`
p50 of 59 frames against 21, because only one request is in flight and a ~1.4 s call
means triggers fire and are skipped. It is both slower and apparently worse and these
games cannot separate the two.

What rules out the *cheapest* alternative explanation is already measured:
**`code-planner` makes 28.2 plans a game - the same as `jev-planner`'s 30, and fewer per
decision (13.6 against 15.3).** The control does not win by re-deciding more often; it
changes its mind slightly less and scores 601 more.

For Haiku the test is to **throttle Jev to Haiku's latency** with an artificial delay and
re-run its 100 games: falling to Haiku's level means the gap is latency, holding near
4,499 means it is judgement. ~$0.73 and ~70 minutes, and until it is run, "a text model
chooses goals worse" should be read as "a text model, at the latency a text model has,
plays worse."

One more number against self-reported confidence: **Haiku reports 0.772 and Jev 0.476,
while Jev scores 1,093 points higher.** Across these two models the signal points the
wrong way.

#### `code-planner`: the control

`jev-planner`'s 3,810 is unattributable on its own, because the routing and the
danger penalty are `ghost-aware`'s. `code-planner` is **the same agent with the model
removed and nothing else changed** - it subclasses `jev-planner` and overrides exactly
one method, so the candidate goals, the exact facts, the replan triggers, the latched
flash and the routing are inherited rather than reimplemented. A test asserts the
override surface is only `_choose`, `_value` and `__init__`, because a control that
diverges anywhere else is not a control.

The rule is a deliberate attempt at a *good* one - a control that loses because it is
stupid proves nothing - and uses the same facts Jev is shown, in the priority order
the planner's question describes: hunt whenever edible ghosts are catchable, escape
when a killer is within 6 steps, take an energizer in proportion to how close trouble
is, otherwise clear a region by dots-per-step discounted by its committed occupancy.
Its client raises if called, so a stray request fails loudly instead of quietly
reaching the network.

What a result would mean:

- **`jev-planner` beats it** - the model's goal choices are worth something.
- **They tie** - the gain was planning and commitment, not the model. Still a real
  finding, just a different one.
- **`code-planner` wins** - Jev's choices are actively worse than arithmetic, which
  the confidence figures would not make surprising: the plan call in the 3,810 game
  came back at 0.28, well under the 0.6 floor at which TypeSafe's own guidance says
  not to act automatically.

Neither has been run enough to say. At roughly a cent a game for `jev-planner` and
nothing at all for `code-planner`, this is the one comparison in the project where the
sample size the variance demands is genuinely affordable.

**Where it stands after the fixes above, one game each, both primed, both at 100% of
real turns accepted:**

| agent | score | decisions | p50 | p95 | plans | plan lag p50 | cost |
|---|---|---|---|---|---|---|---|
| jev-planner | 4,840 | 125 | 1.0 ms | 5.1 ms | 18 | 14 frames | $0.002 |
| code-planner | 3,160 | 104 | 1.1 ms | 4.0 ms | 14 | — | $0 |

The executors are now indistinguishable, which is the point: the 244 ms that used to
separate them was the blocking plan call, not the policy. Whatever remains is
judgement.

**That 4,840 is the top of a wide range, not a new level of play.** Five
`jev-planner` games were played during this work: **2,820, 2,910, 3,160, 3,380,
4,840**. The last three differ by no code change that touches goal choice at all, and
the 1,460-point step to 4,840 came after a change to *how many times priming retries
on failure* - which fired once, successfully, in every one of those games. Within a
single `code-planner` game the per-life scores ran 160, 2,230 and 770. The variance
inside one agent swamps the gap between the two several times over.

So the claim worth making is the narrow one: **both planners sit in the 3,000-5,000
band where every reactive LLM agent topped out at 2,000**, and what moved the score
was planning rather than the model doing the planning. Which of the two planners is
better is not answerable from one game each, and the single-game numbers in the table
above should not be read as a ranking.

The staleness guard does earn its place: `plans_discarded` is non-zero in a normal
game, so plans arriving for boards that had moved on were being thrown out rather
than executed.

#### Inspecting what the model actually receives

`samples/` holds real decision frames from a game (seed 20001), one file each: the
payload **verbatim**, a JSON line then 32 lines of board, which is the whole message
alongside `samples/system-prompt.md`. Interesting states are picked out rather than
taken in sequence — the first decision, three ghosts loose, frightened-blue,
frightened-flashing, a half-cleared board, the last life — with `all-frames.jsonl`
carrying all 72.

Captured with `ghost-aware` driving, not an LLM. The payload is a pure function of
`GameView`, so the frames are byte-identical to what the LLM rung sees, while a
competent driver actually reaches frightened mode and clears real dots instead of
dying in the first corridor.

**One state is missing, and its absence is the point.** Nothing got below 60 dots
remaining, because no policy in this project has ever cleared a level. So the
late-level board — mostly `-`, with the last dots scattered in the corners — has
never been observed. That is exactly the regime where `dot-seeker`'s
distance-to-nearest-dot stops being degenerate (§9.2 below), so the one situation
where dot-seeking logic bites is the one with no sample. Forcing it needs the Rack
Test level skip, which is how a DIP setting once got left enabled, so it wants a
deliberate isolated `-cfg_directory` rather than a casual probe.

#### The token cap silently breaks every reasoning model

`num_predict` was 8 for all models — right for one that answers directly, fatal for
one that reasons. **A reasoning model spends the budget on hidden thinking and
returns empty visible content**, which the parser then recorded as an unparseable
reply. Measured: `gpt-oss:120b` at 8 tokens returns `""` with its reasoning cut off
mid-sentence and answers normally at 120; `muse-glimmer:30b` did the same.

The first run of the model sweep scored both at **0/20**, one step from being written
up as "these models cannot read the board". The budget now depends on whether the
model reasons — 8 tokens direct, 400 reasoning — and an empty reply is its own
counter with a message naming the cap, rather than blaming the model for a
configuration mistake.

400 was still not enough: `qwen3.6:35b-a3b` with reasoning on returned **18 of 20
empty** at that cap. So the escalation is a property of the model, not a constant,
and any sweep has to raise the cap until the empties stop before reporting a score.
A number computed from mostly-empty replies is not a measurement of anything.

#### A dots data bug worth knowing about

One segment in nine runs reported `dots_eaten = -176` with no score change and no death.
Dots are never restored mid-level, so it is a misread, and it landed on **decision #0 of
a new life** — the tilemap sampled while the playfield was being redrawn at the life
start. Rare, but `dots_left` is a field the model is shown, so for that one decision it
is told the level is far fuller than it is. The strategy prompt leans on `dots_left`,
which makes it worth fixing before that advice is trusted.

#### What a smoke test showed

Six hand-built states, one call each — a check that the prompt communicates the rules,
not a measurement of play:

| state | expected | answered |
|---|---|---|
| lethal ghost 2 tiles right | `LEFT` | `LEFT` |
| blue ghost 2 tiles right | `RIGHT` | `RIGHT` |
| flashing ghost 2 tiles right | `LEFT` | `LEFT` |
| lethal ghost 3 tiles left | `RIGHT` | `RIGHT` |
| blue ghost 3 tiles left | `LEFT` | `RIGHT` |
| nothing nearby, ghost in house | any legal | `LEFT` |

All six answers were legal and correctly formatted, with no preamble. Five of six
matched.

The first draft of the prompt got the **frightened cases exactly backwards** — it fled
edible ghosts and chased flashing ones, which is the actively dangerous error. The prose
had explained the mechanic but buried the consequence, so that section was rewritten as
a three-row state table (`frightened` × `frightened_flashing` → lethal / edible / about
to be lethal), after which all three flipped to correct.

The remaining miss was left alone on purpose. Tuning a prompt against six hand-made
states is the same error as drawing conclusions from five games (§3), and this project
has already been wrong twice that way. It is a question for the eval.

### 9.8.1 The undirected-distance bug, and what it invalidates

Watching `jev-planner` play solo turned up a whole life scoring **zero across 23
decisions** while holding one goal. Two diagnoses from the records were wrong, and both
failed for the same reason, which is worth recording before the right one:

1. *"It is holding an already-cleared region."* The region had **11 dots**.
2. *"The energizer toll is stranding the last dots."* Tolled and untolled costs were
   **identical** in a reconstruction.

Both came from reading `distance: 4` and `dots: 11` as constant across twenty decisions
and inferring paralysis. But **the `facts` on a `Goal` are frozen when the plan is
made** - that is one snapshot repeated, not a measurement. The records could not answer
the question, so `note()` gained live routing diagnostics (`route.nearest`,
`route.cost`, `route.options`, `route.live_targets`) taken from what `_route` had already
computed, at no extra cost.

**The next game reproduced it with evidence.** Across one life, `nearest` read
`10 → 7 → 4 → 1 → 4 → 4 → 1 → 3 → 6 → 1` while `live_targets` moved only **17 to 16**.
A target one step away that is never eaten means it is *behind* Pac-Man, and he cannot
reverse: at raw (24,27) arriving LEFT, the barred reversal is (23,27). Every lap of the
circuit, the same dots sat one tile behind at the same points.

**The cause is that every distance field in this project was computed on the undirected
maze.** This was named in §9.8 when `forced_run` was fixed - "the no-reversal rule makes
the maze effectively a directed graph, while every distance field here is computed on the
undirected one" - and then only the one symptom was patched. The router was minimising a
distance Pac-Man could not travel.

`pathing.directed_field` searches over **(tile, arrival heading)** states, from which
every direction except `heading.opposite` is legal. 294 tiles times four headings is
~1,176 states, so it costs nothing that matters. Measured at the exact failing tile:

| | undirected | directed |
|---|---|---|
| dot one tile **behind** | 1 | **21** |
| dot one tile **ahead** | 1 | 1 |

`_route` and the region pull now use it. **The threat field stays undirected on purpose**
- danger asks how close a killer *is*, and assuming ghosts cannot reverse would make them
look further away than is safe for a penalty.

#### What it fixed, and what it invalidates

Three solo `jev-planner` games before and after, nine lives each:

| | before | after |
|---|---|---|
| | 1,760 / **20** / **50** | 850 / 1,250 / 350 |
| | 5,830 / **600** / **80** | 1,020 / 740 / **3,060** |
| | 2,180 / 1,820 / 360 | 730 / 2,980 / **3,380** |

**No scoreless or near-scoreless life in nine**, where before the first death was
followed by collapse - and in two of three games the *last* life is now the best. Dots
per game 183 / 336 / 313 against 107-215 across the earlier solo games. `code-planner` is
unaffected in level (2,310 / 4,970 / 6,010, two clears, 197-330 dots).

Three games is a functional check and not a score. But the change is to **shared
routing**, so it touches all three planners, and **every number in the 500-game canonical
table predates it.** Those results stand as a record of what the agents did then; they no
longer describe the current code. Re-running is the honest next step, and it should
happen before any memory work rather than after, so the third loop is measured against a
router that works.

#### The rerun: 300 games on directed routing

The three planner arms, re-run on the same seeds 1337-1436 at human speed, 5 workers,
with decision records. `ghost-aware` and `dot-seeker` do not use the shared router, so
their rows carry forward unchanged from the 500-game run. **This is the canonical results
table from here on.** *Superseded as the canonical table by the eleven-arm table in
§9.10, "The 2x2"; the rows below remain a record of these runs.*

| agent | n | mean | median | sd | best | cleared L1 | reached L3 | dots/game | bonus | cost |
|---|---|---|---|---|---|---|---|---|---|---|
| `jev-planner` | 100 | **5,174** | **4,980** | 1,675 | 11,980 | 31% | 0 | **253** | 1 | $0.73 |
| `code-planner` | 100 | 4,362 | 4,190 | 1,484 | 10,320 | **37%** | 2 | 248 | 1 | $0 |
| `haiku-planner` | 100 | 4,172 | 3,635 | 2,345 | **13,140** | 22% | **3** | 227 | **5** | $6.80 |
| `ghost-aware` | 100 | 3,757 | 3,515 | 1,397 | 9,910 | 8% | 0 | 194 | 0 | $0 |
| `dot-seeker` | 100 | 3,102 | 2,840 | 1,071 | 6,870 | 33% | 1 | 240 | 0 | $0 |

| comparison | difference | verdict |
|---|---|---|
| `jev-planner` - `code-planner` | **+812 [+372, +1,247]** | **distinguishable** |
| `jev-planner` - `haiku-planner` | **+1,002 [+429, +1,547]** | **distinguishable** |
| `code-planner` - `haiku-planner` | +190 [-373, +714] | not distinguishable |
| `jev-planner` - `ghost-aware` | **+1,418 [+980, +1,844]** | **distinguishable** |
| `code-planner` - `ghost-aware` | **+606 [+194, +995]** | **distinguishable** |
| `haiku-planner` - `ghost-aware` | +415 [-106, +946] | not distinguishable |
| `haiku-planner` - `dot-seeker` | **+1,070 [+582, +1,577]** | **distinguishable** |

Each planner against its own pre-fix run, same seeds:

| agent | before | after | difference |
|---|---|---|---|
| `jev-planner` | 4,499 | 5,174 | **+675 [+209, +1,142]** |
| `haiku-planner` | 3,406 | 4,172 | **+766 [+227, +1,323]** |
| `code-planner` | 5,100 | 4,362 | **-738 [-1,399, -117]** |

Pooled sd 1,594; by the eval's own `16 sd² / d²`, resolving 10% of the top mean (517
points) needs ~150 games an arm.

**The headline reverses.** Before the fix, `code-planner` led `jev-planner` by 601 with
an interval crossing zero, and "goal selection is very nearly arithmetic" was the reading.
On a router that minimises distances Pac-Man can actually travel, **the typed-decision
model beats the hand-written ranking by 812, clear of zero**, on the same facts, executor
and seeds. Part of the arithmetic's apparent win was the routing bug.

**Both models gained by similar amounts; the control did not.** `code-planner`'s drop is
outside its interval and shows in the categorical metrics too (level clears 51 to 37,
level 3 6 to 2, dots 298 to 248), and it does not come from a few outlier games: with
each run's top ten games removed it still trails its old run by ~400. Its plans per game
also fell, 28.2 to 22.7. No cause is established and none is asserted here.

**What still holds.** Jev's lead over Haiku is unchanged at about 1,000 points, at 9x the
cost. Haiku makes 17.8 plans a game against Jev's 30.1, with `plan_lag` p50 of 56 frames
against 20, so the latency confound from the 500-game run is still open. And Haiku's
self-reported confidence (0.782) is still higher than Jev's (0.486) while it scores
1,002 less.

#### The throttle test: Haiku's gap is latency

The confound named above, closed. `jev-planner-throttled` is `jev-planner` with a fixed
delay before every in-game plan call (`plan_delay_s`; not priming, not the executor).
The delay was set from the records: request-to-adoption lag runs ~35 frames longer for
Haiku than for Jev at every quantile, but 35 frames fell ~8 short in a 3-game check, so
`THROTTLE_DELAY_S` is 43 frames (~0.72 s). Calibrated on mechanism, never on score - and
the mechanism matches:

| agent | mean | plan lag p50 | plans / 100 decisions | discarded / game | cleared L1 | dots/game |
|---|---|---|---|---|---|---|
| `jev-planner` | 5,174 | 20 frames | 16.2 | 1.09 | 31% | 253 |
| **`jev-planner-throttled`** | **4,066** | **58** | **13.2** | **1.78** | 25% | 215 |
| `haiku-planner` | 4,172 | 56 | 12.7 | 1.78 | 22% | 227 |
| `code-planner` | 4,362 | 0 (synchronous) | 15.2 | 0 | 37% | 248 |

100 games, seeds 1337-1436, $0.56 of Jev credit:

| comparison | difference | verdict |
|---|---|---|
| `jev-planner` - throttled | **+1,108 [+641, +1,590]** | **distinguishable** |
| throttled - `haiku-planner` | -106 [-683, +462] | not distinguishable |
| throttled - `code-planner` | -296 [-751, +152] | not distinguishable |

**Slowing Jev to Haiku's latency costs 1,108 points - 111% of the Jev-Haiku gap
(interval 64-159%) - and makes the two models indistinguishable.** Haiku's choices were
not worse; they were staler. Every reading in this document of a text model "choosing
goals worse" should be read as "choosing them too slowly".

**And the model's edge over arithmetic is a latency result too.** Throttled, Jev is no
better than the synchronous `code-planner` (-296 [-751, +152]). The 812 points a model
adds over the ranking exist only at Jev's ~200 ms round trip.

Indistinguishable is not equal: at matched latency Haiku could still be ~680 points worse
than Jev or ~460 better. But the point estimate puts all of the gap on latency, which
makes the plan memo (§9.9) a latency lever rather than a judgement test.

#### Lockstep: the zero-latency end, and why one run of it measured nothing

The other end of the curve: `jev-planner-lockstep` pauses the game while Jev answers.
Two pieces, both required. `AgentSpec.mechanism` (new, default `"realtime"`) lets an
agent declare `"block"`, which the eval passes to the bridge so MAME spins without
yielding until the agent answers; and `blocking=True` makes `decide()` wait for the plan
instead of firing it on a thread. `block` alone still runs the plan while emulation
advances between decisions; `blocking` alone in realtime stalls Pac-Man while the ghosts
keep coming. A test pins that no other agent leaves `"realtime"`.

The mechanism worked exactly: plan lag 0 frames in every game, no discards, no errors,
every record header `block`, and 45.5 plans a game against realtime Jev's 30.1, because
nothing is skipped while a request is in flight. Realtime Jev already accepts 100% of
its turns, so freezing the executor's own 3-5 ms is not a confound.

**But 100 seeds produced 10 distinct games.** One score, 7,530, appeared 56 times (in
two variants of identical length, 40 and 16 games); 2,580 thirteen times; 4,420 ten.
Realtime Jev produced 89 distinct scores on the same seeds. **The seed does not change
the emulated game.** Pac-Man's ghosts are deterministic given his inputs, and in realtime
every game diverges only because wall-clock jitter in plan timing moves him a frame or
two differently. Freeze the clock and that source is gone; what is left is Jev
occasionally answering the same board differently, which happened about ten times. The
mean of 6,250 is mostly one game counted 56 times, and a bootstrap over it treats ~10
samples as 100. **No score from this run is quoted.** It cost $1.08 of Jev credit.

The earlier lockstep tables are not affected: every heuristic agent draws on the seed for
its own tie-breaks, and their 220-game runs show 135-181 distinct scores (`eval-final`,
`eval-ladder`, `eval-trigger`). The failure is specific to an agent that does not use
its seed under a frozen clock - and that is worth stating as a rule: **a lockstep arm is
only a sample if something seeded perturbs the game.** A valid zero-latency arm needs
one, e.g. a seeded random direction held for the first few frames of play, after which
the games diverge on their own.

### 9.9 Memory as the third loop

**The full proposal is [MEMORY.md](MEMORY.md)** - four designs, the risks in
each, and what proving them costs. This section is the short version.

**Superseded: §9.3 and §9.4 below describe LangGraph memory bolted onto
`llm-stateless`, a message-based agent on a branch that the planner replaced. They are
kept as a record of the plan, not as the plan.** Checkpointers are the wrong tool here
and the reason is worth stating once: a checkpointer persists a *message list* and
replays it. The planner has no message list - its state is a `Goal`, and every fact is
recomputed exactly each decision, so there is nothing it forgot. Replaying history would
make the prompt grow, which raises latency and cost. A checkpointer adds context; it does
not cache answers.

#### What memory has to supply, or it buys nothing

On directed routing (§9.8.1), `jev-planner` beats `code-planner` by 812 points over 100
matched games, and both models gained ~700 from the routing fix. So the model's judgement
is worth something, but it is judgement **over facts the agent computes exactly every
decision**, and **memory that merely re-derives those facts buys nothing.** Three things
qualify as genuinely outside what the current frame can supply:

1. **Priors conditioned on its own policy.** `ghosts_if_committed` and the 199 attributed
   deaths were measured under `ghost-aware`. §9.8 records three failed attempts to state
   that conditional honestly, ending in selection bias that **cannot be removed from that
   dataset** - it was gathered by a policy that avoided danger. An agent recording its own
   games answers a different and causally correct question: *when **I** commit to the
   top-left in the early phase, what actually happens?*
2. **Outcome attribution across games.** `note()` already writes the active goal, its
   facts and every ghost gap into each decision record. That is the raw material for
   `P(death | goal, phase, threatening count)` - a learned value over the fact space the
   agent already has, and exactly what `SHARE_WEIGHT`, `OCCUPANCY_PENALTY` and
   `ENERGIZER_URGENCY` are currently guessing at by hand.
3. **Level-specific knowledge.** The planners reach level 2 in 22-37% of games and level
   3 in at most 3%. Ghosts speed up and frightened windows shrink with the level, and every
   constant in this agent was tuned implicitly on level 1.

#### Three timescales

The dual loop generalises rather than gets replaced:

| loop | period | job | tolerates |
|---|---|---|---|
| **Tactical** | 16 ms | route to the current goal, exactly | nothing - a stale direction is wrong |
| **Goal** | ~3 s | choose what to aim for | ~20-60 frames of staleness |
| **Prior** | per game, across games | learn what tends to work *under this policy* | minutes; it is a between-games aggregation |

Each layer is slower and coarser than the one below it, and each tolerates more staleness
for that reason. That is why the third loop can be a MongoDB aggregation refreshed between
games and never appear in the hot path.

#### Structured queries, not semantic search

The state is about ten exact numeric fields. Embedding it and ranking by cosine
similarity would be **strictly worse** than an indexed query on the numbers: it discards
the boundaries that matter - a ghost gap of 4 against 6 is the difference between living
and dying, and no embedding preserves that - and it adds an embedding round trip to a
system whose entire problem is latency. Lexical search has no role; none of this is text.

Three collections, on plain MongoDB Community:

| collection | shape | why |
|---|---|---|
| `decisions` | one small doc per decision: goal, kind, facts, ghost gaps, outcome, life, level, phase | ~200 per game, queried independently. **Referenced, not embedded** - as an array on the game doc it would be unbounded |
| `games` | one doc per game: result plus `agent_stats` | bounded, and what the aggregations join on |
| `priors` | the derived aggregates | the aggregation is expensive and read every decision, so it is precomputed and never runs in the hot path |

Compound index on `(agent, level, phase, region)` for the prior lookups, and
`(agent, goal, outcome.died)` for attribution.

#### The plan memo

A separate idea from the priors, aimed at a different measured deficit.

`haiku-planner`'s only non-judgement handicap was **16 plans a game against
`jev-planner`'s 30**: one request is in flight at a time, so a ~1.2 s call means triggers
fire and get skipped. A memo keyed by a *coarsened* situation - phase, frightened mode,
threatening-ghost count, per-quadrant dot counts bucketed - returns the plan chosen last
time that situation came up, in microseconds, and skips the call.

**The dual-loop finding predicts this works.** If "clear the bottom-left" is still true
twelve frames later, it is almost certainly still true across a *family* of similar
boards. The same property that made staleness tolerable makes approximation tolerable,
and the memo is just that property applied to a second axis.

The design question is entirely the coarsening: too fine and it never hits, too coarse
and it reuses a plan that no longer applies. **That is measurable offline against the 500
games of decision records already on disk - no new games are needed to size the hit
rate**, which makes it the cheapest thing in this section to evaluate.

The question it was first meant to unblock - is Haiku's gap judgement or latency - was
settled more cleanly by throttling Jev (§9.8.1): it is latency. So the memo matters as a
latency lever. Sized offline, it hits 65-70% of plans at the design key but returns the
model's own choice only 62-69% of the time ([MEMORY.md](MEMORY.md) §6), so it has to be
judged on score in a measured arm, not on fidelity.

#### Controls, and what this will cost to prove

Everything in §9 says the control is the point, so:

- **frozen priors against live self-measured priors**, same agent otherwise;
- **memo against no memo**, measured on calls per game and hit rate as well as score.

A prediction worth recording before starting: **better facts have helped every agent
that consumes them**, and the routing fix lifted both models by ~700. Memory is a
fact-supply mechanism, so live priors should lift `jev-planner` and `code-planner` alike;
the interesting question is whether they widen or narrow the 812-point gap between them.

Pooled sd is 1,594, so resolving 10% of the top mean needs ~150 games an arm. Any memory change
is either validated at that scale or judged on the categorical metrics - level clears,
level 3, bonus lives - which separate these agents far more cleanly than the mean does.

#### Design A, built

The live-prior design is built and not yet measured; [MEMORY.md](MEMORY.md) §5, *As
built*, has the full account. The short version:

- **It learns what each quadrant costs, not which to choose.** Two tables - P(live ghost
  in q) and P(live ghost in q | Pac-Man in q), by phase - measured under the planner's
  own play and swapped in for the frozen `ghost-aware` values. Jev and the ranking still
  choose; only the facts change.
- **It needed new instrumentation.** Decision records held ghost gaps, never positions,
  so every planner now writes an occupancy sample per decision (`note()["occupancy"]`).
- **MongoDB stays out of the game.** Runs are ingested and the prior aggregated between
  runs, on two commands; a snapshot file is loaded once per game, and frozen for any arm.
  Cells under 200 samples keep the frozen value, and each plan records which it used,
  outside the facts the model sees.
- **First test:** 100 instrumented `jev-planner` games to gather the prior, then 100
  `jev-planner-live`, same seeds. It is effectively a cherry-level prior, and one step
  behind its own policy on the first cycle.

#### Design A, measured: it failed, and it says what to store instead

| pair | control (frozen prior) | live prior | difference |
|---|---|---|---|
| `jev-planner` | 5,280 | 4,823 | **-457 [-881, -41]** |
| `code-planner` | 4,299 | 3,854 | -445 [-897, +22] |

Both pairs lost ~450 points, the same direction and size; the controls reproduced their
earlier runs, so the instrumentation changed nothing. The prior did change - under the
planner's own play the bottom half is about twice as dangerous when committed to as the
frozen table said - but **Jev's region choices did not move** (top-half share 26.5% ->
25.8%). **`code-planner`'s did**, which is what exposed the problem: its snapshot shifted
traffic from screen top-left to top-right, and deaths under top-right goals doubled,
38 -> 75.

| deaths per 100 decisions, by goal region (screen) | bottom-left | bottom-right | top-left | top-right |
|---|---|---|---|---|
| `code-planner` control | **0.1** | 1.0 | 3.3 | 3.4 |
| `code-planner-live` | 0.1 | 1.3 | 2.7 | **5.7** |
| `jev-planner` control | 0.6 | 1.7 | 1.8 | 1.4 |
| `jev-planner-live` | 0.8 | 1.3 | 2.7 | 2.0 |

**Presence is not danger.** Screen bottom-left reads 27-44% "ghost present if committed"
under `code-planner` and kills 0.1 times per 100 decisions - thirty times less than the
top quadrants, which read only about twice as occupied. And ghosts react to Pac-Man, so a
prior measured on old traffic stops being true when the agent acts on it. The quantity
the decision needs is the **outcome of a commitment** - deaths and dots per commitment,
by region and phase - which is already in every decision record and backfills with no
new instrumentation. That is Design C's territory, and it is what `OCCUPANCY_PENALTY`
has been standing in for. Design A is retired as a scoring change; its instrumentation
and store stay. [MEMORY.md](MEMORY.md) §5, *Result*, has the full account.

#### Order of work

1. **Fix the routing bug and re-run the table first.** Done: the "stale goal" was the
   undirected-distance bug, fixed and re-measured in §9.8.1. [MEMORY.md](MEMORY.md) §9
   has the full order from here.
2. **Live self-measured priors** - the one thing prompting never fixed.
3. **The plan memo** - the latency lever, and the only clean way to settle the Haiku
   question.
4. Checkpointers: skipped, for the reasons above.

### 9.10 The death census: the next gains are tactical

Design A failed by changing the planner's facts; every large gain in this project came
from the executor and the facts, not the chooser. So the next line keeps the Goal Loop as
it is and asks what the **Tactical Loop** keeps getting wrong. Two offline tools, no games
played.

#### Speeds: partly settled

`tools/measure_speeds.py`, over the 100 lockstep ghost-trace games (level 1). Tile-level
traces sampled every fourth frame cannot give trustworthy *absolute* speeds - per-step
counting and straight-run windows disagree by ~10 points - but these ratios hold under
both:

| ratio | per-step | straight runs |
|---|---|---|
| ghosts / Pac-Man in a clear corridor | 1.01 | 1.03-1.05 |
| Pac-Man eating / Pac-Man clear | 0.94 | 0.97 |
| Blinky late in a level / early | 1.05 | 1.05 |
| ghost in the tunnel / ghost normal | 0.52 | - |

The tunnel halves ghost speed, as the published tables say. But **ghosts are not
measurably slower than Pac-Man in a clear corridor**, which contradicts the published 75%
against 80%. A race-aware corridor check needs that settled from per-frame pixel
positions before any speed becomes a router constant.

**Settled from pixels.** `tools/capture_pixel_traces.py` recorded every frame of 20
realtime `code-planner-tactics` games (9 reached level 2), and
`tools/measure_pixel_speeds.py` reads them, with ghosts measured only on walkable tiles
(inside the house they bob slowly, which first dragged Inky and Clyde down). The emulator's
frame counter is not the 60.6 Hz clock the published percentages assume, so only ratios
are read:

| ratio | level 1 | level 2 |
|---|---|---|
| ghosts / Pac-Man in a clear corridor | **0.96** | **1.02** |
| Blinky, >20 dots left / Pac-Man clear | 0.97 | 1.02 |
| Pac-Man eating / Pac-Man clear | 0.93 | 0.96 |
| ghost in the tunnel / ghost normal | **0.55** | 0.54 |

So: the tunnel nearly halves a ghost; on level 1 a ghost is slightly slower than a
Pac-Man in a clear corridor and slightly *faster* than one eating dots (0.96 against
0.93) - the intuition that a ghost gains on you while you eat holds for every ghost, not
one in particular; and from level 2 ghosts out-run Pac-Man even in a clear corridor.
Blinky's late-level speed-up is too small to see here. The race check's tile comparison
and 1/8-tile dot drag are within a few percent of these on level 1; a level-aware ratio
is a refinement, not a fix.

#### Where the planners die

`tools/death_census.py` charges each death to the **commitment** that led into it - the
last decision's (tile, direction), the directed key routing already uses - and ranks
commitments by excess deaths over the base rate, not by raw counts. 800 realtime planner
games on directed routing (lockstep excluded), 2,408 deaths, 128,957 commitments, base
rate 1.87 deaths per 100.

| signature | share of deaths |
|---|---|
| killer closing at the last decision | 94% |
| killer within 4 tiles at the last decision | 80% |
| transit (no dots in the final segment) | 63% |
| during a frightened window | 20% |
| <=20 dots left (Blinky's speed-up) | 13%, and Blinky caused only 29% of those |
| killer 10+ tiles away at the last decision | 3% |
| in the tunnel's slow section | 8 deaths, ~0% |

Almost every death was visible at the last decision - a ghost closing and close - so the
executor saw the danger and committed anyway or had nowhere left. Nobody dies in the
tunnel. Pinky kills 44%.

**The opening trap.** **348 deaths - 14% of all of them - are in life 1, on one tile
(screen 21, 21), about 937 frames in** (p10 876, p90 1,261), after the same opening: 347
share their first six decisions, and Pinky is the killer almost every time. Ghosts are
deterministic and the opening is deterministic, so the collision is too. `code-planner`
walks into it in 85% of games, Jev 19%, throttled Jev 50%, Haiku 10%.

**The corridors that kill beyond the base rate** (screen coordinates):

| | from | dir | deaths / taken | per 100 | transit | likely situation |
|---|---|---|---|---|---|---|
| A | (21, 21) | left | 281 / 1,623 | **17.3** | 34% | the opening trap, and escapes into it |
| B | (12, 12) | right | 153 / 696 | **22.0** | 89% | the corridor over the ghost-house door |
| C | (9, 12) | right | 100 / 733 | 13.6 | 99% | the same corridor, one junction earlier |
| D | (6, 15) | right | 99 / 1,176 | 8.4 | 26% | leaving the left tunnel mouth (Inky) |
| E | (21, 21) | down | 94 / 1,154 | 8.1 | 29% | the opening-trap tile, other exit |
| F | (26, 27) | left | 68 / 597 | 11.4 | 99% | bottom-right corner, by the energizer |

**Order of work.** (1) An opening pattern, the way human players beat Pac-Man: a
known-safe opening, in a new agent that improves on `code-planner` with the planner
untouched, tested free on `code-planner`, which hits the trap most often. (2) The
ghost-house door as a threat source while ghosts are housed (B, C). (3) A race-aware
corridor check, once speeds are settled from pixels. One tactic per arm, and every change
to the shared executor invalidates the canonical table.

#### The corridor race: one tactic, the best agent measured

Replaying `code-planner`'s first lives showed the opening trap was not an opening problem
but a corridor problem. **340 of the 348 opening-trap deaths came from one commitment:**
turning DOWN into the six-tile corridor below the tunnel row (screen 21,15) with Pinky
~12 tiles away (p10-p90 12-13) and closing on its *far end*. They meet head-on at screen
(21,21). `COMMIT_GAP` charges only a killer within six tiles of the *entrance* - true in 5
of the 348 - so the router could not see a ghost racing for the exit. (The census charged
these to the last decision, at (21,21); by then Pinky was on the tile. The commitment that
killed was the one before.)

**`race_check`** charges a move `RACE_PENALTY` (200) when the nearest killer's distance
to the far end of the corridor the move commits to is no more than Pac-Man's: the run
length, plus `DOT_DRAG` (1/8 tile) per dot on the way, plus `RACE_MARGIN` (1 tile).
Tiles rather than frames, because ghosts measured no slower than Pac-Man in a clear
corridor. 200 outweighs any detour but sits below `DANGER_OCCUPIED` (500), so a trapped
Pac-Man still ranks his options. Lost races are recorded as `route.race`. It is a flag
on the shared router, **off by default**; `code-planner-tactics` is `code-planner` with
it on, the planner untouched. Pinned by 8 tests on the real trap geometry.

100 games, seeds 1337-1436, free; controls are the instrumented runs from §9.9:

| agent | mean | median | best | cleared L1 | reached L3 | dots/game | bonus | life-1 deaths at the trap | frames/game |
|---|---|---|---|---|---|---|---|---|---|
| `code-planner` (control) | 4,299 | 4,020 | 12,200 | 31% | 2 | 242 | 1 | **88** | 4,653 |
| **`code-planner-tactics`** | **6,226** | **6,170** | **12,920** | **75%** | **12** | **355** | 2 | **1** | **7,327** |
| `jev-planner` (control) | 5,280 | 5,155 | 9,020 | 36% | 0 | 258 | 0 | 12 | 5,537 |

| comparison | difference | verdict |
|---|---|---|
| tactics - `code-planner` | **+1,928 [+1,376, +2,476]** | **distinguishable** |
| tactics - `jev-planner` | **+946 [+418, +1,474]** | **distinguishable** |
| dots, tactics - `code-planner` | **+113 [+84, +142]** | **distinguishable** |

**One tactic, +1,928 points, and free code now beats the model by 946.** The trap is
gone (88 first-life deaths there to 1), first lives earn 2.4x the points, games run 57%
longer, and level clears more than double - which is more than the opening: the check
guards every corridor commitment, and the census found 80% of deaths had a killer within
four tiles and closing. It is the largest single gain in the project, and it came from the
Tactical Loop with the Goal Loop untouched.

**The check fires broadly.** 28% of decisions charge at least one move, far more than the
trap alone explains - a ghost that *could* reach a corridor's exit but is heading
elsewhere still counts. Across games the firing rate correlates weakly with fewer dots
(r = -0.21), so some caution is probably left on the table. Refinements (threatening or
closing killers only; a smaller margin) are separate arms.

**Next.** The same flag under Jev, to see whether a model still adds value over a better
executor; a census of the tactics games for the next killers; and further tactics that
apply whichever planner chooses.

#### The lookahead race: a search that sees danger everywhere

A census of the 100 tactics games (302 deaths, base rate down to 1.16 per 100
commitments) found the race check failing differently: **at 261 of 302 deaths (86%)
every option had already lost the race**, and the last decision that still had a safe
option was 1-4 decisions earlier - where Pac-Man took the safe move in all 302 cases. The
check looked one corridor ahead; the traps were two to four deep.

`code-planner-lookahead` adds `lookahead=3`: a move that wins its own race is charged
`TRAP_PENALTY` (150) if no onward corridor from its far end wins its race and is itself
escapable, three corridors deep, Pac-Man's time accumulating against the killers' fixed
distance field (~0.06 ms a decision). Ten games, seeds 1337-1346, against the tactics
games on the same seeds:

| | mean | reached L2 | dots/game | every option flagged |
|---|---|---|---|---|
| `code-planner-tactics` | 6,408 | 9 | 352 | 8% of decisions with a choice |
| `code-planner-lookahead` | 4,671 | 2 | 235 | **26%** |

Lower on 8 of 10 seeds; ten games is not a measurement, but the mechanism did not need
more. The trap flag fires on ~40% of decisions on top of the race's 25%; once every option
carries the same penalty the penalty stops discriminating, and the last decision with any
unflagged option moved to 6+ back for 18 of 30 deaths. **The search is too pessimistic,
three ways at once:** every ghost is assumed to reach every junction by its shortest path,
though a ghost is in one place; the ghosts' distances are fixed while Pac-Man's time grows,
so at three corridors (~15 tiles) nearly every junction is within reach of *some* ghost;
and the verdict is binary, so escaping by half a tile and by ten score the same.

**Next: score slack, not a verdict.** Charge in proportion to the best margin over a
move's escape paths, so that when everything is dangerous Pac-Man still takes the least
dangerous option - which also addresses the 8% of uniform penalties in the plain race.
After that, predicting each ghost's actual target (Blinky Pac-Man's tile, Pinky four
ahead, Inky off Blinky, Clyde until he is close) instead of assuming the worst.
Run: `runs/2026-10-07T16-25-33-eval`.

#### Graded slack: a lost race is lost

`graded` charges `SLACK_WEIGHT` (50) per tile a move's slack falls short of `SLACK_SAFE`
(1) instead of a fixed penalty - maximin over onward corridors when combined with the
lookahead. Ten games each, seeds 1337-1346:

| | mean | dots/game | frames/game | chosen moves that lost their race |
|---|---|---|---|---|
| `code-planner-tactics` (binary race) | 6,408 | 352 | 6,989 | 0% |
| `code-planner-lookahead` (binary, depth 3) | 4,671 | 235 | 5,762 | - |
| `code-planner-graded` | 4,111 | 223 | 4,950 | **14%** |
| `code-planner-graded-lookahead` | 2,958 | 152 | 5,116 | **26%** |

**Grading made small losses cheap, and small losses kill.** Binary, a race lost by any
margin costs 200 and is almost never taken; graded, a race lost by 0.8 tiles costs ~90,
which ordinary route costs outweigh, so the graded agent took losing corridors on 14% of
its moves and died sooner. This is what the offline check predicted: on the 100 tactics
games, how *badly* a race was lost barely changed death within three decisions (22%
against 24%). **The binary charge is right for the one-step race;** grading can only
serve as a tie-break above it. And it cannot rescue the lookahead, whose fault is the
ghost model - graded or binary, assuming every ghost reaches every junction by its
shortest path charged an option at 62% of decisions.

**Next: predict where each ghost is going.** Pac-Man's ghosts are deterministic: each
picks, at every intersection, the non-reversing move that brings it nearest its target -
Blinky Pac-Man's tile, Pinky four ahead, Inky a vector off Blinky, Clyde Pac-Man until
within eight tiles and his corner after, each its own corner in scatter mode. A predictor
built on that can be scored offline on the per-frame pixel traces before any tactic
depends on it. These 20 games are also the first with ghost tiles in the decision records.
Run: `runs/2026-10-07T16-38-24-eval`.

#### The ghost model, validated offline

`game/ghost_model.py` is the arcade targeting logic as a forward model, and two offline
checks on the 20 per-frame pixel-trace games score it before any tactic depends on it.

**Single turns** (`tools/validate_ghost_model.py`): of 5,566 ghost decisions at
junctions, the model with the mode schedule predicts **94%** (Blinky 95, Pinky 95, Inky
93, Clyde 95), against 72% for "step towards Pac-Man" and 46% for chance. It fits only
with the schedule in this emulator's units: **the frame counter advances ~1.32 times per
arcade frame.** That is the same factor the pixel speeds implied from a different
direction (they came out 1.32x the published figures), and rescaled they match the
published table - Pac-Man 80% clear, ghosts 77%, the tunnel 42%. Unscaled the schedule
scores 86%.

**Rollouts** (`tools/validate_ghost_rollout.py`): each ghost rolled forward k tiles and
scored on the tile it actually reached.

| k tiles ahead | 4 | 8 | 12 | 16 | 24 |
|---|---|---|---|---|---|
| target frozen at the moment of prediction | 89% | 73% | 55% | 42% | 23% |
| target recomputed from where Pac-Man went | 93% | 87% | 82% | **78%** | 69% |
| tiles "anywhere within k" allows | 13 | 37 | 68 | **107** | 195 |

Ghosts react to Pac-Man, so a frozen target goes stale; with the target recomputed from
Pac-Man's path the model still places a ghost exactly 78% of the time sixteen tiles on,
where the lookahead's assumption allowed 107 tiles. A router can use the second row: when
it scores a candidate route it knows where Pac-Man will be along it, so it can roll each
ghost against that route. That is the design for the next tactic.

#### Prediction in the router: two arms, and a blind spot that is not prediction

Ten games each, seeds 1337-1346, against `code-planner-tactics`:

| | mean | median | worst | reached L3 | dots/game | deaths fully flagged | deaths in a frightened window |
|---|---|---|---|---|---|---|---|
| `code-planner-tactics` | 6,408 | 6,840 | 1,420 | 0 | 352 | 29 / 30 | 1 |
| `code-planner-predict` | 5,245 | 4,100 | 2,040 | **2** | 309 | 23 / 31 | 7 |
| `code-planner-hybrid` | 5,993 | 5,885 | **4,050** | 0 | 332 | 25 / 30 | 5 |

**`code-planner-predict`** replaces the worst-case race with rollouts of each killer
under the ghost model, its target following Pac-Man along the candidate route, two
onward corridors deep, keeping the worst case within four tiles (p99 6.9 ms a decision).
It is far less pessimistic - every option flagged at 5% of decisions - and when right it
played the best games on these seeds (9,960 and 11,380, both to level 3). But 8 of its 31
deaths came with an option it believed safe, against 1 in 30.

**Replaying those eight found the cause is mostly not prediction.** 7 came during a
frightened window and 3 with the killer not on the board: ghosts outside the threat set -
frightened, or in the house after being eaten - that became killers when the window ran
out or they came back out, in a corridor chosen while they did not count. Only 2 were
model misses, both plausibly the scatter/chase clock. Every agent has this blind spot;
the worst-case race merely hid it behind more caution.

**`code-planner-hybrid`** keeps the worst-case one-step race unchanged and uses
prediction only for the lookahead, so it can add warnings but never remove one. It keeps
the floor - the most consistent arm, worst game 4,050 - and does not raise the ceiling:
4 of 10 seeds better, -415 on the mean, inside ten-game noise. The predicted lookahead
fires on only 5% of decisions, and 25 of 30 deaths still come fully flagged.

**Next: close the threat-set blind spot,** as its own tactic on `code-planner-tactics`.
Runs: `runs/2026-10-07T17-00-24-eval` (predict), `...17-09-17-eval` (hybrid).

#### The threat set: a fix for an agent that did not have the problem

`GameView.threats` returns no ghost at all while the frightened flag is set, and ghosts
in the house are off the playfield. `code-planner-wide` builds the killer set itself:
outside a window every ghost on the board, plus the two tiles above the house gate while
one is inside; inside a window only ghosts eaten and back out, or every ghost once the
flash is latched. Ten games, seeds 1337-1346:

| | mean | median | reached L2 | dots/game | deaths in a window | deaths near the door | every option flagged |
|---|---|---|---|---|---|---|---|
| `code-planner-tactics` | 6,408 | 6,840 | 9 | 352 | **1** | 2 | 8% |
| `code-planner-wide` | 4,631 | 3,380 | 3 | 286 | 2 | 0 | 11% |

7 of 10 seeds worse (one excellent game, 11,670 to level 3). **The blind spot was
`code-planner-predict`'s problem, not the tactics agent's:** the worst-case race keeps it
out of enough corridors that missing killers rarely mattered - one death in a window on
these seeds. The diagnosis of one agent's failure did not transfer to an agent that did
not share it. And **the door is a standing hazard**: early in each life three ghosts wait
in the house, so the corridor above it is charged for long stretches; door deaths went
2 -> 0 and dots fell by ~65 a game.

**The pattern across six variants.** Since the race check (+1,928), lookahead, graded,
graded-lookahead, predict and wide all lost to it on ten games and hybrid tied. The
worst-case one-step race is a strong local optimum: removing caution is punished by what
the removal misses, and adding caution broadly costs more in dots than it saves in
deaths. **Next: a targeted resource rather than more caution** - the tunnel, where ghosts
move at 0.55 and nobody has died. Run: `runs/2026-10-07T17-57-38-eval`.

#### The tunnel as an escape

Premise, from the 100 tactics games: under pursuit (a threatening, closing killer within
six tiles), taking a corridor into the tunnel was followed by **no death in 25 cases**;
passing one up, by death within five decisions 14% of the time (22 of 162). Most
pursuits start where the tunnel is not one corridor away, so `tunnel_escape` is a *pull*:
each move pays 1.5 per tile of directed distance to the tunnel, scaled by the pursuer's
closeness, while one is within six tiles and the tunnel within twelve; never in a
frightened window; the race check still vetoes. Ten games, seeds 1337-1346:

| | mean | median | reached L3 | bonus lives | dots/game | deaths | moves into the tunnel |
|---|---|---|---|---|---|---|---|
| `code-planner-tactics` | 6,408 | 6,840 | 0 | 0 | 352 | 30 | 5 |
| `code-planner-tunnel` | 6,473 | 5,630 | **2** | **2** | 381 | 32 | 9 |

The first variant since the race check not to lose to it - two level-3 games and the
first bonus lives on these seeds - but **the mechanism barely engaged**: the pull was
active on 5.8% of decisions and added four tunnel entries in ten games, too few to
account for score differences this size. In realtime, a small change early sends the
game down a different path, so much of the seed-by-seed difference is divergence, not
the tactic. Ten games cannot separate the two; a 100-game arm follows.
Run: `runs/2026-10-07T18-39-23-eval`.

**100 games: no measurable difference.**

| 100 games, seeds 1337-1436 | mean | median | best | cleared L1 | reached L3 | bonus lives | dots/game |
|---|---|---|---|---|---|---|---|
| `code-planner-tactics` | 6,226 | 6,170 | 12,920 | 75% | 12 | 2 | 355 |
| `code-planner-tunnel` | 6,035 | 5,695 | 13,740 | 75% | 14 | 8 | 352 |

Score -191 [-854, +467]; dots -3 [-38, +31]. The pull more than doubled tunnel use under
pursuit (25 -> 58), but those escapes were followed by death within five decisions 7% of
the time (4 of 58), against 14% for other moves under pursuit - the earlier 0 of 25 was
partly selection, the tactics agent taking the tunnel only when it was plainly safe.
Halving the death rate on ~33 extra escapes saves about two deaths per hundred games, far
too few to move a mean with sd 2,500. The tail is suggestive (bonus lives 8 against 2,
p ~0.1) and not distinguishable.

**Seven variants, one result.** Lookahead, graded, graded-lookahead, predict, hybrid,
wide and tunnel: none beats the one-step race check over a full measurement. What remains
of the trapped deaths is not reached by more caution, by prediction, or by an escape
route in these forms. Run: `runs/2026-10-07T18-53-00-eval`.
Two gentler follow-ups also failed; the verdict is under "Next steps", item 6.

#### The 2x2: the race check, the model, and the canonical table

`jev-planner-tactics` is `jev-planner` with `race_check=True` and nothing else, which
completes a two-by-two: planner (ranking or Jev) by executor (with or without the race
check). **This is the canonical results table from here on** - every 100-game arm on
directed routing, seeds 1337-1436, human speed:

| agent | n | mean | median | sd | best | cleared L1 | reached L3 | dots/game | bonus | life-1 trap deaths | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`code-pattern-apple`**‡ | 100 | **18,293** | **13,425** | 14,746 | **90,390** | **100%** | **89** | ~1,025‡ | **67** | - | $0 |
| `code-planner-no-escape` | 100 | **6,565** | 6,145 | 2,767 | **18,330** | 72% | 11 | **356** | **9** | 3 | $0 |
| `code-planner-learned` | 100 | 6,302 | **6,250** | 2,224 | 14,320 | **77%** | 11 | **371** | 6 | 0 | $0 |
| **`code-planner-tactics`*** | 100 | **6,226** | **6,170** | 2,205 | 12,920 | **75%** | 12 | **355** | 2 | 1 | $0 |
| `code-planner-escape-abort` | 100 | 6,185 | 5,865 | 2,408 | 13,040 | 73% | 10 | 347 | **8** | 2 | $0 |
| `code-planner-tunnel`* | 100 | 6,035 | 5,695 | 2,573 | **13,740** | 75% | **14** | 352 | **8** | 3 | $0 |
| `code-planner-escape-threat` | 100 | 6,024 | 5,680 | 2,436 | **15,430** | 72% | 12 | 348 | 4 | 1 | $0 |
| `code-planner-endgame-energizer` | 100 | 5,636 | 5,480 | 2,103 | 13,360 | 71% | 6 | 320 | 2 | 0 | $0 |
| `jev-endgame-tactics` | 100 | 5,335 | 5,040 | 1,922 | 13,270 | 51% | 3 | 280 | 1 | 1 | $0.87 |
| `jev-planner-risk-endgame` | 100 | 6,034 | 5,780 | 2,477 | 15,080 | 57% | 7 | 304 | 6 | 0 | $0.76 |
| `jev-planner-risk` | 100 | 5,908 | 5,440 | 2,084 | 12,360 | 46% | 2 | 285 | 4 | 0 | $0.71 |
| `jev-planner-no-escape` | 100 | 5,644 | 5,575 | 2,039 | 13,290 | 50% | 3 | 290 | 3 | 1 | $0.66 |
| `jev-planner-tactics`† | 100 | 5,517 | 5,205 | 2,039 | 11,750 | 34% | 0 | 260 | 1 | 0 | $0.83 |
| `jev-planner`* | 100 | 5,280 | 5,155 | 1,551 | 9,020 | 36% | 0 | 258 | 0 | 12 | $0.75 |
| `jev-planner-live`* | 100 | 4,823 | 4,690 | 1,502 | 9,150 | 35% | 0 | 250 | 0 | 19 | $0.70 |
| `code-planner-threat-energizer` | 100 | 4,501 | 4,215 | 2,312 | 13,320 | 39% | 4 | 259 | 2 | 0 | $0 |
| `code-planner`* | 100 | 4,299 | 4,020 | 1,719 | 12,200 | 31% | 2 | 242 | 1 | 88 | $0 |
| `haiku-planner` | 100 | 4,172 | 3,635 | 2,345 | 13,140 | 22% | 3 | 227 | 5 | 1 | $6.80 |
| `jev-planner-throttled` | 100 | 4,066 | 3,905 | 1,781 | 9,920 | 25% | 0 | 215 | 0 | 38 | $0.56 |
| `code-planner-live`* | 100 | 3,854 | 3,115 | 1,586 | 9,590 | 24% | 1 | 220 | 0 | 90 | $0 |
| `ghost-aware` | 100 | 3,757 | 3,515 | 1,397 | 9,910 | 8% | 0 | 194 | 0 | 0 | $0 |
| `dot-seeker` | 100 | 3,102 | 2,840 | 1,071 | 6,870 | 33% | 1 | 240 | 0 | 1 | $0 |

\* Instrumented runs of 2026-10-07; instrumentation did not change play (the `jev-planner`
control reproduced its earlier run within +106 [-340, +549]). `ghost-aware` and
`dot-seeker` do not use the shared router and carry forward. Costs are Jev credit except
Haiku's (Anthropic). Pooled sd 1,839: ~140 games an arm resolves 10% of the top mean.
† The run of 2026-10-09 (`runs/2026-10-09T16-24-55-eval`), with menus logged and play
unchanged, recorded beside `jev-planner-no-escape`; it replaces the run of 2026-10-07
(5,321, `runs/2026-10-07T19-51-32-eval`), which it reproduced within +196 [-355, +745].
Every row was measured on a maze with the corridor under the ghost house walled off
(9.12). Reruns of `code-planner-no-escape` and `code-planner-tactics` on the fixed maze
came out at 6,542 and 6,108, within -23 and -119 of these rows, so the rows stand.
‡ Not a planner: it replays recorded routes (9.12) and hands over to
`code-planner-no-escape`; measured on the fixed maze (`runs/2026-10-10T21-54-57-eval`).
Its dots are counted from frame-to-frame score changes, and the trap-death column is
a planner measure, not computed for it.
The 9.10 analysis of Jev's first and later lives below was done on that earlier run.
`jev-planner-no-escape` was recorded under its first name, `jev-planner-noescape`; the
run's records keep it.

| comparison | difference | verdict |
|---|---|---|
| **the pattern, against the best planner: `code-pattern-apple` - `code-planner-no-escape` (fixed maze)** | **+11,751 [+8,980, +14,860]** | **distinguishable** |
| race check, under the ranking: `code-planner-tactics` - `code-planner` | **+1,928 [+1,376, +2,476]** | **distinguishable** |
| race check, under Jev: `jev-planner-tactics` - `jev-planner` | +236 [-268, +751] | not distinguishable |
| the model, old executor: `jev-planner` - `code-planner` | **+982 [+522, +1,433]** | **distinguishable** |
| the model, race-check executor: `jev-planner-tactics` - `code-planner-tactics` | **-709 [-1,277, -120]** | **distinguishable** |
| endgame rule, under Jev: `jev-endgame-tactics` - `jev-planner-tactics` | -182 [-723, +366] | not distinguishable |
| `jev-endgame-tactics` - `code-planner-tactics` | **-891 [-1,453, -310]** | **distinguishable** |
| `jev-planner` - `haiku-planner` | **+1,108 [+544, +1,633]** | **distinguishable** |
| `jev-planner-throttled` - `haiku-planner` | -106 [-683, +462] | not distinguishable |
| `jev-planner` - `jev-planner-live` | **+457 [+29, +874]** | **distinguishable** |
| `code-planner` - `code-planner-live` | +445 [-17, +899] | not distinguishable |
| `code-planner-tunnel` - `code-planner-tactics` | -191 [-854, +467] | not distinguishable |
| `code-planner-escape-abort` - `code-planner-tactics` | -41 [-673, +593] | not distinguishable |
| `code-planner-escape-threat` - `code-planner-tactics` | -202 [-840, +444] | not distinguishable |
| `code-planner-endgame-energizer` - `code-planner-tactics` | -590 [-1,184, +15] | not distinguishable (borderline worse) |
| `code-planner-threat-energizer` - `code-planner-tactics` | **-1,725 [-2,354, -1,090]** | **distinguishable (worse)** |
| `code-planner-no-escape` - `code-planner-tactics` | +339 [-324, +1,033] | not distinguishable |
| `code-planner-learned` - `code-planner-no-escape` | -262 [-964, +416] | not distinguishable |
| `code-planner-learned` - `code-planner-tactics` | +76 [-515, +686] | not distinguishable |
| escape off, under Jev: `jev-planner-no-escape` - `jev-planner-tactics` | +127 [-426, +685] | not distinguishable |
| the model, no escape: `jev-planner-no-escape` - `code-planner-no-escape` | **-921 [-1,616, -266]** | **distinguishable** |
| risk facts, under Jev: `jev-planner-risk` - `jev-planner-no-escape` | +264 [-298, +821] | not distinguishable |
| `jev-planner-risk` - `code-planner-no-escape` | -657 [-1,344, -3] | distinguishable, barely |
| endgame rule on top: `jev-planner-risk-endgame` - `jev-planner-risk` | +126 [-504, +755] | not distinguishable |
| all three Jev changes: `jev-planner-risk-endgame` - `jev-planner-tactics` | +517 [-96, +1,150] | not distinguishable |
| **the model, all three changes: `jev-planner-risk-endgame` - `code-planner-no-escape`** | **-531 [-1,269, +161]** | **not distinguishable** |
| `jev-planner-risk-endgame` - `code-planner-tactics` | -192 [-810, +452] | not distinguishable |
| `jev-planner` - `ghost-aware` | **+1,524 [+1,103, +1,926]** | **distinguishable** |
| `haiku-planner` - `dot-seeker` | **+1,070 [+582, +1,577]** | **distinguishable** |

| | old executor | + race check | the race check's effect |
|---|---|---|---|
| hand-written ranking | 4,299 | **6,226** | **+1,928** |
| Jev | 5,280 | 5,517† | +236 |
| **the model's effect** | **+982** | **-709** | |

(First measured on the 2026-10-07 run: Jev 5,321, +40, and the model's effect -905. The
paragraphs that follow were written on those numbers; the rerun moves them, not the
verdict.)

**The verdict on the model reverses a third time.** Over the old executor Jev beat the
ranking by 982; over the better one the ranking beats Jev by 905 and clears level 1 twice
as often. Prompt parity, directed routing and now a corridor race check have each flipped
"model against arithmetic" - three executor-side changes, each moving the answer more than
the choice of chooser did.

**Why the race check did nothing for Jev.** It fires on 28% of Jev's decisions, as for the
ranking, and Jev's first life improves by a thousand points (1,630 -> 2,659). The later
lives lose almost exactly that (life 2: 2,178 -> 1,414; life 3: 1,472 -> 1,235):

| | score | from dots | everything else | `finish_level` share | `energizer` share | cleared L1 |
|---|---|---|---|---|---|---|
| `code-planner-tactics` | 6,226 | 3,552 | 2,674 | **19.1%** | 4.0% | 75% |
| `jev-planner-tactics` | 5,321 | 2,631 | 2,690 | **2.4%** | **18.7%** | 37% |
| `jev-planner` | 5,280 | 2,579 | 2,701 | 2.2% | 15.2% | 36% |

**The whole 905-point gap is dots**; points from energizers, ghosts and fruit are equal
across all three. And the dots are lost in the endgame: the ranking spends 19% of its
decisions on `finish_level` - mop up the scattered remnant - and Jev 2.4%. A longer first
life eats the easy dots; the later lives inherit a scattered remnant that needs a
`finish_level` goal Jev almost never chooses, and drift (escape goals average 0.28 dots
a decision). **Jev's ceiling is board clearing, not survival.** The race check fixed a
problem Jev barely had - 12 opening-trap deaths against the ranking's 88 - and the
ranking's endgame rule is what converts the survival it bought into level clears.
Run: `runs/2026-10-07T19-51-32-eval`.

#### The endgame rule in Jev's prompt: Jev now finishes boards, and scores the same

`jev-endgame-tactics` is `jev-planner-tactics` with `prompts/jev-planner-endgame.json`:
the shared prompt plus `the_endgame` (once `finish_level` is offered, prefer it to
sweeping any quadrant under ~20 dots unless a window is open or a ghost threatens), a
sharper `finish_level` template and one worked choice. Nothing else changes. The control
is `jev-planner-tactics`, whose row above reproduces exactly from its stored run.

**The prompt did what it said.** Share of decisions by goal once 60 or fewer dots remain:

| | `finish_level` | `clear_region` | `escape` | `hunt` | `energizer` |
|---|---|---|---|---|---|
| `jev-planner-tactics` | 7% | 44% | 30% | 11% | 8% |
| **`jev-endgame-tactics`** | **61%** | **2%** | 23% | 10% | 4% |
| `code-planner-tactics` | 64% | 0% | 13% | 23% | - |

(Dots remaining are inferred from each goal's `dots` and `share_of_remaining_dots`, so
these differ by a few points from the 6% / 58% in the commit that added the arm.) Over
all decisions `finish_level` goes from 2.4% to 17.4%, against the ranking's 19.1%.

**And the score did not move: +15 [-515, +547].** Level-1 clears rise from 37% to 51%,
three games reach level 3 against none, and dots per game rise 263 -> 280 - but points
from everything else fall by about as much (2,690 -> 2,535), and the ranking still leads
by 891 [+310, +1,453]. Two things absorb the extra clears:

- **The clears come late.** Points scored on level 2 and later rise only from about 620
  to 730 a game, against the ranking's ~1,610 (sums over decision records, which
  undercount the final score - read them as a comparison). Jev reaches the next board
  with too few lives left to use it. (Deaths per game are 3.0 in every arm by the rules -
  three lives; the rate that differs is deaths per 1,000 frames: 0.567 against 0.511.)
- **Deaths move rather than fall.** Level-1 endgame deaths fall from 1.21 to 0.98 a game
  (the ranking: 0.68), but deaths while holding `finish_level` rise from 7 to 61, the
  ranking's 62. Energizer and ghost points fall (`energizer` goes from 18.7% of decisions
  to 13.6%), and the first life loses about 200 (2,659 -> 2,458) while lives two and three
  gain about 100 each.

**So the endgame was a symptom, not the whole gap.** "Jev's ceiling is board clearing"
was half right: Jev now chooses to finish boards nearly as often as the ranking does, and
over 100 games that alone is worth nothing. The remaining 891 points are about reaching
the endgame, and level 2, with lives in hand.

**The ten-game check was wrong by 3,000 points.** A separate 10-game run on seeds
1337-1346 averaged 7,755 - +3,087 [+1,248, +5,010] over the control on the same seeds,
and the highest 10-game mean of any variant. The same seeds averaged 5,999 in this run.
Seeds fix the start, not the game: under the realtime mechanism a rerun of the same seeds
is a fresh sample (`code-planner-tactics` has averaged both 5,190 and 6,408 on them). The
behavioural change, measured over ~670 endgame decisions, did survive - that is what a
small run can resolve. Run: `runs/2026-10-07T21-24-44-eval` ($0.87 of Jev credit).

#### Next steps: six tactics

Tactics are what have moved scores - one race check was worth +1,928 to the ranking -
and memory in either loop has not yet earned a place (§1 of MEMORY.md). The candidates
below come from the death census (`tools/death_census.py`) over the 100-game runs of
`code-planner-tactics` (302 deaths), `jev-planner-tactics` (301) and
`jev-endgame-tactics` (301).

**What the census says first.** In 81% of the ranking's deaths the race check had
already flagged the move taken (77% for `jev-endgame-tactics`): every exit looked
dangerous and one had to be picked. Lookahead, graded, predict, wide and tunnel all
attacked that cornering inside the router, and none beat the one-step check. So the
first three candidates below change *when and how much* danger Pac-Man takes on, not
how the router scores a single junction.

1. **Blinky's endgame speed-up in the race check.** Blinky speeds up once few dots
   remain ("Cruise Elroy"); `ghost_model.py` does not model it, so the race check gives
   him his ordinary speed. 16% of the ranking's deaths are at 20 or fewer dots, and
   Blinky causes 21 of those 47 (45%) against about a third elsewhere. Under Jev the same
   zone holds 18% of deaths but Blinky only 12 of 53, so expect this to help the ranking
   more. Same kind of change as the race check itself: a corrected speed, no new
   behaviour.

   **Checked offline: nothing to fix.** The premise was wrong. The race check does not
   give Blinky his ordinary speed; it treats every ghost as exactly as fast as Pac-Man
   plus `RACE_MARGIN`, which on the arcade's published speeds (level 1: Pac-Man 80%,
   ghosts 75%, Elroy 80% at 20 dots left and 85% at 10) already *is* Blinky's first
   speed-up. Only the second exceeds it, by ~6%. Over 914 deaths in three 100-game
   ranking runs with ghost tiles (`runs/2026-10-08T11-07-59-eval`, `...12-17-40-eval`,
   `...15-04-02-eval`), 68 came at Blinky's second speed-up: 57 on a move the race had
   already flagged (cornered), 3 with Blinky off the board, and 8 inside a frightened
   window, where `GameView.threats` is empty and no race is run (item 4's ground). **In
   none would a 6%-faster Blinky have flagged the move taken.** Not built.

   (Recording note: the decision record's `window_age_frames` holds the frame the
   window *opened* (`_window_opened`), not its age; the age is `frame_start` minus it -
   median 172 frames, p90 355, max 928. Read raw, it looks like windows lasting 60-150
   seconds.)

2. **Save an energizer for the endgame.** Hold the last energizer until about 30 dots
   remain, then clear the stragglers under it - the standard human play. It targets
   what the endgame prompt exposed: `finish_level` is where deaths now land (66 for the
   ranking, 63 for `jev-endgame-tactics`), and level 2 starts with too few lives. A timing
   rule on the existing `energizer` goal; no new goal.

   **Reframed, built, and worse.** Offline, the ranking never needed to *save* one: it
   reached every endgame with 1-4 energizers left (0 never; 2-3 typically), 46 of its
   62 `finish_level` deaths came with one on the board, and it could never choose one
   there - an energizer is worth at most 96 against `finish_level`'s ~400. 41 of 67
   endgame deaths had at most one decision's warning, too late to fetch a pellet in
   reaction, so `code-planner-endgame-energizer` (`endgame_energizers`) spends them while
   calm: once `finish_level` is offered, an energizer within 15 steps is worth 450 less
   its distance, while no window is open and at most two ghosts are housed. (The first
   run required none housed; all four were out for only 30 of 138 endgame decisions,
   so it fired about as often as the control's accidents and was stopped after a few
   games.)

   100 games: **5,636, -590 [-1,184, +15]**. Endgame energizer plans rose 44 -> 119, but
   endgame hunts fell 346 -> 284 and points other than dots fell ~240 a game; dots fell
   355 -> 320, level 3 12 -> 6, `finish_level` deaths 62 -> 72 (with an energizer on the
   board 46 -> 48), and deaths per 1,000 frames rose 0.444 -> 0.476. A pellet fetched at a calm
   moment is eaten with the ghosts far off or housed, so the window is spent walking;
   the control's accidental endgame energizers are eaten on its route, often with ghosts
   near enough to catch. The timing that paid was the one it already had. Parked.
   Run: `runs/2026-10-08T15-04-02-eval`.

3. **Time the busy half to scatter.** Ghosts alternate scatter and chase on a fixed
   schedule that `ghost_model.py` already has; the planner is never told the phase
   (`base.py`: chase/scatter is not exposed). Expose "frames until chase resumes" as a
   fact, and start top-half work at the start of a scatter phase. Unlike `predict`,
   which used the ghost model inside the router, this uses it to choose *when* to
   commit.

   **Checked, half right, built, and it backfired.** Over 200 ranking games with ghost
   tiles, outside frightened windows, Pac-Man died 3.3x less often per decision in
   scatter (0.57 per 100) than in chase (1.86). By screen quadrant, scatter against
   chase: bottom-left 0.30 / 2.27, bottom-right 0.58 / 1.63, top-right 0.86 / 1.41 - and
   top-left 1.75 / 2.12, because two ghosts' scatter corners are up there (a ghost in it
   84% of scatter decisions). The ranking spent 81% of its top-right decisions in chase.
   `code-planner-scatter` (`scatter_timing`) tracks the life's scatter/chase clock
   (`scatter_left`) and doubles the top-right's value while a scatter phase has 150
   frames left. Ten games (seeds 1337-1346): 6,249, between the control's two runs of
   these seeds (5,190 / 6,408). **Top-right decisions in scatter did not rise (64,
   against 53-63); in chase they rose to 339 (198-250).** Scatter phases are ~320 then
   ~230 of our frames, and Pac-Man starts each life at the bottom: by the time he is
   there, chase has resumed, so the bonus sends him to the top-right as the ghosts turn
   to chase him. Doing it properly means starting the trip before scatter, timed to the
   distance - more speculative still. Parked. Run: `runs/2026-10-08T16-17-15-eval`.

4. **Respawned ghosts in a frightened window.** 13% of the ranking's deaths and 18-22%
   of Jev's fall inside a frightened window, to a ghost that was eaten and has come back
   lethal. Treat the ghost-house door and any respawned ghost as threats during the
   window, and stop hunting near the house as it ages.

5. **Diagnose the new worst corridor before writing a tactic.** With the opening trap
   fixed, the ranking's top excess killer is screen (1, 30) right - the 11-tile corridor
   along the bottom-left edge: 24 deaths in 327 entries, all in transit (no dots eaten
   in the final segment), Inky in 20, and an `energizer` goal in 14. The opening trap
   was solved by replaying the deaths offline first; this costs nothing and says whether
   it is a race the check cannot see or a goal choice.

   **Diagnosed: a second opening trap, and it is a goal choice.** In raw coordinates the
   commitment is (26, 30) RIGHT - the corner, where RIGHT is the only legal move, as it
   is at (26, 27) and (21, 27). 20 of the 21 deaths charged to it follow the same three
   real choices, (21, 21) DOWN, (21, 24) DOWN, (24, 27) LEFT, and by the first of them
   every alternative had already lost its race: a funnel three choices deep, the race
   check steering down the only winnable corridor into the bottom-left pocket, whose exit
   Inky reaches first. At (24, 27) itself both moves lost the race in 212 visits and
   Pac-Man survived 194 of them, so the alarm there does not discriminate.

   - **15 of 100 games die here in life 1, all sharing one opening** of 34-51 decisions;
     no survivor shares more than 39. Every race-check arm has it: 9 life-1 deaths for
     `code-planner-tunnel`, 8 for `jev-planner-tactics`, 7 for `jev-endgame-tactics`.
   - **The trigger is an `escape` at decision 35**, raw (6, 6), with Blinky six tiles
     behind and closing. 11 of the 15 fatal games switched to `escape` there; none of the
     71 survivors that reached the same decision did (67 kept clearing a region, 4 took an
     energizer). Realtime jitter decides which happens - the fatal example reached
     decision 33 at frame 1,343, a survivor at 1,406 - but arrival frame alone does not
     separate the groups.
   - **The escape never ends.** It ends at a gap of `ESCAPE_CLEAR` (8); Blinky holds
     station at 6-8 for fifteen decisions and the goal changes only at (24, 27), inside
     the pocket.
   - **The tunnel was refused on the way.** At decision 42, on the tunnel row, the move
     into the tunnel lost its race (13 tiles against 8); from there the escape had no
     destination and drifted seven decisions into the corner.
   - **Long escapes are not deadly in general.** Escapes of 10+ decisions are followed
     by death within three decisions 22% of the time against 21% for 1-2 - and eat 16
     dots an episode - so "end long escapes" would be the wrong fix.

   Candidate fixes, narrowest first: (1) end an escape when its way into the tunnel
   loses the race, so the planner re-chooses instead of drifting; (2) do not start one
   for a pursuer behind Pac-Man that is holding station; (3) check whether the race
   undercounts ghosts in the tunnel (0.55 speed, modelled only by `predict`) - this run
   has no ghost tiles, so whether decision 42 was winnable needs a replay. Checked
   offline before building (1): in the 11 escape-triggered deaths, the real choices left
   after the tunnel refusal number 16 in all, and only 5 had more than one race-won
   move - every other move carried the 200-point race penalty against goal terms of
   ~10-60, so a re-plan there would rarely change the route. The free choices are at
   decisions 35-40, where the escape steered for the tunnel row unopposed and the
   survivors diverged; that is where (2) acts.

   **Both built, ten games each** (seeds 1337-1346; `code-planner-tactics` 5,190 /
   6,408 in two runs of them, 1-2 life-1 pocket deaths, ~11% of decisions in escape):
   `code-planner-escape-abort` (1, `escape_tunnel_abort`, escape off the menu for
   `ESCAPE_BLOCK_FRAMES` = 120 after a refusal) scored 7,570, fired 10 times, cut escape
   to 7.4% of decisions, and had no life-1 pocket death; `code-planner-escape-trailing`
   (2, `escape_ignores_trailing`) scored 5,083 and still escaped at the trigger once -
   there the escape was licensed by Blinky at 6 (not threatening) while the threatening
   ghost was Pinky at 12, so the ranking's escape rule can take its distance from one
   ghost and its threat from another, and (2) had nothing to judge. The pocket is too
   rare at ten games to show either working on it, and a gain from (1) would more
   likely come from ending fruitless escapes everywhere. (1) goes to 100 games; (2) is
   parked. Run: `runs/2026-10-08T10-02-31-eval`.

   **100 games: no difference.** `code-planner-escape-abort` 6,185 against 6,226,
   -41 [-673, +593]. The abort fired 78 times and escape fell from 11.9% of decisions to
   8.8%, but life-1 pocket deaths went only 15 -> 12 and escapes at the trigger 11 -> 7,
   both inside run-to-run variation - as the offline check predicted, the funnel is
   closed by the time the tunnel is refused. Deaths moved rather than fell (escape 72 ->
   67, `finish_level` 66 -> 82; deaths per 1,000 frames 0.444 -> 0.454). Bonus lives 8 against 2, the
   same tail as `code-planner-tunnel` and as undistinguished. The ten-game 7,570 is the
   third ten-game lead this session to vanish at 100 (after 7,755 and the tunnel's
   6,473). Parked. Run: `runs/2026-10-08T11-07-59-eval`.

   **The escape rule's two-ghost mismatch, fixed: no difference either.**
   `code-planner-escape-threat` (`escape_same_ghost`: pressure from the nearest
   *threatening* ghost) scored 6,024, -202 [-840, +444]. Offline it would have blocked
   86 of the control's 533 escape starts, and those were the safe ones (1 followed by
   death within six decisions, against 17% for the rest). Escapes at the trigger fell
   11 -> 6 and life-1 pocket deaths 15 -> 9, but pocket deaths over all lives only
   25 -> 23 and the death rate is unchanged (0.442 per 1,000 frames against 0.444):
   `clear_region` deaths rose 117 -> 130.
   Its best game, 15,430, is the highest single game in the project and means nothing
   on its own. Every fix to this trap has moved deaths rather than removed them; the
   trap is parked. Run: `runs/2026-10-08T12-17-40-eval`. The measure
   is life-1 deaths in this pocket, not only the mean: all 15 are worth about a fifth of
   the opening-trap fix (88). Run: `runs/2026-10-07T15-13-46-eval`.

6. **A gentler tunnel escape (`code-planner-tunnel-lite`).** `code-planner-tunnel`
   scored -191 [-854, +467] against the tactics control but had the better tail - best
   13,740, 14 games to level 3, 8 bonus lives against 2 (p ~0.1, not distinguishable) -
   at a higher sd (2,573 against 2,205). The aim is to keep the escapes that work and
   drop the pulls that do not. Rebuilding the 987 pull episodes from
   `runs/2026-10-07T18-53-00-eval` (an episode is a run of consecutive decisions with
   `tunnel_pull > 0`; outcome is death within five decisions of its end; entry is a
   decision at screen (6, 15) LEFT or (21, 15) RIGHT):

   | pull episodes | n | died within 5 | dots per episode |
   |---|---|---|---|
   | never reached the tunnel | 903 | 12% | 2.1 |
   | ...tunnel 5-8 tiles away | 145 | **25%** | **0.6** |
   | ...pursuer 1-2 tiles away | 121 | **38%** | 0.8 |
   | ...pursuer 5-6 tiles away | 503 | 7% | 2.9 |
   | reached the tunnel | 84 | 23% | 2.9 |
   | ...pursuer 3-4 tiles away | 24 | 8% | 1.8 |
   | ...tunnel 5-8 tiles away | 22 | 5% | 2.2 |
   | ...pursuer 1-2 tiles away | 30 | **47%** | 4.8 |

   **91% of pulls never reach the tunnel.** They bend the route without completing the
   escape, and the half-finished ones from mid-range are the worst bucket in the table.
   With the pursuer one or two tiles away the outcome is poor whether or not Pac-Man
   gets there: too late for the tunnel to help. The successful escapes are
   mid-range, with a pursuer three to four tiles away. So the lite version pulls only
   when the escape can finish:
   - no pull at a gap of 1-2 (leave it to the race check);
   - tunnel reach of 8, not 12;
   - pull only when the route to the tunnel mouth wins its own race against every
     threatening ghost, so the pursuer is behind Pac-Man and not between him and the tunnel;
   - once pulled, hold the escape to the tunnel instead of re-deciding each junction
     (half-finished pulls are the costly ones).

   Caveats: these definitions differ from the 9.10 tunnel count (58 escapes, 7%), the
   buckets are small, and the better tail is itself not established - the measurement
   is whether the lite arm keeps `code-planner-tactics`' mean while beating its
   level-3 and bonus-life counts.

   **Tried at ten games, then parked.** Two arms, seeds 1337-1346, against
   `code-planner-tunnel` (6,473 / 5,112 in two runs of these seeds) and
   `code-planner-tactics` (5,190 / 6,408):

   | | mean | pull episodes | reached the tunnel | died within 5 | tunnel entries |
   |---|---|---|---|---|---|
   | `code-planner-tunnel-8` (`tunnel_reach=8`) | 5,439 | 37 | 6 | 22% | 39 |
   | `code-planner-tunnel-race` (`tunnel_race`) | 4,753 | 33 | 1 | 3% | 30 |

   The reach cut removed the wrong pulls: those from 9-12 tiles that fell short were the
   *safest* bucket (10%, 2.5 dots), and every 5-8 pull was kept. The race version pulls
   only towards the entrance Pac-Man reaches first and wins (the far side can be "won"
   through the wraparound past a guarded near side), and holds the escape once begun.
   Its escapes lasted 1-3 decisions and one reached the tunnel; tunnel use fell to the
   tactics agent's level. Traced, they end for two reasons: a ghost overtakes Pac-Man to
   the entrance (the race doing its job - a winnable tunnel rarely stays winnable), or
   the pull, capped at 1.5 a tile so it "steers and never overrides", is worth about a
   point one tile from the entrance against danger terms near 100 (seed 1337: UP 105,
   into the tunnel 111). Both settings stay, off by default. Runs:
   `runs/2026-10-08T09-09-20-eval`, `runs/2026-10-08T09-39-54-eval`.

   **Verdict: the tunnel escape has failed.** Three forms, none better than the
   one-step race check: the original pull over 100 games (-191 [-854, +467]), a shorter
   reach (removed the harmless pulls and kept the costly ones) and a raced, committed
   pull (1 of 33 escapes reached the tunnel). The ghosts are slow inside the tunnel,
   but a chase in which the tunnel is reachable rarely stays that way long enough to use
   it, and a pull strong enough to finish the escape would override the danger terms
   that keep Pac-Man alive. Its one promising signal - more bonus lives, 8 against 2 -
   was never distinguishable, and the escape-abort arm showed the same tail without a
   tunnel. Not to be revisited without a new mechanism.

**How to test them.** Each as its own arm on `code-planner-tactics`, one tactic per arm,
100 games straight away - two 10-game screens in a row have pointed the wrong way. On
the ranking that costs nothing. Only a winner gets a Jev arm (~$0.90 per 100 games),
because the race check added +1,928 to the ranking and +40 to Jev: a tactic that helps
one chooser need not help the other. Suggested order: 5 (offline, free), then 1, 2 and
6, then 3 and 4.

**Outcome: none of the six beat `code-planner-tactics`.**

| # | tactic | arm | result |
|---|---|---|---|
| 1 | Blinky's endgame speed-up | - | no target: 0 of 68 deaths at his second speed-up would have been flagged; not built |
| 2 | energizers in the endgame | `code-planner-endgame-energizer` | 100 games, -590 [-1,184, +15] |
| 3 | scatter timing | `code-planner-scatter` | 10 games, level with the control; the mechanism backfired |
| 4 | respawned ghosts in a window | `code-planner-wide` (earlier) | 10 games, lost; the trigger is rare for this agent |
| 5 | the bottom-left trap | `code-planner-escape-abort`, `-escape-threat` | 100 games each, -41 and -202; deaths moved, not removed |
| 6 | the tunnel escape | `code-planner-tunnel`, `-tunnel-8`, `-tunnel-race` | 100 + 10 + 10 games; failed |

Counting the seven router variants before these, **fourteen Tactical Loop changes since
the race check, and none has beaten it**. Two things held across every arm: the death
rate stayed at **0.44-0.48 per 1,000 frames** of play for the ranking's arms, and **~80% of
deaths came at a decision where the race check had already flagged the move taken** -
every exit judged lost. (An earlier draft of these notes cited "3.0 deaths a game" as an
invariant. It is not evidence of anything: the game ends after three deaths unless a
bonus life is earned. The rate per frame is the measure.) Rules that change where
Pac-Man goes move his deaths around rather than remove them; the lever that is left is
what the planner chooses, and when (9.11).

### 9.11 The planner, from the records: assessment and plan

The planner chooses among **eleven goals** - four quadrants, `finish_level`, four
energizers, `hunt` and `escape` - by a hand-written ranking (`code_planner._value`) or by
Jev. Fourteen Tactical Loop changes after the race check moved nothing (9.10, "Next
steps"), so the next lever is the choice itself. There is now enough history to choose
from measurements instead of hand-set weights: **2,377 recorded games, 472,417 decisions,
426,012 of them with the goal and its facts**, across 37 runs and two dozen planners.

#### What the records say about the choice

**Score is scoring rate times survival, and only survival varies much.** Points per 1,000
frames of play (decision-record sums, which undercount the final score, so compare them
with each other) are 700-840 for every planner measured; deaths per 1,000 frames range
from 0.444 to 0.776:

| | points / 1,000 frames | deaths / 1,000 frames |
|---|---|---|
| `code-planner-tactics` | 713 | **0.444** |
| `code-planner-escape-threat` | 700 | 0.442 |
| `code-planner-escape-abort` | 736 | 0.454 |
| `code-planner-tunnel` | 726 | 0.474 |
| `code-planner-endgame-energizer` | 707 | 0.476 |
| `jev-planner-tactics` | 722 | 0.511 |
| `jev-endgame-tactics` | **837** | 0.567 |
| `haiku-planner` | 753 | 0.776 |

`jev-endgame-tactics` scores fastest of all - finishing boards pays - and dies fastest,
which is why its score did not move. The ranking's lead is a lower death rate, not
faster scoring.

**Being threatened decides deaths far more than the goal does.** Pooled over the
race-check family (same executor), with "threatened" meaning a threatening ghost within
six tiles:

| goal | share of decisions | points / 1,000 f, calm | deaths / 1,000 f, calm | points / 1,000 f, threatened | deaths / 1,000 f, threatened |
|---|---|---|---|---|---|
| `clear_region` | 48.7% | 722 | 0.101 | 469 | 1.616 |
| `finish_level` | 17.2% | 548 | 0.194 | 144 | 2.022 |
| `energizer` | 6.9% | 510 | 0.297 | 318 | 1.888 |
| `hunt` | 15.9% | 1,590 | 0.138 | - | - |
| `escape` | 11.3% | 164 | 0.051 | 256 | **1.329** |

Threatened time is ~21% of play and about three-quarters of deaths, and once threatened
the goals differ only modestly (escape 1.33 to `finish_level` 2.02). Valued at the
pooled **1,533 points per death**, escape is the best response to a threat and every
other goal loses points net. The lever is upstream: **how often a calm choice leads into
a threat.**

| calm choice | threatened within 3 decisions | dead within 10 |
|---|---|---|
| clear top-right | 40.4% | 12.4% |
| clear top-left | 28.2% | 14.0% |
| clear bottom-right | 23.7% | 10.4% |
| clear bottom-left | 14.7% | **5.0%** |
| `finish_level`, top-right / bottom-left | 30.6% / 14.0% | 13.6% / 6.1% |
| `energizer`, bottom-left | 27.0% | **21.0%** |
| `escape` continued while calm, top quadrants | 41-45% | 17-18% |

The ranking's values carry none of this. They are untuned weights in arbitrary units
("chosen to express the ordering, not fitted to any score"), with no exchange rate
between points and a life.

**What the records cannot yet support.** Only the *chosen* goal's facts are logged, not
the alternatives on offer, so a model can learn what a choice returned but not compare it
with the choices passed over. The choices are not random: the ranking is deterministic
and Jev is close to it, so "threatened energizer" is mostly the energizer taken when
cornered, and its 1.89 is partly the corner. And a short-horizon rate rewards avoiding
the top forever - the occupancy-prior failure of 9.8, which never finished a board -
because the dots it leaves are still there later.

#### The plan

**Objective, in points.** Value a choice by the points Pac-Man scores **from it until
this life ends** (a Monte Carlo return; a death ends it, a cleared board and a bonus life
are in it). That one number prices risk without a hand-set exchange rate, and it charges
a choice for the dots it leaves behind. A short-horizon alternative - points over the
next ~300 frames less 1,533 per death - is the comparison, fitted alongside.

**Two levers, kept apart.** Picking the existing goals better is one; a richer menu -
more, and more precise, goals - is the other. The same data answers which one limits
the score, so the plan collects for both and decides at step 3.

1. **Log the menu (code, free).** At every plan, record every goal on offer with its
   facts and the ranking's value for it, which goal was chosen and with what
   probability, plus the life clock (`scatter_left`), lives, level, dots left and each
   ghost's tile, gap and flags. The format is menu-agnostic - a list of whatever goals
   were offered - so new goal kinds slot in without changing it. Without this nothing
   below can compare alternatives.
2. **Explore (free).** `code-planner-explore`: the ranking, but at each plan, with
   probability 0.2, a goal drawn uniformly from those on offer, the probability logged.
   200 games (~100 minutes). That gives the counterfactual coverage the deterministic
   ranking never produces, and propensities for unbiased off-policy estimates. **The
   exploration menu also carries one or two cheap candidate goals** - new target sets
   the existing router can already follow, so no new executor behaviour: half-quadrants
   (a quadrant is ~60 dots and one goal; the planner cannot choose the safe side first),
   and an energizer-then-sweep goal (the pellet and the stragglers near it as one plan;
   as separate goals the window was spent walking, 9.10 item 2). They are offered only
   to the exploration draw, never to the ranking, so they collect history without
   being scored as an arm. A learned planner cannot value a goal it has never seen
   chosen; this is where new goals get their first data.
3. **Fit, check offline, and decide which lever (free).** Per goal kind, models of the
   life return and of death within the horizon, on the goal's facts plus the global
   state: interpretable first (binned tables, logistic/linear), gradient-boosted trees
   second. Train on whole games, test on held-out games. Pass bar before any arm runs:
   calibrated death predictions, and on held-out exploration data an inverse-propensity
   estimate showing the model's choices return more than the ranking's. Then measure
   the two headrooms:
   - **choice regret** - in each state, the predicted return of the best goal on offer
     minus that of the goal chosen;
   - **menu exhaustion** - the share of deaths (and of lost return) in states where
     *every* goal on offer is predicted to go badly, which no picking can fix.

   If exhaustion dominates, a richer menu comes before the learned planner: first the
   cheap candidates from step 2, judged on their own logged returns; and only if those
   do not close it, goals that need new executor behaviour - **hold** (wait in a safe
   loop for scatter, a passing ghost or a window's end; the scatter rule failed for
   want of it, 9.10 item 3) and **lure** (draw ghosts out of a quadrant, then double
   back). Those are new tactical sections, and after fourteen failed executor changes
   they have to earn their place on this evidence.
4. **The learned planner (free).** If choice regret dominates - or once the menu is
   settled - `code-planner-learned` picks the goal with the highest predicted life
   return. 100 games against `code-planner-tactics`. Success: the
   score interval clears zero, or the death rate falls at an unchanged scoring rate.
5. **Give Jev the evidence (~$1).** The predicted return and death risk for each goal on
   offer become facts in Jev's prompt - "from 2,377 recorded games, from states like
   this one". This is the MEMORY.md §1 test exactly: it supplies something the agent
   cannot compute from the current frame. `jev-endgame-tactics` with the facts against
   without, 100 games, within the ~$2.70 of credit left.
6. **Iterate.** Each new arm's games are new, better-covered data; refit and repeat
   while the held-out estimate keeps improving.

**Risks.** Realtime play does not reproduce a seed, which is more data rather than less
but means held-out splits must be by game. Life returns are high-variance; 426,000
decisions should carry it for the common choices, not for rare ones (threatened `hunt`
has almost no samples). Levels 3+ are thin. A model that learns "the top is dangerous"
without the dots it strands is the known failure, which is what the life-return target
is for.

#### Steps 1-3, run: the planner is not asked when it matters

**Step 1** (`log_menu`, `code-planner-menu`): every plan's whole menu in the record. The
first 3-game check lost each game's opening menu - the first decision plans again and
overwrote it - so menus are queued; re-checked, menus equal plans in every game.
**Step 2** (`code-planner-explore`): 200 games, 6,100 plans, all with menus, **1,189 drawn
at random** (19.5%), every goal kind covered - `clear_region` 263, `clear_half` 252,
`energizer` 247, `escape` 187, `energizer_sweep` 134, `finish_level` 106, `hunt` 46 (only
offered in windows). 606 deaths, all attributed to a plan. Its score is not a
comparison. Run: `runs/2026-10-08T17-42-30-eval`; dataset: `tools/plan_dataset.py`, one
row per plan with its menu, the state, and what it returned.

**Step 3, model-free first.** A random pick is independent of the outcome given the
situation, so per situation the random picks of each kind are unbiased against the
ranking's own picks. Outcomes: net points over the next 300 frames, with a death at the
pooled 1,533 points a life, and the points scored until the life ended:

| situation | ranking: net 5 s / died within 5 s / life return | best random kind |
|---|---|---|
| calm, board | -7 / 14.7% / 1,197 | `energizer_sweep` +91 [-38, +204] / 11.5% / 1,224 |
| calm, endgame (60 dots or fewer) | -71 / 14.0% / 1,037 | `energizer` +56, `escape` +29, `finish_level` -16 - intervals overlap |
| **threatened, board** | **-237 / 29.0% / 948** | **`energizer` +226 [-16, +424] / 5.0% (1 death in 20) / 1,426** |
| threatened, endgame | -367 / 30.0% / 758 | `finish_level` -167 (n = 17) |

Calm, nothing beats the ranking clearly. Threatened, a random energizer did far better
than the ranking's choice - usually `escape`, since an energizer is worth at most 96
against escape's ~500. The pooled table above said the opposite (threatened energizers
dying at 1.89 per 1,000 frames); those were energizers the ranking took when already
cornered, and the random picks remove that selection. Twenty samples: a lead, not a
result.

**And the bigger finding: the planner is rarely asked.** Of the 606 deaths, 472 came
after a threat was flagged, and in **333 of those (71%) no plan was made from the
decision the threat appeared to the death** - the plan in force had been chosen while
calm (378 of the 472) and simply continued, leaving the danger to the executor. (First
reported as 398, 84%: that count excluded a plan made on the onset decision itself,
which is exactly where a threat trigger acts.) Onset to death took a
median of ~200 frames (p25 184, p75 239), ample for a choice that costs microseconds;
threat onset is just not a replan trigger (`_replan_reason`: no goal, mode change,
achieved, stale at 240 frames). So the first lever step 3 found is neither better
picking nor a richer menu but **when the planner is consulted**. The fitted models and the
regret/exhaustion split are deferred until that is measured: neither can matter for
choices the planner is never offered.

#### Asking the planner when a threat appears

`threat_replan`: the decision on which a threatening ghost first comes within six
steps triggers a plan, once per threat. `threat_energizer` adds the random picks' lead:
under a threat, an energizer within 12 steps is worth 520 less its distance, above
`escape`. Ten games each, seeds 1337-1346 (`code-planner-tactics` twice on them):

| | mean | median | points / 1,000 f | deaths / 1,000 f | plans / game | asked before a warned death |
|---|---|---|---|---|---|---|
| `code-planner-tactics` | 5,190 / 6,408 | 5,065 / 6,840 | 778 / 783 | 0.585 / 0.452 | 27 / 35 | 19% / 14% |
| `code-planner-threat-replan` | 4,969 | 4,490 | **668** | 0.500 | 39 | **100%** |
| `code-planner-threat-energizer` | 5,898 | 6,115 | 732 | 0.473 | 43 | **100%** |

Both triggers work - the planner is now asked before every warned death, for 10-13 more
plans a game. **Asking alone costs scoring**: consulted under threat the ranking chooses
`escape`, which scores little, and the death rate does not fall outside the control's
range to pay for it. With the energizer the scoring rate mostly returns, at the lowest
of these death rates, with 15 energizer plans begun under threat. Neither beats the
control at ten games; `code-planner-threat-energizer` goes to 100. Asking only helps if
the planner has a good answer. Run: `runs/2026-10-08T21-09-55-eval`.

**100 games: clearly worse.** `code-planner-threat-energizer` 4,501 against 6,226,
**-1,725 [-2,354, -1,090]** - the first distinguishable result since the race check, the
wrong way. Level-1 clears 75% -> 39%, dots 355 -> 259, deaths per 1,000 frames 0.433 ->
0.575, points per 1,000 frames 708 -> 678. Asked at threat onset, the ranking chose
`escape` 922 times and an energizer (one within 12 steps) 149:

| chosen at threat onset | plans | died within 300 frames | net over 300 frames |
|---|---|---|---|
| `escape` | 922 | **43.1%** | -548 |
| `energizer` | 149 | 18.1% | -149 |

Against the control, which keeps its calm plan: after a threat appears,
`code-planner-tactics` dies within 300 frames **28.0%** of the time (376 of 1,343 onsets),
the trigger arm 39.6% (424 of 1,071). **Keeping the plan through a threat is safer than
switching** - the executor's danger-aware routing inside a dot-clearing goal handles a
threat better than `escape`, which runs for the tunnel row through whatever is in the way.
The random-energizer lead did not survive: those 20 picks were far pellets (median 24
steps) drawn at stale and mode-change replans, not at onset. What step 3 found is real -
71% of warned deaths had no plan in between - but the planner's answer to a threat is
worse than not asking it. That makes `escape` itself the suspect.
Run: `runs/2026-10-08T21-43-27-eval`.

#### Escape off the menu

`code-planner-no-escape` (`offer_escape=False`): the ranking unchanged, `escape` never
offered, so a threat is left to the executor inside whatever plan is in force. 100
games: **6,565, +339 [-324, +1,033]** - not distinguishable, but the highest 100-game mean
in the project and the first change since the race check with a positive one, with the
best single game (18,330) and 9 bonus lives against 2.

| 100 games | points / 1,000 f | deaths / 1,000 f | died within 300 f of a threat appearing | dots / game | cleared L1 |
|---|---|---|---|---|---|
| `code-planner-tactics` | 708 | 0.433 | 28.0% | 355 | 75% |
| `code-planner-no-escape` | **773** | 0.458 | 29.2% | 356 | 72% |

**Escape was a sink, not a shelter.** It held 11.9% of the control's decisions at 164-256
points per 1,000 frames, and taking it away raised the scoring rate 9% while the death
rate rose about 6% and survival after a threat appeared did not change (29.2% against
28.0%). Without it, under a threat the ranking's own urgency term reaches for an energizer
281 times (plans begun under threat) - none of which the control ever did - and those
deaths moved to `clear_region` (125) and `finish_level` (120). With pooled sd ~2,500,
resolving +339 needs ~400 games an arm; the scoring-rate gain is the firmer reading.
Run: `runs/2026-10-09T01-16-24-eval`.

#### Step 3, fitted: the menu is rarely exhausted, and the ranking is hard to beat

`tools/fit_plans.py` fits gradient-boosted trees (scikit-learn, via `uv run --with`, not a
project dependency) on 13,615 logged plans from every menu-logging run - all on the
race-check executor - and scores **every option on every menu**, cross-fitted by game so
no game is predicted by a model that saw it. Features: the goal's own facts plus the state
it was chosen in.

**The death model passes the bar; the points models are weak.** Death within 300 frames:
AUC 0.814, Brier 23% better than the base rate (18.3%), and calibrated - predicted against
observed by decile runs 0.2/0.0, 3.3/3.8, 10.8/12.9, 20.0/18.9, 33.9/32.4, 63.3/62.4%. Net
points over 300 frames: R² 0.25 on held-out games. Points until the life ends: R² 0.08 -
life returns are too noisy to predict well from one plan.

**Menu exhaustion is small.** On `code-planner-no-escape`'s menus, of the 505 plans
followed by a death within 300 frames, only **3%** had every option predicted at 50% risk
or more; 81% had one under 25%, 30% one under 10%. A richer menu is not the binding
constraint; the safer choice was usually on the menu already.

**Choice regret looks large and mostly is not.** By the net-points model the best option
beats the chosen one by a median 40 points (p90 308), but the "better" picks are mostly
energizers - 648 from `clear_region`, 284 from `finish_level` - which a 300-frame horizon
flatters: the pellet and any ghosts are scored at once, the pellet spent is charged later.
That is the `code-planner-endgame-energizer` policy, which lost 590 over 100 games. The
honest test is off-policy: self-normalised inverse-propensity estimates of each policy's
points until the life ends, from the 200 exploration games' logged probabilities, 95%
bootstrap over games:

| policy | points until life ends | died within 300 f | agrees with ranking |
|---|---|---|---|
| ranking | 1,108 [1,007, 1,199] | 17.3% | 100% |
| model: best net points | 1,029 [819, 1,260] | 19.5% | 27% |
| model: best life return | 1,058 [854, 1,318] | 12.4% | 22% |
| **model: safest option** | **1,293** [1,025, 1,629] | 15.1% | 26% |
| ranking, safest dot goal when >= 10 points safer | 1,140 [994, 1,281] | 18.3% | 88% |
| ranking, safest dot goal when >= 20 points safer | 1,117 [1,013, 1,215] | 16.5% | 95% |
| model: best net, no energizers | 1,108 [831, 1,441] | 21.5% | 36% |

No policy is distinguishable from the ranking; policies that disagree with it often are
judged only on the 20% of random plans, so their intervals are wide. The one lead is
**choosing the option the death model rates safest** (+185, fewer deaths). The candidate
goals did not stand out either: random `clear_half` picks returned 1,287 until the life
ended against the ranking's 1,197 when calm on the board, inside each other's intervals.

**So the step-3 verdict is "pick better", narrowly.** Exhaustion is small, the points
models are too weak or too myopic to choose by, and the death model is good enough to try
as a chooser. Step 4 is a `code-planner-safest` arm on top of `code-planner-no-escape`;
it needs the death model inside the agent, which the project cannot yet load.

#### Step 4: the learned planner moves the trade-off, not the score

**The shippable model.** `agents/death_model.py` holds the one feature definition (the
fitting tools import it) and evaluates boosted trees exported to JSON in pure Python - no
numpy, scikit-learn or pickle at play time; `tools/export_death_model.py` checks the
export against scikit-learn exactly. Held-out AUC at 300 frames: full trees 0.813, 150
depth-4 trees 0.799, 80 depth-3 0.789, logistic regression 0.741.

**The 300-frame model has the energizer blind spot too.** Re-estimated with the shippable
model, "choose the safest option" fell to 1,194 [890, 1,639] with no fewer deaths (17.6%
against 17.3%), and its picks were mostly energizers (1,618) and sweeps (1,142) of 6,100:
a pellet is safe for its window and the cost of spending it comes after. So the shipped
model predicts death within **1,200 frames** (AUC 0.658, Brier 7.5% better than the 59.5%
base rate). Its safer picks are half-quadrants and quadrants, and the off-policy
estimates were the best of the project:

| policy (1,200-frame model) | points until life ends | died within 1,200 f | agrees with ranking |
|---|---|---|---|
| ranking | 1,108 [1,007, 1,199] | 59.0% | 100% |
| safest option | 1,378 [1,025, 1,822] | 54.2% | 14% |
| **ranking unless an option is >= 10 points safer** | **1,465 [1,113, 1,891]** | **53.3%** | 67% |
| ranking unless an option is >= 20 points safer | 1,287 [1,029, 1,584] | 55.8% | 94% |

`code-planner-learned` (`death_model`, `safety_margin` 0.10): `code-planner-no-escape`
with half-quadrants and sweeps on the menu and that rule; 0.7 ms a plan for 20 goals. It
overrode the ranking on 31% of plans in play (972 of 3,430; the estimate said 33%).

100 games: **6,302, -262 [-964, +416] against `code-planner-no-escape`**, +76 [-515, +686]
against `code-planner-tactics`. It did what it was built to do - the death rate fell back
from no-escape's 0.458 to 0.435 per 1,000 frames, and level-1 clears (77%), dots per game
(371) and the median (6,250) are the best of any arm - but the scoring rate fell from 773
to 705 points per 1,000 frames, and the two cancel. The overridden plans were predicted
at 48.4% risk against 63.3% for the ranking's picks they replaced, and died within 1,200
frames 52.3% of the time - about calibrated, so the model chose what it meant to; safer
simply scored slower. The +357 off-policy estimate is the fourth small-sample lead this
session not to survive a full run.

**What steps 1-4 established.** The ranking sits on a flat optimum of a trade-off between
scoring and survival: every planner change since the race check has moved along it -
no-escape towards scoring, the learned model towards survival - and none has moved off
it. The menu is rarely the constraint (3% exhausted), and the information the planner
lacks is not about which goal is safer: the model knows that, and acting on it costs
exactly what it saves. Run: `runs/2026-10-09T13-39-25-eval`.

#### Escape off under Jev, and Jev's choices read from its menus

`jev-planner-no-escape` is `jev-planner-tactics` with `offer_escape=False`; both now log
their menus (play unchanged), and the control was rerun beside it. 100 games each,
$1.49 of Jev credit for the pair:

| 100 games | mean | cleared L1 | dots / game | points / 1,000 f | deaths / 1,000 f | plans / game |
|---|---|---|---|---|---|---|
| `jev-planner-tactics` (2026-10-07) | 5,321 | 37% | 263 | 722 | 0.511 | 34 |
| `jev-planner-tactics` (rerun) | 5,517 | 34% | 260 | 782 | 0.527 | 34 |
| `jev-planner-no-escape` | **5,644** | **50%** | **290** | 790 | 0.529 | 27 |

The rerun reproduces the original (+196 [-355, +745]). Escape off: **+127 [-426, +685]**,
not distinguishable - the same direction as under the ranking (+339) and the same
signature, more level clears and dots at an unchanged death rate. The model still trails
the arithmetic: -709 [-1,277, -120] with escape, -921 [-1,616, -266] without. As before,
the gap is survival: Jev scores as fast (782-790 points per 1,000 frames against the
ranking's 708-773) and dies faster (0.53 against 0.43-0.46).

**What Jev chooses**, from its logged menus, scored by the 1,200-frame death model:

| | `clear_region` | `escape` | `energizer` | `hunt` | `finish_level` | predicted risk of the choice |
|---|---|---|---|---|---|---|
| `jev-planner-tactics` | 37% | **28%** | 17% | 15% | **2%** | 61.3% |
| `jev-planner-no-escape` | 54% | - | **21%** | 20% | **6%** | 60.6% |
| `code-planner-no-escape` | 41% | - | 11% | 21% | **27%** | 57.8% |

Jev escapes on 28% of its plans (the ranking's escape held 12% of decisions), finishes
boards on 2-6% against the ranking's 27% - the endgame gap of 9.10, still there - and
takes twice the ranking's share of energizers. By the death model its picks run about
three points riskier than the ranking's on similar menus, and sit 6.9-7.5 points above
the safest option on offer against the ranking's 6.0. Run: `runs/2026-10-09T16-24-55-eval`.

#### Step 5: Jev given the death model's risks

`jev-planner-risk` is `jev-planner-no-escape` with each goal's predicted `death_risk` -
death within 1,200 frames, about 15 seconds, from `samples/death-model.json` - added to
its facts, and `prompts/jev-planner-risk.json`: the standard prompt plus `the_death_risk`
(what the number is, that it is learned from what happened after similar choices, and
the measured cost of always taking the safer goal) and one sentence per template showing
it. No rule is prescribed: the test is Jev's judgement. 100 games, $0.71:

| 100 games | mean | cleared L1 | points / 1,000 f | deaths / 1,000 f | goals: clear / energizer / hunt / finish | choice above the safest option |
|---|---|---|---|---|---|---|
| `jev-planner-no-escape` | 5,644 | 50% | 790 | 0.529 | 54 / 21 / 20 / 6% | 6.9 points |
| **`jev-planner-risk`** | **5,908** | 46% | **837** | 0.539 | 53 / 20 / 22 / 5% | **5.1 points** |
| `code-planner-no-escape` | 6,565 | 72% | 773 | 0.458 | 41 / 11 / 21 / 27% | 6.0 points |

**+264 [-298, +821]**, not distinguishable, and the best Jev mean measured; still -657
[-1,344, -3] against the ranking without escape. Jev used the number: its picks moved
closer to the safest option on offer (5.1 points above it, against 6.9 without the fact
and the ranking's 6.0) - but within kinds, not across them: the goal mix is unchanged,
`finish_level` still 5% against the ranking's 27%, and the death rate did not fall (0.539
against 0.529). The scoring rate rose to 837 points per 1,000 frames, the highest of any
arm, which carries the gain if it is one.

**What is left of the Jev gap.** By the death model, Jev's picks are now no riskier than
the ranking's relative to what was on offer, yet it still dies faster - 0.53-0.54 per
1,000 frames against 0.43-0.46 - so the remaining gap is not in which goal it picks by
risk. Two candidates the records name: it rarely chooses `finish_level` (5% against
27%), and its plans arrive late - a median 20 frames after the request, with ~5%
discarded as stale, where the ranking's arrive in 0 and none are discarded. Slowing Jev
to Haiku's latency once cost 1,108 points (9.8), so lag is a live suspect.
Run: `runs/2026-10-09T18-35-55-eval`.

#### The endgame rule on top: Jev level with the ranking

`jev-planner-risk-endgame` is `jev-planner-risk` with `prompts/jev-planner-risk-endgame.json`:
the risk prompt plus exactly what `jev-planner-endgame.json` adds to the standard one (the
endgame paragraph, the uneven-endgame worked choice, the sharper `finish_level` template),
derived programmatically and pinned by a test. 100 games, $0.76:

| 100 games | mean | cleared L1 | reached L3 | dots / game | points / 1,000 f | deaths / 1,000 f | `finish_level` share |
|---|---|---|---|---|---|---|---|
| `jev-planner-tactics` (rerun) | 5,517 | 34% | 0 | 260 | 782 | 0.527 | 2% |
| `jev-planner-no-escape` | 5,644 | 50% | 3 | 290 | 790 | 0.529 | 6% |
| `jev-planner-risk` | 5,908 | 46% | 2 | 285 | 837 | 0.539 | 5% |
| **`jev-planner-risk-endgame`** | **6,034** | **57%** | **7** | **304** | 823 | **0.517** | **23%** |
| `code-planner-no-escape` | 6,565 | 72% | 11 | 356 | 773 | 0.458 | 27% |

+126 [-504, +755] over `jev-planner-risk`; across the three changes - escape off, the
risk fact, the endgame rule - **+517 [-96, +1,150]** over a same-day `jev-planner-tactics`.
Each step was positive and none was distinguishable alone. Against the ranking it is now
**-531 [-1,269, +161] without escape and -192 [-810, +452] with it**: for the first time
since the race check went in, the model is not distinguishably behind the arithmetic.

The endgame rule did here what it could not alone (9.10): `finish_level` rose from 5% of
plans to 23%, near the ranking's 27%, level-1 clears from 46% to 57%, and seven games
reached level 3. Without it, the extra endgames had been spent on escapes and risky
picks; with those gone, finishing boards paid. The death rate fell to 0.517 - the first
Jev change to lower it - but it is still above the ranking's 0.458, and the plans still
arrive a median 20 frames late. Run: `runs/2026-10-09T19-51-03-eval`.

### 9.12 `code-pattern`: the level-1 pattern, from video (plan)

None of the agents found what human players have used since 1980: Pac-Man's ghosts are
deterministic given Pac-Man's movements, and the frightened-mode random turns restart
identically at each level, so **the same path at the same timing reproduces the same game**.
A level can be cleared from a memorised sequence of turns. Pac-Man's speed depends only on
the frame and whether he is eating, so the same path brings the same timing; what has to
be reproduced is the ordered list of turns at junctions, each taken at the same moment.

**The source** (`https://www.youtube.com/watch?v=9nDj1tgiGhM`, downloaded for analysis to
the scratchpad, not the repo): the arcade game inside a modern Namco compilation, captured
at 640x480 and 30 fps (one video frame per two game frames), playfield ~330x470 px, about
12x13 px a tile, static and clean. It holds **two independent, deathless level-1 clears of
the same pattern** - run 1 from ~11 s to 66 s (cleared at 3,300), run 2 from ~78 s to 120 s
(3,500) - each quit just after level 2 begins. Two runs let the pattern be extracted from
one and checked against the other. Namco's and Midway's ghost logic is the `puckman`
logic, so it should transfer.

**Step 0 - check the harness (reading only).** (1) The ROM's difficulty DIP must be Normal:
Hard changes the ghost speed tables. (2) How turns are applied: players pre-turn - push the
stick before the corner so Pac-Man cuts it at the earliest frame - while our agents are
asked at each decision tile; if that turns later than a pre-turned corner, every turn
loses frames and the ghosts drift. (3) Frame conversion: our counter runs ~1.32x the
arcade's (`ghost_model.FRAME_SCALE`). (4) Lockstep, which pauses the emulator per
decision, for frame-exact development.

**Pre-turning, measured from the previous runs (Step 0, item 2).** Agents are asked on
the first frame Pac-Man is on a decision tile - junctions *and* corners, which
`is_decision_point` includes - 3-4 pixels before its centre (within-tile offset 0 or 7
in the direction of travel for 89% of decisions, one pixel later for most of the rest),
and only 0.6% of decisions come from the blocked-heading fallback. So no agent runs into
corners. But the per-frame traces (`runs/pixel-traces`, 20 realtime games of
`code-planner-tactics`, 2,792 turns) show the cornering is partial:

| frames moving diagonally through a turn | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| turns | 334 (12%) | 1,644 (59%) | 668 (24%) | 136 (5%) | 10 |

Mean 1.2 diagonal frames where a direction already held on entry gets about 4: the
decision lands a frame after tile entry and uses up most of the window. Ghosts cannot
corner, so this is the one place Pac-Man is strictly faster than a pursuer, and about two
of every three pixels of it are being left unused - roughly 0.25-0.3 tiles a turn. In the
100 games of `code-planner-no-escape`, 821 of 8,128 lost-race flags (10%) were lost by
no more than 0.25 tile per turn on the committed run, and 31 of the 250 fatal moves taken
against a lost race (12%) were lost by that little; 9.5% of decisions had every option
flagged. Corners alone are 7,380 of 24,284 decisions (30%), and a corner's exit is known
as soon as the previous decision is made, so holding it early is always right. A
`code-planner-preturn` arm - hold the next corner's exit as soon as Pac-Man leaves the
current decision tile, and later the next junction's choice a few tiles early,
re-checked on arrival - is the executor change this measures, and `code-pattern` needs
the same mechanism.

**`code-planner-preturn`, built and run at ten games.** `agents/preturn.py` wraps
`code-planner-no-escape`: asked every frame, it consults the inner agent exactly when the
decision-point runner would (arrival on a decision tile, or a blocked heading), and once
Pac-Man has left the tile it decided on, holds the next corner's exit. The first version
had a bug that mattered: `GameView.heading` is the *held input*, so after the early hold
the view reported the corner's exit - a wall in the corridor - as the heading. The
blocked-heading trigger then asked the inner agent on every corridor frame (868
corridor decisions in ten games, each overriding the hold), and at the corner the inner
agent excluded the wrong reversal from its legal moves; ten games averaged 1,387 at 1.21
deaths per 1,000 frames. The fix uses the direction of travel while a hold is in force,
for the wrapper's trigger and in the view it hands the inner agent (15 corridor
decisions in the next ten games). Per-frame traces, three games each version, split by the
tile type of the turn:

| | corners: mean diagonal frames | not cut | junctions: mean diagonal frames | not cut |
|---|---|---|---|---|
| `code-planner-tactics` (20 games) | 1.36 | 9% | 1.13 | 14% |
| `code-planner-preturn`, fixed (3 games) | **2.19** | **0%** | 0.85 | 25% |

Corners work as designed. Junctions are untouched by the hold, and their decisions land as
early as before (98% within two pixels of tile entry, 5 ms median), so the junction figure
is three games of noise or something not yet found. Ten games, seeds 1337-1346: **4,317**
(1,580-6,340), 0.642 deaths and 618 points per 1,000 frames, against `code-planner-no-escape`'s
7,450 on the same seeds - its best ten; its 100-game rates are 0.458 and 773. Thirty
deaths put a 95% range of about 0.41-0.87 on the death rate, so ten games do not settle
it; the scoring rate is the worrying number. *Reading these records:* a decision record's
`heading_in` and `legal` come from the play loop's view, i.e. the held input, so for the
inner agent's decision at a corner after an early hold they show the exit as the heading
and a spurious second legal move. The play itself used the corrected view. Runs:
`runs/2026-10-09T21-56-43-eval` (bug), `runs/2026-10-09T22-13-56-eval` (fixed);
traces in `runs/pixel-traces-preturn`.

**100 games: no gain.** `code-planner-preturn` 6,141, -424 [-1,132, +263] against
`code-planner-no-escape` and -85 [-679, +529] against `code-planner-tactics`. It held a
corner's exit early 66 times a game, and the death rate rose rather than fell - 0.524
deaths per 1,000 frames against 0.458 (about 300 deaths each, so roughly two standard
errors) - with fewer dots (317 against 356) and fewer games to level 3 (4 against 11), at
a similar scoring rate (751 against 773) and the same level-1 clears (73% against 72%).
Cutting corners fully did not buy survival. Two readings the records cannot yet separate:
the corner gain is real but small next to the race check's one-tile margin and is offset
elsewhere - the three-game traces had junction turns cut less (0.85 diagonal frames
against 1.13), which the hold does not touch and the decision timing does not explain - or
arriving earlier at corners changes where Pac-Man meets the ghosts in ways the router's
tile-based race does not model. Parked as a tactic and kept out of the canonical table;
`code-pattern` still needs early held turns to reproduce a pattern's timing, at
junctions as well as corners.
Run: `runs/2026-10-09T23-44-26-eval`.

**Step A - extract the pattern (offline tool, run once).** Calibrate video pixels to tiles
by fitting the walls to `maze.py`'s layout for each run (mirrored raw columns included);
track Pac-Man (yellow), each ghost by colour (and frightened), dots and score, every frame;
derive the ordered tile path, each turn as (junction, new direction, game frame), any
deliberate stops against a wall, and whether each corner was cut; cross-check run 1
against run 2; record checkpoints - ghost tiles, score and dots left every few seconds.
Output `samples/pattern-level1.json`; the video and frames stay out of the repo.

**Step B - the agent.** A *follower* plays the turn list on level 1, life 1, holding each
next direction as early as is safe (after the last junction where it would be a wrong
turn), so decision latency does not shift the turn. A *monitor* compares the live game with
the checkpoints and stops following if Pac-Man is off time, a ghost is off its tile, or the
race check flags the next pattern move. A *fallback* - `code-planner-no-escape` - plays
from the first divergence, a death, or level 2 on, so the worst case should be the best
agent so far. Logged: how far each game got into the pattern, and why it stopped.

**Step C - test (free).** Three lockstep games as a functional check (does it reproduce
the video and clear level 1 without a death?), ten at human speed (does it survive our
timing jitter?), then 100 against `code-planner-no-escape` on level-1 clears (72% now),
life-1 deaths before the clear, and score.

**Risks.** Turn timing at human speed is the main one: this harness's games differ only
because latency wobbles by a frame or two, which is exactly what breaks a pattern; early
held inputs should neutralise it, and step C tests it. The 30 fps capture fixes a turn's
frame only to about two game frames. A version or DIP mismatch shows at the first
checkpoint. The pattern covers level 1; the video stops there.

#### Steps A-B built: the route, the follower, and the lockstep check

The extraction, re-run on the fixed maze, gives two clean level-1 clears without a death
(video runs 1 and 2, 3,300 and 3,500 points; a third run is the start of level 2). The two
agree on 81% of their turns; they differ in three places (the lower right, and the two
top corners) where the player took other ways round, so they are two patterns, not one
with noise, and each must be replayed whole. Run 1 is the route:
`tools/build_pattern_route.py` drops the start flicker (Pac-Man straddles two tiles) and
fills one tile the tracker skipped, giving `samples/pattern-level1.json` - 358 tiles,
every dot and energizer on it, three mid-corridor reversals kept. The pauses in the
video are eaten ghosts' scores, when the game freezes everyone, so nothing in the route
has to wait.

`code-pattern` (`agents/pattern.py`) is asked every frame. It keeps an index into the
route and holds the move the route makes at the *next* decision tile as soon as Pac-Man
is past the last one - a wall until the corner, then the turn on the first frame
geometry allows - and a reversal on arrival at its tile. It stops following for the
game when Pac-Man is on a tile the route does not go to next, on a lost life, on level
2, or at the route's end; `code-planner-no-escape` plays from there, asked only when the
decision-point runner would ask it, with the view's heading replaced by the direction of
travel until it has decided (the `preturn` lesson). `code-pattern-lockstep` is the same
agent with emulation paused for each reply.

**Three lockstep games** (a functional check; lockstep is deterministic, so they are one
game three times): the route ran to its end - all 358 tiles, no death - and level 1 was
cleared at 3,100 (the video's clear was at 3,300: one fewer ghost or fruit, so the
replay is close to the video's game but not identical). The replay's arrival at each
decision tile tracks the video at 1.92 game frames per video frame (60 against 30 fps)
with a residual sd of 27 game frames (max 51), so the route survives timing that drifts
by up to about a second. The fallback then lost all three lives on level 2. Run:
`runs/2026-10-10T15-27-03-eval`.

**Ten games at human speed** (seeds 1337-1346): the route ran to its end in all ten - no
game left it, none lost a life on it - and every game cleared level 1 with all three
lives, at 2,900 (eight games) or 3,100 (two). Realtime latency jitter did not knock
Pac-Man off the route once; the level-1 score varies by one 200-point ghost, so the
ghosts' paths differ a little from game to game, and the route survives them. Against
`code-planner-no-escape`'s 72% level-1 clears (and its lives lost before them), this is
the first agent that has cleared level 1 every time. The games: mean 8,795 (6,460-14,040),
seven reached level 3 and one level 4 - everything after level 1 is the fallback's.
Ten games do not settle the score; `code-planner-no-escape`'s run on the fixed maze
averaged 6,156 on the same seeds (and 7,450 on them before the fix), so seed sets this
small swing by more than the gap. Run: `runs/2026-10-10T15-51-07-eval`.

#### `code-pattern-mid-fruit`: the mid-fruit pattern on levels 2-4

The cherry route is level 1's pattern. The "mid-fruit" pattern is the one players use on
the strawberry and both orange levels (2-4), where ghost speeds are the same and only
the frightened time shortens (5, 4, 3 seconds). A second video
(https://www.youtube.com/watch?v=qDZryA_jGtw, the same capture setup, started at stage 2)
gives one clear of each, without a death: levels 2, 3 and 4 at 5,100, 9,400 and 16,100. The
three agree on 73-85% of their tiles; the player varied the route by level. The extraction
needed three edits, each checked against the frames: level 3's run ends with a jump to a
ghost (cut), level 4's tracker missed a one-tile reversal to (6,27) (its dot goes dark
at frame 4,863), and each run's last dot or two is eaten as the clear hides Pac-Man
(reached nearest-first). `build_pattern_route.py` gained `--cut`, `--detour`, the
end-walk, `--level` and `--source` for these; the cherry route rebuilds unchanged.

`PatternAgent` now holds a route per level and starts each from the level's start: a
death ends the route for that level, and the next level that has one starts it afresh,
as a new level restarts the ghosts. In lockstep, levels 2 and 3 replay to their routes'
ends with no death. Level 4's own route does not: the replay matches the video point for
point - 1,380 points on the level by the corridor under the house, fruit included - but
Clyde is not where the video has him, and catches Pac-Man there, 131 tiles in (level 2's
route dies at the same tile). The cause is not found: no energizer has been eaten by
then, so frightened time and its random turns cannot be it. Level 3's route on level 4
runs to tile 377 of 387 before Blinky catches him on the final stretch; handing over to
the fallback at tile 366 or at 372 finished the level both times, so level 4 plays level
3's route to tile 372.

**Three lockstep games** (one deterministic game, a functional check): routes ran out on
levels 1-4 with no death, and the first life lasted into level 5; 27,070, level 7. Run:
`runs/2026-10-10T18-22-42-eval`.

#### `code-pattern-apple`: the apple pattern from level 5 on

The apple pattern is meant to take a player from level 5 to the end of level 16 (and
through 18); from level 5 the ghosts' speeds no longer change, only the frightened time
(2, 5, 2, 2, 1, 5, 2, 1, 1, 3, 1, 1 seconds on levels 5-16). Its video
(https://www.youtube.com/watch?v=EZwYP3uKmSw, started at stage 5) clears levels 5 and 6
with it; a third run, level 7, stops at a pause menu. The two clears agree on 89% of their
tiles, differing at four places. Both runs' trackers missed the same one-tile reversal
into (5,6) - Pac-Man sits on (4,6) for two tiles' time and turns back - which `--detour`
restores; run 1's first tile was an energizer's blink (`--start 1`).

The agent is `code-pattern-mid-fruit` plus an apple route on every level from 5, chosen
from one deterministic lockstep game per version:

| levels 5+ | final | level | route ran out on |
|---|---|---|---|
| run 1 (level 5), whole | 31,150 | 8 | none: dies at tile 320 on every level |
| run 2 (level 6), whole | 53,840 | 11 | 5, 6, 10; dies at 422 on 7, 8, 11 |
| run 2 with run 1's ending | 53,440 | 11 | 5, 6, 10; dies at 419 on 7, 8, 11 |
| **run 2 to tile 410, then the fallback** | **75,080** | **13** | **5-8, 10, 11**; dies at 343 on 9, 12, 13 |
| the same with run 1's turn round the top | 37,880 | 9 | 5, 6 |
| the same, handing over at 330 on 1-second levels | 75,080 | 13 | all; the fallback then dies at (6,6) |

Run 2 to tile 410 is the route (`samples/pattern-apple.json`, cut by `APPLE_CUT`). Its
failures are on levels 9, 12 and 13 - the three 1-second levels reached - each at tile
343, Pinky at (12,6), where the two runs part at the top of the board; handing over
before it did not save the life, so the simpler rule stands. **Three lockstep games**
(one deterministic game; a functional check): 75,080 on level 13, the cherry and
mid-fruit routes unchanged on levels 1-4 and the apple route to its hand-over on
levels 5-8, 10 and 11. Run: `runs/2026-10-10T19-46-23-eval`. `code-pattern-mid-fruit`'s
lockstep game ended at 27,070 on level 7.

#### `code-pattern-apple` at human speed: 100 games, and where the routes break

`code-pattern-apple` was run for 100 games at human speed on the canonical seeds
(1337-1436), with no errors:

| agent | n | mean | 95% CI | median | sd | best | cleared L1 | reached L3 | reached L5 | bonus |
|---|---|---|---|---|---|---|---|---|---|---|
| `code-pattern-apple` | 100 | **18,293** | 15,580-21,332 | **13,425** | 14,746 | **90,390** (level 14) | **100%** | **89** | **25** | **67** |
| `code-planner-no-escape` (fixed maze) | 100 | 6,542 | | 6,305 | 2,785 | 15,680 | 73% | 11 | 0 | 9 |

`code-pattern-apple` - `code-planner-no-escape`: **+11,751 [+8,980, +14,860]**,
distinguishable; the pattern agent scores higher on 92 of the 100 seeds. The games end
on level 2 (11), 3 (29), 4 (35), 5 (5), 6 (2), 8 (3), 9 (10), 10 (2), 11, 12 and 14 (one
each). The spread is bimodal: a game that reaches the apple levels scores 20,000-90,000,
and one that does not scores 6,000-15,000, so the sd is five times no-escape's.

Each level's route, from `agent_stats.pattern_levels` (the route is begun on every
level the game reaches with lives in hand):

| level | route ran to its end | where it stopped otherwise |
|---|---|---|
| 1 (cherry) | **100 / 100** | - |
| 2 (strawberry) | 32 / 100 | died at tile 268 (44), 259 (19), 336 (4), 339 (1) |
| 3 (orange) | 17 / 89 | died at tile **129** (45), 253 and 258 (1 each); left the route at (14,24), at tiles 372-379 on its last stretch (19) or 258-272 (6), and the fallback played on |
| 4 (orange) | 17 / 60 | died at tile **129** (33), 305 (4), others (6) |
| 5 and on (apple) | **101 / 108** | died at tile 381 on level 9 (5), 357-358 on levels 12-13 (2) |

**The routes that work in lockstep work at human speed only at the cherry and apple
levels.** Levels 2-4 lose a life on the route in 68%, 53% and 72% of the games that
start it, and at the same few tiles: 268 or 259 on level 2, and 129 on both orange
levels (level 4 plays level 3's route, so it is the same place). Those are the tiles at
which the lagged lockstep twins (`code-pattern-apple-lag0`/`-lag1`, below) die
deterministically, so the losses are the realtime timing - the agent sees every
second frame and its input lands two frames late - meeting a ghost that the lockstep
replay passes by a frame or two, not latency jitter. The apple route survives that
timing 94% of the time; the games that reach it end in the fallback, after the route's
hand-over at tile 410, or at tile 381 on the 1-second level 9. Twenty-five games reach
level 5; if levels 2-4 held as level 1 does, nearly all would. Run:
`runs/2026-10-10T21-54-57-eval`.

**Dots per game** are not comparable with the planners' column as recorded: the pattern
agent's per-frame records carry `dots_eaten` as 0, so its count (about 1,025 a game, 240
on every level 1) comes from the score's change frame to frame, and the fallback's own
decisions from their `dots_eaten`.

**The lagged lockstep twins and the lead option** (built for this diagnosis):
`agents/lag.py`'s `LagAgent` gives a lockstep game the realtime timing - the inner agent
is asked on alternate frames and its answer sent a frame late - and `phase` picks which
frames it sees. `code-pattern-apple-lag0` and `-lag1` reproduce the human-speed
failures in one deterministic game each: lag1 dies at tiles 259 (level 2) and 129
(level 3), 8,170; lag0 runs levels 1-3 out and dies at 306 on level 4, 90,520 on level 14.
The first frame at which a lagged replay's moves differ from lockstep's is the route's
first reversal (tile 42/43). `code-pattern-timed` adds a lead to the follower: it
predicts the pixel Pac-Man will be on when the input lands (from his speed over the last
seen frames, less a margin) and holds the next tile's move if that pixel is on the next
tile. Under both phases it did worse (lag1 8,970, dying at 268 and 129; lag0 40,480,
dying on level 3 and level 9), so it is kept as an option and not used. With the input
landing on alternate frames only, lockstep's frame-exact turns cannot be matched by
holding earlier or later; the remaining lever is a bridge that answers within the same
frame, or per-spot timing fixes tested in the lag twins.

#### The maze was wrong under the ghost house, and fixing it changed nothing measurable

Extracting the video's path (step A) turned up a maze bug. The frozen grid in `maze.py`
had been captured from a playfield dump taken while "READY!" was on screen, and the
banner's letters sit on row 18, columns 11-16 - the corridor directly under the ghost
house. Those six tiles were therefore wall to every agent that reads the maze: 294
walkable tiles instead of 300, two dead-end alcoves that do not exist, and 66 decision
points instead of 64. Pac-Man in the video uses that corridor; none of our agents ever
did. The fix opens the six tiles, and the play loop's maze check now waits until
`verify_after` (450) frames into play, past the banner, before comparing the live
playfield with the grid; tests pin both (a dump with the banner must fail the check).

Both leading code agents were rerun on the fixed maze, 100 games each, the same seeds
(rates are from each game's recorded frames, computed the same way for both runs):

| agent | maze | mean | median | sd | best | cleared L1 | reached L3 | dots/game | bonus | deaths / 1,000 frames | points / 1,000 frames |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `code-planner-no-escape` | old | 6,565 | 6,145 | 2,767 | 18,330 | 72% | 11 | 356 | 9 | 0.434 | 922 |
| `code-planner-no-escape` | fixed | 6,542 | 6,305 | 2,785 | 15,680 | 73% | 11 | 365 | 9 | 0.434 | 919 |
| `code-planner-tactics` | old | 6,226 | 6,170 | 2,205 | 12,920 | 75% | 12 | 355 | 2 | 0.412 | 850 |
| `code-planner-tactics` | fixed | 6,108 | 6,020 | 2,514 | 15,830 | 70% | 9 | 340 | 5 | 0.436 | 873 |

Fixed minus old: no-escape -23 [-788, +744], tactics -119 [-754, +541]. On the fixed
maze no-escape leads tactics by +435 [-280, +1,170] (it led by +339 on the old one).
The agents do use the corridor now - 90 entries in 55 of no-escape's games and 108 in 60
of tactics', against 2 and 0 before - but it did not move score, survival or scoring
rate. So the old canonical rows stand as measured on a maze six tiles short, and the
fix does not reorder them; rows for agents not rerun are left as they were. Runs:
`runs/2026-10-10T12-06-38-eval` (fixed), against `runs/2026-10-09T01-16-24-eval` and
`runs/2026-10-07T15-13-46-eval`.

### 9.3 `llm-st` — short-term memory: the checkpointer

Add `MongoDBSaver` against a local instance and give each game its own thread:

```python
from langgraph.checkpoint.mongodb import MongoDBSaver

with MongoDBSaver.from_conn_string("mongodb://localhost:27017", db_name="pacman") as cp:
    agent = create_agent(model, tools=[], checkpointer=cp, prompt=SYSTEM)
    # one thread per game, so "this game so far" is the thread
    cfg = {"configurable": {"thread_id": f"{run_id}:{seed}"}}
```

**`thread_id` is the game.** That is the whole of short-term memory: LangGraph persists
the message list per thread and replays it on the next call, so the model sees every
decision it has already made this game without this project storing or retrieving
anything. The checkpointer owns its collection layout — there is no schema here to
design, which is what the earlier draft of this section got wrong.

This runs on **plain MongoDB Community**: it is ordinary document persistence, no
search or vector index involved. `mongod` and `mongosh` are already installed.

The `game_NNN.jsonl` records (§12) stay as they are — the eval artefact of scores,
deaths and retroactive outcomes, which serves a different purpose from the agent's own
memory.

### 9.4 `llm-st-lt` — long-term memory: the store

Add `MongoDBStore`, which is cross-thread by design, so earlier games are reachable:

```python
from langgraph.store.mongodb import MongoDBStore

with MongoDBStore.from_conn_string(
    "mongodb://localhost:27017", db_name="pacman",
    index_config={"embed": embeddings, "dims": 768},   # only if semantic recall
) as store:
    agent = create_agent(model, tools=[...], checkpointer=cp, store=store)
```

Namespaces are the design decision here — probably `(agent, model)` so a rung's memory
is not polluted by a different model's, and keys that make a *situation* retrievable:
tile, heading, and a bucketed ghost configuration. Writing is a tool call the model
makes, or a node that writes after each life.

**One deployment catch worth knowing before starting.** Semantic retrieval from the
store needs a vector index, and `$vectorSearch` is not part of MongoDB Community's
`mongod`. Two ways round it:

- Run `mongodb/mongodb-atlas-local` in Docker instead — `mongod` plus `mongot` as a
  single-node replica set, which is the supported local way to get Search and Vector
  Search. Development only, not production, which is exactly our case.
- Or skip embeddings: the store works without `index_config`, retrieving by namespace
  and key rather than by similarity. Enough to answer "what happened last time at this
  tile", which may be the whole of what we want.

Starting without embeddings is the cheaper experiment and avoids an embedding call on
top of an already slow decision. Switching the container later is a connection string.
Settled when we get to this rung, not now.

The §9.4.1 hypothesis applies here too, and harder: long-term memory is expected to
help and then bloat, with the turn arriving sooner because the store accumulates across
*every* game rather than resetting each one. So the same instrumentation applies, and
how much the store is allowed to return per decision is the knob that moves the curve.

### 9.4.1 The hypothesis: memory helps until it hinders

**The thread growing without bound is the subject of the study, not a defect in it.**
The expectation is an inverted U: the checkpointer helps, then the thread bloats, the
model has more and more to weigh, responses slow, and somewhere past that the memory
starts costing more than it gives. Long-term memory is expected to do the same thing
later. The point of the exercise is to find where each curve turns — so `llm-st` runs
with an **unbounded thread and no trimming**, and is allowed to degrade. Trimming it up
front would delete the measurement.

Nothing here is a custom memory system. The stock constructs are the apparatus.

**What a decision costs the thread.** Measured by serialising a real `GameView`: 171
tokens without the dot set, 715 with it (240-odd `[x, y]` pairs). The reply is ~10. So
each decision adds **~180 tokens** and **2 messages** to the thread:

| | median game (112 decisions) | long game (190) |
|---|---|---|
| messages in the thread at the end | ~225 | ~380 |
| thread size at the end | ~20k tokens | ~34k tokens |

Dots are the first thing that cannot go in: at 725 tokens per turn a median game's
thread reaches ~81k. They have to become something compact — distance to the nearest
dot, or a count per region — which is a prompt-design decision, not a memory one.

#### Where the ceiling is, and why it has to be pinned

The curve does not end in gentle degradation. It ends at the context window, and
Ollama's is **VRAM-dependent by default**: `ollama serve --help` on 0.32.15 gives
`OLLAMA_CONTEXT_LENGTH` as "default: 4k/32k/256k based on VRAM". The models themselves
advertise far more — `qwen3-coder:30b` 262,144 and `gpt-oss:120b` 131,072 — so the
runtime default, not the model, is what binds.

At ~180 tokens per decision that default decides the whole experiment:

| context window | thread fills after | relative to a game |
|---|---|---|
| 4k | ~22 decisions | a fifth of a median game |
| 32k | ~180 decisions | most of a long game |
| 256k | never | no ceiling reached in one game |

Two things follow, and both are validity threats rather than tuning notes:

- **Pin `num_ctx` explicitly and record it per run.** Left at the default, the same
  agent could get 4k on one run and 32k on another depending on what else is loaded on
  the GPU. "Where memory stops helping" is partly a function of the window, so an
  unrecorded, machine-dependent window makes the curve meaningless.
- **Overflow is silent.** The runtime drops the oldest tokens rather than failing, so
  hitting the ceiling looks exactly like "memory stopped helping" when what actually
  happened is that the agent silently became a trimmed agent. This project has been
  bitten twice by predicates that were wrong rather than noisy (§5.4 in DESIGN.md, and
  the Rack Test DIP), so the overflow point must be *observed*, not inferred.

#### Instrumenting the turn

A per-game mean score cannot show an inverted U — the curve lives *inside* a game, so
the unit of analysis is the decision. Per decision, record alongside what §12 already
captures:

- `thread_messages` and `thread_tokens` before the call
- `latency_s` — already recorded
- `context_window` and `truncated` (thread tokens exceeded the window)
- and the retroactive outcome §12 already attaches: dots eaten, score delta, whether
  this decision led to a death

Then the question "does memory help" becomes a plot rather than an argument: outcome
quality and latency against thread size, pooled across games. If the theory holds there
is a rise, a plateau and a fall, and the fall begins at a thread size we can name.

A caveat on predicted latency: the thread is replayed every turn, but a stable prefix
is largely a KV-cache hit, so per-call cost grows with context length rather than
re-paying for the whole thread. Latency will grow; whether it grows gently or sharply
is a measurement, and an earlier draft of this section overstated it as a flat
multiple.

#### What happens after the turn

Pruning is the response to the finding, not a precaution taken before it — and it is
still stock: `trim_messages` in a `pre_model_hook`, or a summarisation node folding
completed lives into a precis. That makes a natural fourth rung, `llm-st-pruned`, whose
only job is to test whether pruning restores the benefit the bloat took away. Worth
building only once `llm-st` has actually been seen to turn, with the cap set from the
measured turning point rather than guessed.

### 9.5 How many calls a game costs, and when that starts to bite

Counted from the records of 14 decision-point games: **69 to 189 calls per game,
median ~112**. The spread is not noise — it tracks survival. The 189-decision game
scored 5,470; the 69-decision game scored 2,370. **A better agent is a more expensive
agent**, so these figures are a floor for a rung that works.

That count is what turns a per-decision latency into a cost, and §9.2 has the measured
latencies. Note that **wall clock is no longer the interesting column**: the ladder runs
at human speed, so a game costs ~86 s regardless of the agent, and the thinking time is
spent *inside* that budget rather than added to it. What latency buys is missed turns,
not a longer run.

| per-decision latency | thinking per game (~112) | frames lost per decision | what that is |
|---|---|---|---|
| 0.4 ms | 0.05 s | 0 | the hand-written policies |
| **0.13 s** | **~15 s** | **~8** | **`qwen3-coder:30b`, no thinking** |
| 0.77 s | ~86 s | 46 | `gpt-oss:120b`, reasoning low |
| 12 s | ~22 min | 720 | a 30B with thinking on |
| 78 s | ~2.4 h | 4,680 | `gpt-oss:120b`, reasoning high |

A game only takes materially longer than ~86 s once the thinking time exceeds it, which
happens from the `gpt-oss low` row down.

A hand-written game takes four seconds because of its ~5,000 frames of bridge round
trips, not because of its thinking, so anything above a second or so a call makes the
emulator a rounding error and the model the whole cost.

**Both play and measurement degrade in the slow rows**, because the ladder now runs in
real time (§9.2): the frames in that table are frames Pac-Man travels without new
instructions, not just wall clock spent waiting. Only the top two rows are playable at
all. And the old parallelism argument is weaker than it was — the hand-written ladder
managed 1,320 games in six minutes unthrottled across twelve workers, but throttled
games cannot be compressed that way and twelve LLM workers all queue behind one GPU,
which inflates per-decision latency exactly where it hurts.

Levers, roughly in order of how much they buy:

- **Thinking, by far.** Turning reasoning off is worth roughly 100× to 600× (§9.2) —
  more than every other lever here combined, and it cost nothing in answer quality on
  the states tried.
- **The size of the state payload.** The system prompt is cached and free; the ~170-token
  state message is re-evaluated every call and is most of the 121 ms. This is the first
  lever to pull on `llm-stateless`, and the only one that attacks missed turns directly.
- **Model size.** A 30B against a 120B is minutes against hours for one eval.
- **Prompt length.** The memory rungs are structurally slower than the stateless one
  and get slower as a game goes on, so a fair comparison has to report latency
  alongside score — and per §9.4.1 that growth is the thing being measured, so it is
  not a lever to pull on `llm-st` itself.
- **Fewer decisions.** The trigger could be sparser still — only junctions with three
  or more exits, or only when a ghost is within N tiles, falling back to `ghost-aware`
  elsewhere. That makes the LLM a consultant on hard decisions rather than the driver,
  which is a different experiment and possibly a better one.
- **Caching.** Discretise the situation — tile, heading, legal moves, ghost distances
  bucketed, frightened — and reuse the answer. There are only 66 decision tiles, so
  the hit rate may be high. It also makes the policy more deterministic, which helps
  the eval.
- **A deadline with a fallback.** `--decide-timeout` plus `OnFailure.RANDOM_LEGAL`
  already exist; a better fallback is `ghost-aware`'s choice, which turns a slow model
  into a *degraded* agent rather than a stalled one.

### 9.6 One finding that makes this easier than it looks

`ghost-aware` scores **worse** when asked every frame than when asked at junctions —
+691 points for the sparse trigger (§7). Asked 60 times a second it dithers, changing
its mind faster than Pac-Man can act.

A local model physically cannot be asked 60 times a second. That constraint was
looking like the main handicap of an LLM policy, and the measurement says the sparse
cadence it forces is the *better* one. The LLM rungs start at the cadence the
hand-written policies had to be corrected back to.

Worth being careful about how far that consolation stretches, now that the ladder runs
in real time (§9.2). It says a *lower decision rate* is not a handicap. It says nothing
about *latency within* a decision, which is a straight cost: at 50 ms Pac-Man slips a
third of a tile, and the dithering finding does not buy that back. Being asked less often
is free; being slow to answer is not.

### 9.7 What would make these rungs worth keeping

Each should be judged against the rung below it and against `ghost-aware` at 4,316,
over at least 114 games, reporting latency as well as score:

- `llm-stateless` beating `dot-seeker` (3,401) would show a model can play at all
  from a symbolic view.
- `llm-stateless` beating `ghost-aware` (4,316) would be the real result.
- `llm-st` beating `llm-stateless` would show memory helps within a game.
- `llm-st-lt` beating `llm-st` would show cross-game memory helps.

But a mean score is the wrong instrument for the memory rungs, because §9.4.1 predicts
they are **not monotone**. A rung whose score is merely equal to the one below it may
be rising and then falling, and the mean hides both halves. The result that matters for
`llm-st` and `llm-st-lt` is therefore not a score but **a turning point**: the thread
size, or store volume, past which more memory makes play worse. A clean inverted U is a
finding whether or not the rung wins on average.

Two possibilities worth writing down before measuring. **The stateless rung may win
outright** — Pac-Man is close to fully observable, so the current frame may contain
everything a good decision needs. And **the curve may never turn within a game**,
because at 256k context a median game's 20k-token thread never gets near the ceiling;
if so, the turn has to be provoked — a smaller `num_ctx`, or longer games from a better
agent — and that provocation is part of the experiment rather than a workaround.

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
indefinitely. Under the lockstep mechanisms a hang stalls the run silently rather than
noisily; under `realtime` (now the default, §9.2) it is louder but worse — the game
carries on without instructions until `--decide-timeout` fires, so Pac-Man keeps running
in his last direction into whatever is waiting for him.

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
