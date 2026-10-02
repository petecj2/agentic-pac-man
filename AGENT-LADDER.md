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
| `mode` | Game state: attract / ready / playing / dying / game over | ❌ step 6 |
| `ghosts` | Ghost positions and chase/scatter/frightened modes | ❌ Phase 2 |

```bash
uv run pacman-agent agents    # the live version of this table
```

`AVAILABLE` and `BLOCKED_BY` in `agents/base.py` are the source of truth; flipping a
capability on is how a build step unlocks the policies waiting for it.

---

## 2. The protocol

```python
class Agent(Protocol):
    name: str
    def decide(self, view: GameView) -> Direction | None: ...
```

`decide` is called **every frame** and returns the direction to hold, or `None` to
leave the current one alone.

Returning `None` is how a policy sets its own cadence. The tier-0 walk re-rolls every
10 frames; the tier-1 policy answers only at decision points. Putting cadence in the
policy rather than the play loop is what lets agents with completely different rhythms
share one loop.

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
| `dots`, `energizers`, `dots_left` | remaining, or `None` if not sampled this frame |
| `raw` | escape hatch for anything not decoded yet |

`legal_moves` excludes a straight reversal, because reversing undoes the previous
decision and leaves a policy oscillating — unless reversing is the only way out, which
happens in the two dead ends, where refusing it would wedge Pac-Man against a wall.

---

## 3. The ladder

```
agent                tier  status        requires
random-walk           0    ready         nothing
random-intersection   1    ready         maze, position
dot-seeker            2    unavailable   dots, maze, position
ghost-aware           3    unavailable   dots, ghosts, maze, position
llm                   4    unavailable   dots, ghosts, maze, mode, position, score
```

Planned policies are registered too, with `planned=True` and no factory, so the
intended ladder is visible in `pacman-agent agents` rather than living only in a
design document — and each build step has a concrete definition of done.

### Results

Four seeds, 8000 frames each, `--max-frames 8000`:

| | tier 0 `random-walk` | tier 1 `random-intersection` |
|---|---|---|
| Sees | nothing | the maze |
| Decides | every 10 frames | on arrival at a junction/corner/dead end, and whenever its heading is blocked |
| Decisions per run | ~720 | ~185 |
| Scores | 570, 860, 710 | 1530, 2080, 1670, 2490 |
| **Mean** | **~713** | **~1940** |

Tier 1 makes a quarter as many decisions and scores 2.7× as much, which is the point:
its decisions are choices between real options.

---

## 4. Tier 0 — `random-walk`

Uniform random direction, re-rolled every 10 frames, avoiding immediate reversals.
**Sees nothing at all** — no walls, dots or ghosts.

It still produces real movement, because Pac-Man buffers the desired heading and
commits a turn only when geometry allows, so an impossible direction is simply
ignored. But it has no idea where anything is, and will hold a direction into a corner
until a ghost arrives.

`avoid_reversal` is the one piece of structure worth keeping without maze knowledge:
reversing immediately undoes the previous decision, so a pure uniform walk spends most
of its time oscillating in place rather than covering the maze.

**Why it exists.** It is the control. Tier 1's ~1940 only means something against a
baseline, and this is the cheapest honest one. It also shook out the decision-record
format and proved end-to-end control before the maze existed.

Its records are not useful as training data — a blind re-roll is not a decision.

---

## 5. Tier 1 — `random-intersection`

The policy [DESIGN.md](DESIGN.md) specifies: at genuine decision points, choose
uniformly among legal moves. The first rung that knows the maze exists. Still blind to
dots and ghosts — it is a baseline, not an attempt to play well — but every move is a
real choice between real options, which makes its records meaningful as eval data.

Three details matter, and all three are about **when** to decide rather than what to
choose. Each was a bug first.

### Decide once per *arrival*, not once per tile

Pac-Man sits on a decision tile for several consecutive frames, so answering every
frame would log a dozen decisions for one junction and re-roll the direction while
crossing it.

But the guard has to be "did we just arrive here", tracked against the **previous
frame's** tile — not "is this the last tile we decided on". The latter silently
suppresses every *return* visit, and Pac-Man revisits junctions constantly: reversing
out of a dead end brings him straight back to the one he just left, and he would then
sail through it holding a stale direction.

### Never decide off the playfield

During the boot self-test, death and level transitions, position reads 0 and there is
no meaningful tile. The agent returns `None` rather than acting on noise — and clears
its arrival tracker, so the first decision after respawning is not suppressed by
having happened to respawn where it last decided.

### Speak up when the held direction is blocked

Pac-Man can leave a junction on a heading that later runs into a wall — he overshoots
a turn, or the chosen direction was never takeable. He then stops dead on a corridor
tile, where a decision-point-only policy has nothing to say, and stands there until a
ghost arrives.

So a blocked heading is itself a reason to decide, wherever it happens. Without this,
one run showed 1806-frame gaps between decisions.

---

## 6. Planned rungs

### Tier 2 — `dot-seeker`

*Requires `dots`.* Greedy: at each decision point, head towards the nearest remaining
dot by shortest path through the maze. Still ignores ghosts.

The capability is already available — dots are read from the tilemap — so this is
purely unwritten. It is the first rung where the policy has an objective rather than a
distribution, and the first where the score should jump rather than drift.

### Tier 3 — `ghost-aware`

*Requires `ghosts` (Phase 2).* Dot-seeking with a danger penalty: avoid moves that
close distance on a chasing ghost, chase frightened ones after an energizer.

Blocked on probing ghost positions and mode encoding, which is the same empirical
exercise as step 4 applied to four more actors.

### Tier 4 — `llm`

*Requires everything, including `mode`.* A LangChain agent over a local Ollama model,
given a compact board view and the legal moves, asked for a direction.

The emulator work already makes this viable: because emulation is frozen while Python
thinks, a multi-second inference costs wall-clock time but never game state. The
`pause` mechanism exists specifically so the window keeps redrawing during those waits.

`qwen3-coder:30b` is the likely first model — small enough to answer quickly. The seam
is a small tool surface over `GameView`: `get_game_state()`, `get_legal_moves()`,
`move(direction)`.

---

## 7. Adding an agent

1. Write the policy. It needs a `name`, and `decide(view) -> Direction | None`.
2. Register it in `agents/registry.py` with an `AgentSpec` and a **factory**, not an
   instance:

```python
register(
    AgentSpec(
        name="my-policy",
        tier=2,
        summary="What it sees and how it chooses.",
        requires=frozenset({Capability.POSITION, Capability.MAZE, Capability.DOTS}),
    ),
    lambda seed: MyPolicy(seed=seed),
)
```

3. `uv run pacman-agent play --agent my-policy`

The factory matters: each episode gets a fresh agent with its own seed. A policy
carrying state between episodes would quietly correlate runs that are supposed to be
independent.

Declare `requires` honestly. It is what stops the policy running before the data it
depends on is trustworthy, and `pacman-agent agents` reads it to explain what is
blocking what.

### Conventions worth keeping

- **Seeded RNG, stored on the agent.** Runs have to be replayable; the seed goes into
  every episode record.
- **Return `None` liberally.** It is cheaper and clearer than tracking cadence in the
  loop.
- **Check `view.in_play` before touching `view.tile`.** It is `None` more often than
  you would think — about 16% of frames in a typical run, which is death and respawn.
- **Test against the real maze.** `maze.all_decision_points()` and friends are
  importable with no emulator, so a policy's geometry can be exercised exhaustively in
  unit tests.

---

## 8. Episode records

One JSON line per decision, in `runs/<id>/episode_NNN.jsonl`:

```json
{"record": "decision", "decision": 3, "frame": 1114, "tile": [9, 24],
 "pixel": [95, 196], "heading_in": "RIGHT", "at_decision_point": true,
 "legal": ["DOWN", "RIGHT"], "chosen": "DOWN", "policy": "random-intersection",
 "score": 50, "lives": 3, "dots_left": null}
```

`legal` and `at_decision_point` are what distinguish a real decision from a blind
re-roll, and are what make these records usable for comparing policies later.

**Not yet recorded: the outcome of each movement.** DESIGN §7 specifies a two-stage
record — open a decision, close it at the next terminating event with what happened
(tiles travelled, dots eaten, score delta, died). That needs game-state decoding to
know when a life ended, so it arrives with step 6, along with real episode boundaries:
three lives, death as a within-episode event, score per life.
