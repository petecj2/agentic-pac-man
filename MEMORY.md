# Agentic Pac-Man — Memory

Designs for giving the planner memory, and what each one could plausibly buy.

> **Which document to read.** This one is the *proposal and the reasoning* for memory:
> four designs, how each might help, what could go wrong, and how each would be proved.
> For the agents as built read [AGENT-LADDER.md](AGENT-LADDER.md) (§9.9 carries the
> short version of this); for the system beneath them, [ARCHITECTURE.md](ARCHITECTURE.md).
> Nothing here is built yet.

---

## 1. The test any design has to pass

**Current state (canonical table: AGENT-LADDER §9.10, "The 2x2").** Over the original
executor Jev beats the hand-written ranking by 982. Add one Tactical Loop rule - a
corridor race check - and the ranking jumps to **6,226** while Jev stays at 5,321: the
ranking now leads by 905 [+327, +1,474], clearing level 1 75% of the time against 37%.
The gap is entirely dots, lost in the endgame: the ranking chooses `finish_level` on 19%
of decisions, Jev on 2.4%. The verdict on "model against arithmetic" has now flipped
three times, each time because of an executor change, not a chooser change.

Giving Jev the ranking's endgame rule in its prompt (`jev-endgame-tactics`, §9.10 "The
endgame rule in Jev's prompt") moved its `finish_level` share to 17.4% and its level-1
clears to 51%, and its score not at all: **5,335**, +15 [-515, +547] over its control,
still 891 [+310, +1,453] behind the ranking. Its later boards arrive with too few lives
left to pay, so the gap is reaching the endgame with lives in hand, not the endgame.

**Since then (AGENT-LADDER §9.10-9.11):** fourteen Tactical Loop changes after the race
check moved nothing, and the planner work began from the records instead. Score is
survival: every planner scores 700-840 points per 1,000 frames, while deaths per 1,000
frames run 0.44-0.78. In 71% of warned deaths the planner was never consulted; consulting
it at threat onset was worse (-1,725), because its answer was `escape`; and removing
`escape` from the menu gave the best mean yet, **6,565** (+339 [-324, +1,033] over the
ranking). The exploration arm's logged menus - every goal on offer, its facts, the
choice and its probability - are the first records that let a planner be judged against
the choices it passed over, which is the evidence base any memory design here would draw on.

**And that evidence base has now been used once, without a gain.** A death model fitted on
13,615 logged plans (boosted trees, exported to JSON and evaluated in pure Python;
predicting death within 1,200 frames, since at 300 it mistook energizers for safety)
went into the ranking as `code-planner-learned`: keep the ranking's pick unless another
option is predicted at least 10 points safer. It chose as intended - overrides died at
about their predicted rate - and moved the agent along the trade-off, not off it: deaths
per 1,000 frames back to 0.435, the best level-1 clears (77%) and dots (371) of any arm,
but a scoring rate down from 773 to 705, for **6,302** (-262 [-964, +416] against
no-escape). Knowing which goal is safer is not what the planner lacks. For a memory
design the bar is unchanged and now sharper: it must supply something that moves score
off that trade-off, not just along it.

Under Jev the same change, escape off (`jev-planner-no-escape`), gave **5,644**, +127
[-426, +685] over a rerun of `jev-planner-tactics` (5,517, reproducing 5,321), and Jev
still trails the ranking by 709-921 points - all of it survival. Its logged menus show
why in choices: escape on 28% of plans, `finish_level` on 2-6% against the ranking's 27%,
energizers twice as often, and picks about three points riskier by the death model.

**The §1 test, run.** Given each goal's predicted death risk as a fact - something it
cannot compute from the frame, learned from what happened after similar choices - Jev
scored **5,908**, +264 [-298, +821] over the same agent without it, its best mean. It used
the fact (picks 5.1 points above the safest option on offer, against 6.9) but only within
goal kinds, and its death rate did not fall. Information from the records reached the
choice; it did not reach the outcome. What remains of the gap to the ranking is not
choice-by-risk: Jev still rarely finishes boards, and its plans arrive ~20 frames late.

Adding the endgame rule on top (`jev-planner-risk-endgame`) closed the first of those:
`finish_level` 5% -> 23% of plans (the ranking's 27%), level-1 clears 57%, **6,034**. Escape
off, the risk fact and the endgame rule together come to +517 [-96, +1,150] over a same-day
`jev-planner-tactics`, and the model now trails the ranking by -531 [-1,269, +161] -
not distinguishable, for the first time since the race check. Plan lag is what is left.

*History:* on directed routing before the race check, `jev-planner` averaged 5,174 and
beat `code-planner` (4,362) by 812 [+372, +1,247]; before directed routing, the reading
was that goal selection was "very nearly arithmetic".

But it is judgement over facts the agent already computes exactly, every decision. So the
bar is not "does this add memory" but:

> **Does it supply something the agent cannot already compute from the current frame?**

A design that re-derives available facts buys nothing, however sophisticated. Three
things pass that test, and every design below is an attempt at one of them.

**(a) Priors conditioned on its own policy.** `ghosts_if_committed` and the 199
attributed deaths were measured under `ghost-aware`. §9.8 records three failed attempts
to state that conditional honestly, ending in selection bias that cannot be removed from
that dataset — it was gathered by a policy that avoided danger, so the moments it spent
in a region are disproportionately the moments that region was clear. An agent recording
its own games answers a causally different question: *when **I** commit to the top-left
in the early phase, what actually happens?*

**(b) Outcome attribution across games.** `note()` already writes the active goal, its
facts, every ghost gap, and now the live routing costs into each decision record. That is
the raw material for `P(death | goal, phase, threatening)` — a learned value over the
fact space the agent already has, and exactly what `SHARE_WEIGHT`, `OCCUPANCY_PENALTY`
and `ENERGIZER_URGENCY` currently guess at by hand.

**(c) Level-specific knowledge.** The planners reach level 2 in 22–37% of games and
level 3 in at most 3%. Ghosts speed up and frightened windows shrink with the level, and every
constant in the agent was tuned implicitly on level 1.

---

## 2. Memory is the third loop

The dual loop generalises rather than gets replaced. Each layer is slower and coarser
than the one below, and tolerates more staleness for exactly that reason:

| loop | period | job | tolerates |
|---|---|---|---|
| **Tactical** | 16 ms | route to the current goal, exactly | nothing — a stale direction is wrong |
| **Goal** | ~3 s | choose what to aim for | 20–60 frames |
| **Prior** | per game, across games | learn what tends to work *under this policy* | minutes |

This is why the third loop can be a MongoDB aggregation refreshed between games and never
appear in the hot path. It is also the reason to be suspicious of anything that puts a
query inside `decide()`: the Tactical Loop's budget is 16 ms and it currently uses 3.

---

## 3. What we are not doing, and why

**Checkpointers.** A LangGraph `MongoDBSaver` persists a *message list* per thread and
replays it. The planner has no message list — its state is a `Goal`, and every fact is
recomputed exactly each decision, so there is nothing it forgot. Replaying history makes
the prompt grow, raising latency and cost. A checkpointer adds context; it does not cache
answers. (§9.3/§9.4 of the ladder describe checkpointers bolted onto `llm-stateless`, an
agent shape the planner replaced. Kept as a record of the plan, not as the plan.)

**Semantic search.** The state is about ten exact numeric fields. Embedding it and
ranking by cosine similarity discards the boundaries that decide everything — a ghost gap
of 4 against 6 is the difference between living and dying — and adds an embedding round
trip to a system whose entire problem is latency. **Lexical search** has no role either;
none of this is text. Indexed queries on numbers are not a lesser option here, they are
the correct one.

---

## 4. Storage

Plain MongoDB Community, three collections. Decisions are **referenced, not embedded** in
the game document: there are ~200 per game, they are queried independently, and as an
array they would grow without bound.

| collection | one document per | key fields | notes |
|---|---|---|---|
| `games` | game | `agent`, `seed`, `level`, `score`, `deaths`, `extra_lives`, `agent_stats` | bounded; what aggregations join on |
| `decisions` | decision | `game_id`, `life`, `frame`, `tile`, `heading`, `goal`, `kind`, `facts`, `ghosts[]`, `route`, `outcome` | small docs, high volume |
| `priors` | aggregate cell | `agent`, `level`, `phase`, `region`, `occupancy`, `occupancy_committed`, `deaths`, `n` | precomputed; read every plan, so it must never run the aggregation in the hot path |

Indexes: `(agent, level, phase, region)` for prior lookups; `(agent, goal, outcome.died)`
for attribution; `(game_id, life, frame)` for replay.

The decision records already exist on disk as JSONL for 800 games, and ingesting them is
a backfill. **But that is not enough for Design A, and an earlier draft of this section
said it was.** The records carry each ghost's *gap* to Pac-Man, never its position, so
the occupancy prior cannot be rebuilt from them. Design A needed new instrumentation (§5,
*As built*); Designs B, C and D can use the backfill. Death tiles are on the game record,
so a deaths prior can be backfilled too.

As built, `priors` cells are keyed `(agents, table, phase, region)` with `n` and `value`,
and pooled across levels; `decisions` lifts the occupancy sample to a top-level
`occupancy` field and keeps the rest of the agent's note under `agent_note`.

---

## 5. Design A — live self-measured priors

**The one that addresses the unfixable thing.** Replace the two frozen facts on every
`clear_region` goal with figures measured from this agent's own games.

```
after each game:  decisions + result  ->  mongo
between games:    aggregate           ->  priors
during a game:    candidates() reads  priors  (in-memory snapshot, loaded once)
```

`_occupancy_now` and `_occupancy_committed` keep their signatures and change their source.
Nothing in the hot path changes: the snapshot is loaded at agent construction.

**How it might help.** The occupancy prior is currently the single most influential fact
in the agent — it is what made the model refuse the top half of the board for 1.7% of its
decisions while that half held 46% of the dots, and adding `share_of_remaining_dots` as a
counterweight was worth three level clears in ten games. A prior that is *correct for this
policy* removes the need for that counterweight to fight a wrong number.

**Two risks worth naming before building.**

*Cold start.* A fresh agent has no history. Fall back to the frozen table below some `n`
per cell, and record which source each fact came from so a result can be attributed.

*The feedback loop.* Priors shape the policy, and the policy generates the priors. That can
converge, but it can also lock in: avoid a region early, never gather data about it, keep
avoiding it. This is the exploration problem and it is real — the frozen prior at least
came from a *different* policy. Mitigations, in order of preference: keep a floor of
exploration by sampling the less-visited region occasionally; weight recent games but never
to zero; and **freeze the priors for the duration of any measured arm**, so an eval is not
chasing a moving target.

**How to prove it.** `jev-planner` and `code-planner`, frozen priors against live priors,
on identical seeds. Watch the categorical metrics as well as the mean — if live priors work,
the top-quadrant decision share should rise and level clears with it, which resolves far
faster than 250 games.

### As built: learning what each quadrant costs, on the cherry level

**What it learns.** Not which quadrant to choose. The choice still belongs to Jev or the
`code-planner` ranking. It learns **what each quadrant costs**, now and if committed,
under this planner's own play. Same chooser, different facts, so a change in play is
attributable to the facts.

**The memories, in three layers:**

| layer | where | one per | what it holds |
|---|---|---|---|
| episodic | `decisions` | decision (~250 a game) | the move, its outcome, the agent's note, and a new **occupancy sample**: phase, Pac-Man's quadrant, every quadrant holding a live ghost |
| per game | `games` | game | score, level, deaths and their tiles, bonus lives, the agent's counters, mechanism |
| distilled | `priors` → `samples/priors/<name>.json` | cell | **24 numbers**: `any_live_ghost` and `any_live_ghost_if_committed`, 3 phases × 4 quadrants, each with `n` and `live`/`frozen` |

The agent reads only the distilled layer. The other two exist so it can be rebuilt,
audited, and extended by Designs B, C and D.

**How it is used, in a game and between runs:**

```
in a game     agent constructed  ->  loads samples/priors/<name>.json once (a dict)
              each plan          ->  ghosts_now / ghosts_if_committed are dict lookups
                                     Goal.sources records live|frozen per fact
              each decision      ->  occupancy sample written to decisions.jsonl
              MongoDB is never touched

between runs  pacman-agent memory ingest <run>        ->  games, decisions
(manual)      pacman-agent memory priors --agents ... --name <name>
                                                      ->  aggregation -> priors
                                                      ->  snapshot file
              the next run's agents load the new file
```

This is narrower than the diagram above: learning happens **between runs**, on two
commands, not automatically between games. Within an arm every game plays the same
snapshot, which is the "freeze during any measured arm" rule.

**What we expect it to learn**, stated so it can be wrong. The frozen early-phase table
says committing to the top-right is *safer* than not (78% against 94% now), which is the
driver's selection bias, not a fact about ghosts. Under the planner, which goes to the top
half deliberately, we predict: the committed figures move most and the "now" figures
little; the top-right's "safer if you commit" artefact shrinks or reverses; the
bottom-left's committed 10% rises. Success shows first in top-quadrant decision share,
level clears and dots per game.

**Effectively a cherry prior.** The tables pool levels, but the planners clear level 1 in
only 22-37% of games and rarely last long in level 2, so nearly every sample is from the
cherry board.

**What it does not learn yet, and where that lives:**

| future learning | design |
|---|---|
| situations - "last time the board looked like this, this plan worked" | B (memo), C (outcome-weighted) |
| dangerous corridors | D (tile x arrival heading danger map) |
| within a run, game to game | A's live mode: rebuild between games. Possible, but it is where the feedback loop bites, and it cannot be measured while moving |
| levels beyond the cherry | §1(c): key the aggregation by level as well as phase - a one-key change; the problem is sample size, since level-2 cells would sit below `n` for a long time |

**Caveats on the first measurement.**

1. *One step behind its own policy.* The first snapshot comes from `jev-planner` games,
   played on the frozen prior. `jev-planner-live` then plays differently from the policy
   that measured it. One cycle is the honest first test; repeated cycles should converge,
   or lock in avoidance.
2. *Sampling differs.* The live prior samples at decisions (~250 a game, denser at
   junctions); the frozen one every fourth frame. Some of any difference between the
   tables is sampling.
3. *Not built:* the exploration floor, recency weighting, per-level priors, a live deaths
   fact (that is Design D), automatic per-game ingest.

**The code.** `occupancy_sample` and `Goal.sources` in `agents/jev_planner.py` (provenance
is kept out of `facts`, so the prompt does not change - a test enforces it);
`memory/store.py` (ingest, indexes); `memory/priors.py` (the aggregation pipelines, a pure
`build_snapshot` with the `MIN_N = 200` fallback, snapshot I/O); `pacman-agent memory`;
agents `jev-planner-live` and `code-planner-live`, which refuse to run without their
snapshot rather than silently playing the control. 19 tests, four of them against a live
MongoDB in throwaway databases.

### Result: the first cycle failed, and it says what to store instead

Two pairs, each 100 games on seeds 1337-1436, each control instrumented on current code
and its snapshot built from its own games (`samples/priors/jev-planner-live.json`,
`code-planner-live.json`; 22 of 24 cells self-measured in both, the two early top-half
cells frozen because neither planner commits there early).

| pair | control (frozen prior) | live prior | difference |
|---|---|---|---|
| `jev-planner` | 5,280 | 4,823 | **-457 [-881, -41]** |
| `code-planner` | 4,299 | 3,854 | -445 [-897, +22] |

Two independent pairs, the same direction, the same size. Level clears 36 -> 35 (Jev) and
31 -> 24 (code); dots -8 and -22. The controls reproduced their earlier runs (Jev 5,174
-> 5,280, +106 [-340, +549]; code 4,362 -> 4,299), so the instrumentation itself changed
nothing.

**The prior changed; Jev's choices did not.** Measured under the planner, the bottom
half is about twice as dangerous when committed to as the frozen table said (Jev's
snapshot: bottom-left 10/26/40% -> 27/52/55% by phase), and the top barely moves. Jev's
top-half share of region decisions went 26.5% -> 25.8%. Two of three predictions held in
the *numbers* (bottom-left committed rises; the top-right "safer if you commit" artefact
reverses where measurable); the third failed (the "now" table moved nearly as much as the
committed one).

**`code-planner`'s choices did move - and that is what exposed the problem.** Its snapshot
made screen top-left look more dangerous (mid 76% -> 88%) and top-right slightly less
(71% -> 67%); the ranking followed, top-left 12.4% -> 7.9% of region decisions and
top-right 12.3% -> 15.5%. Deaths under top-right goals then **doubled, 38 -> 75**, on 19%
more decisions there:

| deaths per 100 decisions, by goal region (screen) | bottom-left | bottom-right | top-left | top-right |
|---|---|---|---|---|
| `code-planner` control | **0.1** | 1.0 | 3.3 | 3.4 |
| `code-planner-live` | 0.1 | 1.3 | 2.7 | **5.7** |
| `jev-planner` control | 0.6 | 1.7 | 1.8 | 1.4 |
| `jev-planner-live` | 0.8 | 1.3 | 2.7 | 2.0 |

**Why occupancy is the wrong thing to remember:**

1. **Presence is not danger.** Under `code-planner`'s own play, screen bottom-left reads
   27-44% "ghost present if committed" - and Pac-Man dies there 0.1 times per 100
   decisions, thirty times less than the top quadrants, which read only about twice as
   occupied. A ghost somewhere in a quadrant may be far away, heading elsewhere, or
   frightened; 24 occupancy numbers cannot tell.
2. **The numbers stop being true once acted on.** Ghosts react to Pac-Man. Shifting
   traffic from top-left to top-right made top-right deadlier, which a prior measured on
   the old traffic could not anticipate.
3. **The decision-relevant quantity is the outcome, and it is already recorded.** Deaths
   per commitment by region and phase - the table above - is §1(b)'s outcome
   attribution, `P(death | goal, phase, ...)`, plus dots gained while holding the goal.
   It backfills from every recorded game with no new instrumentation. That is Design C,
   and it is what `OCCUPANCY_PENALTY` has been standing in for.

**Design A as built is retired as a scoring change.** The instrumentation and the store
stay: the occupancy samples cost nothing and the `games`/`decisions` collections are what
any outcome-based memory reads. The proposed restructure is to remember **how
commitments turned out, not where the ghosts were**. The free check before building it: does
a per-(phase, region) death rate measured on half the seeds predict per-region deaths on
the other half better than occupancy does?

Runs: `runs/2026-10-07T10-26-41-eval` (Jev control), `...11-18-14-eval` (Jev live),
`...12-33-06-eval` (code control), `...13-09-25-eval` (code live). $1.45 of Jev credit;
the code pair was free.

---

## 6. Design B — the plan memo

**The latency lever, and the only clean way to settle the Haiku question.**

`haiku-planner`'s one non-judgement handicap is **17.8 plans a game against
`jev-planner`'s 30.1** (plan lag p50 56 frames against 20): one request is in flight at a
time, so a ~1.2 s call means triggers fire and get skipped. The routing fix lifted Haiku
by 766 without changing that, and the gap to Jev is still ~1,000. A memo keyed by a *coarsened* situation returns the plan chosen last
time that situation arose, in microseconds, and skips the call.

```
key = (level, phase, frightened_mode, threatening_count,
       bucket(dots per quadrant), nearest_killer_bucket)
value = {goal_name, n, mean_dots_per_frame_after, death_rate_after}
```

**Why it should work.** The dual-loop finding was that a goal chosen twelve frames ago is
still true, because goals are coarse. The same property says a goal that was right for one
board is probably right for a *family* of similar boards. The memo is that property applied
to a second axis — situation space instead of time.

**The whole design question is the coarsening.** Too fine and it never hits; too coarse and
it reuses a plan that no longer applies. **This is measurable offline against the decision
records already on disk — 300 games on directed routing, 500 before it — so no new games
are needed to size the hit rate.** That
makes it the cheapest thing in this document to evaluate, and it should be evaluated before
a line of agent code is written.

**How it might help, specifically.** The throttle test (§9, step 3) settled the question
this was first meant to answer: Haiku's gap to Jev is latency. That makes the memo more
interesting, not less - it is a latency lever, and latency is now the measured lever. If
a memo restores Haiku's plan frequency toward Jev's, the prediction is that most of the
~1,000-point gap closes.

**Risk.** A memo can lock in a bad plan and repeat it forever. Storing the *outcome* beside
the plan (above) lets a cell be overridden when it has a poor record, which is Design C in
miniature.

### Offline sizing: the memo hits, but it does not cache the model

`tools/size_plan_memo.py`, over the 300 directed-routing games. A decision record carries
only the chosen goal's facts, so the board is **rebuilt by replaying each segment** from
its tile to the next decision's tile; it reaches exactly zero dots at all 95 level
clears, and matches each `clear_region` plan's own dot count up to that quadrant's
energizer and the dots eaten while the plan was in flight. Plans are paired request to
adoption through `plan_in_flight` (`held_frames` resets at both), which reproduces each
agent's own plan counter: 23.1 a game against Jev's 27.9 adopted, 21.7 against 21.7,
14.4 against 14.7. Scored online in seed order, each plan looked up before it is added:

| key | Jev hit / agree | Haiku hit / agree | `code-planner` hit / agree |
|---|---|---|---|
| fine (finer buckets, plus Pac-Man's quadrant) | 51% / 80% | 51% / 85% | 64% / 85% |
| **design** (the key above) | **70% / 62%** | **65% / 69%** | 74% / 78% |
| coarse | 88% / 54% | 83% / 58% | 88% / 73% |
| coarsest (phase, frightened, any threat, fullest quadrant) | 99% / 48% | 98% / 52% | 99% / 55% |

*Agree* is whether a hit returns the goal the agent actually chose.

- **Hit rate is not the problem.** The design key hits on two-thirds of plans with a
  memo that starts empty.
- **Fidelity is.** At that key a third of Haiku's hits return a goal Haiku would not have
  chosen. ~85% agreement needs the fine key, which serves ~43% of plans.
- **The key captures real structure.** On replans the memo agrees 69% against 15% for
  "keep the current goal" (Haiku); these models change goal on most replans.
- **`code-planner` calibrates the coarsening.** Its choice is a pure function of the full
  facts, and the design key still reproduces it only 78% of the time - that 22% is what
  the key throws away before any model noise.
- **A memo filled by Jev and read by Haiku agrees 45%** at the design key. It would
  substitute Jev's judgement, not cache Haiku's.

**Verdict.** The memo is **not a clean test of the Haiku latency question**: if it lifted
Haiku toward 30 plans a game, 15-30% of those plans would not be Haiku's, and a majority
vote may simply choose better than Haiku does. That question went to a cleaner test -
throttling Jev to Haiku's latency (§9) - which found the gap is latency. So the memo
survives as a latency lever judged on score, which needs a measured arm.

Biases worth knowing: the situation is read at request time, but a slow model's goal was
chosen for that board and adopted ~56 frames later, which flatters agreement slightly.
The rebuilt board eats ~6% more dots than the recorded `dots_eaten` total; against the
plans' own counts it is exact, so the recorded totals are the likelier under-count, but
that is not proven.

---

## 7. Design C — outcome-weighted selection

**Store how plans turned out, not just which was chosen.** From `decisions` joined to
`games`, for each (situation cell, goal): dots gained per frame afterwards, and death rate
within N frames.

Two uses, in increasing ambition:

1. **Fit the hand-tuned constants.** `SHARE_WEIGHT`, `OCCUPANCY_PENALTY`,
   `ENERGIZER_URGENCY`, `ESCAPE_RADIUS` and the rest are currently guesses. With outcome
   data they can be fitted. This is the most likely-to-work idea in the document and the
   least glamorous.
2. **Select directly on the learned value**, with the model as a tie-breaker or gone
   entirely. This is contextual-bandit territory, and the data is off-policy — generated by
   the policy being improved — so any estimate is biased towards what the agent already
   does. Worth attempting only after (1).

**A prediction to record before starting.** Better facts have helped every agent that
consumes them: the routing fix lifted Jev by 675 and Haiku by 766. Memory is a
fact-supply mechanism, so **Design C most likely lifts the planners together rather than
reordering them.** C(1) fits constants that only `code-planner`'s ranking and the shared
router read, so it is also the one design that could narrow the 812-point gap from the
arithmetic side. If the gap moves sharply in either direction, that is the result worth
having.

---

## 8. Design D — a learned danger map, keyed the way routing now is

**The newest idea, and it fits the code better than it has any right to.**

Twenty of thirty deaths over ten games ate **zero dots** in their final segment, with
segments of 112–198 frames: Pac-Man was travelling a long way into trouble. The routing
fix for the undirected-distance bug (§9.8.1) means every distance field is now keyed on
**(tile, arrival heading)** — and that is exactly the right key for a learned danger map.

```
deaths_by_state: (level, tile, heading) -> count, exposures
```

A tile entered one way can be a trap and entered the other way be safe, and until the
directed field existed there was no way to express that. Fold the learned rate into
`_route` as an additive penalty beside the existing ghost-distance ramp.

**How it might help.** It attacks the specific failure the measurements keep pointing at —
dying in transit — and it needs no model at all. It also subsumes the frozen per-region
`deaths` fact with something far finer: region-level counts cannot distinguish a corridor
that kills you from the quadrant containing it.

**Risk.** Overfitting to a handful of deaths, and the same policy-feedback problem as
Design A: tiles you learn to avoid stop generating data. Needs a visit-count denominator
(a *rate*, not a count) and a floor below which the prior is ignored.

---

## 9. Order of work, and what it costs to prove

1. ~~**Re-run the planner arms on directed routing.**~~ **Done**: 300 games, $6.80 of
   Anthropic and $0.73 of Jev credit. It reversed the headline (above), so every memory
   result is now measured against that table.
2. ~~**Design B's offline sizing.**~~ **Done** (§6): 65-70% hit rate at the design key,
   but only 62-69% agreement, so the memo cannot settle whether Haiku's gap is latency.
3. ~~**Throttle Jev to Haiku's latency.**~~ **Done: the gap is latency.**
   `jev-planner-throttled` adds 43 frames (~0.72 s) to every in-game plan call, calibrated
   so plan lag, plan rate and discards match Haiku's. Same seeds, 100 games, $0.56 of Jev
   credit.

   | agent | mean | plan lag p50 | plans / 100 decisions | discarded / game | cleared L1 | dots/game |
   |---|---|---|---|---|---|---|
   | `jev-planner` | 5,174 | 20 frames | 16.2 | 1.09 | 31% | 253 |
   | **`jev-planner-throttled`** | **4,066** | **58** | **13.2** | **1.78** | 25% | 215 |
   | `haiku-planner` | 4,172 | 56 | 12.7 | 1.78 | 22% | 227 |
   | `code-planner` | 4,362 | 0 (synchronous) | 15.2 | 0 | 37% | 248 |

   | comparison | difference | verdict |
   |---|---|---|
   | `jev-planner` - throttled | **+1,108 [+641, +1,590]** | **distinguishable** |
   | throttled - `haiku-planner` | -106 [-683, +462] | not distinguishable |
   | throttled - `code-planner` | -296 [-751, +152] | not distinguishable |

   Slowing Jev to Haiku's speed costs 1,108 points - 111% of the 1,002-point Jev-Haiku
   gap, interval 64-159% - and leaves it indistinguishable from Haiku. **Haiku's choices
   were not worse, they were staler.** And at that latency Jev is no better than the
   synchronous `code-planner`: **the model's 812-point edge over the arithmetic exists only
   at Jev's ~200 ms.** Indistinguishable is not equal - at matched latency Haiku could
   still be ~680 worse or ~460 better - but the point estimate puts all of the gap on
   latency.

   **The zero-latency end did not measure.** `jev-planner-lockstep` pauses the game while
   Jev answers (`AgentSpec.mechanism = "block"` plus a blocking plan call), and the
   mechanism worked - plan lag 0, 45.5 plans a game - but **100 seeds produced 10
   distinct games**, one of them 56 times. The seed does not change the emulated game;
   in realtime, games diverge only through wall-clock jitter, and lockstep removes it.
   No score is quoted ($1.08 of Jev credit). A valid zero-latency arm needs a seeded
   perturbation, such as a seeded direction held for the opening frames. AGENT-LADDER
   §9.8.1 has the detail.
4. ~~**Design A.**~~ **Done, and it failed** (§5, *Result*): live occupancy priors cost
   ~450 points in both pairs (Jev -457 [-881, -41]; code -445 [-897, +22]). Presence is
   not danger. Next is an outcome-based memory (Design C's territory): an offline check
   first, on records already on disk.
5. **Design D.** Cheap, model-free, and aimed at the failure mode that actually kills.
6. **Design C(1).** Fitting the constants.
7. Design C(2) only if C(1) pays.

**Redirected, after Design A.** The largest gains in this project have come from the
executor, not the chooser, and a death census over 800 games (AGENT-LADDER §9.10) found
tactical targets far larger than anything left for memory: 14% of all deaths are one
deterministic first-life collision, and the corridor over the ghost-house door kills 22
times per 100 commitments against a 1.87 base. The next work keeps the Goal Loop fixed
and improves the Tactical Loop. Memory resumes afterwards with outcomes of commitments,
not ghost presence (§5, *Result*).

**And it paid.** One tactic - a corridor race check, charging a move when a killer can
reach the far end of the corridor before Pac-Man - took `code-planner` from 4,299 to
**6,226** (+1,928 [+1,376, +2,476]) over 100 matched games, free, beating Jev by 946
[+418, +1,474]: level clears 31% -> 75%, opening-trap deaths 88 -> 1 (AGENT-LADDER
§9.10). The largest single gain in the project came from the Tactical Loop. That sets the
bar for any memory design from here: it is measured against the tactics agent, not
against the agents it was first proposed for.

**What proof costs.** Pooled sd is 1,594, so resolving 10% of the top mean (517 points)
needs ~150 games an arm by the eval's `16 sd² / d²`. Any memory change is either validated at that scale or judged on the categorical
metrics — level clears, level 3, bonus lives, top-quadrant decision share — which separate
these agents far more cleanly than the mean does and move on far fewer games.

**And the control is the point, as it has been throughout.** Every design above is run
against the same agent without it, on identical seeds. The 500 games exist because
`code-planner` was built as a control and overturned a conclusion that four ten-game runs
had supported, and the rerun then overturned the 500 games because one shared component
changed underneath them. Memory deserves the same discipline, and so does any change to
shared code during the memory work: it invalidates the table it touches.
