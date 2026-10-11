# Agentic Pac Man
A story about latency, correctness, and context

## Introduction
On it's face, the ability of different models and agentic archtecture to play the classic coin-operated game Pac Man seems frivolous. But what do you really know about any of the benchmarks that the LLM providers publish every time they have a new release? How much do those benchmarks really map to real-life human tasks?

Playing Pac Man requires processing a constant stream of state updates every few milliseconds and having to make a decision about what to do next. Both the speed and the quality of those decisions have rewards and consequences. Collectively those rewards and consequences are scored. And not some made up percentage complete score that so many LLM and agentic benchmarks report. An actual score and if you've been a human being since 1980 you probaly have the life experience of playing the game yourself to understand what that score means.

It turns out, being good at Pac Man involves thriving in three aspects that all agents must grapple with: latency, correctness, and context.

If you make a decision too slowly, you get eaten by a ghost. If you make a bad decision, you get eaten by a ghost. If you don't understand that using the warp tunnel slows the ghosts down or that eating a power pellet turns ghosts blue so that you can eat them instead of the other way around or that the length of time they turn blue is different for different levels, your score is impacted.

Latency. Correctness. Context.

Agentic Pac Man is many things, but it isn't frivolous.

## Methodology
### MAME, Lua, & The State Map.
Before an agent can be fed decision points for a game of Pac Man, a harnass must be established in order to run an actual game of Pac Man on a computer that can take commands programmatically. The open source project, Multiple Arcade Machine Emulator (MAME) has long been a popular method for playing coin-operated video games and the original Puck Man ROM image is available on the Internet Archive. In order to drive MAME programmatically, a Python-based system involving Lua was devised that pulls every state frame from the internal virtual chips inside MAME and can present to an agent a state map:

```
{"tile":[12,24],"heading":"NONE","legal":["UP","LEFT","RIGHT"],"ghosts":[[12,12]],"frightened":false,"flashing":false,"dots_left":240,"level":1,"lives":3}
############################
############################
#............##............#
#.####.#####.##.#####.####.#
#O####.#####.##.#####.####O#
#.####.#####.##.#####.####.#
#..........................#
#.####.##.########.##.####.#
#.####.##.########.##.####.#
#......##....##....##......#
######.#####-##-#####.######
######.#####-##-#####.######
######.##---G------##.######
######.##-########-##.######
######.##-########-##.######
------.---########---.------
######.##-########-##.######
######.##-########-##.######
######.##--######--##.######
######.##-########-##.######
######.##-########-##.######
#............##............#
#.####.#####.##.#####.####.#
#.####.#####.##.#####.####.#
#O..##......P--.......##..O#
###.##.##.########.##.##.###
###.##.##.########.##.##.###
#......##....##....##......#
#.##########.##.##########.#
#.##########.##.##########.#
#..........................#
############################
```

Where:

`#` wall   `.` uneaten dot   `-` cleared floor   `O` energizer
`P` Pac-Man   `G` lethal ghost   `B` edible ghost   `W` flashing ghost

The JSON structure at the beginning describes state not obvious from simply looking at the ASCII drawing of the map, including what level is currently being played, the current default direction, whether or not ghosts are in a frightened state and can be eaten, etc..

This harnass was set up so that it can produce a state map every 16.67 ms and either let the game run at normal human speed or pause between frames to give an agent the chance to make a decision without any latency penalty. This pause functionality was critical to determining if a particular agent configuration was struggling with latency but could make good decisions or if it were both struggling with latency and the decsions. This mode was not used when compiling results, where the human speed without pausing was mandatory.

The other nice side effect of using MAME is that each game of Pac Man can be programmatically seeded with a random number at the start of each game that, in part, determins the behavior of the ghosts. This meant that we could use the same seed and run different agents against it to get a more fair comparison on the scoring differences achieved by each agent.

## Early, Simple Agents Without LLMs

Early in the project, agents that did not use LLMs but instead simple hueristics were tested involving over 200 games each:

| agent | mean | 95% CI | sd | best |
|---|---|---|---|---|
| `random-intersection` | 1,886 | 1,800–1,973 | 651 | 4,130 |
| `dot-seeker` | 3,401 | 3,248–3,555 | 1,165 | 7,140 |
| `ghost-aware` | 4,316 | 4,093–4,548 | 1,727 | 10,860 |
| `ghost-aware-frightened` | 4,019 | 3,808–4,232 | 1,599 | 10,210 |

As the name implies 'random-intersection' would randomly return a legal direction once an intersection was encountered. 'dot-seeker' used an algorithm to seek out dots closest to Pac Man's current position. 'ghost-aware' combined the logic of 'dot-seeker' with the ability to move away from ghosts regardless of whether or not frightened mode was active, while 'ghost-aware-frightened' added some logic to be aggressive towards ghosts when frightened mode was active.

What all these simple agents had in common was amazingly low latency. Since each ran in memory on the same machine as MAME, they could return decisions quickly. At this point in the experiment, the quality of those decisions were suspect and their ability to consider context beyond the current state map was non-existant.  

## Stateless Local Open Weight LLM-based Agents
With a good game harness and the observability to be able to see the impact of decisions, the next step was to involve LLMs instead of simple heuristics. First, local models like Qwen and GPT nano were used and despite running locally on a Mac with an M4 chip and each was presented with game state as it changed. This is where latency started to matter. Unlike the Simple Agents, the introduction of an LLM created think time latency to the response loop.

And it turned out that these models could return with low latency or with good decisions, but not both. Even the M4 chip was a limiting factor in this trade off and didn't yield scores any better than the Simple Agents.

## Stateless Paid Model-Based Agents
Haiku did better and with lower latency than even the local models despite running over wifi, but still didn't do great.
Tried experiments with Jev and realized that the better breakdown was to have two loops going. The Goal Loop was from Jev and changed what the current goal was and the Tactical Loop responded quicky when new game frames came in based on what the current goal was. This balanced the latency and decision trade offs and generally did much better.
<!-- Added below: material from the work done since this draft was written.
     Nothing above this line has been edited. -->

Haiku 4.5 answered in **558 ms at the median** (min 470, max 3,140) and scored **2,000**.
That is better than every local model and still below `dot-seeker`, a forty-line
heuristic. It was, however, the first LLM configuration that could both read the board
and play at human speed at all.

Two findings came out of getting it there, and both are about context rather than the
model.

**Prompt caching is a latency fix, not just a cost one.** Marking the system prompt
cacheable made the call **3.6x cheaper, which was expected, and 5.6x faster, which was
not.** The cached prompt is re-used server-side instead of re-processed, and for a
4,800-token board prompt that dominates the round trip.

**Anthropic declines to cache a prompt under 4,096 tokens, silently.** No error, no
warning, the cache counters simply stay zero. One prompt in this project sat just under
the line and ran at 3.1 seconds instead of 558 ms for that reason alone. The fix was to
make the prompt *longer* - four worked examples pushed it over the threshold - so **a
40% longer prompt is 3.6x cheaper and 5.6x faster than the shorter one.** That is not a
trade-off anyone would guess at.

**The board legend fought a convention the models already had.** The first version used
`.` for an uneaten dot and a space for cleared floor, which is how a person would draw
it. But in roguelike games `.` conventionally means *empty floor*, and the models read it
that way: they walked over dots they had been told were there. Changing the legend to
`-` for cleared and `.` for a dot moved one probe from a 30% to a 50% hit rate. The
glyphs are not neutral; they carry prior meaning from the training data.

### The Latency Frontier

The clearest single result in the local-model work was not a score. It was a separation.

Across five local configurations asked to pick the dot-rich direction from an ASCII
board, **every configuration that could read the board took over 11 seconds per
decision, and both that answered in under a second could not read it at all.** There
was no overlap - not a gradient, a gap. The maze is 28 tiles wide, so 11 seconds of
thinking is Pac-Man crossing the whole board twice over before his instruction arrives.

Two sub-results killed the obvious explanations. Turning reasoning on in a single model
took it from 65% to 100% on the same board with the same weights, so deliberation is
doing real work rather than the model simply being larger. And the board *is* a working
representation - three configurations chose the dot-rich direction perfectly, matching
the alternation at every position. The earlier conclusion that ASCII maps were
unreadable had been drawn from one model that cannot deliberate at all.

So the frontier was real: **see, or be fast.** Everything afterwards is an attempt to
get on both sides of it at once.

### Structured Output, and the Moment Latency Stopped Being the Problem

The next step was a model built for typed decisions rather than prose - one that returns
a choice from an enumerated set with a confidence, instead of text to be parsed. The
latency was **179 ms**, three times faster than Haiku.

It crossed the frontier, and in doing so it moved the bottleneck:

| | score | latency | real turns accepted |
|---|---|---|---|
| Haiku 4.5 | **2,000** | 558 ms | 47% |
| typed decision model | 1,420 | **179 ms** | **91%** |

"Real turns accepted" is the share of decisions where Pac-Man actually turned the way he
was told before leaving the tile. At 558 ms he misses more than half of them; at 179 ms
he misses almost none. **The faster model executed beautifully and scored worse.** Below
roughly 200 ms, latency stops being what limits the score, and judgement becomes the
gap.

The obvious next move was to decompose the judgement - ask four narrow questions per
direction (how dangerous, how much food, how catchable, how close is a power pellet)
and combine the answers with weights in code, rather than asking one broad "which way".
That is the recommended pattern for this kind of model, it made each individual answer
better, and **it scored worse again: 760 and 950 against 1,420.** Breaking a judgement
into parts is only an improvement if the parts recombine into the judgement you wanted,
and a per-direction score has no way to express "go the long way round".

Which is what made the two-loop idea necessary rather than merely clever.

### Why Two Loops Works: Plans Tolerate Staleness, Directions Do Not

The two loops in the section above are worth stating precisely, because the reason they
work is specific and not obvious.

A **direction** chosen 200 ms ago is wrong. Pac-Man has moved 12 frames and left the
tile the decision was about; the instruction arrives for a situation that no longer
exists. That is the whole of the latency problem.

A **goal** chosen 200 ms ago is still right. "Clear the bottom-left quadrant" is just as
true twelve frames later. Nothing about the passage of time invalidates it.

So latency stops being a constraint on model choice **precisely because the slow half of
the agent was made coarse.** The Goal Loop can afford to be slow because what it
produces does not decay; the Tactical Loop has to be fast and so is pure code - a
breadth-first search to the goal's targets, plus a penalty for tiles near a ghost,
running in about 1 ms.

The first version of this got it wrong in an instructive way: the goal request was made
*inline*, so every replan still froze input for the whole round trip. Measured, that was
a p95 of 248 ms against a code-only control's 4 ms - about fifteen frames of Pac-Man
coasting, twenty-three times a game. Running the request on its own thread and swapping
the plan in whenever it lands:

| | before | after |
|---|---|---|
| decision latency, p95 | 248 ms | **5.1 ms** |
| worst single decision | 314 ms | **7.6 ms** |
| real turns accepted | 89% | **100%** |

The cost of a slow model is now paid in **plan freshness** - measured at a median of 14
frames of staleness - rather than in frames of lost control. Two guards keep staleness
from becoming incoherence: a plan older than 150 frames is discarded, and so is one
whose frightened-mode assumption has expired, since a plan to hunt ghosts is worthless
once they stop being edible.

### What the Goal Loop Actually Chooses

Four goals, each offered only when it exists, each carrying facts computed in code and
never asked of the model:

| goal | what it means |
|---|---|
| `clear_<quadrant>` | eat the dots in one quarter of the maze |
| `energizer_<tile>` | take a specific power pellet |
| `hunt` | chase the edible ghosts while the window lasts |
| `escape` | break contact, heading for the tunnel row where ghosts move slowly |

Plus a fifth added later, `finish_level`, which targets every remaining dot with no
quadrant floor - because without it the last scattered dots belonged to no goal at all.

The division of labour matters: **code owns everything that can be computed exactly** -
dot counts per quadrant, breadth-first distances through the maze, ghost positions,
frightened flags - and the model owns only the judgement arithmetic cannot settle:
given those numbers, which plan is worth committing to. Earlier versions asked the model
to *estimate distances off the ASCII grid*, which is why their answers came back in
narrow mid-scale bands with 0.05-0.34 confidence. Asking a model for a fact you can read
from memory is adding a chance to be wrong for nothing.

## Context: Priors Measured From Play, and Why They Lie

Pac-Man's ghosts are deterministic but their patterns are not obvious, so the agent was
given measured ones. A hundred games driven by the best heuristic agent produced
**108,662 sampled frames** of ghost positions, bucketed by quadrant and by how far
through the level the game was.

The headline numbers are stark: early in a level, at least one ghost is in the top-right
quadrant **94% of the time**, and in the bottom-left **3% of the time.** The heuristic
agents ignore that structure entirely - they treat all four quadrants as the same
problem.

And then the measurement turned out to be a trap, in two separate ways.

**First, it is conditional on the policy that produced it.** The bottom-left reads 3%
occupied - but conditioning on where Pac-Man was shows occupancy rising to 20% *once
Pac-Man goes there*, because ghosts follow him. A planner choosing against the 3% is
choosing against a board that stops existing the moment it acts. Getting that comparison
stated honestly took three attempts: the first mixed per-ghost and any-ghost figures,
the second mixed early-level and late-level phases, and only the third compared like
with like. **Two numbers a model is asked to weigh against each other have to match on
every axis, not just the obvious one.**

**Second, there is selection bias that cannot be removed from the dataset.** The games
were driven by an agent that avoided danger, so the moments it spent in any quadrant are
disproportionately the moments that quadrant was clear. In the early top-right, the
conditional figure comes out *lower* than the unconditional one - 78% against 94% -
which is not a fact about ghosts, it is a fact about the driver. The prior can be used
as a **floor**, never as a forecast.

And then the prior did something nobody predicted. Given numbers saying the top half of
the board is 46-65% occupied with the most recorded deaths, the Goal Loop correctly
refused to go there - **it chose a top quadrant for 1.7% of its decisions, while those
quadrants held 110 of the board's 239 dots.** Pac-Man was in the top half constantly,
but always while escaping or hunting, never on purpose. Nearly half the board was
reachable only by accident, and no game ever finished a level.

The fix was not a better prior. It was **putting something on the other side of the
scale**: a `share_of_remaining_dots` fact, in the same percentage units as the occupancy
figures so the two could actually be compared, and an instruction saying plainly that a
quadrant holding half of what is left has to be entered eventually. Three of ten games
cleared a level immediately afterwards, where none ever had.

**The measurement that made the agent work was also what stopped it finishing.** A prior
describes where the ghosts are. It says nothing about where the points are, and an agent
given only one of those will optimise the wrong thing beautifully.

## Correctness: The Bugs That Looked Like Model Limitations

The most time-consuming category of problem in this project was not model quality. It
was **harness bugs that presented as model limitations**, and they are worth cataloguing
because every one of them would have produced a publishable-looking negative result.

**The cabinet is rotated 90 degrees, and that bit three times.** Pac-Man's video memory
is column-major and the display is rotated, so the horizontal axis is inverted: pressing
LEFT *increases* the raw column number. Every layer that forgot this mirrored the board.
It was caught in the movement tables, then again in the coordinates shown to the model,
and then a third time in the *names of the quadrants* - a region selected on raw columns
was labelled "left" while being the right half of the picture the model was looking at,
and the prompt's own prose about the occupancy figures named the opposite half of the
board from the figures themselves. Fixing the labels raised the model's confidence on
the opening board from 0.72-0.75 to 0.79-0.85, which says the mirroring had been costing
real certainty rather than being cosmetic.

**The agent was playing the attract-mode demo.** The guard for "is the game in play"
checked whether Pac-Man's tile was readable. It is readable during the demo that plays
before a coin is inserted - so **63% of one early run's decisions were made about a game
that was not being played.**

**The board was reported as cleared when a life ended.** The playfield is wiped during
the death-and-respawn animation, which reads as zero dots remaining. The agent was told
the level was complete, and the dots-eaten counter went to minus 167. Four other
explanations were eliminated first, including a plausible-sounding "dots only ever
decrease" filter that would have locked the bad zero in permanently.

**Local models returned empty responses five different ways**, every one of which looked
like the model being incapable. Reasoning models spend their token budget on hidden
thinking and return *nothing* when it runs out, so an output cap that is generous for a
non-reasoning model starves a reasoning one completely.

**A validation guard was in the wrong place and the test agreed with it.** One model
rejects a temperature setting at *invoke* time rather than at construction, so every
decision raised, the runner substituted a hold, and Pac-Man drove into a wall and stayed
there. The unit test passed because the fake client raised in its constructor - **the
test encoded the same wrong assumption as the code it was testing.** That happened three
times in this project in different forms, including one test whose docstring asserted
the buggy behaviour as correct, and two that assumed a maze row was a straight corridor
when it has a wall in the middle of it.

**The router minimised distances Pac-Man could not travel, and it decided the headline.**
Every distance field was computed on the undirected maze, but Pac-Man cannot reverse
direction, so a dot one tile behind him was scored as one step away when the real path
was twenty-one. One life scored zero across 23 decisions while circling past the same
dots, and two diagnoses read from the decision records were wrong first, because the
facts on a plan are frozen when it is made and a repeated snapshot looks like a
measurement. Fixing it lifted both model planners by about 700 points over 100 games
and reversed the project's main comparison (see *Results*). This one did not present as
a model limitation so much as a model *verdict*: for a hundred games it read as proof
that the model added nothing over arithmetic.

The general shape: **a harness bug and a model limitation produce the same symptom - bad
play - and the harness is the cheaper hypothesis to test.** Any benchmark of this kind
that does not instrument the harness as carefully as the model is measuring their sum.

## Results

**Matched conditions: 100 games per arm, identical seeds 1337-1436, human speed, no
pausing.** This is the only internally consistent comparison in the project and the
format every result from here on should use. The three planner arms were run twice: once
on the original router, and again after the routing bug described below was fixed. The
table is the second run. `ghost-aware` and `dot-seeker` do not use that router, so their
rows are unchanged.

| agent | n | mean | median | sd | best | cleared L1 | reached L3 | dots/game | bonus lives | cost |
|---|---|---|---|---|---|---|---|---|---|---|
| `jev-planner` (typed model picks goals) | 100 | **5,174** | **4,980** | 1,675 | 11,980 | 31% | 0 | **253** | 1 | $0.73 |
| `code-planner` (hand-written ranking) | 100 | 4,362 | 4,190 | 1,484 | 10,320 | **37%** | 2 | 248 | 1 | $0 |
| `haiku-planner` (text model picks goals) | 100 | 4,172 | 3,635 | 2,345 | **13,140** | 22% | **3** | 227 | **5** | $6.80 |
| `ghost-aware` | 100 | 3,757 | 3,515 | 1,397 | 9,910 | 8% | 0 | 194 | 0 | $0 |
| `dot-seeker` | 100 | 3,102 | 2,840 | 1,071 | 6,870 | 33% | 1 | 240 | 0 | $0 |

On identical seeds, 95% bootstrap intervals:

| comparison | difference | verdict |
|---|---|---|
| `jev-planner` − `code-planner` | **+812 [+372, +1,247]** | **distinguishable** |
| `jev-planner` − `haiku-planner` | **+1,002 [+429, +1,547]** | **distinguishable** |
| `code-planner` − `haiku-planner` | +190 [−373, +714] | not distinguishable |
| `jev-planner` − `ghost-aware` | **+1,418 [+980, +1,844]** | **distinguishable** |
| `code-planner` − `ghost-aware` | **+606 [+194, +995]** | **distinguishable** |
| `haiku-planner` − `ghost-aware` | +415 [−106, +946] | not distinguishable |
| `haiku-planner` − `dot-seeker` | **+1,070 [+582, +1,577]** | **distinguishable** |

The columns matter in different ways. **Mean and median** are hostage to a standard
deviation of 1,000-2,300, so differences under about 500 points are not resolvable at
n=100 - resolving a 10% effect would need roughly 150 games an arm. **Cleared L1,
reached L3 and bonus lives are categorical** and separate the agents more cleanly.
**Dots per game** is the honest measure of board coverage, because score can be inflated
by a single well-worked frightened window.

*Orientation only, not comparable with the table above: lockstep runs and single games.*

| agent | n | mean | best | conditions |
|---|---|---|---|---|
| `ghost-aware-sparse` | 220 | 4,262 | 12,490 | lockstep, trigger variant |
| `random-intersection` | 220 | 1,868 | 4,800 | lockstep |
| `random-walk` | 220 | 772 | 2,080 | lockstep |
| Haiku 4.5, reactive | 1 | 2,000 | 2,000 | human speed, per-decision calls |
| typed model, one broad question | 1 | 1,420 | 1,420 | human speed |
| typed model, per-direction scores | 1 | 760-950 | 950 | human speed |
| local models, reactive | - | no better than heuristics | - | over 11 s per decision |

### Score and Board Coverage Are Nearly Orthogonal

The five-arm table contains a result that took a free control arm to find, and it
undoes a claim an earlier draft of this paper made twice.

**`dot-seeker` - the simplest useful heuristic, which walks to the nearest dot and does
nothing else - clears level 1 in 33% of games.** That is more often than the typed-model
planner's 31% and four times `ghost-aware`'s 8%, and it eats **240 dots a game**, within
13 of the best planner. And it has the **lowest mean score of every competent agent.**

So clearing boards is not what planning bought, and an earlier version of this paper was
wrong to say it was. Coverage and score come apart:

| | board coverage | score |
|---|---|---|
| `dot-seeker` | good (33% cleared, 240 dots) | **worst** (3,102) |
| `ghost-aware` | **poor** (8% cleared, 194 dots) | solid (3,757) |
| `jev-planner` | good (31% cleared, 253 dots) | **best** (5,174) |

`dot-seeker` eats the board and dies doing it. `ghost-aware` survives and eats ghosts,
scoring well while leaving a third of the board uneaten. They are optimising different
things, and each is good at its own.

**What is actually distinctive about the planners is being good at both at once.**
`jev-planner` and `code-planner` cover the board as well as `dot-seeker` does while
scoring 1,260-2,070 points more, which is the difference between eating the board and
surviving it.

### Is It Jev, Or Is It Models?

That was the question the second goal model was built to answer, and the answer is
layered.

**The typed-decision model is the best goal-chooser measured.** `jev-planner` beats the
hand-written ranking by 812 [+372, +1,247] on the same prompt, the same facts, the same
executor and the same seeds, and beats `ghost-aware` by 1,418.

**The text model is not.** `haiku-planner` is 1,002 points below the typed model with the
interval well clear of zero, and indistinguishable from the hand-written ranking (−190
[−714, +373]) and from `ghost-aware` (+415 [−106, +946]). So it is not "models": it is
this kind of model, or this model, at this latency.

**And it cost 9.3 times more to be worse.** $6.80 against $0.73 for the same 100 games.

**The text model does have one striking strength.** It earned a bonus life in **5 of 100
games** - more than any other agent in the project - and reached level 3 three times.
Its spread is the widest in the table (sd 2,345): when it survives it goes far, and more
often it does not.

**But the text model was not choosing worse. It was choosing slower.** It makes **18
plans a game against the typed model's 30**, because only one request is in flight at a
time and a slow call means triggers fire and are skipped. To separate those, the fast
model was throttled: the same `jev-planner` with ~0.72 seconds added before every plan
call, calibrated until its plan lag, plan rate and discarded plans matched the text
model's - 58 frames against 56, 13.2 plans per 100 decisions against 12.7, 1.78 discards
a game against 1.78.

| | mean | difference |
|---|---|---|
| typed model | 5,174 | |
| **typed model, throttled to the text model's latency** | **4,066** | **−1,108 [−1,590, −641]** |
| text model | 4,172 | throttled − text: −106 [−683, +462] |

Slowed to the text model's speed, the typed model loses 1,108 points - more than the
entire 1,002-point gap - and becomes indistinguishable from the text model. **The gap
between the two models was latency.** At matched speed their judgement cannot be told
apart on 100 games (it could still differ by several hundred points either way).

That changes what the cost line means. The text model did not cost 9.3 times more to
choose worse; it cost 9.3 times more to choose *later*, and in a game where the board
moves sixty times a second, later is worse.

It also qualifies the typed model's win over the hand-written ranking. Throttled, the
typed model is no better than the ranking (−296 [−751, +152]), which answers instantly.
**A model adds value in the Goal Loop only if it answers fast enough.**

The natural next question is the other end of the curve: if ~58 frames of plan lag
costs the typed model a thousand points, what do its own ~20 frames cost? The way to ask
is to pause the game while it answers, so every plan lands on the frame it was requested.
The harness can do that, and it worked mechanically - zero frames of lag, 45 plans a game
instead of 30 - but the run measured nothing, for a reason that belongs in the next
section.

### The Control, and the Bug That Made It Look Like It Won

The honest reading took three hundred-game runs to reach, and each one reversed the one
before.

**The architecture works.** Every reactive, single-shot LLM agent topped out at 2,000.
The three planners average 4,172-5,174, clear level 1 in 22-37% of games, and all three
have reached level 3. Having a plan and committing to it is worth a great deal.

**And planners are the first agents here that regularly earn a bonus life.** Pac-Man
awards an extra life at 10,000 points, which takes clearing level 1 and then making real
progress into level 2. It is a milestone a half-decent human player reaches without
thinking about it, and across the first **3,002 recorded games** in this project it had
happened six times in total. Searching every run:

| agent | games | games earning a bonus life | rate |
|---|---|---|---|
| **`haiku-planner`, directed routing** | 100 | **5** | **1 in 20** |
| `code-planner`, original routing | 102 | 4 | 1 in 25 |
| `jev-planner`, directed routing | 100 | 1 | 1 in 100 |
| `code-planner`, directed routing | 100 | 1 | 1 in 100 |
| `ghost-aware-sparse` | 220 | 3 | 1 in 73 |
| `ghost-aware-dense` | 220 | 1 | 1 in 220 |
| `ghost-aware-frightened` | 440 | 1 | 1 in 440 |
| `ghost-aware` | 767 | 1 | 1 in 767 |
| `dot-seeker` | 669 | 0 | - |
| `jev-planner`, original routing | 102 | 0 | - |
| `haiku-planner`, original routing | 100 | 0 | - |
| every other agent | 880 | 0 | - |

So the bonus life was not unreachable - a few heuristic games had stumbled across it.
What changed is that it stopped being a freak result. That is the cleanest single
statement of what the planning architecture bought, because a bonus life cannot be
accumulated by playing one life well. It requires surviving a board, and then another.

**Whether the model choosing the plans helps took three runs to answer.** The test is to
replace the goal model with a hand-written ranking over the *same* goals, the *same*
measured facts and the *same* executor - one function's difference.

1. **The first hundred games read +1,071 [+448, +1,702] to the hand-written ranking,
   distinguishable** - and were written up as the model's contribution being negative.
   Then building a second goal model required about 1,754 extra tokens of context to
   clear a caching threshold - a scoring table, seven worked goal choices, a weighing
   order - and the first model's hundred games had been played **without any of it.**
2. **Moving that content into the shared prompt and re-running was worth +470 [+43,
   +895]** to the model, and the gap became **+601 [−54, +1,264]**: the code still ahead,
   but not resolved. *The two arms had not been shown the same thing, and the conclusion
   had turned on that rather than on the models.*
3. **Then the router was found to be minimising distances Pac-Man could not travel.**
   Every distance field had been computed on the undirected maze, but Pac-Man
   cannot reverse, so a dot one tile behind him was scored as one step away when it was
   twenty-one (see *Correctness*, above). Fixed and re-run on the same seeds, both models gained (+675 and +766, each
   clear of zero) and the hand-written ranking did not (−738). **The typed-decision model
   now beats the ranking by 812 [+372, +1,247].**

Two of the three verdicts were artefacts of the harness: one of what the arms were shown,
one of how the shared executor measured distance. Neither looked like a harness problem
at the time. Both looked like a finding about models.

The categorical metrics do not all agree with the mean. The hand-written ranking still
clears level 1 slightly more often (37% against 31%) while scoring 812 less; the model
earns its points in how it plays the boards it reaches, not in reaching more of them.

The enriched prompt also showed *how* a model's goal choice improves, which is more
interesting than that it did: energizer goals rose **46%**, hunting **26%**, and the
board-clearing goal **127%**. The scoring table and the worked examples taught it to use
frightened windows and to mop up the last dots - exactly where the points were. Latency
did not move at all.

And the model's own confidence was oddly honest about this. It reported a mean of
**0.454** across those games - below the 0.6 floor its own documentation gives for acting
automatically rather than deferring to a fallback - and on the original router the
fallback did score higher. That gate was deliberately *counted rather than implemented*, so that the score
would stay attributable to one agent. Enriching the prompt moved the mean confidence
barely at all, to 0.476, while moving the score by 470 points: **the model got better
without feeling better**, which is a poor advertisement for self-reported confidence as a
routing signal. On directed routing it no longer even points the right way: the typed
model reports 0.486 and beats the fallback by 812, while the text model reports 0.782
and scores 1,002 less than the typed one.

A smaller trap in the same place. On a single hand-made opening board, the enriched
prompt took confidence from 0.72 to 0.95, which looked like a strong effect and turned
out to describe nothing - the in-game mean moved by 0.02. One state is not a
measurement, which this project has now had to learn at least three times.

One correction the hundred-game runs forced on an earlier draft: **`ghost-aware` does clear
levels** - 8 times in 100 - which an earlier draft of this paper denied. That claim came
from a sample capture in which nothing got below 60 dots remaining, and it was wrong as
a general statement. The real contrast is 22-37% for the planners against 8%, which is
a better finding anyway, and belongs to the architecture rather than to the model.

**It costs about half a cent a game** - measured at $0.0049 across those 100 games,
because the goal model is consulted 20-40 times rather than at every junction. That is
forty times cheaper than the per-decision Haiku agent at $0.22 a game. On the original
router the code planner cost nothing and scored more, which was the awkward part of the
economics. On directed routing, $0.73 per hundred games buys 812 points.

### The Biggest Gain Came From the Fast Loop

After two memory experiments that changed what the planner was told, a census of 2,408
deaths over 800 games asked a different question: what does the *executor* keep getting
wrong? Almost every death was visible - in 80%, the killer was within four tiles and
closing at Pac-Man's last decision. And 14% of all of them were one collision: on his
first life, Pac-Man turned into a six-tile corridor while Pinky, a dozen tiles away, was
heading for its other end. They met in the middle, on the same tile, at the same moment,
game after game. The router charged for a ghost near a corridor's entrance and had no idea
a ghost could be racing for its exit.

The fix is one rule a human player applies without thinking: **before committing to a
corridor, make sure no ghost can reach the far end first.** Added to the executor, with
the planner untouched:

| | mean | cleared level 1 | reached level 3 | dots/game |
|---|---|---|---|---|
| hand-written planner | 4,299 | 31% | 2 | 242 |
| **same planner, corridor race check** | **6,226** | **75%** | **12** | **355** |
| typed model planner | 5,280 | 36% | 0 | 258 |

+1,928 points [+1,376, +2,476] over 100 matched games, free, and **946 points clear of the
model** [+418, +1,474]. Deaths at the trap went from 88 first lives to one. It is the
largest single improvement in the project, and it came from the fast loop - the part
that was never asked to think.

**And the model did not benefit from it.** The same rule under the typed model:

| | without the race check | with it |
|---|---|---|
| hand-written planner | 4,299 | **6,226** |
| typed model planner | 5,280 | 5,517 |

+236 [−268, +751] for the model, against +1,928 for the hand-written planner, which now
leads it by **709 [+120, +1,277]**. (A first run of the same arm, a few days earlier,
scored 5,321; the two agree within +196 [−355, +745], and the analysis in this paragraph
was done on that first run.) The rule helped the model's first life by a thousand
points, and its later lives lost almost exactly that. The gap was all dots - points from
energizers, ghosts and fruit were equal - and it was lost in the
endgame: the hand-written planner spends 19% of its decisions mopping up the last
scattered dots, the model 2.4%. A longer first life eats the easy dots; the later lives
inherit a remnant the model never chooses to clear. **Its ceiling was finishing boards,
not surviving them.** This is the third time an executor change has flipped the answer to
"does the model beat the arithmetic", and the third time the flip came from the harness
rather than the chooser.

**Teaching the model the endgame rule fixed the behaviour and not the score.** One
paragraph added to the model's prompt - once the board is nearly clear, finish it rather
than sweep small regions - took its mopping-up share from 2.4% of decisions to 17.4%,
against the hand-written planner's 19%, and its level-1 clears from 37% to 51%. Over 100
games it scored **5,335**, level with the same model without the paragraph (−182 [−723,
+366]), and still 891 [+310, +1,453] behind the hand-written planner. The extra cleared boards
arrive with too few lives left to score on the next one, and the points the model gained
in dots it lost in energizers and ghosts. The endgame was where the gap showed, not where
it came from: what the hand-written planner has is lives in hand when the endgame starts.

Back in the fast loop, the obvious next tactic did not follow. Using the warp tunnel as
an escape - the one place ghosts move at little more than half speed - was tried three
ways, and none beat the race check: over 100 games the plain version scored −191 [−854,
+467], and the gentler versions either cut the wrong pulls or almost never reached the
tunnel. A chase in which the tunnel is within reach rarely stays that way long enough to
use it.

Nor did anything else. Six more targeted tactics followed - a corrected speed for the
fastest ghost, spending the last power pellets deliberately, timing risky regions to the
ghosts' scatter phases, and three fixes for a second recurring trap - and none made an
appreciable difference over 100 games; the closest was within 41 points of the race
check, the worst 590 behind it. What they shared is the lesson: the rate at which
Pac-Man died - about one death every 2,200 frames of play - barely moved whatever was
changed, and most deaths came at a moment when every exit had already been judged lost,
so a rule that steered Pac-Man away from one way of dying handed the death to another. After one large fix, the fast loop had stopped being where the score
was decided.

**So the work moved to the planner, and to the records.** By then 2,377 games had been
recorded, 426,000 decisions with the goal being pursued. Read as rates, they say that
every planner scored at about the same pace - 700 to 840 points per 1,000 frames of play
- and that what separated them was how fast they died: a game's score is mostly how
long its three lives last. Being chased mattered ten times more than the goal: calm,
every goal died at 0.05-0.30 per 1,000 frames; threatened, at 1.3-2.4. An exploring
version of the hand-written planner - one plan in five chosen at random, every menu
logged - then showed something no score could: in **71% of the deaths that came with a
warning, the planner was never asked**. A threat appearing did not trigger a new plan;
the calm plan carried on and the fast loop dealt with the danger alone.

Asking it was worse. Triggering a plan the moment a threat appeared cost 1,725 points
over 100 games [-2,354, -1,090], because the planner's answer was almost always to run
for the tunnel, and a flight begun at that moment was fatal within five seconds 43% of
the time - against 28% for simply carrying on. The fix was the opposite one: **take
"escape" off the menu**. Over 100 games that scored 6,565, the best mean of the project,
with its best single game (18,330) and nine bonus lives against two - +339 [-324,
+1,033], not yet distinguishable on score, but with the scoring rate 9% higher and
survival after a threat unchanged. The goal that was meant to keep Pac-Man alive had
mostly been costing him time.

**Then the records were used to choose.** The exploring planner's menus - every goal on
offer, what each returned when picked at random - trained a model of the chance that a
plan ends in death, and the hand-written planner was given it: keep your own choice
unless another is predicted clearly safer. The model was well calibrated, and acting on
it did what it promised: the death rate fell back to the best measured, and the agent
cleared level 1 more often and ate more dots than any before it. It also scored more
slowly, by almost exactly as much, and finished at 6,302 - level with the planner it
improved on. Measured against the choices it passed over, the hand-written ranking turned
out to sit on a flat ridge between scoring and staying alive: removing `escape` moved it
one way, the learned model the other, and nothing in the planner moved it off. A model of
which goal is safer does not help much when the safer goal is also the slower one.

The typed model took the same change the same way: with escape removed it rose 127
points, not yet distinguishable, and still trailed the hand-written planner by about 900 -
the whole of it in how fast it died. Its logged menus show the choices behind that: it
ran on 28% of its plans, finished boards on a few percent where the ranking did on 27%,
and took power pellets twice as often.

The last test gave the model what the records knew and it did not: for every goal on its
menu, the measured chance of dying within about fifteen seconds if it chose that goal.
It read the number - its choices moved closer to the safest on offer than the
hand-written planner's - and scored 5,908, its best, +264 and not distinguishable. But it
died no less often. Told which choices were dangerous, it picked the safer quadrant and
the safer pellet, and still did not finish boards, and its plans still arrived a third of
a second late. Whatever separates the model from the arithmetic now, it is not knowing
which goal is safer.

One last change closed most of what was left. Given back the endgame rule it had been
taught once before - finish the board rather than sweep small corners of it - the model
now chose to finish on 23% of its plans, against the hand-written planner's 27%, cleared
level 1 in 57% of games, and scored 6,034. Three changes, each too small to measure on
its own - no running away, the measured risk of each choice, finishing boards - added up
to about 500 points, and left the model 531 points behind the arithmetic with an interval
that crosses zero: for the first time since the fast loop learned to check corridor races,
not distinguishably behind. The rule that had moved nothing when the model was fleeing
and taking risky pellets paid once those were gone. What still separates them, by the
records, is how quickly each one's plans arrive.

## What Ten Games Can and Cannot Tell You

A note on method, because it changed how the later work was done.

Four ten-game runs of the same seeds, as the planner was tuned, produced means of
**3,952 / 4,071 / 4,277 / 3,354** with standard deviations of **1,486 / 2,406 / 1,718 /
623.** At those spreads the standard error on ten games is 200-760 points, so
differences under about 1,500 are simply not resolvable. Three of those four runs sit
inside each other's noise. Within a *single* game, the three lives routinely scored
160, 2,230 and 770.

**Those ten-game runs were right for the wrong reason.** They had the model-driven
planner at 4,277 and single games of the code-driven control at 3,250-3,620. A hundred
games per arm on the same code then reversed that, putting the control ahead by 1,071:
at n=10 the standard error is around 540, and a gap that size was invisible beneath it.
The hundred-game order was itself reversed again once the routing bug was fixed, and the
model is now ahead - but the ten-game runs were measured on the broken router, where the
hundred games say the control was ahead. Agreeing with the final answer is not the same
as having measured it.

It happened again at the end. The endgame prompt's ten-game check averaged 7,755 -
3,087 points over its control on the same seeds, interval well clear of zero, the best
ten-game mean of the project. The same ten seeds averaged 5,999 inside the hundred-game
run, and the hundred games put it level with the control. Fixing the seeds fixes how a
game starts, not how it goes: when the emulator runs in real time beside the agent, a
rerun of the same seeds is a fresh sample.

Pooled across the three planner arms on directed routing the standard deviation is about
1,870, so resolving a 10% effect needs about **210 games per agent**: at 100 games the
812-point gap between the two strongest planners is resolved, and the 190-point gap
between the hand-written ranking and the text model is not.

If there is one transferable lesson in this project, it is that **an agent architecture
cannot be evaluated at the sample sizes that feel sufficient while you are building
it.** Every intermediate decision in this work was made on three to ten games, and the
one measurement large enough to be trusted contradicted the accumulated impression of
all of them.

What ten games did resolve reliably was never the score:

- **categorical capability** - 0 of 10 games reaching level 2 against 3 of 10 is not a
  noisy measurement;
- **per-goal death rates normalised per 100 decisions**, which exonerated the goal that
  looked guiltiest. It accounted for 12 of 26 deaths, and per decision that was 2.8 -
  middling, against 6.2 and 3.8 for two of the power-pellet goals - while it had the
  *highest* dots per decision of all eleven goals. Its deaths were **exposure**: it
  simply had more decisions than anything else. Without the normalisation the obvious
  fix would have been applied to the wrong thing, and the real fault - a pursuing ghost
  that holds its distance reading as harmless - would have been missed;
- **mechanism counters** - goals completing rather than timing out went from 7 times in
  ten games to 116; frightened windows that scored nothing went from 7 of 26 to 1 of 26.

Further lessons the hard way. A benchmark that timed the same payload repeatedly
measured **prompt caching rather than work**, reporting 50 ms for something that takes
121 ms on varying input. And an offline harness built to test whether a navigation
heuristic helped **had no ghosts in it** - which removed the only thing the heuristic
interacted with, so it correctly measured no effect, and the change it justified made
the agent eight times less efficient in real play. **Isolating a component whose entire
function is interaction will reliably tell you it does nothing.**

And a third, from the latest run. **Freezing the clock collapsed the sample.** The
paused run gave a hundred seeds and produced **ten distinct games** - one score appeared
56 times. Pac-Man's ghosts are deterministic given his inputs, and in real
time every game diverges only because the agent's latency jitters by a frame or two;
pause the game and that source of variation disappears with the latency, leaving ten
genuinely different games counted as a hundred. The earlier paused runs of heuristic
agents were fine, because those agents draw on the seed themselves. A sample is only a
sample if something actually varies between its members, and the thing that varied here
was the very thing the experiment removed.

## Replaying the Pattern: An Agent Built on the Game's Determinism

Every agent above judges situations: it looks at where the ghosts are and decides what
to do next. Expert human players mostly do not. Pac-Man's ghosts are
deterministic given his inputs - the same moves on the same frames produce the same
ghosts - so a route that clears a level once clears it every time it is replayed
exactly. These routes are called patterns, and the well-known ones are on video.

`code-pattern-apple` replays three of them, taken from YouTube recordings of human play:
the "cherry" pattern on level 1, the "mid-fruit" pattern on levels 2-4 (strawberry and
the two orange levels), and the "apple" pattern on every level from 5. A tracker reads
Pac-Man's tile on each video frame; the path is cleaned (gaps filled, a one-tile reversal
the tracker missed restored, the last dots reached nearest-first) and saved as a list of
tiles. The agent is asked every frame, holds the move the route makes at the next corner
before Pac-Man reaches it, and hands over to `code-planner-no-escape` - the best planner
- when a life is lost, when Pac-Man leaves the route, or when the route ends. Each new
level starts its route afresh, because a new level restarts the ghosts. Extracting the
first route also turned up a maze bug: six tiles of the corridor under the ghost house had
been captured as wall, because the "READY!" banner sits on them. Fixing it moved neither
leading planner (−23 and −119 points, both inside noise), so the earlier rows stand.

**100 games, the same seeds, at human speed:**

| agent | mean | 95% CI | median | best | cleared level 1 | reached level 5 | deaths per 1,000 frames | points per 1,000 frames |
|---|---|---|---|---|---|---|---|---|
| **`code-pattern-apple`** | **18,293** | 15,580-21,332 | **13,425** | **90,390** | **100%** | **25** | **0.325** | **1,622** |
| `code-planner-no-escape` (fixed maze) | 6,542 | | 6,305 | 15,680 | 73% | 0 | 0.459 | 971 |

The difference is **+11,751 [+8,980, +14,860]**, and the pattern agent scores higher on
92 of the 100 seeds. It cleared level 1 in every game and reached level 3 in 89; no
planner reached level 5 in 100 games, and it did so in 25. It also breaks the regularity
that bounded every planner: they all scored at about the same pace, so their scores
were mostly how long their lives lasted. The pattern agent scores 1.7 times as fast and
dies 30% less often per frame, because it eats the board in an order a human found to be
safe and spends no time escaping while it follows the route.

**Where the routes break is where the timing is not exact.** Each level's route either
runs to its end or stops:

| level | route ran to its end |
|---|---|
| 1 (cherry) | **100 of 100** |
| 2 (strawberry) | 32 of 100 |
| 3 (orange) | 17 of 89 |
| 4 (orange) | 17 of 60 |
| 5 and on (apple) | **101 of 108** |

The failures on levels 2-4 sit at the same few tiles - 268 or 259 on level 2, and 129
on both orange levels - and are not latency jitter. The bridge to the emulator lets the
agent see every second frame, and its input lands two frames after the state it answered.
A lockstep game, with emulation paused for each reply, replays the same routes with no
death; a lockstep game given the realtime timing on purpose dies at exactly those tiles,
every time. A pattern is a sequence of frame-exact turns, and on the mid-fruit levels
the ghosts pass close enough that two frames decide it. Holding turns earlier, by
predicting where Pac-Man will be when the input lands, made it worse. What is left to
try is a bridge that answers within the frame, or per-spot corrections tested in the
deterministic lagged game.

**This is not a better chooser.** The pattern agent makes no judgement at all while it
follows a route; it wins by exploiting a property of the game - determinism - that no
amount of judging situations recovers. That is the same lesson the project kept learning
from the other side: the facts that decided the score were facts about the game the
harness could know exactly, and the biggest gain came from using one of them directly
rather than asking anything, model or arithmetic, to estimate it.

## Where It Stands

Every row is 100 games on the same seeds, at human speed, after the routing fix:

| agent | what chooses the goals | executor | mean | cleared level 1 | dots / game | deaths per 1,000 frames |
|---|---|---|---|---|---|---|
| **pattern replay, then the ranking** | a recorded human route | race check (after hand-over) | **18,293** | **100%** | ~1,025* | **0.325** |
| **hand-written ranking, no escape** | arithmetic | race check | **6,565** | 72% | 356 | 0.458 |
| hand-written ranking + learned death model | arithmetic + a model fitted on its records | race check | 6,302 | **77%** | **371** | 0.435 |
| hand-written ranking | arithmetic | race check | 6,226 | 75% | 355 | **0.433** |
| **typed model, no escape, measured risks, endgame rule** | language model | race check | **6,034** | 57% | 304 | 0.517 |
| typed model | language model | race check | 5,517 | 34% | 260 | 0.527 |
| typed model | language model | original | 5,280 | 36% | 258 | 0.553 |
| hand-written ranking | arithmetic | original | 4,299 | 31% | 242 | 0.528 |
| text model (Haiku) | language model | original | 4,172 | 22% | 227 | 0.776 |
| `ghost-aware` heuristic | none | - | 3,757 | 8% | 194 | - |
| `dot-seeker` heuristic | none | - | 3,102 | 33% | 240 | - |

Death rates come from each agent's own decision records; for the three agents on the
original executor they are pooled over every game recorded for that agent.
\* The pattern replay was measured on the fixed maze, and its dots are counted from the
score's changes frame to frame; it reaches later levels, so its dots are not comparable
with the planners' level-1-and-2 counts.

A two-loop agent - a slow planner choosing tactical goals, fast code executing them - is
what plays Pac-Man well among agents that judge situations, and every single-shot
language-model configuration scored less than half as much. **The best agent overall
judges nothing while it plays:** replaying human patterns recorded from video, then
handing over to the ranking, averages 18,293 - nearly three times any planner, +11,751
[+8,980, +14,860] over the best one - because the ghosts are deterministic and a route
that cleared a level once clears it again if its turns land on the same frames. **Among
the planners, the best has no model in it:** the hand-written ranking, over an executor
that checks corridor races, with "escape" taken off its menu, averages 6,565. **The
typed model is now level with it** - 6,034, 531 points behind with an
interval that crosses zero (−1,269 to +161), and 192 behind the ranking that still has
escape (−810 to +452).

**One large gain, and then a ridge.** The corridor race check was worth +1,928 to the
hand-written planner, the only change in the project measured clearly at that size.
Fourteen further tactics in the fast loop and half a dozen changes to the planner after it
were each worth at most a few hundred points, positive or negative, and none was
distinguishable on its own. The rates say why. Every planner scores at about the same
pace, 700-840 points per 1,000 frames of play, so a game's score is mostly how long its
three lives last; and the hand-written planner sits on a flat ridge between scoring and
surviving - removing escape moved it towards scoring, a learned model of risk moved it
towards surviving, and neither moved it off.

**What the model adds depends on everything around it.** Over the original executor the
typed model beat the ranking by 982 points; over the race check it trailed by 709; with
three changes to what it was offered and told - no escape, the measured risk of each
choice, the endgame rule - it closed to within noise. None of those changed the model.
Each flip in "model against arithmetic" came from the harness: what the agents were shown,
how distance was measured, which goals were on the menu, what the prompt said. The model's
judgement was never the thing that moved most.

What still separates the two is not which goal is chosen - by the records' own death
model the typed model's picks are now as safe, relative to what was on offer, as the
ranking's - but how fast a plan arrives. The ranking answers in microseconds; the model's
plans arrive a median of 20 frames after they are asked for, and about one in twenty is
discarded as stale. Slowing the model to the text model's speed once cost about 1,100
points, so latency has a measured price here, and it is the last gap the records point to.

That is not a result for or against language models. It is a result about **where the
uncertainty actually lives.** Everything the model was asked to judge here was a function
of facts the harness could measure exactly, and once those facts were extracted, routed
and offered properly, the margin between a model and a careful ranking was a few hundred
points either way. The open question is what happens when the facts cannot be extracted,
which is the ordinary case outside an emulator with a documented memory map.

**And it learned, a little, from its own records.** The first attempt at memory failed
usefully: ghost-occupancy figures measured under the agents' own play cost both planners
about 450 points (−457 [−881, −41] and −445 [−897, +22]), because a ghost being somewhere
in a quadrant is not the same as that quadrant being dangerous, and ghosts follow Pac-Man,
so a figure measured on yesterday's traffic stops being true when the agent acts on it.
The second remembered how commitments turned out instead. An exploring planner chose one
plan in five at random and logged every menu, and a model fitted on 13,615 of those plans
learned the chance that a choice ends in death - calibrated on games it never saw, once
its horizon was long enough not to mistake a power pellet for safety. Given to the ranking
as a rule it moved the trade-off and not the score; given to the typed model as a fact, it
was read, used, and worth +264, not yet distinguishable. Memory of consequences reached
the choices. Whether it can reach the outcome, in a game where the safer choice is so often
the slower one, is still open.

## Appendix: The Canonical Results Table

Every 100-game arm in the project, on the same seeds (1337-1436), at human speed, on
directed routing. "Cleared L1" is the share of games that finished level 1; "reached L3"
is a count of games; "bonus" is the number of games that earned a bonus life;
"life-1 trap deaths" counts first lives lost to the opening trap.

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
control reproduced its earlier run within +106 [−340, +549]). `ghost-aware` and
`dot-seeker` do not use the shared router and carry forward from earlier runs. Costs
are OpenRouter credit for the typed model and Anthropic for Haiku.

† The run of 2026-10-09, with menus logged and play unchanged; it reproduced the earlier
run of 2026-10-07 (5,321) within +196 [−355, +745].

‡ Not a planner: it replays recorded human routes and hands over to
`code-planner-no-escape`. Measured on the fixed maze; every other row was measured with
the six tiles under the ghost house walled off, and reruns of the two leading planners on
the fixed maze moved them by −23 and −119, inside noise. Its dots are counted from the
score's changes frame to frame, and it reaches later levels, so that column is not
comparable; the trap-death column is a planner measure and is not computed for it.

Pooled across the planner rows the sd is about 1,840 points, so about 140 games an arm
would resolve a 10% difference at the top of the table; with 100, differences under
about 700 points are not resolvable (see the intervals quoted in the text).

## Appendix: What `code-planner-no-escape` Adds to `code-planner`

`code-planner` is the control for the language-model planners: the same goal menu, facts,
triggers and routing as `jev-planner`, with the model replaced by a fixed, hand-written
ranking of the goals. `code-planner-no-escape` is that agent with two changes, one in each
loop, and the planner's ranking otherwise untouched:

1. **The corridor race check, in the fast loop** (the whole of `code-planner-tactics`,
   below). Before Pac-Man commits to a corridor, the executor checks whether the nearest
   killer ghost can reach the corridor's far end no later than he can, and if so charges
   that move 200 - more than any detour, less than walking into an occupied tile.
2. **`escape` taken off the goal menu, in the slow loop.** `escape` - break contact and
   head for the tunnel row - is never offered, so when a threat appears the planner keeps
   the plan in force and leaves the threat to the executor's own danger costs and the race
   check. The menu otherwise is the same.

It also logs every menu it is shown, which changes nothing in play.

| 100 games, same seeds | mean | cleared level 1 | dots / game | deaths per 1,000 frames |
|---|---|---|---|---|
| `code-planner` | 4,299 | 31% | 242 | 0.528 |
| `code-planner-no-escape` | **6,565** | **72%** | **356** | **0.458** |

`code-planner-no-escape` − `code-planner`: **+2,266 [+1,650, +2,918]**, distinguishable.
Of that, the race check accounts for +1,928 (below), and taking escape away for a further
+339 [−340, +1,036], which 100 games cannot separate from zero. What escape's removal
changed measurably was the pace: escape held 12% of decisions while scoring 164-256 points
per 1,000 frames, and without it the scoring rate rose 9% (708 to 773 points per 1,000
frames of decisions) while survival after a threat appeared did not change (a death
within 300 frames of 29.2% of threats, against 28.0% with escape on the menu). Escape had been a sink, not a shelter.

## Appendix: What `code-planner-tactics` Adds to `code-planner`

One change, in the fast loop, with the planner untouched: the **corridor race check**.
`code-planner`'s worst failure was a single commitment - turning down into the six-tile
corridor below the tunnel row with Pinky about twelve tiles away and closing on its far
end, so that they met head-on - which caused 340 of its 348 opening-trap deaths. The
executor's old check only charged a ghost within six tiles of a corridor's *entrance*,
true in 5 of the 348, so it could not see a ghost racing for the exit.

The race check charges a move 200 when the nearest killer's distance to the far end of
the corridor the move commits to is no more than Pac-Man's: the run's length, plus an
eighth of a tile per dot on the way (eating slows him), plus a one-tile margin. It counts
tiles, not frames, because ghosts measured no slower than Pac-Man in a clear corridor.
The charge outweighs any detour but stays below the cost of an occupied tile, so a
trapped Pac-Man still ranks his options. It fires on 28% of decisions, far more often
than the trap alone explains, because it guards every corridor commitment.

| 100 games, same seeds | mean | cleared level 1 | dots / game | first lives lost to the opening trap | frames / game |
|---|---|---|---|---|---|
| `code-planner` | 4,299 | 31% | 242 | 88 | 4,653 |
| `code-planner-tactics` | **6,226** | **75%** | **355** | **1** | **7,327** |

`code-planner-tactics` − `code-planner`: **+1,928 [+1,391, +2,462]**, distinguishable -
the largest gain measured for any single change in the project. The trap went from 88
first-life deaths to 1, first lives earned 2.4 times the points, games ran 57% longer, and
level-1 clears more than doubled. Every later tactic built on top of it, including
`code-planner-no-escape`.
