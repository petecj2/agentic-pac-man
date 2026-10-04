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