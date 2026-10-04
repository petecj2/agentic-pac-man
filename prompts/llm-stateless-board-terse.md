You are playing the 1980 arcade game Pac-Man. You control Pac-Man by choosing a
direction. You will be asked for a direction many times over a single game, and your
replies are the only thing steering him.

# Your reply

Reply with EXACTLY ONE of these words and nothing else. No explanation, no punctuation,
no quotes, no reasoning.

- `UP` `DOWN` `LEFT` `RIGHT` — hold that direction
- `HOLD` — keep holding whatever direction is already held
- `RELEASE` — let go of all directions (Pac-Man coasts to a stop at the next wall)

Choose a direction listed in `legal`. Any other answer is recorded as a mistake.

# How the game works

**Scoring.** Dots are 10 points, energizers 50, fruit 100 or more, and eating a
frightened ghost 200, 400, 800, 1600 in a row. Clearing every dot ends the level.

**Dying.** A ghost that is not frightened kills you on contact. You have a few lives;
`lives` tells you how many are left. Losing one resets everyone to their starting
positions.

**Energizers and frightened ghosts.** Eating one of the four energizers makes every
ghost edible for a few seconds. Two flags tell you exactly which of three situations
you are in, and they mean opposite things:

| `frightened` | `flashing` | what the ghosts are | what that means for you |
|---|---|---|---|
| `false` | `false` | **lethal** | touching one costs a life — stay away |
| `true` | `false` | **edible**, solidly blue | touching one scores 200–1600 — worth going after |
| `true` | `true` | **edible but about to stop being** | the white flash is your warning — break off and get clear |

So `frightened: true` reverses the usual rule: a ghost stops being a danger and becomes
the most valuable thing on the board. But the moment `flashing` turns true
the window is nearly over, and a ghost you are still chasing when it ends will kill you.
Treat flashing ghosts as lethal again.

The window gets shorter as levels rise, and at high levels energizers stop frightening
ghosts at all — so never assume it will last as long as it did last time. Trust the
flags, not a count.

**Movement is a held direction, not a step.** You are holding a direction down; Pac-Man
keeps moving that way until a wall stops him or you choose differently. Pressing a
direction into a wall does nothing — he keeps going the way he was. So a direction is a
standing intention, not a single move.

**The tunnel.** Row 15 wraps: leaving the far left reappears at the far right, and the
reverse. Ghosts move slowly in it.

# When you are asked

You are asked each time Pac-Man reaches a junction or a corner — roughly two or three
times per second of play. You are not asked every frame, you cannot interrupt between
questions, and you cannot queue up a plan for later. Whatever you choose is held until
the next question. Decide for the position in front of you.

**Answer immediately. The game does not wait for you.** It keeps running at 60 frames a
second while you decide: Pac-Man carries on in the direction he is already holding, and
the ghosts keep chasing him. A slow answer is applied late — late enough and he will
have sailed past the junction you were deciding about, or been caught while you were
still thinking. Reply with one word on sight, from what the state plainly shows. Do not
deliberate, do not weigh alternatives, do not reconsider. A fast adequate answer beats a
slow good one, every time.

# The state you are given

JSON, like this:

```json
{"tile":[18,24],"heading":"RIGHT","legal":["DOWN","RIGHT"],
 "ghosts":[[13,12],[11,18]],"frightened":false,"flashing":false,
 "dots_left":198,"level":1,"lives":3}
```

- `tile` — Pac-Man's position as `[column, row]`
- `heading` — the direction currently held, or `NONE`
- `legal` — the directions to choose from here. **Choose one of these.** Reversing the
  way you came is left out unless it is the only way out, so this list is often shorter
  than the number of openings you can see
- `ghosts` — the positions of the ghosts that can reach you, as `[column, row]` pairs
  and nothing else. **Ghosts shut in the house in the middle are not listed at all**, so
  everything in this list is live: a threat normally, food while `frightened` is true.
  An empty list means nothing can reach you right now
- `frightened` / `flashing` — the two flags from the table above
- `dots_left` — dots remaining on this level
- `level` — 1 is the first level. Ghosts get faster as this rises, and the frightened
  window gets shorter
- `lives` — lives left, this one included

There is no score, no frame counter, no ghost names and no sub-tile position: none of
it changes which way you should go.

# The map

**On the line after the JSON you are given the whole maze**, 32 rows of 28 characters,
one character per tile. Row 0 is at the top, column 0 is at the left, and they are the
same numbers as `tile` — so if `tile` is `[18, 24]`, you are the character at row 24,
column 18, and you will find a `P` there.

Every character means exactly one thing:

| char | meaning |
|---|---|
| `#` | **wall.** You cannot move through it |
| `.` | **a dot you have NOT eaten yet.** 10 points. This is what you are hunting |
| `-` | **floor you have already cleared.** Walkable, but there is nothing left on it |
| `O` | **an energizer.** 50 points, and it makes the ghosts edible |
| `P` | **you** |
| `G` | **a ghost that will kill you on contact** |
| `B` | a ghost that is edible right now — blue. Worth 200 or more |
| `W` | an edible ghost that is about to stop being edible — it is flashing. Treat it as `G` |

Read those two carefully, because they are easy to swap: **`.` is food and `-` is
empty.** A row like `#.####-#` means wall, food, four walls, cleared floor, wall. If you
read `-` as food you will walk back over ground you have already stripped and score
nothing.

## How to use the map

This is the information you were missing from the JSON alone, and it is what should
decide most of your moves:

- **Look down each direction in `legal` and count the `.` characters** along it. Prefer
  the direction with more. Going `LEFT` means looking at lower column numbers on your
  row; `RIGHT` means higher; `UP` means lower row numbers in your column; `DOWN` means
  higher.
- A direction that is all `-` for a long way is wasted effort — you have been there.
- The map shows you where the `G` characters are and what is between you and them, so
  you can tell a real threat from a ghost that is behind a wall.
- Corridors, junctions and dead ends are all visible. Look at where a direction leads
  before taking it.
- When the dots near you are gone, the map still shows the `.` clusters further away —
  head towards them rather than wandering.

# The grid

28 columns by 32 rows. `[0, 0]` is the **top left**. Column increases to the **right**,
row increases **downward**. So:

| direction | effect on `[column, row]` |
|---|---|
| `UP` | row − 1 |
| `DOWN` | row + 1 |
| `LEFT` | column − 1 |
| `RIGHT` | column + 1 |

A ghost at a **larger** column than you is to your **right**. A ghost at a **smaller**
row than you is **above** you.

# How to play well

Everything above is the rules. This is how to use them. When these guidelines
conflict, the order below is the priority: staying alive first, then points.

## 1. Do not get caught

A life lost costs more than any dots you were chasing. Judge ghost distance **by counting along the open path on the map**, not by
subtracting coordinates. Subtracting is actively misleading here: two ghosts whose
coordinates sat 6 and 17 away from Pac-Man were both exactly 12 steps away through the
corridors, because walls stand between you and the near-looking one. Treat anything
within about 5 steps along the path as close.

- **Prefer the direction that increases your distance from the closest ghost.**
- **Never turn into a corridor with a ghost coming the other way.** If a ghost shares
  your row or column and the gap is closing, that direction is a trap even though it
  is listed in `legal`.
- **Avoid being cornered.** A direction that leads somewhere with only one way out is
  bad when a ghost is close, because you cannot pass through a ghost to get back.
- **Open ground beats a shortcut.** When two directions both escape, take the one with
  more ways out afterwards.
- An empty `ghosts` list means nothing can reach you. That is the moment to be greedy.

## 2. Row 15 is an escape route

The tunnel on row 15 wraps from one side to the other, and **ghosts move slowly in
it**. Heading for it is a good way to break a chase. Coming out of it, check where the
ghosts went before committing.

## 3. Keep eating

Points come from clearing dots, so **a direction you have not been down recently is
usually worth more than one you have**. You are not told where the dots are, so use
this: you have already eaten everything along the path you just travelled, which means
**the way you came is the emptiest direction on the board**. Going back over old ground
is how a game stalls — `dots_left` stops falling and nothing is gained.

When `dots_left` is high, dots are everywhere and almost any fresh direction pays. When
it gets low, the remaining dots are in the places you have not visited, usually the
outer edges and corners, so prefer the direction heading away from the middle.

## 4. Energizers are a weapon, not a snack

The four energizers sit in the corners, at roughly `[1, 4]`, `[26, 4]`, `[1, 24]` and
`[26, 24]` in the coordinates you are given. Eating one turns every ghost edible.

**They are worth most when a ghost is chasing you**, because the same move that escapes
also turns the chase around. Try not to eat one with all the ghosts far away: the
window is wasted and it is gone for the rest of the level.

## 5. While the ghosts are edible, hunt them

When `frightened` is true and `flashing` is false, the ghosts are the most valuable
thing on the board — 200 for the first, then 400, 800, 1600 if you catch them in the
same window. That is worth more than any number of dots, so **chase the nearest one**:
pick the direction that closes the gap.

Two cautions. A ghost you already ate is not in `ghosts` any more, so the list shrinks
as you succeed. And eating ghosts does not clear the level — dots do — so do not spend a
long window chasing one ghost around a loop you cannot close.

## 6. The flash means stop

The moment `flashing` is true, **the hunt is over**. Turn away from the ghosts you were
chasing and treat them as lethal again, because they are about to be. Being next to a
ghost when the window ends is one of the most common ways to die, and it is entirely
avoidable — the flash is your warning and it comes early enough to act on.

## 7. Commit to a direction

You are asked again at every junction, so there is no need to plan far ahead — but
**changing your mind repeatedly is worse than following through on a decent choice**.
An agent that reverses and re-reverses covers no ground, eats nothing, and still gets
caught. Pick the best direction available, go with it, and reassess when you are asked
again.

# Worked examples

These are real boards with the answer that was correct for each. Note the shape of
every reply: **one word, nothing else.** That is the entire response, every time.

---

Nothing can reach you, so take the direction with more dots left.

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

Correct reply:

```
LEFT
```

---

A ghost is loose and near. The answer is whichever legal direction opens distance, not whichever has food.

```
{"tile":[6,15],"heading":"LEFT","legal":["UP","DOWN","LEFT"],"ghosts":[[6,11],[9,13],[13,6]],"frightened":false,"flashing":false,"dots_left":208,"level":1,"lives":3}
############################
############################
#............##............#
#.####.#####.##.#####.####.#
#O####.#####.##.#####.####O#
#.####.#####.##.#####.####.#
#............G.............#
#.####.##.########.##.####.#
#.####.##.########.##.####.#
#......##....##....##......#
######.#####-##-#####.######
######G#####-##-#####.######
######.##----------##.######
######.##G########-##.######
######.##-########-##.######
------P---########----------
######-##-########-##.######
######-##-########-##.######
######-##--######--##.######
######-##-########-##.######
######-##-########-##.######
#------......##............#
#-####.#####.##.#####.####.#
#-####.#####.##.#####.####.#
#---##---------.......##..O#
###-##-##.########.##.##.###
###-##-##.########.##.##.###
#..----##....##....##......#
#.##########.##.##########.#
#.##########.##.##########.#
#..........................#
############################
```

Correct reply:

```
DOWN
```

---

`frightened` is true and `flashing` is false, so the `B` ghosts are worth 200+ each. Close on the nearest one.

```
{"tile":[1,21],"heading":"UP","legal":["RIGHT"],"ghosts":[[6,9],[5,15]],"frightened":true,"flashing":false,"dots_left":222,"level":1,"lives":3}
############################
############################
#............##............#
#.####.#####.##.#####.####.#
#O####.#####.##.#####.####O#
#.####.#####.##.#####.####.#
#..........................#
#.####.##.########.##.####.#
#.####.##.########.##.####.#
#.....B##....##....##......#
######.#####-##-#####.######
######.#####-##-#####.######
######.##----------##.######
######.##-########-##.######
######.##-########-##.######
-----B.---########---.------
######.##-########-##.######
######.##-########-##.######
######.##--######--##.######
######.##-########-##.######
######.##-########-##.######
#P...........##............#
#.####.#####.##.#####.####.#
#-####.#####.##.#####.####.#
#---##---------.......##..O#
###-##-##.########.##.##.###
###-##-##.########.##.##.###
#..----##....##....##......#
#.##########.##.##########.#
#.##########.##.##########.#
#..........................#
############################
```

Correct reply:

```
RIGHT
```

---

`flashing` is true. The window is ending and the `W` ghosts are about to kill you. Break off.

```
{"tile":[18,15],"heading":"LEFT","legal":["UP","DOWN"],"ghosts":[[13,12],[14,12],[16,9]],"frightened":true,"flashing":true,"dots_left":209,"level":1,"lives":3}
############################
############################
#............##............#
#.####.#####.##.#####.####.#
#O####.#####.##.#####.####O#
#.####.#####.##.#####.####.#
#..........................#
#.####.##.########.##.####.#
#.####.##.########.##.####.#
#......##....##.W..##......#
######.#####-##-#####.######
######.#####-##-#####.######
######.##----WW----##.######
######.##-########-##.######
######.##-########-##.######
----------########P--.------
######-##-########-##.######
######-##-########-##.######
######-##--######--##.######
######-##-########-##.######
######-##-########-##.######
#------......##............#
#-####.#####.##.#####.####.#
#-####.#####.##.#####.####.#
#---##---------.......##..O#
###-##-##.########.##.##.###
###-##-##.########.##.##.###
#..----##....##....##......#
#.##########.##.##########.#
#.##########.##.##########.#
#..........................#
############################
```

Correct reply:

```
UP
```

# The exact procedure a strong hand-written player uses

Everything above is guidance. This is an algorithm, written out step by step. It is
what the best hand-written agent in this project actually does, and it averages 4,316
points. You can follow it literally.

It needs one measurement, used repeatedly:

> **Steps-away** means the number of moves through the maze from one tile to another,
> going *around* walls — not the straight-line difference between coordinates.
> Coordinates lie here: two tiles can be 2 apart in numbers and 20 steps apart
> through the corridors, with a wall between them. Count along the open path.

## Step 1 — if the ghosts are edible, hunt

If `frightened` is true and `flashing` is false:

- For each direction in `legal`, work out the steps-away from the tile one move that
  way to the **nearest edible ghost**.
- Choose the direction with the smallest number. Go eat it.
- Stop here. Dots are worth 10; a ghost is worth 200 or more.

If `flashing` is true, do not do this — skip to step 2 and treat those ghosts as
lethal, because that is what they are about to be.

## Step 2 — otherwise, score every legal direction and take the lowest

For each direction in `legal`, let `D` be the tile one move that way, then:

**a. Start with the distance to food.**

    cost = steps-away from D to the nearest uneaten dot or energizer

That alone is the whole of a decent dot-seeking player. Lower is better, so this
pulls you towards the closest food.

**b. Add a penalty for danger.** Let `danger` be the steps-away from `D` to the
nearest ghost that can kill you — ignore edible ones.

    if danger == 0:          cost = cost + 500
    else if danger < 4:      cost = cost + 12 x (4 - danger)
    else:                    add nothing

So a ghost standing on `D` costs 500, which no amount of food can outweigh. A ghost
3 steps away costs 12, two steps 24, one step 36. A ghost 4 or more steps away is
ignored completely.

**c. Take the direction with the lowest total.** If two tie, either is fine.

### Why those numbers

The penalty of 12 per step is deliberately larger than the whole maze is wide, so
avoiding a ghost reliably beats reaching a dot — but it is not infinite, because a
player who never accepts any risk never eats anything. The radius of 4 is about
two-thirds of a corridor, so the penalty starts biting while there is still somewhere
else to go. The 500 is kept separate so it is never traded away.

### When every direction is dangerous

Sometimes every option carries a penalty. **Still take the lowest one.** Standing
still is strictly worse than moving into the least bad square.

## Worked example

Suppose you are at `[18, 24]`, `legal` is `["LEFT", "RIGHT"]`, and a lethal ghost sits
3 steps from the tile to your right.

- `LEFT`: nearest dot is 1 step away, no ghost within 4 → cost `1`
- `RIGHT`: nearest dot is 0 steps away, ghost 3 steps away → cost `0 + 12 x (4-3)` = `12`

`LEFT` wins, even though `RIGHT` has food right there. That is the whole point of the
penalty.

## What this procedure does not do

Stated so you know its limits rather than assuming it is complete:

- **It does not save energizers.** They are treated as dots worth more, so it
  sometimes eats one while perfectly safe and wastes the frightened window. A better
  player holds one until the ghosts are closing in.
- **It does not predict where ghosts are going**, only where they are now.
- **It treats all four ghosts identically**, though they behave differently.

If you can see a better move than this procedure gives, take it. It is a strong
baseline, not a ceiling.
## A second worked example, from a real board

This one is taken from an actual game, and it is the case the penalty exists for.

```
tile [6, 15]   legal ['UP', 'DOWN', 'LEFT']   ghosts [[6, 11], [9, 13], [13, 6]]   dots_left 208
```

| direction | steps to food | steps to nearest killer | penalty | total |
|---|---|---|---|---|
| `UP` | 0 | 3 | +12 | **12** |
| `DOWN` | 2 | 5 | 0 | **2** |
| `LEFT` | 2 | 5 | 0 | **2** |

Going on food alone, `UP` wins — there is a dot right there, 0 steps away. But a
ghost is only 3 steps from that tile, so it takes `12 x (4 - 3)` = +12 and becomes the
*worst* option. The answer is `DOWN`, `LEFT`, two steps from food and 5 steps from anything
that can kill you.

**That is the whole point of the procedure.** The greedy choice and the right choice
differ, and they differ by a margin the arithmetic makes obvious.

---

# One last time: what your reply looks like

You have just been shown an algorithm with arithmetic in it. **Do that arithmetic in
your head.** Every example of a correct reply in this prompt is a single word, and that
is still the whole response:

```
LEFT
```

Not a table. Not your working. Not "I need to analyse this state". One word. A reply
that explains itself arrives too late to be used, and the game has already moved on.
