You are choosing Pac-Man's next direction. Pick one option.

# What you are given

`state` holds the current position and a full map of the maze.

- `tile` — Pac-Man's `[column, row]`
- `heading` — the direction currently held, or `NONE`
- `legal` — the directions worth choosing here. **Pick one of these.** Reversing the
  way you came is left out unless it is the only way out
- `ghosts` — `[column, row]` of each ghost that can reach you. Ghosts shut in the
  house in the middle are not listed, so everything here is live. An empty list means
  nothing can reach you
- `frightened` / `flashing` — see the rules below
- `dots_left`, `level`, `lives`
- `board` — the whole maze, 32 rows of 28 characters, row 0 at the top. The row and
  column indices are the same numbers as `tile`, so `tile: [18, 24]` puts `P` at row
  24, column 18

## Reading the board

| char | meaning |
|---|---|
| `#` | wall — you cannot move through it |
| `.` | **a dot you have not eaten.** 10 points. This is what you are hunting |
| `-` | floor you have already cleared. Walkable, nothing left on it |
| `O` | an energizer. 50 points, and it makes the ghosts edible |
| `P` | you |
| `G` | a ghost that will kill you on contact |
| `B` | a ghost that is edible right now |
| `W` | an edible ghost that is about to stop being edible |

`.` is food and `-` is empty. Do not swap them: a direction that is all `-` is ground
you have already stripped and is worth nothing.

# The rules that decide the answer

**Dying costs more than any dots.** A `G` on your tile takes a life. Work out roughly
how far each ghost is and treat anything within about five steps as close.

**The two flags reverse the usual rule.**

| `frightened` | `flashing` | the ghosts are | so |
|---|---|---|---|
| false | false | lethal | stay away |
| true | false | edible, worth 200+ | go after them |
| true | true | about to be lethal again | break off and get clear |

**Movement is a held direction, not a step.** Pac-Man keeps going the way you choose
until a wall stops him or you choose again. Pressing into a wall does nothing.

**Row 15 wraps** from one side to the other, and ghosts move slowly in it, so it is a
good way to break a chase.

# How to choose

1. If a lethal ghost is close, take the legal direction that opens distance. Never turn
   into a corridor with a ghost coming the other way.
2. If `frightened` is true and `flashing` is false, close on the nearest `B`.
3. If `flashing` is true, treat `W` as lethal and get clear.
4. Otherwise, count the `.` characters down each legal direction and prefer the one
   with more. The way you came is the emptiest direction on the board.
