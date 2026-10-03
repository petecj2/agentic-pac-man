# Sample game-state frames

What `llm-stateless-board` actually sends a model, captured from a real game
(seed 20001, level 1, all three lives).

Each `NN-*.md` is one decision frame: a short header of context, then the payload
**verbatim** — one line of JSON, then 32 lines of board. That is the whole message;
the model gets this and the system prompt in `system-prompt.md`, and nothing else.

| file | why it is here |
|---|---|
| `01-first-decision.md` | the opening move, board untouched |
| `02-early-full-board.md` | over 200 dots left |
| `03-ghosts-loose.md` | three ghosts out of the house, none edible |
| `04-frightened-blue.md` | just ate an energizer — ghosts are `B`, and the eaten `O` is visibly gone |
| `05-frightened-flashing.md` | the window is ending — ghosts are `W` |
| `06-board-half-cleared.md` | mid-level, `-` showing where Pac-Man has been |
| `08-last-life.md` | `lives` down to 1 |

`all-frames.jsonl` has all 72 decision frames from the game, one JSON object per
line, with the same fields plus the board as a string.

There is no `07-board-nearly-cleared`: nothing in this game got below 60 dots
remaining. No policy in the project has yet cleared a level, so the late-level
board — where most dots are gone and `-` dominates — is a state we have never
actually observed. Worth knowing, since that is exactly the regime where
`dot-seeker`'s distance-to-nearest-dot stops being degenerate.

## Reading the board

```
#  wall              .  uneaten dot        -  floor, already cleared
O  energizer         P  Pac-Man
G  lethal ghost      B  edible ghost       W  edible but flashing
```

Row 0 is the top; row and column indices line up with `tile`, so `tile: [18, 24]`
puts `P` at row 24, column 18. Ghosts shut inside the house are **not drawn** —
they cannot reach Pac-Man, so they are left out of both the board and the JSON.

**Columns are screen-aligned, which is a flip of the hardware.** In `maze.STEPS`,
measured, pressing `LEFT` *increases* the raw column index, because the monitor is
rotated 90° in hardware. Everything here is presented as `27 - column` so that
`LEFT` means a smaller column, as it reads on screen. Without that flip a model
would conclude a ghost at a higher column was to its right and steer into every
threat it meant to avoid.

## Regenerating

Driven by `ghost-aware`, not by an LLM. The payload is a pure function of
`GameView`, so the frames are byte-identical to what the LLM rung sees, and a
competent driver reaches frightened mode and clears real dots instead of dying in
the first corridor — it also needs no GPU. Captured in lockstep and unthrottled
because only the states matter here, not the timing.
