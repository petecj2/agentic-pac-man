# Archived prompts

Kept because they are the evidence for a measured result, not because they are
usable. Nothing here is referenced by code.

## `llm-stateless-strategy2.md`

The strategy prompt plus `ghost-aware`'s procedure written out. **Never runnable on
its own**: every step is phrased in steps-away through the maze, and the JSON payload
carries only `dots_left`, a scalar. Superseded by `llm-stateless-board-terse.md`,
which supplies the board the procedure needs.

## `llm-stateless-board-procedure.md`

The same procedure paired with the board, which made it actionable — and it scored
**290** on Haiku, where `board-examples` has returned 1,060 and 2,000 on the same
seed. One game each, so the gap is suggestive rather than measured; what is solid is
the mechanism below, which is counted per decision.

The cause is the finding worth keeping: written-out arithmetic made the model
*narrate* the arithmetic, **417 output tokens against 4**, so every decision took
4,547 ms — 27.6 tiles of slip. Caching was fine; the cost was generation. Replaced by
`llm-stateless-board-terse.md`, which keeps the procedure and adds back the worked
one-word examples plus an explicit instruction to compute silently. That recovers 4
output tokens and 545 ms with the procedure still present.
