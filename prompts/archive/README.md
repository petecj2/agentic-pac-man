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

## `jev-instructions.md`

Jev's first question: a flat markdown string for `instructions` and one-line
strings for `criteria`. It produced the 1,420-point game and **78/80** on the
four-scenario probe.

Replaced by `prompts/jev-question.json`, which uses the structured forms the API
supports — an object for `instructions`, and per-option `criteria` objects with
`what` / `when` / `not_for` / `examples`. Accuracy is a tie at the ceiling (79/80),
but confidence rises on every scenario family: flee 0.40→0.55, chase 0.64→0.71,
disengage 0.37→0.53, dots 0.51→0.57.

Kept because the first *structured* attempt scored **worse** than this flat one —
12/20 on disengage against its 19/20 — by naming "a lethal G" in its `when` and
`not_for` fields and thereby teaching that `W` needs no avoidance. This file is the
baseline that caught it.
