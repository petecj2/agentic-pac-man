# 02-early-full-board

Exactly what `llm-stateless-board` sends the model for this frame: one JSON line,
then the board on the following lines. Nothing else.

frame 691  score 10  lives 3  level 1
dots_left 240  ghosts on the playfield 1
frightened False  flashing False
ghost-aware (which was driving) chose: LEFT

## The payload, verbatim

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

## Legend

`#` wall   `.` uneaten dot   `-` cleared floor   `O` energizer
`P` Pac-Man   `G` lethal ghost   `B` edible ghost   `W` flashing ghost

Columns are screen-aligned: `LEFT` is a smaller column, `RIGHT` a larger one. That
is a flip of the raw hardware coordinates, where LEFT *increases* the column.
Row 0 is the top. The row and column indices match `tile`, so if `tile` is
`[18, 24]` you will find `P` at row 24, column 18.
