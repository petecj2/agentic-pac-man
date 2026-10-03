# 05-frightened-flashing

Exactly what `llm-stateless-board` sends the model for this frame: one JSON line,
then the board on the following lines. Nothing else.

frame 1197  score 970  lives 3  level 1
dots_left 209  ghosts on the playfield 3
frightened True  flashing True
ghost-aware (which was driving) chose: UP

## The payload, verbatim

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

## Legend

`#` wall   `.` uneaten dot   `-` cleared floor   `O` energizer
`P` Pac-Man   `G` lethal ghost   `B` edible ghost   `W` flashing ghost

Columns are screen-aligned: `LEFT` is a smaller column, `RIGHT` a larger one. That
is a flip of the raw hardware coordinates, where LEFT *increases* the column.
Row 0 is the top. The row and column indices match `tile`, so if `tile` is
`[18, 24]` you will find `P` at row 24, column 18.
