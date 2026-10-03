# 06-board-half-cleared

Exactly what `llm-stateless-board` sends the model for this frame: one JSON line,
then the board on the following lines. Nothing else.

frame 2460  score 1600  lives 2  level 1
dots_left 145  ghosts on the playfield 2
frightened False  flashing False
ghost-aware (which was driving) chose: UP

## The payload, verbatim

```
{"tile":[26,9],"heading":"RIGHT","legal":["UP"],"ghosts":[[24,2],[1,2]],"frightened":false,"flashing":false,"dots_left":145,"level":1,"lives":2}
############################
############################
#G...........##.........G..#
#.####.#####.##.#####.####.#
#O####.#####.##.#####.####O#
#.####.#####.##.#####.####.#
#..........................#
#.####.##.########.##.####.#
#.####.##.########.##.####.#
#......##....##....##-----P#
######.#####-##-#####-######
######.#####-##-#####-######
######.##----------##-######
######.##-########-##-######
######.##-########-##-######
----------########----------
######-##-########-##-######
######-##-########-##-######
######-##--######--##-######
######-##-########-##-######
######-##-########-##-######
#------------##......-.....#
#-####-#####-##.#####-####.#
#-####-#####-##.#####-####.#
#---##---------......-##..O#
###-##-##-########.##-##.###
###-##-##-########.##-##.###
#..----##----##....##------#
#.##########-##.##########-#
#.##########-##.##########-#
#...........---------------#
############################
```

## Legend

`#` wall   `.` uneaten dot   `-` cleared floor   `O` energizer
`P` Pac-Man   `G` lethal ghost   `B` edible ghost   `W` flashing ghost

Columns are screen-aligned: `LEFT` is a smaller column, `RIGHT` a larger one. That
is a flip of the raw hardware coordinates, where LEFT *increases* the column.
Row 0 is the top. The row and column indices match `tile`, so if `tile` is
`[18, 24]` you will find `P` at row 24, column 18.
