# 04-frightened-blue

Exactly what `llm-stateless-board` sends the model for this frame: one JSON line,
then the board on the following lines. Nothing else.

frame 853  score 250  lives 3  level 1
dots_left 222  ghosts on the playfield 2
frightened True  flashing False
ghost-aware (which was driving) chose: RIGHT

## The payload, verbatim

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

## Legend

`#` wall   `.` uneaten dot   `-` cleared floor   `O` energizer
`P` Pac-Man   `G` lethal ghost   `B` edible ghost   `W` flashing ghost

Columns are screen-aligned: `LEFT` is a smaller column, `RIGHT` a larger one. That
is a flip of the raw hardware coordinates, where LEFT *increases* the column.
Row 0 is the top. The row and column indices match `tile`, so if `tile` is
`[18, 24]` you will find `P` at row 24, column 18.
