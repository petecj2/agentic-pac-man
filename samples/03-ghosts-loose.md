# 03-ghosts-loose

Exactly what `llm-stateless-board` sends the model for this frame: one JSON line,
then the board on the following lines. Nothing else.

frame 1316  score 970  lives 3  level 1
dots_left 208  ghosts on the playfield 3
frightened False  flashing False
ghost-aware (which was driving) chose: DOWN

## The payload, verbatim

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

## Legend

`#` wall   `.` uneaten dot   `-` cleared floor   `O` energizer
`P` Pac-Man   `G` lethal ghost   `B` edible ghost   `W` flashing ghost

Columns are screen-aligned: `LEFT` is a smaller column, `RIGHT` a larger one. That
is a flip of the raw hardware coordinates, where LEFT *increases* the column.
Row 0 is the top. The row and column indices match `tile`, so if `tile` is
`[18, 24]` you will find `P` at row 24, column 18.
