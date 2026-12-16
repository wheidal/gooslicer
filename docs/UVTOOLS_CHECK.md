# gooslicer's print files, read by UVtools

Checked with UVtools 2.2.0+3cd629d1672aa93ef5fe0c2a0a7bd785264ec4e5 and gooslicer 0.1.0 by `scripts/uvtools_check.py`.
Each print is sliced by gooslicer, then UVtools reads it: the header, every layer's settings
and pixels (compared with gooslicer's own decoder), and its issue detection.

**About UVtools' islands.** UVtools calls a part of a layer an island when less than a
quarter of it rests on the layer below (tested: a 10 mm slab on a 4 mm post is an
"island", on a 5 mm post it isn't). So where a model starts on its support tips, which
touch far less than a quarter of it, UVtools reports an island that is really held by
the supports. gooslicer's checks only call a part an island when nothing at all holds
it; those UVtools islands are expected, as long as each one sits on support tips (the
layer the model starts at, above the raft and lift).

**About specks.** UVtools reports every enclosed pocket and every loose pixel, however
small; a pixel is 18 µm across. gooslicer's checks leave out pockets under 0.25 mm²,
which light bleed closes as it prints. The report counts UVtools' findings under
0.05 mm² (about 0.2 mm across) as specks rather than listing them.

## supports, label, necks

- tee.goo, 340 layers: header and layer settings: no differences; pixels identical in every layer
- gooslicer's checks: nothing found
- UVtools' issues: Island at layer 100, 8.98 mm², Island at layer 300, 35.85 mm²; and 3 specks under 0.05 mm²

## hollow with lattice

- block.goo, 400 layers: header and layer settings: no differences; pixels identical in every layer
- gooslicer's checks: nothing found
- UVtools' issues: nothing found

## split piece

- long_part1.goo, 200 layers: header and layer settings: no differences; pixels identical in every layer
- gooslicer's checks: nothing found
- UVtools' issues: nothing found

## anti-aliasing x4

- ball.goo, 320 layers: header and layer settings: no differences; pixels identical in every layer
- gooslicer's checks: nothing found
- UVtools' issues: nothing found

## calibration part

- calibration.goo, 140 layers: header and layer settings: no differences; pixels identical in every layer
- gooslicer's checks: nothing found
- UVtools' issues: nothing found

## feature test plate

- test-plate.goo, 310 layers: header and layer settings: no differences; pixels identical in every layer
- gooslicer's checks: nothing found
- UVtools' issues: Island at layer 100, 96.19 mm², Island at layer 100, 96.18 mm², Island at layer 100, 95.99 mm²

## Elegoo's Rook on supports

- ROOK.goo, 1100 layers: header and layer settings: no differences; pixels identical in every layer
- gooslicer's checks: suction_cup at layer 921, 0.87 mm²
- UVtools' issues: Island at layer 100, 673.09 mm², ResinTrap at layer 690-725, 0.18 mm²; and 95 specks under 0.05 mm²

