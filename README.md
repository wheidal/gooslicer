# gooslicer

[![tests](https://github.com/wheidal/gooslicer/actions/workflows/tests.yml/badge.svg)](https://github.com/wheidal/gooslicer/actions/workflows/tests.yml)

A command-line slicer for MSLA resin printers, starting with the Elegoo Mars 5 Ultra.
See [SPEC.md](SPEC.md) for the design and roadmap.

**Status:** phases 1–4 done (slicing, `.goo` output, checks, hollowing); nothing has
been printed yet. Until the first test prints, open every file in UVtools before printing it.

## Install

```sh
uv tool install git+https://github.com/wheidal/gooslicer     # or: pipx install git+https://github.com/wheidal/gooslicer
gooslicer --version
```

Upgrade later with `uv tool upgrade gooslicer` (or `pipx upgrade gooslicer`).

## Development

```sh
uv venv && uv pip install -e . pytest
.venv/bin/pytest
```

## Usage

```sh
gooslicer slice model.stl                         # writes model.goo here
gooslicer slice model.stl -o out/ --rotate 0,0,30 --preview out/prev --preview-layers every:250
gooslicer slice parts/*.stl -o out/ --report out/report.json   # batch: one .goo per model
gooslicer slice rook.stl --copies 4                # four on one plate
gooslicer slice a.stl b.stl c.stl --plate -o plate.goo   # several models on one plate
gooslicer slice bust.stl --hollow 2                # 2 mm walls, two automatic drain holes
gooslicer slice part.stl --supports                # lift 5 mm and add supports
gooslicer slice part.stl --supports --orient --branching   # choose the orientation, share trunks
gooslicer gui part.stl                             # the window: settings, slicing, layer viewer
gooslicer calibrate                                # test prints at 5 exposures + what to measure
gooslicer calibrate --square 10.06 --base 44.2      # measurements -> [compensation] settings
gooslicer slice bust.stl --hollow 2 --drain-holes "12,0,4;-12,0,4" --drain-diameter 2.5
gooslicer slice model.stl --aa 4                   # anti-aliasing: smoother surfaces
gooslicer slice model.stl --strict                 # exit code 2 if a check finds a problem
gooslicer info model.goo --check                   # header summary; decode and verify every layer
gooslicer info model.goo --export pngs/ --layers 0,500
gooslicer profiles
```

Every slice repairs the mesh and checks for islands, suction cups and resin traps
(`--no-repair`, `--no-checks` to skip).

Profiles are looked up in `./profiles/`, then `~/.config/gooslicer/`, then the built-in ones.
The default resin profile, `elegoo-standard-grey-0.05`, is a **starting point** taken from
Elegoo's factory Rook test file for this printer. Calibrate it with an exposure test and
change the values (or use `--set exposure.normal_s=2.4`).

Tests that compare with Elegoo's reference files run if `reference/ROOK.goo` and
`reference/ROOK.stl` are present (from Elegoo's Mars 5 Ultra USB drive files).

## License

MIT, see [LICENSE](LICENSE).
