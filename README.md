# gooslicer

[![tests](https://github.com/wheidal/gooslicer/actions/workflows/tests.yml/badge.svg)](https://github.com/wheidal/gooslicer/actions/workflows/tests.yml)

A slicer for MSLA resin printers, starting with the Elegoo Mars 5 Ultra: a command
line and a window. The [user guide](docs/GUIDE.md) walks through the window, with
pictures; read [docs/FIRST_PRINT.md](docs/FIRST_PRINT.md) before your first print, and
[SPEC.md](SPEC.md) for the design and roadmap.

**Status:** slicing, `.goo` output, checks, hollowing, supports, orientation,
calibration and compensation are done; nothing has been printed yet. Until the first
test prints, open every file in UVtools before printing it.

## Install

```sh
sudo apt install python3-tk                  # Tk for the system's Python (Ubuntu, Debian)
uv tool install --python /usr/bin/python3 git+https://github.com/wheidal/gooslicer
gooslicer --version
```

Use the system's Python (`--python /usr/bin/python3`, or `pipx install
git+https://github.com/wheidal/gooslicer`): the Python that uv downloads by itself
has a Tk that can't use your desktop's fonts, so the window's text looks rough.
Everything else works the same either way.

Upgrade later with `uv tool upgrade gooslicer` (or `pipx upgrade gooslicer`).

The window draws its 3D view with the graphics card (OpenGL 3.3) when there is one,
and without it otherwise (slower to turn and zoom); `GOOSLICER_NO_GPU=1` turns the
graphics card off. `gooslicer gui --light` gives the light theme. File pickers are
the desktop's own (GNOME's through zenity, or KDE's kdialog), or Tk's when neither
is installed; `GOOSLICER_TK_DIALOGS=1` always uses Tk's.

## Development

```sh
uv venv && uv pip install -e . pytest
.venv/bin/pytest
```

## Usage

```sh
gooslicer slice model.stl                         # writes model.goo here (STL, 3MF, OBJ, PLY, OFF)
gooslicer slice model.stl -o out/ --rotate 0,0,30 --preview out/prev --preview-layers every:250
gooslicer slice parts/*.stl -o out/ --report out/report.json   # batch: one .goo per model
gooslicer slice rook.stl --copies 4                # four on one plate
gooslicer slice a.stl b.stl c.stl --plate -o plate.goo   # several models on one plate
gooslicer slice bust.stl --hollow 2                # 2 mm walls, two automatic drain holes
gooslicer slice part.stl --supports                # lift 5 mm and add supports
gooslicer slice part.stl --supports --orient --branching   # choose the orientation, share trunks
gooslicer gui part.stl                             # the window: 3D preview, support editing, slicing, layers
gooslicer slice part.stl --to-usb --eject          # copy the .goo to the USB stick, then eject it
gooslicer usb                                      # list USB drives; `gooslicer usb a.goo --eject` copies
gooslicer printer find                             # find the printer on the network, once
gooslicer printer send a.goo --start               # send it over the network, then start (asks first)
gooslicer printer status --watch                   # layer, time left; also: files, pause, resume, stop, camera
gooslicer printer status --details                 # hardware checks, film wear, the last print
gooslicer watch ~/prints --supports --to-usb       # slice every model saved into a folder
gooslicer desktop                                  # add goo slicer to the app menu; open STL/3MF files with it
gooslicer slice big.stl --split                    # too big: cut into pieces with pegs (STLs saved too)
gooslicer slice bust.stl --hollow 2 --lattice      # a light lattice inside the hollow
gooslicer slice scan.stl --remesh                  # rebuild a broken mesh as a closed one
gooslicer log                                      # prints sent to the stick, results, which exposures worked
gooslicer log result last good --temp 21           # record how the last print went
gooslicer calibrate                                # test prints at 5 exposures + what to measure
gooslicer calibrate --square 10.06 --base 44.2      # measurements -> [compensation] settings
gooslicer calibrate --test-plate                   # pegs, support necks, lattice, text: which guesses work
gooslicer slice bust.stl --hollow 2 --drain-holes "12,0,4;-12,0,4" --drain-diameter 2.5
gooslicer slice model.stl --aa 4                   # anti-aliasing: smoother surfaces
gooslicer slice model.stl --strict                 # exit code 2 if a check finds a problem
gooslicer info model.goo --check                   # header summary; decode and verify every layer
gooslicer info model.goo --export pngs/ --layers 0,500
gooslicer profiles
```

Every slice repairs the mesh and checks for islands, suction cups and resin traps
(`--no-repair`, `--no-checks` to skip). Each kind of problem comes with a suggested fix, and
`--preview DIR` saves a close-up of each in `DIR/issues/`. With `--supports`, islands the
automatic supports missed get supports of their own and the model is sliced again
(`--keep-islands` to only report them). Rafts get a label tab with the name, exposure and
date (`--label TEXT`, `--no-label`); support tips narrow just under the model so they snap
off cleanly (`--neck`). With `--orient`, flat bottoms that would land on the supports all at
once are tilted when that doesn't create suction cups. The summary splits the resin between the model and
the supports, and says how much of a bottle that is (`bottle_g` in the resin profile).

In the window: drag to turn the 3D view, click to add or remove a support, shift-drag to
add several, Ctrl+Z / Ctrl+Y to undo and redo. After slicing, click a problem in the list to
see it on its layer. **Edit...** next to the resin changes a profile's main values and saves
it as your own in `~/.config/gooslicer/resins/` (comments kept; built-in ones aren't changed).

Profiles are looked up in `./profiles/`, then `~/.config/gooslicer/`, then the built-in ones.
The default resin profile, `elegoo-standard-grey-0.05`, is a **starting point** taken from
Elegoo's factory Rook test file for this printer. Calibrate it with an exposure test and
change the values (or use `--set exposure.normal_s=2.4`).

Tests that compare with Elegoo's reference files run if `reference/ROOK.goo` and
`reference/ROOK.stl` are present (from Elegoo's Mars 5 Ultra USB drive files).

## License

MIT, see [LICENSE](LICENSE).
