# The gooslicer user guide

This guide walks through gooslicer's window, from a model file to a print on the
Elegoo Mars 5 Ultra, and then the command-line extras. Before your very first print,
read [FIRST_PRINT.md](FIRST_PRINT.md) too: it covers safety, calibration and cleaning.

The pictures show a goblet: a deliberately awkward model, because its bowl is a
suction cup and its flat foot peels hard. That's a good way to see what the checks
are for.

## Starting it

```sh
gooslicer gui                 # the window
gooslicer gui model.stl       # the window, with a model already added
gooslicer gui --light         # the light theme (dark is the default)
gooslicer desktop             # once: puts goo slicer in your applications menu
```

`gooslicer desktop` also makes goo slicer the program that opens `.stl`, `.3mf`,
`.ply` and `.off` files, but only for types that no other program owns yet. It never takes a file type away from another program (OBJ files stay with
FreeCAD, for example); add `--no-defaults` to change nothing at all, and
`gooslicer desktop --remove` to take it all away again.

## The window

![The window with a model added](images/gui_model.png)

On the left are the settings, top to bottom:

- **Models**: **Add...** model files (STL, 3MF, OBJ, PLY, OFF). With **All models
  on one plate** ticked, they're arranged together into one print; otherwise each
  becomes its own file. **Copies** repeats each model.
- **Printer** and **Resin**: the resin profile holds the exposure times and layer
  height. **Edit...** changes it (see [The resin editor](#the-resin-editor)).
- **Layer height** and **Resin overrides** change one print without touching the
  profile, e.g. `exposure.normal_s=2.4` to try a different exposure.
- **Anti-aliasing**: 1 is off; 2, 4 or 8 give smoother curved surfaces.
- **Split models that are too big**: cuts a model that doesn't fit the build
  volume into pieces, with pegs and holes so they glue together in line.
- **Rebuild broken meshes**: for models with holes or overlapping parts that slice
  wrong. Slower, and details smaller than about 0.1 mm are lost.
- **Hollowing and supports**: hollow with the given wall thickness (drain holes are
  added automatically), and supports. **lift** is how far the model sits above the
  raft, **angle** how steep a surface may be before it needs supports, **spacing**
  how close together they go. **Orient** finds a good tilt first; **Bracing** ties
  tall supports together; **Branching** grows supports from shared trunks.
- **Compensation**: corrections for your printer and resin, measured with the
  calibration prints. Leave blank to use the profile's.
- **Output**: where the `.goo` files go, and whether to run the checks.

Then **Slice**. **Calibration prints** makes the exposure test prints, and **How
did it go?** records how a print came out.

## The 3D preview and editing supports

![The 3D preview with supports](images/gui_3d.png)

**3D preview** shows the model as it will print, with its supports, raft and
label. Drag to turn it; the mouse wheel zooms. The graphics card draws it, so even
big models with hundreds of supports turn smoothly (the first line in the log
says which card; without one it still works, just slower).

To change the supports:

- **Click the model** where it needs a support; one is added there.
- **Shift-drag** over the model to add a support everywhere you drag.
- **Click a support** to remove it.
- **Undo** and **Redo** (Ctrl+Z, Ctrl+Y) step through your changes; **Clear
  support edits** goes back to the automatic supports.

Your edits are kept when you slice. Supports start narrow where they touch the
model (the neck), so they snap off cleanly.

## After slicing: layers, problems and the layer chart

![A sliced print with a problem selected](images/gui_layers.png)

After slicing, the view shows the layers as the printer's screen will light them.
Move through them with the slider or the Left and Right arrow keys.

The **Problems** list (bottom right) lists what the checks found. Click one to jump
to its layer; a red ring marks the spot, and the text below says what it is and how
to fix it. The checks look for:

- **Islands**: a part that starts in mid-air, with nothing under it. It would print
  stuck to the film instead of the model. gooslicer adds supports under islands it
  finds by itself before you see the result (unless you ask it not to on the command
  line, with `--keep-islands`); what's left in the list needs your attention.
- **Suction cups**: a hollow open towards the film, like the goblet's bowl here.
  Each lift pulls a vacuum in it, which can rip the print off. Turn the model so the
  opening faces the plate or sideways, or drill a small hole into it.
- **Resin traps**: a closed hollow full of liquid resin. Add a drain hole.

The **layer chart** under the slider shows how much area each layer cures. Click it
to jump to that layer. A **red** line marks a problem; an **orange** line marks a
big jump in area, where a large flat area peels off the film all at once (the
goblet's foot, here, as it starts printing above the supports). Tilting the model 20
to 45 degrees spreads such an area over many layers.

**Open .goo...** opens any `.goo` file to look through, including Elegoo's own.
**Open in UVtools** opens the sliced file in UVtools, if you have it, for a second
opinion.

## The resin editor

![The resin editor](images/gui_resin.png)

**Edit...** next to the resin shows its profile. Change the exposure once you have
picked one from the calibration prints, the compensation once you've measured it,
and the bottle size so the resin estimate says how much of a bottle a print uses.

Saving never changes the built-in profile: it saves your own copy in
`~/.config/gooslicer/resins`, which is used in its place from then on. Save it
under a new name to keep both.

## How did it go?

![Recording how a print went](images/gui_log.png)

After a print, **How did it go?** records whether it was good, partly good or
failed, the room temperature, and a note ("supports too weak at the overhang",
"text unreadable"). Resin prints change a lot with temperature and exposure, so
these notes are how you find out what works. The list is kept in
`~/.local/share/gooslicer/prints.jsonl`; `gooslicer log list` shows it.

## Getting the print to the printer

**Over the network.** With the printer on your network, **Send to printer** sends
the open `.goo` file (the one just sliced, or one opened with **Open .goo...**). The
first time, it finds the printer by itself. When the file is there it asks whether
to start printing; check the plate, the resin and the lid first. Under the button
the window shows what the printer is doing: the layer, the time left, or idle.

From the command line:

```sh
gooslicer printer find                 # once: finds the printer and remembers it
gooslicer printer send print.goo       # into the printer's memory (add --start to start it)
gooslicer printer status --watch       # what it's doing, every 5 seconds
gooslicer printer status --details     # everything it reports: hardware checks, release
                                       # film wear, temperatures, storage, the last print
gooslicer printer pause / resume / stop
gooslicer printer camera --snapshot now.jpg   # a picture from the printer's camera
```

The camera's live video is at `rtsp://PRINTER:554/video`: open it in VLC
(Media > Open Network Stream). Pictures from it need ffmpeg
(`sudo apt install ffmpeg`). With the lid on and the room dark the picture is
nearly black: the camera has no light of its own.

Nothing starts or stops a print without asking, and nothing is sent while the
printer is busy.

**By USB stick.** After slicing:

```sh
gooslicer usb print.goo --eject      # copies it to the stick and ejects it safely
```

Or copy the `.goo` file to the stick yourself. gooslicer keeps a note of every file
sent either way, so **How did it go?** can offer it later.

## On the command line

Everything in the window works from the command line too, and a few things are
command line only. Some useful ones:

```sh
gooslicer slice model.stl --supports                 # slice with supports
gooslicer slice model.stl --supports --orient        # find a good tilt first
gooslicer slice model.stl --hollow 2 --lattice       # hollow, with an inner lattice
gooslicer slice big.stl --split                      # cut a too-big model into pieces
gooslicer slice broken.stl --remesh                  # rebuild a broken mesh
gooslicer slice model.stl --supports --label "Bob"   # text on the raft
gooslicer slice model.stl --preview out/             # pictures of the layers and problems
gooslicer watch ~/Downloads/models                   # slice whatever lands in a folder
gooslicer info print.goo                             # what's in a .goo file
gooslicer calibrate                                  # exposure test prints
gooslicer calibrate --test-plate                     # the feature test plate
gooslicer log list                                   # your print notes
```

`gooslicer slice --help` lists all the options.

### Hollow prints and lattices

`--hollow 2` hollows a model to 2 mm walls and adds drain holes near the plate.
Hollow prints use much less resin, but a big hollow can be weak or warp; `--lattice`
adds a light inner lattice of pillars and diagonal struts that holds the walls in
shape, and `--lattice-strut` sets its thickness.

### Splitting

`--split` (or **Split models that are too big** in the window) cuts a model that
is bigger than the build volume across its longest side, as few times as needed.
Where the cut leaves enough material, one side gets pegs and the other matching
holes, so the pieces glue together in line.

### Raft labels

With supports, each raft carries a label: by default the model's name, the
exposure and the date, so you can tell your test prints apart later. `--label TEXT`
sets your own text; `--no-label` leaves it off.

## The feature test plate

Some of gooslicer's values are guesses until they've been printed: how loose a peg
should be in its hole, how narrow the support tips can be, how thin a lattice strut,
how small readable text. `gooslicer calibrate --test-plate` makes one print that
tests all of them:

![The feature test plate](images/test_plate.png)

Print it after the exposure calibration, then follow the README that comes with it
and note what worked. See [FIRST_PRINT.md](FIRST_PRINT.md#the-calibration-prints).

## Checking with UVtools

UVtools is a separate program that reads and checks resin print files. Every new
kind of print gooslicer makes has been read by UVtools, layer by layer, and the
result is in [UVTOOLS_CHECK.md](UVTOOLS_CHECK.md). Until you've printed with
gooslicer a few times, it's still worth opening each file in UVtools before you
print it.
