# goo slicer — Specification

Status: **draft v0.1** (2026-12-15)

A command-line slicer for MSLA resin printers. It targets the Elegoo Mars 5 Ultra first, and is written in Python + numpy for Linux.

## 1. Goals

| Goal | What it means for the design |
|---|---|
| Learning / fun | Clear, readable code; every stage is in its own module and can be inspected (PNG dumps, debug output). |
| Daily driver | Output must be correct and reliable enough to replace CHITUBOX Basic / Lychee for pre-supported models. |
| Automation | Scriptable CLI, batch slicing of many files, deterministic output, non-zero exit codes on failure. |

### Non-goals (v1)
- Clever supports: the generator (§7) is a simple first version: straight pillars, no branching, no manual editing.
- A 3D viewer or editor: the window (`gooslicer gui`) shows a still 3D view of the model and the sliced layers, nothing more.
- Windows / macOS.
- OBJ / 3MF input.

## 2. Target hardware: Elegoo Mars 5 Ultra

| Property | Value | Source / status |
|---|---|---|
| LCD resolution | 8520 × 4320 px (9K mono, 7") | Elegoo product page |
| XY pixel size | 18 µm (0.018 mm) | Elegoo product page |
| Build volume | 153.36 × 77.76 × 165 mm | Elegoo product page |
| Layer height range | 0.01 – 0.2 mm | review sources |
| File format | `.goo` (Elegoo GOO, V3.0) | Elegoo published spec |
| LCD orientation / mirroring | **X mirrored**, Y not | Elegoo's `ROOK.goo`, and our slices match it pixel for pixel |
| Preview thumbnail sizes | 116×116 and 290×290, RGB565 | GOO spec, confirmed in `ROOK.goo` |

Printer data lives in `printers/mars5ultra.toml`, not in the code.

## 3. User interface (CLI)

```
gooslicer slice MODEL.stl [MODEL2.stl ...] -p mars5ultra -r <resin-profile> [options] [-o OUT]
gooslicer info FILE.goo           # print header + summary of an existing .goo
gooslicer profiles                # list printer & resin profiles
gooslicer printer send FILE.goo   # network upload (SDCP), see §9 phase 5
```

`slice` options (first draft):

| Option | Meaning |
|---|---|
| `-p, --printer NAME` | printer profile (default from config) |
| `-r, --resin NAME` | resin profile (exposure, lifts, layer height) |
| `--set KEY=VALUE` | override any profile value, e.g. `--set exposure.normal_s=2.4` |
| `--layer-height MM` | shortcut override |
| `--aa N` / `--anti-alias N` | anti-aliasing: 1 (off), 2, 4 or 8 sub-rows per pixel; gray edge pixels |
| `--rotate X,Y,Z` | rotation in degrees, applied in X, Y, Z order |
| `--scale F` or `--scale X,Y,Z` | uniform or per-axis scale |
| `--move X,Y` | model center relative to plate center (default: centered); Z is always dropped to the plate |
| `--hollow MM` | hollow with this wall thickness |
| `--drain-holes auto\|none\|X,Y,Z[;X,Y,Z...]` | drain holes (default `auto` when hollowing) |
| `--drain-diameter MM` | default 3.0 |
| `--hollow-voxel MM` | hollowing grid size (default automatic, 0.1–0.25 mm) |
| `--no-repair` | skip mesh repair (on by default) |
| `--no-checks` | skip the print checks (faster) |
| `--no-goo` | don't write a print file (previews / checks only) |
| `--preview DIR` | dump PNG layers + contact sheet |
| `--preview-layers SPEC` | e.g. `0,10,100-120`, `every:50` (default: contact sheet only) |
| `--plate` | put all the models on one plate, in one `.goo` (arranged automatically in rows, centered) |
| `--copies N` | N copies of each model (on one plate per model, or on the shared `--plate`) |
| `--spacing MM` | gap between models on a plate (default 3) |
| `--threads N` | layers worked on at once (default: number of cores, at most 8) |
| `--supports` | lift the model and add supports (`--lift`, `--support-angle`, `--support-spacing`, `--tip-diameter`, `--support-diameter`, `--no-raft`, `--no-bracing`, `--branching`) |
| `--orient` | with `--supports`: choose the orientation automatically |
| `--report FILE.json` | write a machine-readable report |
| `--strict` | exit code 2 if any check finds a problem (islands, suction cups, resin traps) |
| `-o OUT` | output file, or a directory in batch mode |

**Batch mode:** several input files (or a glob) produce one `.goo` per model. Each model is sliced separately with the same settings. One failure doesn't stop the batch, and the exit code is non-zero if any model failed.

**Exit codes:** 0 = ok, 1 = error, 2 = finished with warnings (only with `--strict`).

## 4. Profiles

TOML files (Python's built-in `tomllib`). They are looked up in `./profiles/`, then `~/.config/gooslicer/`.

`printers/mars5ultra.toml`:
```toml
name = "Elegoo Mars 5 Ultra"
format = "goo"
resolution = [8520, 4320]
pixel_size_mm = [0.018, 0.018]
build_volume_mm = [153.36, 77.76, 165.0]
mirror_x = true          # confirmed from ROOK.goo
```

Example resin profile. The real built-in one, `elegoo-test-0.05`, copies the settings of Elegoo's factory `ROOK.goo`: 2 bottom layers at 32 s, 5 transition, 2.5 s normal, 0.05 mm lift/retract because the Mars 5 Ultra peels by tilting the vat:
```toml
name = "Elegoo ABS-like Grey @ 0.05mm"
layer_height_mm = 0.05
bottom_layers = 5
transition_layers = 4      # exposure steps down linearly from bottom to normal
[exposure]
normal_s = 2.5
bottom_s = 30.0
light_off_delay_s = 0.0
[lift]                     # two-stage lift/retract if the format supports it
distance_mm = [3.0, 4.0]
speed_mm_min = [60, 150]
bottom_distance_mm = [3.0, 4.0]
bottom_speed_mm_min = [60, 150]
[retract]
distance_mm = [5.0, 2.0]
speed_mm_min = [150, 60]
[wait]
before_cure_s = 0.5
after_cure_s = 0.0
after_lift_s = 0.0
```

The exact set of fields follows whatever the GOO header supports. Fields the format can't express are rejected, not silently ignored.

## 5. Pipeline

```
load → repair → transform → place → [hollow + drain holes] → slice → rasterize → checks → estimate → encode → write
```

### 5.1 Load
- Binary and ASCII STL (`numpy-stl` or `trimesh`).
- Units are assumed to be mm.

### 5.2 Mesh repair
- Uses `trimesh` (+ `networkx`): merge duplicate vertices, remove zero-area and duplicate triangles, make each shell's winding consistent and outward, fill small (3–4 edge) holes. Reports what it changed.
- Winding matters more here than in most slicers: the fill rule (§5.6) uses each triangle's orientation.
- Reports whether the mesh is watertight. If it isn't watertight after repair, slicing continues with the **nonzero winding** fill rule, which copes better with overlapping and self-intersecting pre-supported models, and gives a warning.
- Pre-supported models are often several overlapping shells, so the fill rule must be **union-of-shells (nonzero)**, not even-odd.

### 5.3 Transform & place
- Apply scale → rotate → translate. Drop the model to Z=0. Center it on the plate (or use `--move`).
- Fail with a clear message if the model doesn't fit the build volume.

### 5.4 Hollowing + drain holes
- **Voxel-based** (`hollow.py`). The placed model is voxelized with the slicer itself on a coarse grid (automatic: 0.1–0.25 mm, at most about 30 M voxels), so overlapping shells are handled the same way as in slicing.
- A 3D Euclidean distance transform (`scipy.ndimage`) gives each solid voxel's distance to the surface; voxels deeper than the wall thickness (plus half a voxel) are the cavity. Peak memory is about 1 GB at the voxel limit.
- Cavities smaller than 20 mm³ are left solid: not worth the risk of trapped resin.
- At slice time, each full-resolution layer has the cavity (upscaled from the grid, nearest voxel) and the drain holes removed. The outside surface isn't affected; the inside of the wall is stepped at the grid size.
- **Automatic drain holes** (default with `--hollow`): two per cavity. Each starts just above the cavity's lowest point (half the hole radius above the floor) and runs out through the shortest wall path, trying 24 directions at 0–65° below horizontal. The opening must end above the build plate. The second hole points at least 90° away from the first.
  - Sloping holes drain bowl-shaped cavity bottoms (a raised sphere gets them); on a flat floor resting on the plate they would hit the plate, so the holes come out horizontal.
  - Starting at the lowest point means a hole also cuts a shallow groove (up to half the hole radius deep) along the inside of a flat floor. That was chosen over leaving the bottom of a bowl sealed.
- **Manual holes**: `--drain-holes X,Y,Z;...` (plate mm, after placement): a hole from that point straight to the nearest part of a cavity.
- A cavity without a drain hole is reported (and the print checks flag it as a resin trap).
- Checked: hollowed balls with and without holes give the same resin-trap result in our checks and in UVtools (trap at layers 40–559 without holes; none with them).

### 5.5 Slice
- For each layer `i`, cut at `z = (i + 0.5) * layer_height` (mid-layer).
- Vectorized triangle/plane intersection in numpy gives line segments. Each segment is oriented using its triangle's normal (worked out from vertex order) so the solid is on its left.
- Segments are **not** joined into closed loops. The rasterizer fills directly from oriented segments, which copes with open, overlapping or messy meshes.
- Triangles are sorted by lowest Z, so each layer only looks at triangles that can cross it.

### 5.6 Rasterize
- Fill the polygons at LCD resolution with the nonzero winding rule, using a scanline fill in numpy (scanlines through pixel centers).
- Output per layer: a bool mask (pixel center inside). With anti-aliasing (`--aa 2/4/8`) also a gray image: each pixel row is sampled on N sub-rows, and along each sub-row the covered spans' coverage of each pixel is computed **exactly** (fractional ends included), so no high-resolution image is built. Gray = 255 × covered fraction. The checks use "at least half covered"; volume, encoding, previews and hollowing use the gray values. About 24 ms per layer at 4× and 8× (Rook: 52 s with checks at 4×, file 2.4× larger). UVtools reads the files (anti-aliasing level, gray scale). Without `--aa` the output is unchanged, byte for byte.
- Layers are worked on one at a time and the whole layer stack is never kept in memory. A full stack can be over 100 GB, since one layer is about 36.8 MB.
- Map mm to pixels with the printer's pixel size and mirroring settings.

### 5.7 Print checks
Each check gives warnings with the layer range, area and XY position (`checks.py`). Layers are checked as they're sliced; connected regions are found with OpenCV (6× faster than `scipy.ndimage.label` here).
- **Islands:** a solid region (pixels touching at corners count as connected) in layer `i` with no solid pixel under it in layer `i-1`. Layer 0 sits on the plate. Islands under 0.01 mm² (about 30 pixels) are ignored: on a shared plate, models sit at different fractions of a pixel, and isolated stair-step pixels appeared as 1-pixel "islands". Corner-touching stair-step pixels on sloped edges are therefore *not* islands; UVtools, which reports them, finds 8 one-pixel islands in the Rook where we find none.
- **Cavities:** an empty region inside a layer not connected to the open space around the model. Overlapping cavities in neighbouring layers are one 3D cavity (union-find, kept separate from the "vented" flag so unrelated cavities are never lumped together). A cavity is vented when, in some layer, it lies over open space in the layer above or below.
  - **Suction cup:** sealed off from the vat while some layer was printed (closed below by the model or by the build plate). The vat floor closes it on every peel. A tube standing on the plate is one; a tube raised on legs isn't.
  - **Resin trap:** still sealed when the print ends; liquid resin stays inside.
  - Cavities with a largest cross-section under 0.1 mm² are ignored.
- **Out of bounds:** the model is outside the build volume after placement (this is an error).
- **Not watertight:** passed on from repair.

### 5.8 Estimates
- **Resin volume:** total lit pixels × pixel area × layer height, reported in ml. With anti-aliasing it would be pixel value / 255. With supports, split into model and supports (the model from its mesh volume); with `bottle_g` in the resin profile, also the share of a bottle. No cost: prices vary.
- **Print time:** the sum over all layers of the wait times, exposure, lift distance / lift speed and retract distance / retract speed, for each stage, using bottom values for the bottom layers and stepped values for the transition layers. Check against the time shown on the printer and in CHITUBOX for the same file, and record how far off it is.

### 5.9 Encode / write (`.goo`)
- Follows Elegoo's official spec ("Goo Format Spec V1.2", file version V3.0; a copy is in `reference/goo-spec/`). Confirmed against Elegoo's `ROOK.goo`:
  - All numbers are **big-endian**.
  - Each layer's image has its own checksum: the bitwise NOT of the sum of the bytes between the `0x55` marker and the checksum, low 8 bits.
  - The file ends with 11 bytes: `00 00 00 07 00 00 00 44 4C 50 00`.
  - The `version` field is a full 4 bytes, `V3.0`, with no terminating NUL.
  - CHITUBOX uses only "all 0x00" and "all 0xFF" chunks with the shortest length field. Our encoder does the same and re-encodes all 1000 Rook layers **byte for byte**.
  - Header: `advance_mode` off (the printer uses header values), `exposure_delay_mode` on (wait times), `gray_scale_level` on (0–255).
  - Per-layer Z is the layer's **top** height. CHITUBOX's float rounding differs from the exact value by up to 0.0005 mm, which we don't copy.
  - Transition exposure step = (bottom − normal) / (bottom layers + transition layers + 1). This matches `ROOK.goo` but is **unconfirmed**, since one file can't rule out other formulas.
  - Print time: CHITUBOX's 5881 s for the Rook is matched exactly using a fitted 2.66 s per-layer overhead for the tilt cycle. This reproduces CHITUBOX's estimate, not a measured print.
- Layer images are run-length encoded per the spec.
- Preview thumbnails: a shaded view of the model from above and in front, drawn back to front (`render.py`).
- References: the official spec repo (`elegooofficial/GOO`), mslicer's `goo_format` crate, and UVtools' GOO implementation. These are read only for understanding the format, and no code is copied without checking its license.

### 5.10 Report (`--report`)
JSON: slicer version, printer, resin, `--set` overrides and a hash of the profiles used; then per model: input and output files, size, layers, layer height, resin volume / weight (and the model / supports split), print time, repair actions, hollowing (cavities, volume saved, drain holes), issues (kind, layers, area, x/y) and warnings, or the error if it failed. One file covers a whole batch.

## 6. Architecture

```
gooslicer/
  cli.py            # argparse/typer; batch handling
  config.py         # profile loading, overrides, validation
  mesh/             # load.py, repair.py, transform.py
  hollow.py         # voxel hollowing + drain holes
  slice.py          # plane intersection → loops
  raster.py         # loops → layer bitmap
  checks.py         # islands, suction cups
  estimate.py       # time, volume
  formats/
    base.py         # PrintFile interface (header + layer iterator)
    goo.py          # GOO writer (+ minimal reader for `info` and tests)
  preview.py        # PNG / contact sheet
  transfer/         # phase 4: Wi-Fi upload
profiles/printers/*.toml
profiles/resins/*.toml
tests/
```

- **Pluggable printers and formats:** new printers are new TOML files. A new file format is a new class in `formats/` that writes the `PrintFile` interface (header fields + streaming layer iterator).
- **Supports (`supports.py`, `--supports`), first version, 2026-12-15:**
  - The model is lifted (`--lift`, default 5 mm). Hollowing runs on the lifted model (drain holes slope at most 35° so they don't open the bottom), then supports are added as meshes and sliced together with the model; the nonzero fill merges the overlapping shells.
  - Support points: on faces whose normal points down more steeply than the overhang angle (`--support-angle`, default 45° from horizontal), surface samples are grouped into `--support-spacing` cells (default 3 mm); in each cell, the lowest point of each overhang at a different height is kept. Every local low vertex is added too (where islands start). Points inside drain holes are dropped.
  - Each support: a contact tip (0.5 mm, reaching 0.3 mm into the model), a 1.2 mm pillar straight down and a 3 mm base pad on the plate. If the model is below, the support stands on the model, ending in a second tip; short gaps get a two-tip strut. Points with another underside below (overlapping shells) or less than 0.6 mm above the model are skipped and counted.
  - Results: Rook 88 on the plate, 127 on the model, no islands (the existing suction cup remains); hollowed ball with supports: no islands, no traps (also checked in UVtools).
  - **Raft** (default on; `--no-raft`): 0.8 mm under each cluster of pillars, made from the convex hull of their pads plus 1 mm, with the top edge set in by 0.6 mm so a scraper gets under it.
  - **Bracing** (default on; `--no-bracing`): pillars taller than 8 mm get a 0.8 mm brace at 45° to their nearest neighbour every 10 mm, only where the brace stays 0.5 mm below the model.
  - **Load sizing:** each support carries the overhang area nearest to it, and its pillar and tip get thicker (up to 1.75× and 1.5×) when that area exceeds spacing².
  - **Branching** (`--branching`): plate supports in the same 6 mm cell share a trunk (1.4× pillar). It splits into branches leaning at most 45°, which must clear the model. On the test model: 5.96 → 5.27 ml, 143 → 45 braces, no islands.
  - **Speed:** column queries use a 2 mm grid index of triangles.
  - **Not yet:** avoiding visible faces, editing support points by hand.
- **Automatic orientation (`orient.py`, `--orient`, needs `--supports`):**
  - About 450 candidate "down" directions: the current one, the 6 axes, the normals of the 30 biggest flat faces, and a 400-point sphere.
  - Score: overhang area (weighted by flatness) ×1, largest cross-section ×0.5, height ×0.25. Each term is divided by its best value among the candidates. Cross-sections come from voxels turned with each candidate.
  - The 12 best and the current orientation are then sliced at 0.3 mm and checked for cups and traps. The pick is the best score among those within 2 mm³ of the least cupped volume. The current orientation is kept unless the best scores at least 10% better.
  - Results: a cube goes onto its corner; an open box tilts so it isn't a cup; the Rook stays upright, because every tilt made cups of its windows (found by the coarse check after a first version tilted it into 29 suction cups).
  - Printing straight on the plate isn't oriented: overhang area doesn't tell which overhangs bridge safely.
- **Library use:** the same functions can be imported from Python, although the CLI is the only interface that's officially supported.

Dependencies: `numpy`, `scipy`, `trimesh`, `networkx` (winding repair), `Pillow`, `opencv-python-headless` (fast region labelling). Python ≥ 3.11.

## 7. Correctness & safety

- **UVtools check (required):** until the output has been confirmed, every `.goo` the slicer writes must open in UVtools with sensible header values, the right layer count and the right orientation before it goes to the printer. This rule is relaxed after the first successful test prints.
- First real print: a small calibration piece (for example a 20 mm cube with text, to check orientation and mirroring), on the printer's own default settings.
- Automated tests (pytest):
  - Simple shapes (cube, sphere, tube with a hole, two overlapping cubes): pixel area per layer and total volume match the analytic values within 1%.
  - A GOO reader decodes what the writer encoded, and the layers come back identical (the reader is used for testing only).
  - Checksums and header byte layout are compared against a known-good `.goo` file. No CHITUBOX export is available, so use the test model on the USB stick that came with the printer, if there is one. Otherwise rely on UVtools.

## 8. Performance targets (soft)

- Slicing a typical 50 mm miniature (≈ 1000 layers at 0.05 mm) on this machine should take under 2 minutes, not counting hollowing.
- Peak memory under 4 GB.

Measured on the Rook (1000 layers, 236k triangles, 16-core machine), 2026-12-15:

| | 1 thread | 8 threads (default) |
|---|---|---|
| Rook, with checks | 34 s | 17 s |
| Rook ×4 on one plate | 186 s | 93 s |
| Rook, `--aa 4` | 52 s | (not measured) |

- Layers are produced on a thread pool (`pipeline.py`): slicing, filling, hollowing, encoding and the one-layer part of the checks (region labelling with sizes and centres) run in parallel; results come back in order. numpy and OpenCV release the GIL, so threads work and no layer images are copied between processes.
- The in-order part of the checks (comparing each layer with the one below) runs on the main thread, about 4–5 ms per layer.
- The output is byte-identical whatever the thread count.
- Earlier steps: the encoder was vectorized and made to work on the cropped region (55 s → 19 s, output byte-identical), and region labelling moved from scipy to OpenCV.

### Calibration and compensation (2026-12-15)

- **`gooslicer calibrate`** writes a test part (44 × 26 × 7 mm, about 3.4 ml, about 15 min each) at five exposure times from −20% to +30% of the profile's, plus a README.txt on what to look at and measure. The part has:
  - a 10 mm square (XY);
  - a 44 mm base (elephant's foot);
  - a 1 mm bridge bar over 8 mm (light bleed);
  - 1–3 mm through holes, vented by a groove under the base;
  - 0.3–2 mm pins, 0.2–0.6 mm walls and 0.1–0.5 mm slots;
  - a raised exposure label in stencil 7-segment digits (closed digit loops would be suction cups).

  The prints are made with compensation forced to 0. Mesh booleans use `manifold3d`.
- **`gooslicer calibrate --square X,Y --base L --bar T`** turns caliper readings into settings:
  - `xy_mm = −(square − 10)/2`;
  - `elephant_foot_mm = (base − 44)/2 + xy_mm`, at least 0;
  - light bleed = bar − 1 mm (reported only; for future Z compensation).
- **Resin `[compensation]`:**
  - `xy_mm` grows or shrinks each layer by whole pixels (OpenCV dilate/erode with a round kernel; gray images with anti-aliasing).
  - `elephant_foot_mm` shrinks the bottom layers further, fading over the transition layers in proportion to their extra exposure.
  - Applied after hollowing and before encoding and checks.
- **Resin `[dynamic]` (optional):** between `area_low_mm2` and `area_high_mm2`, normal and transition layers get up to `extra_wait_s` more wait before exposure and a first lift stage slowed to `lift_speed_factor` × speed. Bottom layers are unchanged. The print-time estimate includes these changes. Unconfirmed: whether the Mars 5 Ultra firmware follows per-layer lift speeds.
- **Layer area:** every slice reports the largest layer and the largest layer-to-layer increase after the transition layers. Peel force follows the area to be released, so a sudden jump is where failures and layer shifts are most likely. This is informational only.
- **Light bleed (`compensation.z_bleed_mm`):** with n = bleed / layer height, a pixel is left dark when it is lit, lit in the next layer, and unlit somewhere in the n layers below. Below layer 0 counts as solid (the plate). Light from the layers after it cures the resin left dark. A surface one layer from its end keeps that layer, so thin features don't vanish.
  - Neighbouring layers come from a shared LRU cache of hollowed layers, so each is sliced about once. Rook: 17 s → 21.5 s.
  - Checks run on the shape before any compensation. Compensation changes exposure so the print comes out as that shape, and checking the compensated layers reported 1-pixel "islands" on slopes.
  - `gooslicer calibrate --bar T` prints the value.
- **Not yet:** per-pixel gray exposure tests.

### Daily-driver additions (2026-12-15)

- **Model files:** STL, 3MF, OBJ, PLY, OFF. Files with several objects become one mesh, with positions kept. 3MF files in other units are converted to mm (needs `lxml`); the other formats have no unit and are taken as mm.
- **USB (`usb.py`):**
  - `--to-usb [--usb-drive MOUNT|LABEL] [--eject]` on `slice`, plus `gooslicer usb [FILES] [--eject]`.
  - Drives are mounted partitions of removable or hot-plug disks, found with `lsblk -J -l`.
  - The copy goes to `NAME.part`, then fsync, rename and directory fsync, so a stick pulled out early never holds a partial file under the real name. Free space is checked first.
  - Eject is `udisksctl unmount` + `power-off`.
- **Watch folder:** `gooslicer watch FOLDER [slice options]` takes the same options as `slice`, since both share one parent parser.
  - Every model saved in FOLDER is sliced into FOLDER/sliced (or `-o DIR`) once its size and mtime are the same in two checks in a row.
  - At start it catches up on files with no up-to-date `.goo`. `--once` for scripts and tests.
- **Window, 3D view:**
  - A numpy renderer: triangles are drawn as row spans, far to near. It records the face under each pixel for picking (0.3 s per frame for the Rook; the old per-triangle loop took 1 s). Drag to turn, wheel to zoom.
  - "3D preview" runs `job.prepare` (orientation, lift, hollowing, supports) without slicing. The model shows in blue and supports in grey.
  - Clicking the model adds a support there (only downward-facing surfaces can take one). Clicking a support removes the nearest contact within 2.5 mm.
  - Edits are kept as points in the prepared frame and saved as `NAME.supports.json`, then given to `slice --support-edits`. The file records the settings that decide the frame (models, scale, rotation, orientation, lift, plate layout); different settings are refused.
- **Code layout:** `job.py` holds preparation (`prepare`) and slicing (`slice_prepared`). `cli.py` parses, prints and writes reports; the window uses `job.py` directly for previews.
- **Speed (Rook, 8 threads):** plain 17 → 14.7 s; with supports 35 → 18.4 s. Support preparation went from 12.4 s to 1.9 s (vectorized low-point search; frustums no longer compute their volume to check orientation). Cavity linking in the checks now works only inside the cavities' bounding box, and cavity sizes and centres moved to the per-layer analysis on the worker threads.
- **Docs:** `docs/FIRST_PRINT.md`: safety, preparation, the calibration prints, washing and curing, and a table of failures with what to change.

### Reliability and comfort (2026-12-16)

- **Islands get supports:** after slicing with supports, any island the checks find gets support points (one per 3 mm square of the island, on the model's underside there). Then it slices again, twice at most. Islands in the supports themselves are left reported. `--keep-islands` only reports them. This catches ridges and edges pointing down, which the low-point and overhang rules miss.
- **Problems explained:** each kind comes with a suggested fix. `--preview` saves close-ups in `issues/` (12 mm across): the layer in white, the layer below in blue, islands in yellow, cavities in orange. Cavities are drawn at their widest layer (`peak_layer` in the report).
- **Window:**
  - Undo and redo for support edits.
  - Shift-drag adds points about one support spacing apart, on surfaces facing down only.
  - A problem list: clicking one jumps to its layer with the spot circled.
  - A resin editor: `profile_edit.py` changes values line by line, keeping the TOML comments. It saves to `~/.config/gooslicer/resins/` only after the result loads cleanly.
- **Desktop:** `gooslicer desktop [--remove] [--no-defaults]` writes a freedesktop launcher and an icon drawn by the renderer. It becomes the default app only for model types that don't have one yet.
- **Resin:** the summary splits the total between the model (mesh volume less the hollowed cavity) and the supports (the rest), and gives the share of a `bottle_g` bottle. Cost was dropped, since prices vary.
- **Warnings:**
  - A layer adding ≥ 600 mm² over the one below gets a peel warning.
  - A model longer than the build volume's diagonal is refused before any work, with a hint to check the file's units.
- **Robustness:** tested on the 93 STL/3MF/OBJ/PLY/OFF files in trimesh's test models (real and deliberately broken meshes). 66 slice, and 27 are refused with a clear message (empty files, point clouds, too big). Fixed along the way:
  - orientation crashed on models smaller than one voxel;
  - orientation tried to allocate terabytes for models in the wrong units;
  - error messages named the file twice.

### Bigger models, cleaner supports, records (2026-12-16)

- **Split (`--split`, `split.py`):**
  - A model too big for the build volume is cut with flat planes into the fewest pieces that fit (turned 90° first if that's enough). The margins are 2 mm, plus the lift with supports.
  - Each cut gets pegs on one side and holes on the other, with 0.15 mm clearance: two 3 mm pegs where the cut face has room, 2 mm pegs or none on thin faces. The spots come from a distance transform of the cut face.
  - Cutting uses manifold3d, so the mesh must be closed.
  - The pieces are saved as STL files next to the output. They're sliced on one plate if they fit together, otherwise one file each.
- **Flat bottoms (`orient.py`):** candidates now record the largest growth in cross-section from one 0.5 mm step to the next. If the choice has a jump of 600 mm² or more, a candidate without one is taken instead, if it scores at most 2× worse and has no more cupped volume. Otherwise the summary says why not: for the Rook, every tilt makes 8-280 mm³ of cups.
- **Raft label:** a tab on the raft's front edge (the back if it's near the plate's edge) with raised stencil text: name, exposure and date by default.
  - Letters are drawn with OpenCV's font into a 0.1 mm bitmap, then merged into boxes.
  - The enclosed holes of letters like O and A are slit open: as raised text they would be suction cups.
- **Support necks:** the contact tip narrows to 75% (`--neck`) 0.3 mm below the model's surface, then widens into the model, so it breaks under the surface.
- **Print log (`printlog.py`):** `~/.local/share/gooslicer/prints.jsonl`.
  - USB copies are logged with their settings, read from the file's header.
  - `gooslicer log result ID|last good|partial|failed [--temp] [--note]` records how a print went; the window has a "How did it go?" button.
  - `gooslicer log` sums up per resin: exposures that worked, partly worked or failed, and the median of those that worked as a suggestion.
- **Layer graph (window):** layer area against layer under the slider. Problems show as red lines, area jumps of 600 mm² or more in orange, the shown layer in white; click to jump. Areas come with the slice result, or are decoded on a thread for an opened file.
- **Remesh (`--remesh [MM]`):** fills with the nonzero rule on a voxel grid (0.1 mm, or coarser to stay under 60 M voxels), applies a Gaussian of 0.6 voxels, then marching cubes (PyMCubes). The result is closed; details smaller than about one voxel are lost.
- **Lattice (`--lattice [CELL]`, with `--hollow`):**
  - Pillars on a grid, with 45° struts in the X-Z and Y-Z planes through them. Each layer rests on the one below and the open space stays connected.
  - Drain holes don't cut the lattice: a cut strut would hang over the hole. The grid is offset by half a cell from the auto holes' axes.
  - The checks now ignore cavities under 0.25 mm² at their largest. Before, slivers where the lattice meets the stepped inner wall were reported as cups.
- **Shrinkage:** `compensation.shrink_xy_percent` and `shrink_z_percent` scale models up. `calibrate --base-top` (with `--square`) separates shrinkage from edge growth: square = 10 (1-k) + 2g, base = 44 (1-k) + 2g. `--height` gives the Z shrinkage, roughly.

## 9. Phases

1. **Core:** STL load, transform/place, slice, rasterize, PNG preview. Checked with tests. ✅ *Done 2026-12-15: 21 tests; a 115k-triangle, 1,060-layer model slices in about 11 s using about 240 MB.*
2. **GOO output:** writer, `info` command, UVtools check, first test print. 🟡 *Writer and `info` done 2026-12-15. Elegoo's `ROOK.stl` slices to 1000 layers with the same header settings and per-layer exposures as their `ROOK.goo`; 0.45% of pixels differ, all at edges. UVtools 7.2.1 check done the same day: `uvtoolscmd compare` finds all print settings identical to Elegoo's file except resin weight (12.8787 vs 12.8782 g), plus `IdleMilliseconds`, a UVtools timing value that also differs when a file is compared with itself. `print-issues` finds the same 17 overhangs, and fewer islands (8 vs 19) and resin traps (6 vs 61) than CHITUBOX's file. Still to do: **a look through it in the UVtools window, then a test print**.*
3. **Daily-driver features:** resin profiles, repair, batch mode, estimates, JSON report, island/suction checks. ✅ *Done 2026-12-15. Resin profile for ELEGOO Standard Grey added (starting point from Elegoo's Rook settings, needs calibrating).*
4. **Hollowing + drain holes.** ✅ *Done 2026-12-15, checked against UVtools. Not printed yet.*
5. **Wi-Fi upload:** ✅ *Done 2026-12-16 (`gooslicer printer`, and Send to printer in the window). The printer (firmware V1.5.1) speaks SDCP V3.0.0: UDP discovery on port 3000 ("M99999"), a WebSocket at ws://ADDRESS:3030/websocket for commands (status 0, attributes 1, start 128, pause 129, stop 130, resume 131, file list 258, delete 259, camera 386), and chunked multipart upload to http://ADDRESS:3030/uploadFile/upload. Status, attributes and the file lists were checked against the real printer while it printed; upload, start, pause, stop and the camera only against a pretend printer in the tests, so far. The printer reports its size as 218.88x128.88x220 mm, not the real build volume.*
6. **Later:** *Supports, first version, done 2026-12-15 (see §7). GUI done 2026-12-15: `gooslicer gui` (Tkinter, no extra dependencies): models, settings, hollowing and supports, slicing on a background thread with progress and log, a layer viewer for any .goo (arrow keys step layers, zoom to model), and Open in UVtools. The window builds the same argument list as the CLI, so options are checked in one place.* *Multiple models per plate done 2026-12-15. Packing uses real outlines: footprints are drawn on a 0.5 mm grid at four quarter turns. Parts are placed largest first where the footprint grown by the spacing is free, at the spot that keeps the layout's bounding box smallest, starting in a corner; the layout is then centered. Three 60 mm L-shapes interlock on the 153 mm plate. 8 Rooks: 3 s.* *Window additions: Calibration prints button, compensation fields, orient/raft/bracing/branching switches.* *Anti-aliasing done 2026-12-15 (not printed yet).*

## 10. Open questions

- [x] Project/command name: **goo slicer** (package `gooslicer`, command `gooslicer`).
- [x] LCD mirroring: X is mirrored (from `ROOK.goo`).
- [x] GOO has two-stage lift/retract and per-layer parameters. The Mars 5 Ultra (tilt release) is given 0.05 mm single-stage moves by CHITUBOX.
- [ ] Transition-layer formula: confirm with a second CHITUBOX file (e.g. with different bottom/transition counts).
- [x] GOO checksum (per layer) and preview sizes (116², 290²).
- [x] Default resin profiles: no resin chosen yet. Ship one profile marked as a **placeholder**, and replace its values with Elegoo's published Mars 5 Ultra settings for the resin you actually use.
- [x] Reference file: Elegoo's USB drive files (`ROOK.goo` + `ROOK.stl`), downloaded from Elegoo's site into `reference/` (git-ignored).
- [x] Wi-Fi protocol and firmware version on your printer: SDCP V3.0.0, firmware V1.5.1.
- [ ] Is there an existing open-source slicer we should study? [mslicer](https://github.com/connorslade/mslicer) (Rust) already supports GOO. It's useful as a reference, and worth a look in case it already does what you need.
