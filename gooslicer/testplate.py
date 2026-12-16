"""The feature test plate: one print that tests the values gooslicer had to guess.

    pegs     three peg-and-hole pairs at 0.10, 0.15 and 0.20 mm clearance (the
             split pieces' pegs are 3 mm with 0.15 mm), printed upright, so the
             fit tested is the one across the plate; the holes are vented by a
             groove underneath, so they aren't suction cups
    necks    three small slabs on supports whose tips narrow to 60, 75 and 90 %
             (--neck); each raft is labelled with its value
    lattice  three lattice cages, 0.6, 0.8 and 1.0 mm struts (--lattice-strut)
             in 7 mm cells, built the way the hollow lattice is: pillars and 45
             degree struts
    text     label text 1.5, 2 and 2.5 mm tall (the raft labels are 2.5 mm)

Everything is labelled with its value and laid out by the plate arranger. The
supports are part of the model, so the plate is sliced without --supports.
"""

from __future__ import annotations

import numpy as np
import trimesh

from .arrange import arrange
from .config import Printer
from .label import text_mesh, text_size_mm
from .supports import SupportSettings, frustum, generate, lift

CLEARANCES = (0.10, 0.15, 0.20)
PEG_D = 3.0
NECKS = (0.60, 0.75, 0.90)
STRUTS = (0.6, 0.8, 1.0)
TEXT_HEIGHTS = (1.5, 2.0, 2.5)
TEXT_Z = 0.6  # raised text height


def _box(x0, x1, y0, y1, z0, z1) -> trimesh.Trimesh:
    b = trimesh.creation.box([x1 - x0, y1 - y0, z1 - z0])
    b.apply_translation([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
    return b


def _union(parts: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    return trimesh.boolean.union(parts, engine="manifold")


def peg_pair(clearance: float) -> trimesh.Trimesh:
    """A block with a peg and a block with a vented hole, side by side, labelled."""
    peg_block = _box(0, 10, 0, 10, 0, 3)
    peg = trimesh.creation.cylinder(radius=PEG_D / 2, height=4.0, sections=96)
    peg.apply_translation([5, 6.2, 3 + 2.0 - 0.01])
    label = f"{clearance:.2f}"
    tw, _ = text_size_mm(label, 1.5)
    text = text_mesh(label, 1.5, 3 - 0.01, 3 + TEXT_Z, (5, 2.2))
    hole_block = _box(12, 22, 0, 10, 0, 6)
    hole = trimesh.creation.cylinder(radius=PEG_D / 2 + clearance, height=8, sections=96)
    hole.apply_translation([17, 5, 3])
    vent = _box(17, 23, 4.5, 5.5, -1, 0.8)  # under the block, out of its side
    solid = _union([peg_block, peg, text, hole_block])
    return trimesh.boolean.difference([solid, _union([hole, vent])], engine="manifold")


def neck_slab(ratio: float) -> trimesh.Trimesh:
    """A 12 x 8 mm slab on supports whose tips neck to `ratio`, on a labelled raft."""
    s = SupportSettings(neck_ratio=ratio, label=f"neck {ratio:.2f}", label_height_mm=2.0)
    slab = lift(_box(0, 12, 0, 8, 0, 2), s)
    sup = generate(slab, s)
    return trimesh.util.concatenate([slab, sup.mesh])


def lattice_cage(strut: float, cell: float = 7.0, cells: int = 2) -> trimesh.Trimesh:
    """Pillars and 45 degree struts (as the hollow lattice) on a labelled base pad."""
    r = strut / 2
    size = cell * cells
    pad = _box(-1.5, size + 1.5, -5.0, size + 1.5, 0, 1.0)
    parts = [pad]
    grid = [i * cell for i in range(cells + 1)]
    top = 1.0 + size
    for x in grid:
        for y in grid:
            # Up past the struts' slanted ends, which would otherwise ring an empty
            # spot on top of the pillar (a tiny suction cup).
            parts.append(frustum(np.array([x, y, 0.5]), np.array([x, y, top + r]), r, r, sections=12))
    for k in range(cells):
        z0, z1 = 1.0 + k * cell, 1.0 + (k + 1) * cell
        for a in grid[:-1]:
            for b in grid:
                for p, q in (((a, b), (a + cell, b)), ((b, a), (b, a + cell))):
                    parts.append(frustum(np.array([p[0], p[1], z0]), np.array([q[0], q[1], z1]), r, r, 12))
                    parts.append(frustum(np.array([q[0], q[1], z0]), np.array([p[0], p[1], z1]), r, r, 12))
    parts.append(text_mesh(f"{strut:.1f}", 2.0, 0.99, 1.0 + TEXT_Z, (size / 2, -2.5)))
    return trimesh.util.concatenate([p for p in parts if p is not None])


def text_sample() -> trimesh.Trimesh:
    lines = [f"Ab 08 {h:g}" for h in TEXT_HEIGHTS]
    widths = [text_size_mm(t, h)[0] for t, h in zip(lines, TEXT_HEIGHTS)]
    w = max(widths) + 4
    h = sum(TEXT_HEIGHTS) + 2 * len(lines) + 2
    parts = [_box(0, w, 0, h, 0, 1.0)]
    y = h - 2
    for t, th in zip(lines, TEXT_HEIGHTS):
        y -= th / 2
        parts.append(text_mesh(t, th, 0.99, 1.0 + TEXT_Z, (w / 2, y)))
        y -= th / 2 + 2
    return trimesh.util.concatenate(parts)


def test_plate(printer: Printer) -> tuple[trimesh.Trimesh, list]:
    """The whole plate (standing on Z = 0, arranged) and where each part went."""
    items = ([(peg_pair(c), f"pegs {c:.2f}") for c in CLEARANCES]
             + [(neck_slab(n), f"neck {n:.2f}") for n in NECKS]
             + [(lattice_cage(s), f"lattice {s:.1f}") for s in STRUTS]
             + [(text_sample(), "text")])
    parts, placements = arrange([m for m, _ in items], [n for _, n in items], printer, spacing_mm=3.0)
    return trimesh.util.concatenate(parts), placements


README = """\
The feature test plate
======================

test-plate.goo tests the values gooslicer had to guess. Print it after the
exposure calibration, with the exposure you picked. Wash and cure it, then:

  pegs     Each block's peg goes into the hole beside it. Write down the
           smallest clearance (0.10, 0.15 or 0.20 mm) where the peg goes in
           by hand without forcing, and doesn't wobble. Split pieces use 0.15 mm.
  necks    Snap the three slabs off their supports. Pick the neck where the
           supports came off cleanly under the surface, but none broke during
           the print. The default is 0.75; use --neck for another.
  lattice  The thinnest struts that printed whole and straight. The default is
           1.0 mm; --lattice-strut for another.
  text     The smallest text you can read. Raft labels are 2.5 mm.

Then record it: gooslicer log result last good --note "pegs 0.15, neck 0.75, ..."
and tell gooslicer's author (or change the defaults with the options above).
"""
