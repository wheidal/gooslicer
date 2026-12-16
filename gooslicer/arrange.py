"""Arranging several models on one build plate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix

from .config import Printer
from .mesh import MeshError


@dataclass
class Placement:
    name: str
    x_mm: float  # center of the model's footprint, plate coordinates
    y_mm: float
    rotated: bool  # turned 90 degrees about Z to fit

    def to_dict(self) -> dict:
        return {"model": self.name, "x_mm": round(self.x_mm, 2), "y_mm": round(self.y_mm, 2), "rotated": self.rotated}


def arrange(meshes: list[trimesh.Trimesh], names: list[str], printer: Printer,
            spacing_mm: float = 3.0) -> tuple[list[trimesh.Trimesh], list[Placement]]:
    """Lay models out in rows on the plate (shelf packing) and center the layout.

    Footprints are bounding rectangles. Models go in order of decreasing depth;
    a model that doesn't fit is turned 90 degrees about Z if that helps.
    Returns the moved meshes (standing on Z=0) and where each one went.
    """
    if spacing_mm < 0:
        raise MeshError("spacing must not be negative")
    bx, by, bz = printer.build_volume_mm
    items = []
    for m, name in zip(meshes, names):
        size = m.bounds[1] - m.bounds[0]
        if size[2] > bz:
            raise MeshError(f"{name} is {size[2]:.1f} mm tall; the printer can do {bz} mm")
        w, d = size[0], size[1]
        rotate = False
        if w > bx or (d > by and w <= by and d <= bx):
            w, d, rotate = d, w, True
        if w > bx or d > by:
            raise MeshError(f"{name} ({size[0]:.1f} x {size[1]:.1f} mm) is larger than the build plate")
        items.append((m, name, w, d, rotate))
    items.sort(key=lambda it: -it[3])

    spots = []  # (item, x, y) lower-left corners in layout coordinates
    x = y = row_depth = 0.0
    for it in items:
        _, _, w, d, _ = it
        if x > 0 and x + w > bx:
            x, y = 0.0, y + row_depth + spacing_mm
            row_depth = 0.0
        if y + d > by:
            raise MeshError(f"only {len(spots)} of {len(items)} models fit on the plate "
                            f"(with {spacing_mm} mm spacing)")
        spots.append((it, x, y))
        x += w + spacing_mm
        row_depth = max(row_depth, d)

    used_w = max(sx + it[2] for it, sx, _ in spots)
    used_d = max(sy + it[3] for it, _, sy in spots)
    out, placements = [], []
    for (m, name, w, d, rotate), sx, sy in spots:
        m = m.copy()
        if rotate:
            m.apply_transform(rotation_matrix(np.pi / 2, [0, 0, 1], m.bounds.mean(axis=0)))
        lo = m.bounds[0]
        cx, cy = sx + w / 2 - used_w / 2, sy + d / 2 - used_d / 2
        m.apply_translation([sx - used_w / 2 - lo[0], sy - used_d / 2 - lo[1], -lo[2]])
        out.append(m)
        placements.append(Placement(name, cx, cy, rotate))
    return out, placements
