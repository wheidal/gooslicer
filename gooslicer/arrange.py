"""Arranging several models on one build plate.

Each model's footprint (its outline seen from above) is drawn on a 0.5 mm grid.
Models are placed largest first, each at the position and quarter turn that
keeps the whole layout's bounding box smallest, wherever its footprint grown by
the spacing doesn't touch the footprints already placed. Because real outlines
are used, parts can nest (an L into the corner of another L). The finished
layout is centered on the plate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix

from .config import Printer
from .mesh import MeshError

GRID_MM = 0.5


@dataclass
class Placement:
    name: str
    x_mm: float  # center of the model's footprint box, plate coordinates
    y_mm: float
    rotation_deg: int  # quarter turns about Z applied to fit

    @property
    def rotated(self) -> bool:
        return self.rotation_deg != 0

    def to_dict(self) -> dict:
        return {"model": self.name, "x_mm": round(self.x_mm, 2), "y_mm": round(self.y_mm, 2),
                "rotation_deg": self.rotation_deg}


def footprint(mesh: trimesh.Trimesh, g: float = GRID_MM) -> np.ndarray:
    """Cells (rows = y, cols = x, from the mesh's lower corner) its shadow touches."""
    lo, hi = mesh.bounds[0][:2], mesh.bounds[1][:2]
    w = int(math.ceil((hi[0] - lo[0]) / g)) + 1
    h = int(math.ceil((hi[1] - lo[1]) / g)) + 1
    tri = ((mesh.triangles[:, :, :2] - lo) / g * 16).round().astype(np.int32)  # 4 fractional bits
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, list(tri), 1, lineType=cv2.LINE_8, shift=4)
    return cv2.dilate(mask, np.ones((3, 3), np.uint8)).astype(bool)  # cover partly touched cells


def _turned(mesh: trimesh.Trimesh, quarter: int) -> trimesh.Trimesh:
    m = mesh.copy()
    if quarter:
        m.apply_transform(rotation_matrix(quarter * np.pi / 2, [0, 0, 1], m.bounds.mean(axis=0)))
    return m


def arrange(meshes: list[trimesh.Trimesh], names: list[str], printer: Printer,
            spacing_mm: float = 3.0) -> tuple[list[trimesh.Trimesh], list[Placement]]:
    """Lay models out on the plate. Returns the moved meshes (standing on Z=0)
    and where each one went."""
    if spacing_mm < 0:
        raise MeshError("spacing must not be negative")
    bx, by, bz = printer.build_volume_mm
    g = GRID_MM
    W, H = int(bx // g), int(by // g)
    grow = int(math.ceil(spacing_mm / g))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)) if grow else None

    items = []
    known: dict[int, list] = {}  # copies of one mesh share their turned versions and footprints
    for idx, (m, name) in enumerate(zip(meshes, names)):
        size = m.bounds[1] - m.bounds[0]
        if size[2] > bz:
            raise MeshError(f"{name} is {size[2]:.1f} mm tall; the printer can do {bz} mm")
        if id(m) not in known:
            turned = [(q, _turned(m, q)) for q in (0, 1, 2, 3)]
            known[id(m)] = [(q, tm, footprint(tm, g)) for q, tm in turned]
        options = [(q, tm, fp) for q, tm, fp in known[id(m)] if fp.shape[0] <= H and fp.shape[1] <= W]
        if not options:
            raise MeshError(f"{name} ({size[0]:.1f} x {size[1]:.1f} mm) is larger than the build plate")
        items.append((idx, name, options, int(options[0][2].sum())))
    items.sort(key=lambda it: -it[3])

    occupied = np.zeros((H + 2 * grow, W + 2 * grow), dtype=np.float32)  # padded by the spacing
    box = None  # bounding box of everything placed: r0, c0, r1, c1
    placed = []
    for idx, name, options, _ in items:
        best = None
        for q, tm, fp in options:
            h, w = fp.shape
            # The footprint grown by the spacing, in a frame `grow` cells bigger all round.
            near = np.pad(fp.astype(np.uint8), grow)
            if kernel is not None:
                near = cv2.dilate(near, kernel)
            # hits[r, c]: overlap if the footprint's corner goes at cell (r, c).
            hits = cv2.filter2D(occupied, -1, near.astype(np.float32), anchor=(0, 0),
                                borderType=cv2.BORDER_CONSTANT)[: H - h + 1, : W - w + 1]
            free = hits < 0.5
            if not free.any():
                continue
            rr, cc = np.nonzero(free)
            if box is None:  # first part in a corner; the layout is centered at the end
                cost = (rr + cc).astype(float)
            else:
                r0, c0 = np.minimum(box[0], rr), np.minimum(box[1], cc)
                r1, c1 = np.maximum(box[2], rr + h), np.maximum(box[3], cc + w)
                cost = (r1 - r0) * (c1 - c0) * 1e3 + (r1 - r0 + c1 - c0)
            k = int(np.argmin(cost))
            cand = (float(cost[k]), q, tm, fp, int(rr[k]), int(cc[k]))
            if best is None or cand[0] < best[0]:
                best = cand
        if best is None:
            raise MeshError(f"only {len(placed)} of {len(items)} models fit on the plate "
                            f"(with {spacing_mm} mm spacing)")
        _, q, tm, fp, r, c = best
        tm = tm.copy()  # each placed copy moves on its own
        h, w = fp.shape
        occupied[grow + r: grow + r + h, grow + c: grow + c + w] += fp
        box = (r, c, r + h, c + w) if box is None else (
            min(box[0], r), min(box[1], c), max(box[2], r + h), max(box[3], c + w))
        placed.append((idx, name, q, tm, r, c))

    out: list = [None] * len(meshes)
    for idx, name, q, tm, r, c in placed:
        lo = tm.bounds[0]
        tm.apply_translation([c * g - lo[0], r * g - lo[1], -lo[2]])
        out[idx] = tm
    # Center the layout (one shift for all keeps the spacing).
    allb = np.vstack([m.bounds for m in out])
    shift = -(allb[:, :2].min(axis=0) + allb[:, :2].max(axis=0)) / 2
    places: list = [None] * len(meshes)
    for idx, name, q, tm, r, c in placed:
        tm.apply_translation([shift[0], shift[1], 0])
        cx, cy = tm.bounds[:, :2].mean(axis=0)
        places[idx] = Placement(name, float(cx), float(cy), 90 * q)
    return out, places
