"""Cutting a model that is too big for the printer into pieces that fit.

Cuts are flat, across the model's longest directions, at equal spacing: as few
pieces as fit the build volume (turning the model 90 degrees on the plate first
if that's enough, or needs fewer pieces). Cuts across X come first, then Y, then
Z, so a later cut never runs through a peg already placed by an earlier one.

Each cut face gets alignment pegs, so the pieces only glue together one way:
pegs on the piece below the cut (in the direction of the cut's axis), holes with
a little clearance in the one above. Pegs go where the cross-section is widest
inside (a distance transform of the cut face): two when there's room, so the
pieces can't turn on one peg; smaller pegs or none on thin cut faces.

The cutting is done with manifold3d, which needs a closed mesh.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import manifold3d as mf
import numpy as np
import trimesh

from .config import Printer
from .mesh import MeshError

MARGIN_MM = 2.0  # pieces stay this much inside the build volume
PEG_SIZES = ((1.5, 3.5), (1.0, 2.5))  # (radius, length) to try, biggest first
PEG_WALL_MM = 1.2  # resin around a peg or hole, at least
CLEARANCE_MM = 0.15  # holes are this much bigger all round
GRID_MM = 0.25  # raster for finding peg positions


@dataclass
class Cut:
    axis: int  # 0 = X, 1 = Y, 2 = Z
    at_mm: float
    pegs: list = field(default_factory=list)  # (x, y, z) of each peg on the cut face
    peg_diameter_mm: float = 0.0
    from_end_mm: float = 0.0  # distance from the model's low end along the axis
    length_mm: float = 0.0  # the model's length along the axis

    def describe(self) -> str:
        ax = "XYZ"[self.axis]
        where = f"cut across {ax} at {self.from_end_mm:.1f} of {self.length_mm:.1f} mm"
        if not self.pegs:
            return f"{where}, no pegs (the cut face is too thin): glue it lined up by eye"
        return (f"{where}, {len(self.pegs)} peg{'s' if len(self.pegs) > 1 else ''} "
                f"of {self.peg_diameter_mm:g} mm")


@dataclass
class SplitResult:
    pieces: list[trimesh.Trimesh]
    cuts: list[Cut]
    turned: bool  # turned 90 degrees on the plate to fit


def _space(printer: Printer, z_reserved: float) -> tuple[float, float, float]:
    bx, by, bz = printer.build_volume_mm
    return bx - 2 * MARGIN_MM, by - 2 * MARGIN_MM, bz - MARGIN_MM - z_reserved


def plan(extents, printer: Printer, z_reserved: float = 0.0) -> tuple[bool, tuple[int, int, int]]:
    """(turn 90 degrees?, pieces along X, Y, Z) with the fewest pieces."""
    sx, sy, sz = _space(printer, z_reserved)
    if min(sx, sy, sz) <= 0:
        raise MeshError("the printer's build volume is too small to split for")
    ex, ey, ez = extents
    nz = max(1, math.ceil(ez / sz))
    options = []
    for turned, (a, b) in ((False, (ex, ey)), (True, (ey, ex))):
        nx, ny = max(1, math.ceil(a / sx)), max(1, math.ceil(b / sy))
        options.append((nx * ny, turned, (nx, ny)))
    _, turned, (nx, ny) = min(options, key=lambda o: (o[0], o[1]))
    return turned, (nx, ny, nz)


def needs_split(mesh: trimesh.Trimesh, printer: Printer, z_reserved: float = 0.0) -> bool:
    turned, counts = plan(mesh.extents, printer, z_reserved)
    return counts != (1, 1, 1)


def _to_manifold(mesh: trimesh.Trimesh) -> mf.Manifold:
    try:
        m = mf.Manifold(mf.Mesh(vert_properties=np.asarray(mesh.vertices, np.float32),
                                tri_verts=np.asarray(mesh.faces, np.uint32)))
    except Exception:  # manifold3d raises ManifoldError for open or tangled meshes
        m = None
    if m is None or m.status() != mf.Error.NoError or m.is_empty():
        raise MeshError("can't split this model: its mesh isn't closed (try opening it in a mesh "
                        "repair tool first)")
    return m


def _to_trimesh(m: mf.Manifold) -> trimesh.Trimesh:
    out = m.to_mesh()
    return trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], np.asarray(out.tri_verts), process=True)


# Rotations taking each axis to +Z (and back), so every cut is at a Z height.
def _to_z(axis: int) -> np.ndarray:
    if axis == 2:
        return np.eye(4)
    return trimesh.geometry.align_vectors(np.eye(3)[axis], [0, 0, 1.0])


def _peg_spots(section: mf.CrossSection, radius: float) -> list[tuple[float, float]]:
    """Up to two spots on the cut face with room for a peg of this radius."""
    polys = section.to_polygons()
    if not polys:
        return []
    pts = np.vstack(polys)
    lo = pts.min(axis=0) - 2 * GRID_MM
    hi = pts.max(axis=0) + 2 * GRID_MM
    w, h = (np.ceil((hi - lo) / GRID_MM).astype(int) + 1)
    if w * h > 16_000_000:  # a huge cut face: a coarser grid is plenty
        return _peg_spots_coarse(polys, lo, hi, radius)
    img = np.zeros((h, w), np.uint8)
    # Even-odd fill: holes in the cut face (inner contours) stay empty.
    contours = [np.round((p - lo) / GRID_MM).astype(np.int32) for p in polys]
    for c in contours:
        layer = np.zeros_like(img)
        cv2.fillPoly(layer, [c], 1)
        img ^= layer
    return _pick(img, lo, GRID_MM, radius)


def _peg_spots_coarse(polys, lo, hi, radius):
    g = max(GRID_MM, float(np.max(hi - lo)) / 4000)
    w, h = (np.ceil((hi - lo) / g).astype(int) + 1)
    img = np.zeros((h, w), np.uint8)
    for p in polys:
        layer = np.zeros_like(img)
        cv2.fillPoly(layer, [np.round((p - lo) / g).astype(np.int32)], 1)
        img ^= layer
    return _pick(img, lo, g, radius)


def _pick(img: np.ndarray, lo: np.ndarray, grid: float, radius: float) -> list[tuple[float, float]]:
    dt = cv2.distanceTransform(img, cv2.DIST_L2, 5) * grid
    need = radius + CLEARANCE_MM + PEG_WALL_MM + 2 * grid  # the raster and polygon are approximate
    if dt.max() < need:
        return []
    r, c = np.unravel_index(int(np.argmax(dt)), dt.shape)
    first = (float(lo[0] + c * grid), float(lo[1] + r * grid))
    # A second peg: room for one, as far from the first as possible.
    rows, cols = np.nonzero(dt >= need + 1.0)  # the second peg a bit further in, if there's room
    if not len(rows):
        rows, cols = np.nonzero(dt >= need)
    if len(rows):
        d = np.hypot(cols - c, rows - r) * grid
        k = int(np.argmax(d))
        if d[k] >= 4 * radius + 2 * PEG_WALL_MM:
            return [first, (float(lo[0] + cols[k] * grid), float(lo[1] + rows[k] * grid))]
    return [first]


def _cut(m: mf.Manifold, axis: int, at: float) -> tuple[mf.Manifold, mf.Manifold, Cut]:
    """Cut at `at` along `axis`: (below, above, Cut), below with pegs, above with holes."""
    rot = _to_z(axis)
    inv = np.linalg.inv(rot)
    mz = m.transform(rot[:3, :])
    # The cut height in the turned frame (the axis maps to +Z, so the height is `at`).
    above, below = mz.split_by_plane((0, 0, 1.0), at)
    cut = Cut(axis, at)
    section = mz.slice(at)
    for radius, length in PEG_SIZES:
        spots = _peg_spots(section, radius)
        if spots:
            break
    if spots:
        cut.peg_diameter_mm = 2 * radius
        for x, y in spots:
            # The peg reaches 1 mm into the piece below, so it's one solid with it.
            peg = mf.Manifold.cylinder(length + 1.0, radius, radius * 0.8, 32).translate((x, y, at - 1.0))
            hole = mf.Manifold.cylinder(length + 0.4, radius + CLEARANCE_MM, -1.0, 32).translate(
                (x, y, at - 0.01))
            below = below + peg
            above = above - hole
            cut.pegs.append(tuple(float(v) for v in (inv @ np.array([x, y, at, 1.0]))[:3]))
    return below.transform(inv[:3, :]), above.transform(inv[:3, :]), cut


def split(mesh: trimesh.Trimesh, printer: Printer, z_reserved: float = 0.0) -> SplitResult:
    """Cut the mesh into pieces that fit (see the module docstring)."""
    turned, (nx, ny, nz) = plan(mesh.extents, printer, z_reserved)
    m = mesh.copy()
    if turned:
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 0, 1]))
    pieces = [_to_manifold(m)]
    lo, hi = m.bounds
    cuts = []
    for axis, n in ((0, nx), (1, ny), (2, nz)):
        for k in range(1, n):
            at = float(lo[axis] + (hi[axis] - lo[axis]) * k / n)
            nxt = []
            for p in pieces:
                b_lo, b_hi = p.bounding_box()[axis], p.bounding_box()[axis + 3]
                if b_lo < at < b_hi:
                    below, above, cut = _cut(p, axis, at)
                    cut.from_end_mm, cut.length_mm = at - float(lo[axis]), float(hi[axis] - lo[axis])
                    cuts.append(cut)
                    nxt += [q for q in (below, above) if not q.is_empty()]
                else:
                    nxt.append(p)
            pieces = nxt
    out = [_to_trimesh(p) for p in pieces]
    # Biggest piece first, so part numbers follow size.
    out.sort(key=lambda t: -abs(t.volume))
    return SplitResult(out, cuts, turned)
