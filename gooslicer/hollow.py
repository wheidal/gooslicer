"""Hollowing with drain holes.

1. Voxelize the placed model on a coarse grid (default about 0.1-0.2 mm) using
   the slicer itself, so overlapping shells and imperfect meshes work the same.
2. Euclidean distance from every solid voxel to the surface; voxels deeper than
   the wall thickness are the cavity. Cavities smaller than min_cavity_mm3 stay
   solid (not worth the risk of trapped resin).
3. Drain holes: cylinders through the wall. Automatic holes go near the bottom
   of each cavity (it's vented early in the print, and resin drains down
   when the part is taken off the plate), sideways through the thinnest wall,
   two per cavity in different directions.
4. While slicing, each full-resolution layer has the cavity (upscaled from the
   grid) and the holes removed, so the outer surface isn't affected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy import ndimage

from .config import Printer
from .slice import Layer, Slicer

MAX_VOXELS = 30_000_000  # about 1 GB peak during the distance transform


class HollowError(Exception):
    pass


@dataclass
class DrainHole:
    start: np.ndarray  # inside the cavity, mm (plate coordinates)
    end: np.ndarray  # just outside the model
    radius: float
    auto: bool = True

    def to_dict(self) -> dict:
        r = lambda v: [round(float(x), 2) for x in v]
        return {"start_mm": r(self.start), "end_mm": r(self.end), "diameter_mm": round(2 * self.radius, 2),
                "auto": self.auto}

    def describe(self) -> str:
        s, e = self.start, self.end
        return (f"{2 * self.radius:.1f} mm hole at z={s[2]:.1f} mm, from ({s[0]:.1f}, {s[1]:.1f}) "
                f"to ({e[0]:.1f}, {e[1]:.1f})")


@dataclass
class Hollowing:
    pitch: float
    x0: float  # plate x of the grid's left edge
    y1: float  # plate y of the grid's top edge
    cavity: np.ndarray  # bool (layers, rows, cols); rows run toward -y like the LCD
    holes: list[DrainHole] = field(default_factory=list)
    cavities: int = 0
    cavity_volume_mm3: float = 0.0
    wall_mm: float = 0.0
    lattice_cell_mm: float = 0.0  # 0 = an empty cavity; else a lattice of this cell size inside
    lattice_strut_mm: float = 1.0

    def apply(self, layer: Layer, printer: Printer) -> Layer:
        """Remove the cavity and the drain holes from a full-resolution layer."""
        mask = layer.mask
        if mask.size == 0:
            return layer
        h, w = mask.shape
        W, H = printer.resolution
        px, py = printer.pixel_size_mm
        xs = (np.arange(layer.col0, layer.col0 + w) + 0.5 - W / 2) * px
        ys = (H / 2 - np.arange(layer.row0, layer.row0 + h) - 0.5) * py
        remove = np.zeros_like(mask)

        k = math.floor(layer.z / self.pitch)
        if 0 <= k < self.cavity.shape[0]:
            plane = self.cavity[k]
            if plane.any():
                vc = np.floor((xs - self.x0) / self.pitch).astype(np.int64)
                vr = np.floor((self.y1 - ys) / self.pitch).astype(np.int64)
                okc = (vc >= 0) & (vc < plane.shape[1])
                okr = (vr >= 0) & (vr < plane.shape[0])
                sub = plane[np.ix_(np.clip(vr, 0, plane.shape[0] - 1), np.clip(vc, 0, plane.shape[1] - 1))]
                remove |= sub & okr[:, None] & okc[None, :]

        for hole in self.holes:
            _mark_hole(remove, hole, xs, ys, layer.z)
        if self.lattice_cell_mm > 0 and remove.any():
            # The lattice stays, in the cavity and where drain holes pass: a strut cut by
            # a hole would hang in mid-air above it. The holes stay open around the struts.
            c = self.lattice_cell_mm
            remove &= ~lattice_mask(xs + c / 2, ys + c / 2, layer.z, c, self.lattice_strut_mm / 2)
        if not remove.any():
            return layer
        gray = None if layer.gray is None else np.where(remove, 0, layer.gray).astype(np.uint8)
        return Layer(layer.index, layer.z, mask & ~remove, layer.row0, layer.col0, gray)

    def summary(self) -> dict:
        return {
            "wall_mm": self.wall_mm,
            "lattice_cell_mm": self.lattice_cell_mm,
            "voxel_mm": round(self.pitch, 4),
            "cavities": self.cavities,
            "cavity_volume_ml": round(self.cavity_volume_mm3 / 1000, 3),
            "drain_holes": [h.to_dict() for h in self.holes],
        }


def lattice_mask(xs: np.ndarray, ys: np.ndarray, z: float, cell: float, r: float) -> np.ndarray:
    """Where the inside lattice is, in one layer: (len(ys), len(xs)) bool.

    Vertical pillars on a cell x cell grid, joined by struts leaning 45 degrees in
    the X-Z and Y-Z planes through the pillars (an X between each pair of
    neighbouring pillars, in every cell height). Every strut leans at most 45
    degrees, so each layer of it rests on the one below (no islands), and the
    space around stays one connected volume, so resin drains out.
    """
    def wrap(a, b):  # distance on a circle of length `cell`
        d = np.abs(a - b) % cell
        return np.minimum(d, cell - d)
    zz = z % cell
    rd = r * math.sqrt(2)  # a 45 degree strut cut flat is sqrt(2) times as long
    du, dv = wrap(xs, 0.0), wrap(ys, 0.0)
    pillars = du[None, :] ** 2 + dv[:, None] ** 2 < r * r
    diag_u = np.minimum(wrap(xs, zz), wrap(xs, cell - zz)) < rd  # struts in the X-Z planes
    diag_v = np.minimum(wrap(ys, zz), wrap(ys, cell - zz)) < rd  # struts in the Y-Z planes
    return pillars | ((dv < r)[:, None] & diag_u[None, :]) | (diag_v[:, None] & (du < r)[None, :])


def _mark_hole(remove: np.ndarray, hole: DrainHole, xs: np.ndarray, ys: np.ndarray, z: float) -> None:
    """Mark the pixels of this layer that lie inside the hole's cylinder."""
    a, b, r = hole.start, hole.end, hole.radius
    if z < min(a[2], b[2]) - r or z > max(a[2], b[2]) + r:
        return
    lo = np.minimum(a, b) - r
    hi = np.maximum(a, b) + r
    ci = np.flatnonzero((xs >= lo[0]) & (xs <= hi[0]))
    ri = np.flatnonzero((ys >= lo[1]) & (ys <= hi[1]))
    if len(ci) == 0 or len(ri) == 0:
        return
    X, Y = np.meshgrid(xs[ci], ys[ri])
    d = np.stack([X - a[0], Y - a[1], np.full_like(X, z - a[2])], axis=-1)
    u = b - a
    t = np.clip((d @ u) / float(u @ u), 0.0, 1.0)
    dist2 = ((d - t[..., None] * u) ** 2).sum(axis=-1)
    remove[ri[0] : ri[-1] + 1, ci[0] : ci[-1] + 1] |= dist2 <= r * r


def _voxelize(mesh: trimesh.Trimesh, printer: Printer, pitch: float):
    """Solid voxels of the placed model: (bool array (layers, rows, cols), x0, y1)."""
    lo, hi = mesh.bounds
    pad = 2
    nx = int(math.ceil((hi[0] - lo[0]) / pitch)) + 2 * pad
    ny = int(math.ceil((hi[1] - lo[1]) / pitch)) + 2 * pad
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    grid = Printer(key="voxels", name="voxel grid", format="none", resolution=(nx, ny),
                   pixel_size_mm=(pitch, pitch), build_volume_mm=(nx * pitch, ny * pitch, hi[2] + 1),
                   layer_height_range_mm=(pitch, pitch))
    m = mesh.copy()
    m.apply_translation([-cx, -cy, 0])
    s = Slicer(m, grid, pitch)
    solid = np.zeros((s.num_layers, ny, nx), dtype=bool)
    for layer in s:
        h, w = layer.mask.shape
        solid[layer.index, layer.row0 : layer.row0 + h, layer.col0 : layer.col0 + w] = layer.mask
    return solid, cx - nx / 2 * pitch, cy + ny / 2 * pitch


def choose_pitch(mesh: trimesh.Trimesh, wall_mm: float) -> float:
    dx, dy, dz = mesh.bounds[1] - mesh.bounds[0]
    budget = (dx * dy * dz / MAX_VOXELS) ** (1 / 3)
    return max(0.1, min(wall_mm / 4, 0.25), budget)


def hollow(mesh: trimesh.Trimesh, printer: Printer, wall_mm: float, holes: str | list = "auto",
           hole_diameter_mm: float = 3.0, pitch: float | None = None,
           min_cavity_mm3: float = 20.0, max_slope_deg: float = 65.0) -> Hollowing | None:
    """Work out the cavity and drain holes for a placed model; None if nothing is thick enough."""
    if wall_mm <= 0:
        raise HollowError("wall thickness must be positive")
    if hole_diameter_mm <= 0:
        raise HollowError("drain hole diameter must be positive")
    pitch = pitch or choose_pitch(mesh, wall_mm)
    solid, x0, y1 = _voxelize(mesh, printer, pitch)
    if solid.size > 2 * MAX_VOXELS:
        raise HollowError(f"voxel grid too large ({solid.size:,} voxels); use a larger --hollow-voxel")

    # Distance from each solid voxel to the nearest empty one (empty above and below too).
    dist = ndimage.distance_transform_edt(np.pad(solid, ((1, 1), (0, 0), (0, 0))), sampling=pitch)[1:-1]
    cavity = dist > wall_mm + pitch / 2  # voxel centers sit half a voxel inside the surface
    del dist

    labels, n = ndimage.label(cavity)
    if n:
        sizes = np.bincount(labels.ravel())
        keep = sizes * pitch**3 >= min_cavity_mm3
        keep[0] = False
        cavity = keep[labels]
        labels = np.where(cavity, labels, 0)
        kept = np.flatnonzero(keep)
    else:
        kept = np.array([], dtype=np.int64)
    if len(kept) == 0:
        return None

    result = Hollowing(pitch, x0, y1, cavity, cavities=len(kept),
                       cavity_volume_mm3=float(cavity.sum()) * pitch**3, wall_mm=wall_mm)
    radius = hole_diameter_mm / 2
    if holes == "auto":
        for lab in kept:
            result.holes += _auto_holes(labels == lab, cavity, solid, result, radius, max_slope_deg)
    elif holes != "none":
        result.holes += [_manual_hole(np.asarray(p, dtype=float), cavity, result, radius) for p in holes]
    return result


def _center(result: Hollowing, k: float, r: float, c: float) -> np.ndarray:
    p = result.pitch
    return np.array([result.x0 + (c + 0.5) * p, result.y1 - (r + 0.5) * p, (k + 0.5) * p])


def _auto_holes(comp: np.ndarray, cavity: np.ndarray, solid: np.ndarray, result: Hollowing,
                radius: float, max_slope_deg: float = 65.0) -> list[DrainHole]:
    """Two holes from the bottom of one cavity, out through the shortest wall path.

    Holes start just above the cavity's lowest point and run sideways or slope
    down and out (0-65 degrees), so they also drain a bowl-shaped bottom. On a
    flat cavity floor this leaves a groove up to half the hole radius deep along
    the inside of the floor, from the middle to the wall. The
    opening must end up above the build plate. The second hole points at least
    90 degrees away from the first.
    """
    p = result.pitch
    k_low = int(np.flatnonzero(comp.any(axis=(1, 2)))[0])
    rows, cols = np.nonzero(comp[k_low])
    i = np.argmin((rows - rows.mean()) ** 2 + (cols - cols.mean()) ** 2)
    start = np.array([k_low + 0.5 * radius / p, float(rows[i]), float(cols[i])])  # (layer, row, col)

    nk, nr, nc = solid.shape
    found = []  # (wall length mm, azimuth, direction, entry, exit) in index space
    for elev in np.radians([e for e in (0, 20, 35, 50, 65) if e <= max_slope_deg]):
        for az in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            d = np.array([-np.sin(elev), -np.sin(az) * np.cos(elev), np.cos(az) * np.cos(elev)])
            entry = start.copy() if solid[_idx(start)] and not comp[_idx(start)] else None
            pos = start.copy()
            for _ in range(int(4 * (nk + nr + nc))):
                pos = pos + d * 0.5
                k, r, c = _idx(pos)
                if k < 0:  # ran into the build plate
                    break
                if not (k < nk and 0 <= r < nr and 0 <= c < nc):
                    break
                if comp[k, r, c]:
                    entry = None
                elif cavity[k, r, c]:  # another cavity: not a way out
                    break
                elif solid[k, r, c]:
                    if entry is None:
                        entry = pos.copy()
                else:
                    if entry is not None and (pos[0] + 0.5) * p >= radius + p:  # opening above the plate
                        found.append((float(np.linalg.norm((pos - entry) * p)), az, d, entry, pos.copy()))
                    break
    if not found:
        return []
    found.sort(key=lambda f: f[0])
    picks = [found[0]]
    for f in found[1:]:
        if abs((f[1] - picks[0][1] + np.pi) % (2 * np.pi) - np.pi) >= np.pi / 2:
            picks.append(f)
            break

    holes = []
    for _, _, d, entry, exit_ in picks:
        dxyz = np.array([d[2], -d[1], d[0]])  # index-space direction -> plate x, y, z
        # From the cavity's lowest point (so even a narrow bowl bottom is opened up)
        # to a little outside the model.
        a = _center(result, *start)
        b = _center(result, *exit_) + dxyz * 0.5
        holes.append(DrainHole(a, b, radius, auto=True))
    return holes


def _idx(pos: np.ndarray) -> tuple[int, int, int]:
    return int(math.floor(pos[0])), int(round(pos[1])), int(round(pos[2]))


def _manual_hole(point: np.ndarray, cavity: np.ndarray, result: Hollowing, radius: float) -> DrainHole:
    """A hole from the given surface point straight to the nearest part of a cavity."""
    if point.shape != (3,):
        raise HollowError("drain hole positions need X,Y,Z")
    shell = cavity & ~ndimage.binary_erosion(cavity)
    k, r, c = np.nonzero(shell)
    centers = np.stack([result.x0 + (c + 0.5) * result.pitch, result.y1 - (r + 0.5) * result.pitch,
                        (k + 0.5) * result.pitch], axis=1)
    target = centers[np.argmin(((centers - point) ** 2).sum(axis=1))]
    d = point - target
    length = float(np.linalg.norm(d))
    if length == 0:
        raise HollowError(f"drain hole position {point.tolist()} is inside the cavity")
    d /= length
    return DrainHole(target - d * 2 * result.pitch, point + d * 1.0, radius, auto=False)


def inside_hole(holes: list[DrainHole], margin: float = 0.0):
    """A test for points inside any of the holes (grown by margin)."""
    def test(p: np.ndarray) -> bool:
        for h in holes:
            u = h.end - h.start
            t = np.clip(np.dot(p - h.start, u) / np.dot(u, u), 0, 1)
            if np.linalg.norm(p - (h.start + t * u)) <= h.radius + margin:
                return True
        return False
    return test
