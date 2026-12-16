"""Automatic supports (first version).

The model is lifted off the plate. Support points are placed on downward-facing
surfaces flatter than the overhang angle, about one per spacing x spacing cell
of the plate (the lowest point in each cell), plus every local low point of the
mesh, where an island would start. Each support is:

    contact tip   a narrow cone from slightly inside the model down to the pillar
    pillar        straight down
    base pad      a wider cone on the build plate

If the model is in the way below a point, the support stands on the model
instead, ending in a second small tip. Supports are meshes, sliced together with
the model; the nonzero fill merges the overlapping shells.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import trimesh

from .mesh import MeshError


@dataclass
class SupportSettings:
    overhang_deg: float = 45.0  # surfaces flatter than this (from horizontal) get supports
    spacing_mm: float = 3.0
    lift_mm: float = 5.0  # gap between the plate and the model's lowest point
    tip_diameter_mm: float = 0.5
    pillar_diameter_mm: float = 1.2
    base_diameter_mm: float = 3.0
    base_height_mm: float = 0.6
    tip_length_mm: float = 2.0
    penetration_mm: float = 0.3  # how far a tip reaches into the model

    def check(self) -> None:
        if not 0 < self.overhang_deg < 90:
            raise MeshError("support overhang angle must be between 0 and 90 degrees")
        if self.spacing_mm <= 0 or self.tip_diameter_mm <= 0 or self.pillar_diameter_mm <= 0:
            raise MeshError("support sizes must be positive")
        if self.lift_mm < self.base_height_mm + self.tip_length_mm:
            raise MeshError(f"lift must be at least {self.base_height_mm + self.tip_length_mm} mm "
                            "(base pad + contact tip)")


@dataclass
class SupportResult:
    mesh: trimesh.Trimesh | None
    on_plate: int
    on_model: int
    skipped: int  # points too close above the model to fit a support

    def summary(self) -> dict:
        return {"on_plate": self.on_plate, "on_model": self.on_model, "skipped": self.skipped}


def frustum(a: np.ndarray, b: np.ndarray, ra: float, rb: float, sections: int = 10) -> trimesh.Trimesh | None:
    """A closed cone/cylinder from point a (radius ra) to point b (radius rb)."""
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return None
    u = axis / length
    helper = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    ang = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    ring = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
    verts = np.vstack([a + ra * ring, b + rb * ring, a, b])
    k = np.arange(sections)
    k1 = (k + 1) % sections
    ca, cb = 2 * sections, 2 * sections + 1
    faces = np.vstack([
        np.stack([k, k1, k1 + sections], axis=1),
        np.stack([k, k1 + sections, k + sections], axis=1),
        np.stack([np.full(sections, ca), k1, k], axis=1),
        np.stack([np.full(sections, cb), k + sections, k1 + sections], axis=1),
    ])
    m = trimesh.Trimesh(verts, faces, process=False)
    if m.volume < 0:
        m.invert()
    return m


def support_points(model: trimesh.Trimesh, s: SupportSettings) -> np.ndarray:
    """Points on the model's underside that need support, (N, 3)."""
    normals = model.face_normals
    need = normals[:, 2] < -math.cos(math.radians(s.overhang_deg))
    pts = np.empty((0, 3))
    if need.any():
        area = float(model.area_faces[need].sum())
        sub = model.submesh([np.flatnonzero(need)], append=True)
        count = int(min(200_000, max(200, 30 * area / s.spacing_mm**2)))
        pts, _ = trimesh.sample.sample_surface(sub, count, seed=0)
        # In each spacing x spacing cell: the lowest sample of every overhang at a
        # different height (an overhang above another one needs its own support).
        cell = np.floor(pts[:, :2] / s.spacing_mm).astype(np.int64)
        order = np.lexsort((pts[:, 2], cell[:, 1], cell[:, 0]))
        pts, cell = pts[order], cell[order]
        new_cell = np.r_[True, (cell[1:] != cell[:-1]).any(axis=1)]
        gap = s.tip_length_mm + 1.0
        keep = np.zeros(len(pts), dtype=bool)
        last_z = -np.inf
        for i in range(len(pts)):
            if new_cell[i] or pts[i, 2] > last_z + gap:
                keep[i] = True
                last_z = pts[i, 2]
        pts = pts[keep]

    # Local low points: vertices lower than all their neighbours (islands start there).
    v = model.vertices
    lows = []
    for i, nbrs in enumerate(model.vertex_neighbors):
        if nbrs and v[i, 2] < v[nbrs, 2].min():
            lows.append(v[i])
    for p in lows:
        if len(pts) == 0 or np.min(np.hypot(*(pts[:, :2] - p[:2]).T) + 2 * np.abs(pts[:, 2] - p[2])) > s.spacing_mm / 2:
            pts = np.vstack([pts, p])
    return pts


class _DownRays:
    """Highest point of the model straight below a given point (vectorized over triangles)."""

    def __init__(self, model: trimesh.Trimesh):
        t = np.asarray(model.triangles)
        self.t = t
        self.nz = model.face_normals[:, 2]
        self.lo = t[:, :, :2].min(axis=1)
        self.hi = t[:, :, :2].max(axis=1)

    def hit_below(self, x: float, y: float, z: float) -> tuple[float, float] | None:
        """(height, normal z) of the first surface straight below (x, y, z), or None."""
        cand = (self.lo[:, 0] <= x) & (self.hi[:, 0] >= x) & (self.lo[:, 1] <= y) & (self.hi[:, 1] >= y)
        t = self.t[cand]
        nz = self.nz[cand]
        if len(t) == 0:
            return None
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        ok = np.abs(det) > 1e-12
        a, b, c, det, nz = a[ok], b[ok], c[ok], det[ok], nz[ok]
        l1 = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (y - a[:, 1])) / det
        l2 = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / det
        inside = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
        zs = (a[:, 2] + l1 * (b[:, 2] - a[:, 2]) + l2 * (c[:, 2] - a[:, 2]))[inside]
        nz = nz[inside]
        below = zs < z - 1e-6
        if not below.any():
            return None
        i = np.argmax(np.where(below, zs, -np.inf))
        return float(zs[i]), float(nz[i])


def generate(model: trimesh.Trimesh, s: SupportSettings, avoid=None) -> SupportResult:
    """Supports for a model that has already been lifted (its lowest point at s.lift_mm).

    `avoid(point) -> bool` drops support points (for example inside drain holes,
    which will be cut away).
    """
    s.check()
    rt, rp, rb = s.tip_diameter_mm / 2, s.pillar_diameter_mm / 2, s.base_diameter_mm / 2
    rays = _DownRays(model)
    parts: list[trimesh.Trimesh] = []
    on_plate = on_model = skipped = 0
    for p in support_points(model, s):
        if avoid is not None and avoid(p):
            continue
        x, y, z = p
        top = np.array([x, y, z + s.penetration_mm])
        hit = rays.hit_below(x, y, z - 1e-3)
        if hit is None:  # nothing below: stand on the plate
            q = np.array([x, y, z - s.tip_length_mm])
            if q[2] < s.base_height_mm:
                skipped += 1
                continue
            base_top = np.array([x, y, s.base_height_mm])
            pieces = [frustum(q, top, rp, rt), frustum(base_top, q, rp, rp),
                      frustum(np.array([x, y, 0.0]), base_top, rb, rp)]
            on_plate += 1
        else:
            z_hit, nz_hit = hit
            gap = z - z_hit
            if nz_hit <= 0 or gap < 0.6:
                # Below is another underside (overlapping shells), or the surfaces nearly touch.
                skipped += 1
                continue
            anchor = np.array([x, y, z_hit - s.penetration_mm])
            if gap < 2 * s.tip_length_mm + 0.5:  # short strut: a tip at each end
                mid = np.array([x, y, (z + z_hit) / 2])
                pieces = [frustum(anchor, mid, rt, rp), frustum(mid, top, rp, rt)]
            else:
                q = np.array([x, y, z - s.tip_length_mm])
                foot = np.array([x, y, z_hit + s.tip_length_mm])
                pieces = [frustum(q, top, rp, rt), frustum(foot, q, rp, rp), frustum(anchor, foot, rt, rp)]
            on_model += 1
        parts += [m for m in pieces if m is not None]
    mesh = trimesh.util.concatenate(parts) if parts else None
    return SupportResult(mesh, on_plate, on_model, skipped)


def lift(model: trimesh.Trimesh, s: SupportSettings) -> trimesh.Trimesh:
    m = model.copy()
    m.apply_translation([0, 0, s.lift_mm - m.bounds[0][2]])
    return m


def settings_dict(s: SupportSettings) -> dict:
    return asdict(s)
