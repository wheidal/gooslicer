"""Automatic orientation.

Each candidate "down" direction is scored on:

    overhang   area facing down more steeply than the overhang angle, weighted by
               how flat it is (what needs supports, and where support marks go)
    peel       the largest cross-section (peel force; with supports, sudden big
               layers are where prints fail)
    height     the number of layers (print time)

Each term is divided by its best value among the candidates, then weighted:
overhang 1, peel 0.5, height 0.25. It's for printing on supports: everything
facing down counts. (Printing straight on the plate is left to the designer:
overhang area doesn't tell which overhangs bridge or arch safely, and scoring it
tilted models that print fine flat.)

The cross-sections come from voxels of the model (made once), turned with each
candidate. Then the 12 best candidates and the current orientation are sliced
coarsely (0.3 mm) and checked for suction cups and resin traps: the choice is
the best score among those with the least cupped volume (within 2 mm^3). The current orientation is kept unless the best is at least 10%
better, so a model its designer already oriented isn't turned for nothing.

Flat areas facing down: if the choice has a big jump in cross-section from one
0.5 mm step to the next (a flat bottom landing on the supports all at once,
which peels hard), a tilted candidate without such a jump is taken instead, as
long as it scores at most twice as badly and has no more cupped volume.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import trimesh

from .config import Printer
from .hollow import _voxelize

WEIGHTS = (1.0, 0.5, 0.25)  # overhang, peel, height
KEEP_MARGIN = 0.9
# Cross-section growth (mm^2) from one 0.5 mm step to the next that counts as a
# flat area landing at once (the slice summary warns at 600 mm^2 per layer).
JUMP_MM2 = 600.0
JUMP_SCORE_LIMIT = 2.0


@dataclass(eq=False)
class Candidate:
    down: np.ndarray  # unit vector, in the model's current coordinates, that will point down
    overhang_mm2: float
    peel_mm2: float
    height_mm: float
    jump_mm2: float = 0.0  # largest growth in cross-section from one step to the next
    score: float = 0.0
    cups_mm3: float | None = None  # suction cups + resin traps (coarse check), if checked

    def to_dict(self) -> dict:
        return {"down": [round(float(v), 4) for v in self.down], "overhang_mm2": round(self.overhang_mm2, 1),
                "peel_mm2": round(self.peel_mm2, 1), "height_mm": round(self.height_mm, 2),
                "jump_mm2": round(self.jump_mm2, 1),
                "score": round(self.score, 3),
                "cups_mm3": None if self.cups_mm3 is None else round(self.cups_mm3, 1)}


@dataclass
class Orientation:
    rotation: np.ndarray  # 4x4 transform to apply to the mesh
    best: Candidate
    current: Candidate
    changed: bool
    note: str = ""

    def summary(self) -> dict:
        return {"changed": self.changed, "chosen": self.best.to_dict(), "original": self.current.to_dict(),
                "note": self.note}


def _directions(mesh: trimesh.Trimesh, count: int = 400) -> np.ndarray:
    i = np.arange(count) + 0.5
    phi = np.arccos(1 - 2 * i / count)
    theta = math.pi * (1 + 5 ** 0.5) * i
    fib = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    axes = np.vstack([np.eye(3), -np.eye(3)])
    flat = np.empty((0, 3))
    if len(mesh.facets):  # outward normals of the biggest flat faces: lying on them
        order = np.argsort(mesh.facets_area)[::-1][:30]
        flat = mesh.facets_normal[order]
    d = np.vstack([[0, 0, -1.0], axes, flat, fib])  # current orientation first
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def evaluate(mesh: trimesh.Trimesh, printer: Printer, directions: np.ndarray,
             overhang_deg: float = 45.0) -> list[Candidate]:
    n = mesh.face_normals
    area = mesh.area_faces
    cos_t = math.cos(math.radians(overhang_deg))

    volume = abs(mesh.volume) if mesh.is_volume else float(np.prod(mesh.extents))
    # About 150,000 voxels, but no finer than 0.25 mm, and at most ~4 million
    # voxels in the bounding box (a thin or open mesh has little volume).
    box = float(np.prod(np.maximum(mesh.extents, 1e-3)))
    pitch = max(0.25, (volume / 150_000) ** (1 / 3), (box / 4_000_000) ** (1 / 3))
    placed = mesh.copy()
    placed.apply_translation(-placed.bounds[0])
    solid, x0, y1 = _voxelize(placed, printer, pitch)
    zz, rr, cc = np.nonzero(solid)
    pts = np.stack([x0 + (cc + 0.5) * pitch, y1 - (rr + 0.5) * pitch, (zz + 0.5) * pitch], axis=1)
    pts += mesh.bounds[0]
    if len(pts) == 0:  # smaller than one voxel, or not closed: use the corners of the mesh
        pts = np.asarray(mesh.vertices, dtype=float)
    bin_mm = max(pitch, 0.5)

    out = []
    for start in range(0, len(directions), 32):
        d = directions[start:start + 32]
        facing = n @ d.T  # (F, k): > 0 means the face will face down
        over = facing > cos_t
        overhang = (area[:, None] * facing * over).sum(axis=0)
        h = -(pts @ d.T)
        for j in range(len(d)):
            hj = h[:, j]
            counts = np.bincount(((hj - hj.min()) / bin_mm).astype(np.int64))
            peel = counts.max() * pitch**3 / bin_mm if len(counts) else 0.0
            jump = np.diff(np.r_[0, counts]).max() * pitch**3 / bin_mm if len(counts) else 0.0
            out.append(Candidate(d[j], float(overhang[j]), float(peel), float(hj.max() - hj.min() + pitch),
                                 float(jump)))
    best = [min(getattr(c, k) for c in out) for k in ("overhang_mm2", "peel_mm2", "height_mm")]
    for c in out:
        c.score = sum(w * (v + 1.0) / (b + 1.0) for w, v, b in
                      zip(WEIGHTS, (c.overhang_mm2, c.peel_mm2, c.height_mm), best))
    return out


def cupped_volume(mesh: trimesh.Trimesh, down: np.ndarray, pitch: float = 0.3) -> float:
    """Volume of suction cups and resin traps with this side down (coarse slicing)."""
    from .checks import Checker  # imported here: checks imports slice, which is heavy

    # At most ~4 million voxels, whatever the model's size.
    pitch = max(pitch, (float(np.prod(np.maximum(mesh.extents, 1e-3))) / 4_000_000) ** (1 / 3))
    m = mesh.copy()
    m.apply_transform(trimesh.geometry.align_vectors(down, [0, 0, -1.0]))
    m.apply_translation([0, 0, -m.bounds[0][2]])
    solid, _, _ = _voxelize(m, Printer(key="g", name="g", format="none", resolution=(1, 1),
                                       pixel_size_mm=(pitch, pitch), build_volume_mm=(1, 1, 1),
                                       layer_height_range_mm=(pitch, pitch)), pitch)
    grid = Printer(key="g", name="g", format="none", resolution=(solid.shape[2], solid.shape[1]),
                   pixel_size_mm=(pitch, pitch), build_volume_mm=(1, 1, 1),
                   layer_height_range_mm=(pitch, pitch))
    from .slice import Layer
    checker = Checker(grid, min_cavity_layers=1)
    for i, mask in enumerate(solid):
        checker.add(Layer(i, (i + 0.5) * pitch, mask, 0, 0))
    return sum(iss.area_mm2 * (iss.last_layer - iss.layer + 1) * pitch
               for iss in checker.finish() if iss.kind in ("suction_cup", "resin_trap"))


def auto_orient(mesh: trimesh.Trimesh, printer: Printer, overhang_deg: float = 45.0) -> Orientation:
    cands = evaluate(mesh, printer, _directions(mesh), overhang_deg)
    current = cands[0]
    shortlist = sorted(cands[1:], key=lambda c: c.score)[:12] + [current]
    # Also the best few without a big jump in cross-section (tilted flat bottoms).
    smooth = sorted((c for c in cands[1:] if c.jump_mm2 < JUMP_MM2 and c not in shortlist),
                    key=lambda c: c.score)[:4]
    shortlist += smooth
    for c in shortlist:
        c.cups_mm3 = cupped_volume(mesh, c.down)
    least = min(c.cups_mm3 for c in shortlist)
    ok = [c for c in shortlist if c.cups_mm3 <= least + 2.0]
    best = min(ok, key=lambda c: c.score)
    if any(c is current for c in ok) and best.score > current.score * KEEP_MARGIN:
        best = current
    if best.jump_mm2 >= JUMP_MM2:
        gentle = [c for c in ok if c.jump_mm2 < JUMP_MM2 and c.score <= best.score * JUMP_SCORE_LIMIT]
        note = ""
        if gentle:
            best = min(gentle, key=lambda c: c.score)
            note = "tilted so its flat underside doesn't land on the supports all at once"
        elif any(c.jump_mm2 < JUMP_MM2 for c in shortlist):
            note = "a tilt would avoid the big flat layer, but would make suction cups or resin traps"
    else:
        note = ""
    rot = trimesh.geometry.align_vectors(best.down, [0, 0, -1.0])
    return Orientation(rot, best, current, best is not current, note)
