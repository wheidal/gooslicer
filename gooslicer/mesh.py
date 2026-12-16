"""Loading, transforming and placing models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix

from .config import Printer


class MeshError(Exception):
    pass


FORMATS = (".stl", ".3mf", ".obj", ".ply", ".off")


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    """Read a model file. STL, 3MF, OBJ, PLY and OFF; a file with several objects
    (a 3MF plate, an OBJ with groups) becomes one mesh, keeping their positions.
    Lengths are millimetres: 3MF files that state another unit are converted;
    STL, OBJ, PLY and OFF have no unit and are taken as millimetres."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in FORMATS:
        raise MeshError(f"{path}: can't read {ext or 'files without an extension'} "
                        f"(supported: {', '.join(f[1:].upper() for f in FORMATS)})")
    if not path.is_file():
        raise MeshError(f"{path}: file not found")
    try:
        loaded = trimesh.load(path, file_type=ext[1:])
        if isinstance(loaded, trimesh.Scene):
            if ext == ".3mf" and loaded.units and loaded.units not in ("mm", "millimeter", "millimeters"):
                loaded = loaded.convert_units("mm")
            meshes = [g for g in loaded.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces)]
            mesh = trimesh.util.concatenate(meshes) if meshes else None
        else:
            mesh = loaded
    except Exception as e:  # trimesh raises many exception types on bad files
        raise MeshError(f"{path}: could not read {ext[1:].upper()} ({e})") from e
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise MeshError(f"{path}: no triangles found")
    return mesh


def transform(
    mesh: trimesh.Trimesh,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rotate_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> trimesh.Trimesh:
    """Scale, then rotate about X, Y, Z in that order (around the model's center)."""
    if any(s == 0 for s in scale):
        raise MeshError("scale factors must be non-zero")
    m = mesh.copy()
    m.apply_transform(np.diag([*scale, 1.0]))
    for axis, deg in zip(np.eye(3), rotate_deg):
        if deg:
            center = m.bounds.mean(axis=0)
            m.apply_transform(rotation_matrix(np.radians(deg), axis, center))
    return m


def place(
    mesh: trimesh.Trimesh, printer: Printer, offset_xy: tuple[float, float] = (0.0, 0.0)
) -> trimesh.Trimesh:
    """Center the model on the plate (plus offset), drop it to Z=0 and check it fits.

    Plate coordinates: the origin is the center of the build plate, Z up.
    """
    lo, hi = mesh.bounds
    shift = np.array(
        [offset_xy[0] - (lo[0] + hi[0]) / 2, offset_xy[1] - (lo[1] + hi[1]) / 2, -lo[2]]
    )
    m = mesh.copy()
    m.apply_translation(shift)

    lo, hi = m.bounds
    bx, by, bz = printer.build_volume_mm
    eps = 1e-6
    size = hi - lo
    if size[0] > bx + eps or size[1] > by + eps or size[2] > bz + eps:
        raise MeshError(
            f"model is {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} mm; "
            f"build volume is {bx} x {by} x {bz} mm (try --scale, or --rotate to fit it diagonally)"
        )
    if lo[0] < -bx / 2 - eps or hi[0] > bx / 2 + eps or lo[1] < -by / 2 - eps or hi[1] > by / 2 + eps:
        raise MeshError("model extends past the edge of the build plate; adjust --move")
    return m


@dataclass
class RepairReport:
    merged_vertices: int = 0
    removed_degenerate_faces: int = 0
    removed_duplicate_faces: int = 0
    flipped_faces: int = 0
    holes_filled: bool = False
    bodies: int = 0
    watertight_before: bool = False
    watertight: bool = False
    winding_consistent: bool = False

    def changed(self) -> bool:
        return bool(self.merged_vertices or self.removed_degenerate_faces or self.removed_duplicate_faces
                    or self.flipped_faces or self.holes_filled)

    def summary(self) -> str:
        parts = []
        if self.merged_vertices:
            parts.append(f"merged {self.merged_vertices} duplicate vertices")
        if self.removed_degenerate_faces:
            parts.append(f"removed {self.removed_degenerate_faces} zero-area triangles")
        if self.removed_duplicate_faces:
            parts.append(f"removed {self.removed_duplicate_faces} duplicate triangles")
        if self.flipped_faces:
            parts.append(f"turned {self.flipped_faces} inside-out triangles the right way")
        if self.holes_filled:
            parts.append("filled small holes")
        return "; ".join(parts) or "nothing to fix"


def repair(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, RepairReport]:
    """Fix common STL problems. The slicer's fill rule relies on triangle winding,
    so making each shell's winding consistent and outward matters most."""
    rep = RepairReport(watertight_before=bool(mesh.is_watertight))
    m = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=mesh.faces.copy(), process=False)

    n = len(m.vertices)
    m.merge_vertices()
    rep.merged_vertices = n - len(m.vertices)

    keep = m.nondegenerate_faces()
    rep.removed_degenerate_faces = int((~keep).sum())
    m.update_faces(keep)

    unique = m.unique_faces()
    rep.removed_duplicate_faces = int(len(m.faces) - unique.sum())
    m.update_faces(unique)
    m.remove_unreferenced_vertices()
    if len(m.faces) == 0:
        raise MeshError("no usable triangles left after removing broken ones")

    before = m.faces.copy()
    trimesh.repair.fix_normals(m, multibody=True)
    if m.faces.shape == before.shape:
        # A face that was flipped has its vertex order reversed (rotations count as the same).
        rot = [np.roll(before, k, axis=1) for k in range(3)]
        same = np.zeros(len(before), dtype=bool)
        for r in rot:
            same |= (m.faces == r).all(axis=1)
        rep.flipped_faces = int((~same).sum())

    if not m.is_watertight:
        n_faces = len(m.faces)
        trimesh.repair.fill_holes(m)  # fills only small (3-4 edge) holes
        rep.holes_filled = len(m.faces) > n_faces

    rep.bodies = int(m.body_count)
    rep.watertight = bool(m.is_watertight)
    rep.winding_consistent = bool(m.is_winding_consistent)
    return m, rep
