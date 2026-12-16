"""Rebuilding a broken mesh as a clean closed one (--remesh).

The model is filled the way the slicer fills it (the nonzero rule, so holes,
flipped and overlapping triangles don't matter) on a voxel grid, lightly
smoothed, and turned back into a surface with marching cubes. Details smaller
than about one voxel are lost; the default voxel is 0.1 mm (coarser for big
models, to stay within about 60 million voxels).
"""

from __future__ import annotations

import warnings

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter

from .config import Printer
from .mesh import MeshError

MAX_VOXELS = 60_000_000


def choose_pitch(mesh: trimesh.Trimesh, pitch: float | None = None) -> float:
    box = float(np.prod(np.maximum(mesh.extents, 1e-3)))
    return max(pitch or 0.1, (box / MAX_VOXELS) ** (1 / 3))


def remesh(mesh: trimesh.Trimesh, printer: Printer, pitch: float | None = None) -> trimesh.Trimesh:
    import mcubes

    from .hollow import _voxelize

    p = choose_pitch(mesh, pitch)
    lo = mesh.bounds[0]
    m = mesh.copy()
    m.apply_translation([0, 0, -lo[2]])  # the voxelizer starts at Z = 0
    solid, x0, y1 = _voxelize(m, printer, p)
    if not solid.any():
        raise MeshError("remesh: nothing solid found (is the model a closed shape at all?)")
    field = gaussian_filter(np.pad(solid, 2).astype(np.float32), sigma=0.6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        verts, faces = mcubes.marching_cubes(field, 0.5)
    # Index space (layer, row, col), padded by 2 -> plate coordinates.
    k, r, c = verts[:, 0] - 2, verts[:, 1] - 2, verts[:, 2] - 2
    xyz = np.column_stack([x0 + (c + 0.5) * p, y1 - (r + 0.5) * p, (k + 0.5) * p + lo[2]])
    out = trimesh.Trimesh(xyz, faces, process=True)
    if len(out.faces) == 0:
        raise MeshError(f"remesh: the model is smaller than the {p:.2g} mm grid")
    if out.volume < 0:
        out.invert()
    if not out.is_watertight:
        trimesh.repair.fill_holes(out)
    return out


def describe(before: trimesh.Trimesh, after: trimesh.Trimesh, pitch: float) -> str:
    return (f"rebuilt on a {pitch:.2g} mm grid: {len(before.faces):,} -> {len(after.faces):,} triangles, "
            f"{'closed' if after.is_watertight else 'still open'}")

