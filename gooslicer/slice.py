"""Cutting a mesh into layers.

Each layer is cut at mid-layer height, z = (i + 0.5) * layer_height. A triangle
crossing that plane contributes one line segment. Segments are oriented so the
solid is on their left; filling then uses the nonzero winding rule (raster.py),
so the segments never have to be joined into closed loops. That keeps slicing
robust for overlapping shells and imperfect meshes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import trimesh

from .config import Printer
from .raster import rasterize, rasterize_aa


@dataclass
class Layer:
    index: int
    z: float  # cutting height, mm
    mask: np.ndarray  # bool, cropped to the lit area (with anti-aliasing: pixels at least half covered)
    row0: int  # position of mask[0, 0] on the LCD
    col0: int
    gray: np.ndarray | None = None  # uint8, same shape as mask; only with anti-aliasing

    @property
    def pixel_count(self) -> int:
        return int(np.count_nonzero(self.mask))

    @property
    def lit_pixels(self) -> float:
        """Exposed area in whole pixels: gray pixels count by how bright they are."""
        if self.gray is None:
            return float(self.pixel_count)
        return float(self.gray.sum(dtype=np.uint64)) / 255

    def image(self) -> np.ndarray:
        """The cropped layer as uint8 (0-255)."""
        if self.gray is not None:
            return self.gray
        return self.mask.astype(np.uint8) * 255

    def full_image(self, printer: Printer) -> np.ndarray:
        """The whole LCD frame as uint8."""
        img = np.zeros((printer.height, printer.width), dtype=np.uint8)
        h, w = self.mask.shape
        img[self.row0 : self.row0 + h, self.col0 : self.col0 + w] = self.image()
        return img


class Slicer:
    def __init__(self, mesh: trimesh.Trimesh, printer: Printer, layer_height: float, antialias: int = 1):
        if layer_height <= 0:
            raise ValueError("layer height must be positive")
        if antialias not in (1, 2, 4, 8):
            raise ValueError("anti-aliasing must be 1, 2, 4 or 8")
        self.printer = printer
        self.layer_height = layer_height
        self.antialias = antialias

        tris = np.asarray(mesh.triangles, dtype=np.float64)
        z = tris[:, :, 2]
        order = np.argsort(z.min(axis=1), kind="stable")
        self._tris = tris[order]
        self._zmin = z.min(axis=1)[order]
        self._zmax = z.max(axis=1)[order]
        # Normals from vertex winding (not the file's stored normals).
        t = self._tris
        self._normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])

        top = float(self._zmax.max()) if len(tris) else 0.0
        # Layer i is cut at (i + 0.5) * layer_height, so it exists only if that
        # height is below the top of the model; a sliver thinner than half a
        # layer at the top would only give an empty layer. (Elegoo's ROOK.stl is
        # 50.0003 mm tall: 1000 layers, as CHITUBOX makes it.)
        self.num_layers = max(0, math.ceil(round(top / layer_height - 0.5, 6)))

    def layer_z(self, index: int) -> float:
        return (index + 0.5) * self.layer_height

    def segments(self, z: float) -> np.ndarray:
        """Oriented cross-section segments at height z, shape (S, 2, 2) in mm."""
        k = int(np.searchsorted(self._zmin, z, side="left"))  # triangles with zmin < z
        sel = self._zmax[:k] >= z
        t = self._tris[:k][sel]
        n = self._normals[:k][sel]
        if len(t) == 0:
            return np.empty((0, 2, 2))

        # A vertex exactly on the plane counts as above it, so every selected
        # triangle has exactly one vertex on its own side ("lone").
        above = t[:, :, 2] >= z
        lone_is_above = above.sum(axis=1) == 1
        lone = np.where(lone_is_above[:, None], above, ~above).argmax(axis=1)
        ar = np.arange(len(t))
        L = t[ar, lone]
        A = t[ar, (lone + 1) % 3]
        B = t[ar, (lone + 2) % 3]

        def cut(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
            s = (z - p0[:, 2]) / (p1[:, 2] - p0[:, 2])
            return p0[:, :2] + s[:, None] * (p1[:, :2] - p0[:, :2])

        p, q = cut(L, A), cut(L, B)
        # Orient so the outward normal points to the right of p -> q
        # (counter-clockwise outer outlines, clockwise holes).
        d = q - p
        right = np.stack([d[:, 1], -d[:, 0]], axis=1)
        flip = (right * n[:, :2]).sum(axis=1) < 0
        p[flip], q[flip] = q[flip], p[flip].copy()
        return np.stack([p, q], axis=1)

    def layer(self, index: int) -> Layer:
        z = self.layer_z(index)
        if self.antialias > 1:
            gray, row0, col0 = rasterize_aa(self.segments(z), self.printer, self.antialias)
            return Layer(index=index, z=z, mask=gray >= 128, row0=row0, col0=col0, gray=gray)
        mask, row0, col0 = rasterize(self.segments(z), self.printer)
        return Layer(index=index, z=z, mask=mask, row0=row0, col0=col0)

    def __iter__(self) -> Iterator[Layer]:
        for i in range(self.num_layers):
            yield self.layer(i)
