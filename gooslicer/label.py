"""Raised text for labelling prints (on a tab at the raft's edge).

Text is drawn with OpenCV's stroke font into a bitmap at 0.1 mm per pixel, and
each run of lit pixels becomes a box; runs that repeat on the next rows are
merged into one taller box, so a label is a few hundred boxes. The slicer's
nonzero fill merges them.
"""

from __future__ import annotations

import cv2
import numpy as np
import trimesh

PX_MM = 0.1


def text_bitmap(text: str, height_mm: float, stroke_mm: float = 0.45) -> np.ndarray:
    """Bool bitmap of the text, row 0 at the top, PX_MM per pixel."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    target = height_mm / PX_MM
    (_, h0), _ = cv2.getTextSize("A", font, 1.0, 1)
    scale = target / h0
    thick = max(1, round(stroke_mm / PX_MM))
    (w, h), base = cv2.getTextSize(text, font, scale, thick)
    img = np.zeros((h + base + 2 * thick, w + 2 * thick), np.uint8)
    cv2.putText(img, text, (thick, h + thick), font, scale, 255, thick, cv2.LINE_8)
    rows = np.flatnonzero(img.any(axis=1))
    cols = np.flatnonzero(img.any(axis=0))
    if not len(rows):
        return np.zeros((0, 0), bool)
    return open_counters(img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] > 127)


def open_counters(bm: np.ndarray, slit_px: int = 3) -> np.ndarray:
    """Cut a slit from each enclosed hole of a letter (the inside of O, A, 8...) down
    to the open space below, stencil-style: an enclosed hole in raised text would
    be a small suction cup."""
    bm = bm.copy()
    for _ in range(8):  # a slit can't create new holes; a few rounds cover nested ones
        empty = np.pad(~bm, 1, constant_values=True).astype(np.uint8)
        n, labels = cv2.connectedComponents(empty, connectivity=4)
        outside = labels[0, 0]
        holes = [k for k in range(1, n) if k != outside]
        if not holes:
            break
        for k in holes:
            rows, cols = np.nonzero(labels[1:-1, 1:-1] == k)
            c = int(np.round(cols.mean()))
            r = int(rows[cols == c].max()) if (cols == c).any() else int(rows.max())
            c0, c1 = max(0, c - slit_px // 2), min(bm.shape[1], c - slit_px // 2 + slit_px)
            bm[r:, c0:c1] = False  # down through the stroke below, to the open space
    return bm


def _boxes(bitmap: np.ndarray) -> list[tuple[int, int, int, int]]:
    """(row0, row1, col0, col1) boxes covering the lit pixels."""
    open_runs: dict[tuple[int, int], int] = {}  # (col0, col1) -> first row
    out = []
    for r in range(bitmap.shape[0] + 1):
        runs = set()
        if r < bitmap.shape[0]:
            row = np.r_[False, bitmap[r], False].astype(np.int8)
            d = np.diff(row)
            runs = set(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
        for run in list(open_runs):
            if run not in runs:
                out.append((open_runs.pop(run), r, *run))
        for run in runs:
            open_runs.setdefault(run, r)
    return out


def text_mesh(text: str, height_mm: float, z0: float, z1: float, center_xy=(0.0, 0.0)) -> trimesh.Trimesh | None:
    """Raised text from z0 to z1, centered on center_xy, reading from above (+Z)."""
    bm = text_bitmap(text, height_mm)
    if bm.size == 0:
        return None
    h, w = bm.shape
    cx, cy = center_xy
    x0, y0 = cx - w * PX_MM / 2, cy + h * PX_MM / 2  # top-left corner; rows go down in -Y
    boxes = []
    for r0, r1, c0, c1 in _boxes(bm):
        b = trimesh.creation.box(extents=[(c1 - c0) * PX_MM, (r1 - r0) * PX_MM, z1 - z0])
        b.apply_translation([x0 + (c0 + c1) / 2 * PX_MM, y0 - (r0 + r1) / 2 * PX_MM, (z0 + z1) / 2])
        boxes.append(b)
    return trimesh.util.concatenate(boxes)


def text_size_mm(text: str, height_mm: float) -> tuple[float, float]:
    bm = text_bitmap(text, height_mm)
    return bm.shape[1] * PX_MM, bm.shape[0] * PX_MM
