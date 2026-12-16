"""Filling cross-section segments into an LCD bitmap.

Scanline fill with the nonzero winding rule. A pixel is lit if its center is
inside the outline. For every pixel row, each segment crossing the row's center
line adds +1 or -1 (by direction) at the first pixel whose center is right of
the crossing; a running sum along the row gives the winding number per pixel.

LCD coordinates: column = x / pixel_x + width / 2, row = height / 2 - y / pixel_y
(row 0 at the top, plate center in the middle). Printer-specific mirroring is
applied later, by the file writer.
"""

from __future__ import annotations

import numpy as np

from .config import Printer

_EMPTY = (np.zeros((0, 0), dtype=bool), 0, 0)


def rasterize(segs: np.ndarray, printer: Printer) -> tuple[np.ndarray, int, int]:
    """Returns (mask, row0, col0): a bool mask cropped to the lit area and its offset."""
    if len(segs) == 0:
        return _EMPTY
    W, H = printer.resolution
    px, py = printer.pixel_size_mm
    u = segs[:, :, 0] / px + W / 2  # columns, continuous
    v = H / 2 - segs[:, :, 1] / py  # rows, continuous
    u0, u1, v0, v1 = u[:, 0], u[:, 1], v[:, 0], v[:, 1]

    winding = np.where(v1 > v0, 1.0, -1.0)
    vmin, vmax = np.minimum(v0, v1), np.maximum(v0, v1)
    # Rows whose center (r + 0.5) lies in [vmin, vmax): half-open, so a vertex
    # shared by two segments is counted exactly once.
    r_start = np.clip(np.ceil(vmin - 0.5), 0, H).astype(np.int64)
    r_end = np.clip(np.ceil(vmax - 0.5), 0, H).astype(np.int64)
    counts = r_end - r_start
    keep = counts > 0
    if not keep.any():
        return _EMPTY
    seg_ids = np.flatnonzero(keep)
    counts = counts[keep]

    seg = np.repeat(seg_ids, counts)
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    rows = np.repeat(r_start[keep], counts) + offsets

    t = (rows + 0.5 - v0[seg]) / (v1[seg] - v0[seg])
    x = u0[seg] + t * (u1[seg] - u0[seg])
    cols = np.clip(np.ceil(x - 0.5), 0, W).astype(np.int64)

    rmin, rmax = int(rows.min()), int(rows.max()) + 1
    cmin, cmax = int(cols.min()), int(cols.max())
    if cmax <= cmin:
        return _EMPTY
    nrows, ncols = rmax - rmin, cmax - cmin + 1
    flat = (rows - rmin) * ncols + (cols - cmin)
    # Winding numbers are small whole numbers; int16 keeps the running sum cheap.
    diff = np.bincount(flat, weights=winding[seg], minlength=nrows * ncols).astype(np.int16)
    wind = np.cumsum(diff.reshape(nrows, ncols), axis=1, dtype=np.int16)
    mask = wind[:, :-1] != 0
    return mask, rmin, cmin


def rasterize_aa(segs: np.ndarray, printer: Printer, ss: int) -> tuple[np.ndarray, int, int]:
    """Anti-aliased fill: (gray uint8, row0, col0), gray = 255 x the fraction of each pixel covered.

    Vertically, each pixel row is sampled on ss sub-rows. Along each sub-row the
    covered spans (nonzero winding, as in rasterize()) are found from the sorted
    crossings, and each span's coverage of the pixels it touches is worked out
    exactly, fractions at the ends included. No high-resolution image is built.
    """
    empty = (np.zeros((0, 0), dtype=np.uint8), 0, 0)
    if len(segs) == 0:
        return empty
    W, H = printer.resolution
    px, py = printer.pixel_size_mm
    Hh = H * ss
    u = segs[:, :, 0] / px + W / 2  # columns, in pixels
    v = (H / 2 - segs[:, :, 1] / py) * ss  # sub-rows
    u0, u1, v0, v1 = u[:, 0], u[:, 1], v[:, 0], v[:, 1]

    winding = np.where(v1 > v0, 1, -1).astype(np.int32)
    vmin, vmax = np.minimum(v0, v1), np.maximum(v0, v1)
    r_start = np.clip(np.ceil(vmin - 0.5), 0, Hh).astype(np.int64)
    r_end = np.clip(np.ceil(vmax - 0.5), 0, Hh).astype(np.int64)
    counts = r_end - r_start
    keep = counts > 0
    if not keep.any():
        return empty
    seg_ids = np.flatnonzero(keep)
    counts = counts[keep]
    seg = np.repeat(seg_ids, counts)
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    rows = np.repeat(r_start[keep], counts) + offsets
    t = (rows + 0.5 - v0[seg]) / (v1[seg] - v0[seg])
    x = np.clip(u0[seg] + t * (u1[seg] - u0[seg]), 0, W)
    w = winding[seg]

    # Sort crossings along each sub-row; running winding number within the row.
    order = np.lexsort((x, rows))
    rows, x, w = rows[order], x[order], w[order]
    run = np.cumsum(w)
    first = np.r_[True, rows[1:] != rows[:-1]]
    row_base = np.maximum.accumulate(np.where(first, np.arange(len(rows)), 0))
    before = np.where(first, 0, run - w)  # winding just before this crossing
    before -= np.where(first, 0, (run - w)[row_base])
    after = run - (run - w)[row_base]
    after = np.where(first, w, after)
    starts = (before == 0) & (after != 0)
    ends = (before != 0) & (after == 0)
    ev = starts | ends
    if not ev.any():
        return empty
    ex, er = x[ev], rows[ev] // ss
    sign = np.where(starts[ev], 1.0, -1.0)

    r0, r1 = int(er.min()), int(er.max()) + 1
    c0 = int(np.floor(ex.min()))
    c1 = min(W, int(np.floor(ex.max())) + 1)
    if c1 <= c0:
        return empty
    ncols = c1 - c0
    fx = np.floor(ex)
    frac = ex - fx
    col = (fx - c0).astype(np.int64)
    width = ncols + 2
    flat = (er - r0) * width + col
    # A span edge at x covers clip(j + 1 - x, 0, 1) of pixel j: (1 - frac) of its
    # own pixel and all of the ones after it.
    diff = np.bincount(np.r_[flat, flat + 1], weights=np.r_[sign * (1 - frac), sign * frac],
                       minlength=(r1 - r0) * width)
    cover = np.cumsum(diff.reshape(r1 - r0, width), axis=1)[:, :ncols] / ss
    gray = np.clip(np.rint(cover * 255), 0, 255).astype(np.uint8)
    return gray, r0, c0
