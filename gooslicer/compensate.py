"""Outline compensation: grow or shrink each layer by whole pixels.

Over-exposure makes parts slightly too big (holes too small); a negative
XY offset fixes both. Light bleeding through the layers thickens surfaces
that face the plate (see z_compensate). Bottom layers are exposed far longer and spread more
("elephant's foot"), so they shrink by an extra amount, fading out over the
transition layers in step with their exposure.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import Printer, Resin
from .estimate import layer_settings
from .slice import Layer


def offset_px(index: int, resin: Resin, printer: Printer) -> int:
    """The offset for one layer, in pixels (positive grows)."""
    px = float(np.mean(printer.pixel_size_mm))
    mm = resin.xy_offset_mm
    if resin.elephant_foot_mm and resin.bottom_exposure_s > resin.exposure_s:
        if index < resin.bottom_layers:
            mm -= resin.elephant_foot_mm
        else:
            e = layer_settings(index, resin).exposure_s
            mm -= resin.elephant_foot_mm * (e - resin.exposure_s) / (resin.bottom_exposure_s - resin.exposure_s)
    return int(round(mm / px))


def _kernel(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def offset_layer(layer: Layer, px: int, printer: Printer) -> Layer:
    """The layer grown (px > 0) or shrunk (px < 0) by px pixels."""
    if px == 0 or layer.mask.size == 0 or not layer.mask.any():
        return layer
    r = abs(px)
    h, w = layer.mask.shape
    # Pad with empty pixels so the operation sees the true outline; when growing,
    # the padding is room for the result (kept on the LCD).
    top, left = min(r, layer.row0), min(r, layer.col0)
    bottom = min(r, printer.height - layer.row0 - h)
    right = min(r, printer.width - layer.col0 - w)
    img = cv2.copyMakeBorder(layer.image(), r, r, r, r, cv2.BORDER_CONSTANT, value=0)
    op = cv2.dilate if px > 0 else cv2.erode
    img = op(img, _kernel(r))
    img = img[r - top: r + h + bottom, r - left: r + w + right]
    mask = img >= 128 if layer.gray is not None else img > 0
    return Layer(layer.index, layer.z, mask, layer.row0 - top, layer.col0 - left,
                 img if layer.gray is not None else None)


def compensate(layer: Layer, resin: Resin, printer: Printer) -> Layer:
    return offset_layer(layer, offset_px(layer.index, resin, printer), printer)


def bleed_layers(resin: Resin, layer_height: float) -> int:
    """Light bleed in whole layers."""
    return int(round(resin.z_bleed_mm / layer_height)) if resin.z_bleed_mm > 0 else 0


def _in_window(layer: Layer | None, row0: int, col0: int, h: int, w: int, fill: bool) -> np.ndarray:
    """layer.mask cut or padded to the window; outside the layer is `fill`."""
    if layer is None:
        return np.full((h, w), fill)
    out = np.zeros((h, w), dtype=bool)
    lh, lw = layer.mask.shape
    r0, c0 = max(row0, layer.row0), max(col0, layer.col0)
    r1, c1 = min(row0 + h, layer.row0 + lh), min(col0 + w, layer.col0 + lw)
    if r0 < r1 and c0 < c1:
        out[r0 - row0:r1 - row0, c0 - col0:c1 - col0] = layer.mask[r0 - layer.row0:r1 - layer.row0,
                                                                    c0 - layer.col0:c1 - layer.col0]
    return out


def z_compensate(cur: Layer, below: list[Layer | None], above: Layer | None) -> Layer:
    """Light bleed (Z overcure) compensation.

    Exposing a layer also partly cures the resin a little way towards the plate,
    where earlier layers left it liquid, so surfaces facing the plate come out
    too thick. A pixel in the first n layers of such a surface is left dark when
    the surface continues in the next layer: the light of the layers after it
    cures it anyway. A surface only one layer from its end keeps its last layer,
    so thin features don't vanish.

    below: layers i-1 ... i-n (None below layer 0: the plate counts as solid).
    above: layer i+1 (None after the last layer).
    """
    if not below or above is None or cur.mask.size == 0 or not cur.mask.any():
        return cur
    h, w = cur.mask.shape
    all_below = np.ones((h, w), dtype=bool)
    for b in below:
        all_below &= _in_window(b, cur.row0, cur.col0, h, w, fill=True) if b is not None else True
    drop = cur.mask & ~all_below & _in_window(above, cur.row0, cur.col0, h, w, fill=False)
    if not drop.any():
        return cur
    mask = cur.mask & ~drop
    gray = None
    if cur.gray is not None:
        gray = cur.gray.copy()
        gray[drop] = 0
    return Layer(cur.index, cur.z, mask, cur.row0, cur.col0, gray)
