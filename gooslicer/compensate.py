"""Outline compensation: grow or shrink each layer by whole pixels.

Over-exposure makes parts slightly too big (holes too small); a negative
XY offset fixes both. Bottom layers are exposed far longer and spread more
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
