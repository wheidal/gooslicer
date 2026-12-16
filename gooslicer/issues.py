"""Explaining what the checks found: advice for each kind of problem, and a
close-up picture of the layer where it starts."""

from __future__ import annotations

import cv2
import numpy as np

from .checks import Issue
from .config import Printer
from .slice import Layer


def advice(issue: Issue, supports: bool) -> str:
    if issue.kind == "island":
        if supports:
            return ("starts in mid-air with nothing under it; add a support there by hand "
                    "(3D preview), or lower the support spacing")
        return "starts in mid-air with nothing under it: it needs a support (--supports)"
    if issue.kind == "suction_cup":
        return ("a cup facing the film: each peel pulls on it. Turn the model so it faces up "
                "(--orient), or add a small hole into it near the plate side")
    if issue.kind == "resin_trap":
        return ("a closed space that keeps liquid resin inside; add a drain hole "
                "(--hollow adds them, or --drain-holes X,Y,Z)")
    return ""


def plate_to_pixel(x_mm: float, y_mm: float, printer: Printer) -> tuple[float, float]:
    """(row, col) on the LCD (before mirroring) of plate coordinates."""
    W, H = printer.resolution
    px, py = printer.pixel_size_mm
    return H / 2 - y_mm / py - 0.5, x_mm / px + W / 2 - 0.5


def picture(issue: Issue, layer: Layer, below: Layer | None, printer: Printer,
            span_mm: float = 12.0, size: int = 360) -> np.ndarray:
    """An RGB close-up around the issue, seen from above: this layer in white,
    the layer below in blue, the problem circled in red."""
    px, py = printer.pixel_size_mm
    r, c = plate_to_pixel(issue.x_mm, issue.y_mm, printer)
    hr, hc = int(span_mm / py / 2), int(span_mm / px / 2)
    r0, c0 = int(r) - hr, int(c) - hc

    def window(lay: Layer | None) -> np.ndarray:
        out = np.zeros((2 * hr, 2 * hc), bool)
        if lay is None or lay.mask.size == 0:
            return out
        h, w = lay.mask.shape
        a0, b0 = max(r0, lay.row0), max(c0, lay.col0)
        a1, b1 = min(r0 + 2 * hr, lay.row0 + h), min(c0 + 2 * hc, lay.col0 + w)
        if a1 > a0 and b1 > b0:
            out[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = lay.mask[a0 - lay.row0:a1 - lay.row0, b0 - lay.col0:b1 - lay.col0]
        return out

    cur, prev = window(layer), window(below)
    img = np.zeros((2 * hr, 2 * hc, 3), np.uint8)
    img[prev] = (40, 80, 170)
    img[cur] = (235, 235, 235)
    if issue.kind == "island":
        img[cur & ~prev] = (255, 200, 60)
    else:  # the enclosed empty space: not reachable from the window's edge
        empty = np.pad(~cur, 1, constant_values=True).astype(np.uint8)
        cv2.floodFill(empty, None, (0, 0), 0)
        img[empty[1:-1, 1:-1].astype(bool)] = (255, 140, 40)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    scale = size / (2 * hc)
    radius = max(12, int(np.sqrt(max(issue.area_mm2, 0.01)) / px * scale * 0.8))
    cv2.circle(img, (size // 2, size // 2), radius, (230, 40, 40), 2, cv2.LINE_AA)
    label = f"{issue.kind.replace('_', ' ')}, layer {layer.index}"
    cv2.putText(img, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"{span_mm:g} mm across", (8, size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (180, 180, 180), 1, cv2.LINE_AA)
    return img
