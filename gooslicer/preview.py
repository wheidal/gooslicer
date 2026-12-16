"""PNG previews of sliced layers."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import Printer
from .slice import Layer


def parse_layer_spec(spec: str, num_layers: int) -> list[int]:
    """'0,10,100-120', 'every:50', 'all' -> sorted layer indices that exist."""
    picked: set[int] = set()
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        if part == "all":
            picked.update(range(num_layers))
        elif m := re.fullmatch(r"every:(\d+)", part):
            step = int(m.group(1))
            if step < 1:
                raise ValueError("every:N needs N >= 1")
            picked.update(range(0, num_layers, step))
        elif m := re.fullmatch(r"(\d+)-(\d+)", part):
            a, b = int(m.group(1)), int(m.group(2))
            picked.update(range(min(a, b), max(a, b) + 1))
        elif part.isdigit():
            picked.add(int(part))
        else:
            raise ValueError(f"bad layer spec {part!r}")
    return sorted(i for i in picked if i < num_layers)


def save_layer_png(layer: Layer, printer: Printer, path: Path) -> None:
    Image.fromarray(layer.full_image(printer), mode="L").save(path, optimize=True)


class ContactSheet:
    """Collects thumbnails of a few layers into one image.

    All thumbnails crop the same plate region (the model's footprint), so they
    line up and can be compared.
    """

    def __init__(self, printer: Printer, footprint_mm: tuple[float, float, float, float],
                 thumb_px: int = 320, columns: int = 4):
        x0, y0, x1, y1 = footprint_mm
        px, py = printer.pixel_size_mm
        W, H = printer.resolution
        pad = 4
        self.c0 = max(0, int(np.floor(x0 / px + W / 2)) - pad)
        self.c1 = min(W, int(np.ceil(x1 / px + W / 2)) + pad)
        self.r0 = max(0, int(np.floor(H / 2 - y1 / py)) - pad)
        self.r1 = min(H, int(np.ceil(H / 2 - y0 / py)) + pad)
        self.thumb_px = thumb_px
        self.columns = columns
        self.thumbs: list[tuple[int, Image.Image]] = []

    def add(self, layer: Layer) -> None:
        crop = np.zeros((self.r1 - self.r0, self.c1 - self.c0), dtype=np.uint8)
        h, w = layer.mask.shape
        # Intersect the layer's mask with the crop window.
        rr0, cc0 = max(layer.row0, self.r0), max(layer.col0, self.c0)
        rr1, cc1 = min(layer.row0 + h, self.r1), min(layer.col0 + w, self.c1)
        if rr1 > rr0 and cc1 > cc0:
            sub = layer.mask[rr0 - layer.row0 : rr1 - layer.row0, cc0 - layer.col0 : cc1 - layer.col0]
            crop[rr0 - self.r0 : rr1 - self.r0, cc0 - self.c0 : cc1 - self.c0][sub] = 255
        img = Image.fromarray(crop, mode="L")
        img.thumbnail((self.thumb_px, self.thumb_px), Image.Resampling.BOX)
        self.thumbs.append((layer.index, img))

    def save(self, path: Path) -> None:
        if not self.thumbs:
            return
        tw = max(t.width for _, t in self.thumbs)
        th = max(t.height for _, t in self.thumbs)
        label_h, gap = 16, 6
        cols = min(self.columns, len(self.thumbs))
        rows = -(-len(self.thumbs) // cols)
        sheet = Image.new("L", (cols * (tw + gap) + gap, rows * (th + label_h + gap) + gap), 40)
        draw = ImageDraw.Draw(sheet)
        for n, (idx, thumb) in enumerate(self.thumbs):
            x = gap + (n % cols) * (tw + gap)
            y = gap + (n // cols) * (th + label_h + gap)
            draw.text((x, y), f"layer {idx}", fill=220)
            sheet.paste(thumb, (x, y + label_h))
        sheet.save(path, optimize=True)


def contact_sheet_indices(num_layers: int, count: int = 12) -> list[int]:
    if num_layers <= count:
        return list(range(num_layers))
    return sorted({round(i * (num_layers - 1) / (count - 1)) for i in range(count)})
