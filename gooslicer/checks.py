"""Print checks run on the sliced layers: islands, suction cups and resin traps.

Layers are checked one at a time, in print order, as they're sliced.

Islands: a solid region (8-connected) with no solid pixel under it in the layer
below; it would be printed in mid-air. Layer 0 sits on the plate.

Cavities: an empty region inside a layer that's enclosed (4-connected, not
touching the empty space around the model). Cavities in neighbouring layers that
overlap are the same 3D cavity (tracked with union-find). A cavity is vented if
it connects to the empty space around the model in some layer, above or below.
  - suction cup: while some layer was printed, the cavity was sealed off (by the
    model or the build plate) from the vat. The vat floor closes it on every
    peel, so it pulls on the print.
  - resin trap: the cavity is still sealed when the print is finished; liquid
    resin stays inside (a hollow model without drain holes, for example).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .config import Printer
from .slice import Layer



def _label(mask: np.ndarray, connectivity: int) -> tuple[np.ndarray, int]:
    """Connected regions of a bool mask: (labels 1..n, 0 = background; n). OpenCV is
    several times faster than scipy.ndimage.label here."""
    n, labels = cv2.connectedComponents(mask.view(np.uint8), connectivity=connectivity, ltype=cv2.CV_32S)
    return labels, n - 1
# Cavities with a smaller largest cross-section are ignored (pinholes, slicing noise, and
# slivers pinched off where a hollow model's lattice meets its wall): a 0.5 x 0.5 mm
# pocket holds no suction worth reporting.
MIN_CAVITY_AREA_MM2 = 0.25
# ... and cavities only 1-2 layers deep (pockets between overlapping support pads
# on a raft, for example): too shallow to hold suction or a useful amount of resin.
MIN_CAVITY_LAYERS = 3
# Islands smaller than this (about 30 pixels, 0.1 x 0.1 mm) are ignored: isolated
# stair-step pixels on sloping edges, depending on where the model sits on the pixel grid.
MIN_ISLAND_AREA_MM2 = 0.01
# Islands get one candidate support point per cell of this size (at least one).
ISLAND_GRID_MM = 3.0


@dataclass
class Issue:
    kind: str  # "island", "suction_cup" or "resin_trap"
    layer: int  # first layer where it appears
    last_layer: int
    area_mm2: float  # island area / largest cavity cross-section
    x_mm: float  # plate coordinates (origin at plate center), before mirroring
    y_mm: float
    # Islands: (x, y) points inside the island where a support could hold it,
    # about one per ISLAND_GRID_MM square (the centre of mass may be outside a
    # ring- or L-shaped island).
    points: list = field(default_factory=list)
    peak_layer: int | None = None  # cavities: the layer with the largest cross-section (where x, y are)

    def describe(self) -> str:
        where = f"layer {self.layer}" if self.last_layer == self.layer else f"layers {self.layer}-{self.last_layer}"
        return f"{self.kind.replace('_', ' ')} at {where}, {self.area_mm2:.2f} mm², x={self.x_mm:.1f} y={self.y_mm:.1f} mm"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["points"] = [[round(x, 3), round(y, 3)] for x, y in self.points]
        return d


class _Cavities:
    """Union-find over cavity ids, with a 'vented' flag per group.

    Groups are kept apart from the vat: joining every vented cavity to one
    "outside" node would lump unrelated cavities into one when reporting.
    """

    def __init__(self) -> None:
        self.parent: dict[int, int] = {}
        self.vented: dict[int, bool] = {}

    def add(self, ids) -> None:
        for i in ids:
            self.parent[i] = i
            self.vented[i] = False

    def find(self, a: int) -> int:
        root = a
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[a] != root:
            self.parent[a], a = root, self.parent[a]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra
            self.vented[ra] = self.vented[ra] or self.vented.pop(rb)

    def vent(self, a: int) -> None:
        self.vented[self.find(a)] = True

    def is_vented(self, a: int) -> bool:
        return self.vented[self.find(a)]


@dataclass
class Analysis:
    """The part of the checks that needs only one layer (can run on any thread)."""
    solid: np.ndarray  # labels of solid regions, 8-connected
    solid_count: int
    solid_area: np.ndarray  # pixels per solid label (index 0 = background)
    solid_center: np.ndarray  # (row, col) centroid per solid label, in mask coordinates
    cavities: np.ndarray  # labels of enclosed empty regions 1..count, 0 = none
    cavity_count: int
    cavity_box: tuple[int, int, int, int] | None = None  # r0, c0, r1, c1 around all cavity pixels
    cavity_area: np.ndarray | None = None  # pixels per cavity label
    cavity_center: np.ndarray | None = None  # (row, col) per cavity label, in mask coordinates


def analyze(mask: np.ndarray) -> Analysis:
    if mask.size == 0 or not mask.any():
        z = np.zeros(mask.shape, dtype=np.int32)
        return Analysis(z, 0, np.zeros(1, np.int64), np.zeros((1, 2)), z, 0)
    n, solid, stats, centroids = cv2.connectedComponentsWithStats(
        mask.view(np.uint8), connectivity=8, ltype=cv2.CV_32S)
    n_solid = n - 1
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.int64)
    centers = centroids[:, ::-1]  # OpenCV gives (x, y) = (col, row)
    # A one-pixel empty border joins all the open space around the model into one region.
    labels, n = _label(np.pad(~mask, 1, constant_values=True), 4)
    open_label = labels[0, 0]
    labels = labels[1:-1, 1:-1]
    cav = labels.copy()
    cav[labels == open_label] = 0
    cav[labels > open_label] -= 1  # enclosed regions 1..n-1, open region 0
    count = max(n - 1, 0)
    box = area = center = None
    if count:
        rows, cols = np.nonzero(cav)
        lab = cav[rows, cols]
        box = (int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1)
        area = np.bincount(lab, minlength=count + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            center = np.stack([np.bincount(lab, rows, count + 1), np.bincount(lab, cols, count + 1)], axis=1) \
                / area[:, None]
    return Analysis(solid, n_solid, areas, centers, cav, count, box, area, center)


@dataclass
class _Snapshot:
    """A layer kept for comparing with the next one."""
    solid: np.ndarray
    cavities: np.ndarray  # local cavity numbers 1..count, 0 = none
    base: int  # global id of local cavity k is base + k
    count: int
    row0: int
    col0: int
    cavity_box: tuple[int, int, int, int] | None = None  # in LCD coordinates
    cavity_area: np.ndarray | None = None
    cavity_center: np.ndarray | None = None  # in LCD coordinates


@dataclass
class _Record:
    layer: int
    area_px: int
    row: float
    col: float


class Checker:
    def __init__(self, printer: Printer, min_cavity_layers: int = MIN_CAVITY_LAYERS):
        self.min_cavity_layers = min_cavity_layers
        self.printer = printer
        px, py = printer.pixel_size_mm
        self.pixel_area = px * py
        self.islands: list[Issue] = []
        self.uf = _Cavities()
        self.next_id = 1
        self.prev: _Snapshot | None = None
        self.sealed: dict[int, list[_Record]] = {}  # cavity id -> layers where it was sealed

    def _xy(self, row: float, col: float) -> tuple[float, float]:
        W, H = self.printer.resolution
        px, py = self.printer.pixel_size_mm
        return (col + 0.5 - W / 2) * px, (H / 2 - row - 0.5) * py

    def add(self, layer: Layer, analysis: Analysis | None = None) -> None:
        """Check the next layer (in print order). `analysis` may be precomputed with analyze()."""
        mask = layer.mask
        a = analysis or analyze(mask)
        base = self.next_id - 1
        self.uf.add(range(self.next_id, self.next_id + a.cavity_count))
        self.next_id += a.cavity_count
        box = None
        if a.cavity_box is not None:
            r0, c0, r1, c1 = a.cavity_box
            box = (layer.row0 + r0, layer.col0 + c0, layer.row0 + r1, layer.col0 + c1)
        center = None if a.cavity_center is None else a.cavity_center + [layer.row0, layer.col0]
        cur = _Snapshot(mask, a.cavities, base, a.cavity_count, layer.row0, layer.col0,
                        box, a.cavity_area, center)
        if layer.index > 0:
            self._find_islands(layer, self.prev, a)
        self._link(layer.index, cur, self.prev)
        self.prev = cur

    def finish(self) -> list[Issue]:
        """All issues, after the last layer has been added."""
        if self.prev is not None:  # above the last layer is open vat
            for k in range(1, self.prev.count + 1):
                self.uf.vent(self.prev.base + k)
        groups: dict[int, list[_Record]] = {}
        for cid, recs in self.sealed.items():
            groups.setdefault(self.uf.find(cid), []).extend(recs)
        cavities = []
        for root, recs in groups.items():
            biggest = max(recs, key=lambda r: r.area_px)
            area = biggest.area_px * self.pixel_area
            depth = len({r.layer for r in recs})
            if area < MIN_CAVITY_AREA_MM2 or depth < self.min_cavity_layers:
                continue
            kind = "suction_cup" if self.uf.vented[root] else "resin_trap"
            x, y = self._xy(biggest.row, biggest.col)
            cavities.append(Issue(kind, min(r.layer for r in recs), max(r.layer for r in recs), area, x, y,
                                  peak_layer=biggest.layer))
        return sorted(self.islands + cavities, key=lambda i: (i.layer, i.kind))

    # -- islands

    def _find_islands(self, layer: Layer, prev: _Snapshot | None, a: Analysis) -> None:
        """A solid region is an island if none of its pixels has solid under it."""
        if not a.solid_count:
            return
        mask = layer.mask
        below = _window(prev, layer.row0, layer.col0, *mask.shape) if prev else np.zeros_like(mask)
        new = mask & ~below
        new_count = np.bincount(a.solid[new], minlength=a.solid_count + 1)
        islands = np.flatnonzero(new_count == a.solid_area)
        for i in islands[islands > 0]:
            area = a.solid_area[i] * self.pixel_area
            if area < MIN_ISLAND_AREA_MM2:
                continue
            r, c = a.solid_center[i]
            x, y = self._xy(layer.row0 + r, layer.col0 + c)
            rows, cols = np.nonzero(a.solid == i)
            pts = [self._xy(layer.row0 + pr, layer.col0 + pc) for pr, pc in self._grid_points(rows, cols, r, c)]
            self.islands.append(Issue("island", layer.index, layer.index, area, x, y, pts))

    def _grid_points(self, rows: np.ndarray, cols: np.ndarray, r: float, c: float) -> list[tuple[int, int]]:
        """One pixel of the island per grid cell: the one nearest the middle of the
        island's pixels in that cell. A single cell gives the pixel nearest the centroid."""
        px, py = self.printer.pixel_size_mm
        gr, gc = max(1, round(ISLAND_GRID_MM / py)), max(1, round(ISLAND_GRID_MM / px))
        cell = (rows // gr) * 1_000_003 + cols // gc
        keys, inv = np.unique(cell, return_inverse=True)
        if len(keys) == 1:
            k = int(np.argmin((rows - r) ** 2 + (cols - c) ** 2))
            return [(int(rows[k]), int(cols[k]))]
        n = np.bincount(inv)
        mr, mc = np.bincount(inv, rows) / n, np.bincount(inv, cols) / n
        d = (rows - mr[inv]) ** 2 + (cols - mc[inv]) ** 2
        order = np.lexsort((d, inv))
        first = order[np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]]
        return [(int(rows[k]), int(cols[k])) for k in first]

    def _link(self, index: int, cur: _Snapshot, prev: _Snapshot | None) -> None:
        if prev is not None and (cur.count or prev.count):
            # Only the area around the cavities matters: everything else is solid or open in both.
            boxes = [b for b in (cur.cavity_box, prev.cavity_box) if b is not None]
            r0, c0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            r1, c1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
            h, w = r1 - r0, c1 - c0
            cc = _window(cur, r0, c0, h, w, cavities=True)
            pc = _window(prev, r0, c0, h, w, cavities=True)
            c_open = ~_window(cur, r0, c0, h, w) & (cc == 0)
            p_open = ~_window(prev, r0, c0, h, w) & (pc == 0)
            if cur.count and prev.count:  # overlapping cavities are one 3D cavity
                both = (cc > 0) & (pc > 0)
                key = cc[both].astype(np.int64) * (prev.count + 1) + pc[both]
                hits = np.flatnonzero(np.bincount(key, minlength=(cur.count + 1) * (prev.count + 1)))
                for k in hits:
                    a, b = divmod(int(k), prev.count + 1)
                    self.uf.union(cur.base + a, prev.base + b)
            # Open below / open above: cavity pixels over the open region of the other layer.
            for cav, snap, other_open in ((cc, cur, p_open), (pc, prev, c_open)):
                if snap.count:
                    vented = np.bincount(cav[(cav > 0) & other_open], minlength=snap.count + 1)
                    for k in np.flatnonzero(vented):
                        self.uf.vent(snap.base + int(k))
        # Layer 0's cavities are closed below by the build plate.

        if not cur.count:
            return
        sealed = [k for k in range(1, cur.count + 1) if not self.uf.is_vented(cur.base + k)]
        if not sealed:
            return
        for k in sealed:
            rec = _Record(index, int(cur.cavity_area[k]), float(cur.cavity_center[k, 0]),
                          float(cur.cavity_center[k, 1]))
            self.sealed.setdefault(cur.base + k, []).append(rec)


def _window(snap, row0: int, col0: int, h: int, w: int, cavities: bool = False) -> np.ndarray:
    """A snapshot's (or layer's) solid mask or cavity ids inside the given window of the LCD."""
    src = snap.cavities if cavities else (snap.solid if isinstance(snap, _Snapshot) else snap.mask)
    out = np.zeros((h, w), dtype=src.dtype)
    sh, sw = src.shape
    r0, c0 = max(row0, snap.row0), max(col0, snap.col0)
    r1, c1 = min(row0 + h, snap.row0 + sh), min(col0 + w, snap.col0 + sw)
    if r1 > r0 and c1 > c0:
        out[r0 - row0 : r1 - row0, c0 - col0 : c1 - col0] = src[r0 - snap.row0 : r1 - snap.row0, c0 - snap.col0 : c1 - snap.col0]
    return out
