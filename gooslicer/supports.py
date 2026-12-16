"""Automatic supports.

The model is lifted off the plate. Support points are placed on downward-facing
surfaces flatter than the overhang angle, about one per spacing x spacing cell
(the lowest point of each overhang in the cell), plus every local low point of
the mesh, where an island would start. Each support is:

    contact tip   a narrow cone from slightly inside the model down to the pillar
    pillar        straight down, thicker when it carries more overhang
    base pad      a wider cone on the raft (or the plate)

If the model is in the way below a point, the support stands on the model
instead, ending in a second small tip; short gaps get a two-tip strut.

Options:
    raft       a thin slab under each group of supports, with a sloped edge so a
               scraper gets under it (one raft per cluster of supports)
    bracing    tall plate pillars are joined to their nearest neighbour by
               45-degree diagonal braces every 10 mm, staying below the model
    branching  nearby plate supports share one trunk that splits into branches
               leaning at most 45 degrees (less resin, fewer pads)

Supports are meshes, sliced together with the model; the nonzero fill merges
the overlapping shells.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .mesh import MeshError


@dataclass
class SupportSettings:
    overhang_deg: float = 45.0  # surfaces flatter than this (from horizontal) get supports
    spacing_mm: float = 3.0
    lift_mm: float = 5.0  # gap between the plate and the model's lowest point
    tip_diameter_mm: float = 0.5
    pillar_diameter_mm: float = 1.2
    base_diameter_mm: float = 3.0
    base_height_mm: float = 0.6
    tip_length_mm: float = 2.0
    penetration_mm: float = 0.3  # how far a tip reaches into the model
    neck_ratio: float = 0.75  # the tip's narrowest point, as a share of its width at the model (1 = no neck)
    neck_depth_mm: float = 0.3  # ... this far below the model's surface, so it snaps off there
    load_sizing: bool = True  # thicker pillars/tips for supports that carry more overhang
    raft: bool = True
    raft_thickness_mm: float = 0.8
    raft_margin_mm: float = 1.0  # beyond the base pads
    raft_chamfer_mm: float = 0.6  # the top is this much smaller all round
    bracing: bool = True
    brace_min_height_mm: float = 8.0  # pillars taller than this get braces
    brace_diameter_mm: float = 0.8
    brace_max_span_mm: float = 7.0
    brace_interval_mm: float = 10.0  # height between braces on one pair of pillars
    branching: bool = False
    branch_cell_mm: float = 6.0  # supports in one cell of this size may share a trunk
    label: str = ""  # raised text on a tab at the edge of the biggest raft ("" = none)
    label_height_mm: float = 2.5
    plate_xy_mm: tuple[float, float] | None = None  # build plate size, to keep the tab on it

    @property
    def floor(self) -> float:
        """Height the supports stand on: the raft's top, or the plate."""
        return self.raft_thickness_mm if self.raft else 0.0

    def check(self) -> None:
        if not 0 < self.overhang_deg < 90:
            raise MeshError("support overhang angle must be between 0 and 90 degrees")
        if not 0.3 <= self.neck_ratio <= 1.0:
            raise MeshError("--neck must be between 0.3 and 1")
        if self.spacing_mm <= 0 or self.tip_diameter_mm <= 0 or self.pillar_diameter_mm <= 0:
            raise MeshError("support sizes must be positive")
        need = self.floor + self.base_height_mm + self.tip_length_mm
        if self.lift_mm < need:
            raise MeshError(f"lift must be at least {need:g} mm (raft + base pad + contact tip)")


@dataclass
class SupportResult:
    mesh: trimesh.Trimesh | None
    on_plate: int
    on_model: int
    skipped: int  # points too close above the model to fit a support
    braces: int = 0
    trunks: int = 0  # branching: trunks that carry several supports
    branched: int = 0  # branching: supports that hang off a trunk
    rafts: int = 0
    contacts: list = field(default_factory=list)  # (x, y, z) where each support touches the model
    labelled: bool = False  # the raft has a label tab

    def summary(self) -> dict:
        return {"on_plate": self.on_plate, "on_model": self.on_model, "skipped": self.skipped,
                "braces": self.braces, "trunks": self.trunks, "branched": self.branched, "rafts": self.rafts}


def contact(start: np.ndarray, surface_z: float, r_start: float, r_tip: float, s: "SupportSettings",
            up: bool = True) -> list:
    """A contact tip from `start` (radius r_start) to slightly inside the model at
    surface_z. With a neck: narrowest neck_depth below the surface, widening again
    to r_tip into the model, so it breaks off under the surface (a nub to sand,
    not a pit in the model)."""
    sign = 1.0 if up else -1.0
    top = np.array([start[0], start[1], surface_z + sign * s.penetration_mm])
    gap = abs(surface_z - start[2])
    if s.neck_ratio >= 1.0 or gap <= s.neck_depth_mm * 2:
        return [m for m in (frustum(start, top, r_start, r_tip),) if m is not None]
    neck = np.array([start[0], start[1], surface_z - sign * s.neck_depth_mm])
    r_neck = max(0.12, r_tip * s.neck_ratio)
    return [m for m in (frustum(start, neck, r_start, r_neck), frustum(neck, top, r_neck, r_tip)) if m is not None]


def frustum(a: np.ndarray, b: np.ndarray, ra: float, rb: float, sections: int = 10) -> trimesh.Trimesh | None:
    """A closed cone/cylinder from point a (radius ra) to point b (radius rb)."""
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return None
    u = axis / length
    helper = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    ang = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    ring = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
    verts = np.vstack([a + ra * ring, b + rb * ring, a, b])
    k = np.arange(sections)
    k1 = (k + 1) % sections
    ca, cb = 2 * sections, 2 * sections + 1
    faces = np.vstack([
        np.stack([k, k1, k1 + sections], axis=1),
        np.stack([k, k1 + sections, k + sections], axis=1),
        np.stack([np.full(sections, ca), k1, k], axis=1),
        np.stack([np.full(sections, cb), k + sections, k1 + sections], axis=1),
    ])
    # Outward-facing by construction: e1, e2, u are right-handed, so the rings run
    # anticlockwise seen from b, and the side and cap faces above wind outwards.
    return trimesh.Trimesh(verts, faces, process=False)


def support_points(model: trimesh.Trimesh, s: SupportSettings) -> tuple[np.ndarray, np.ndarray]:
    """Points on the model's underside that need support, (N, 3), and the overhang
    area (mm^2) each one carries."""
    normals = model.face_normals
    need = normals[:, 2] < -math.cos(math.radians(s.overhang_deg))
    pts = np.empty((0, 3))
    loads = np.empty(0)
    if need.any():
        area = float(model.area_faces[need].sum())
        sub = model.submesh([np.flatnonzero(need)], append=True)
        count = int(min(200_000, max(200, 30 * area / s.spacing_mm**2)))
        samples, _ = trimesh.sample.sample_surface(sub, count, seed=0)
        # In each spacing x spacing cell: the lowest sample of every overhang at a
        # different height (an overhang above another one needs its own support).
        cell = np.floor(samples[:, :2] / s.spacing_mm).astype(np.int64)
        order = np.lexsort((samples[:, 2], cell[:, 1], cell[:, 0]))
        srt, cell = samples[order], cell[order]
        new_cell = np.r_[True, (cell[1:] != cell[:-1]).any(axis=1)]
        gap = s.tip_length_mm + 1.0
        keep = np.zeros(len(srt), dtype=bool)
        last_z = -np.inf
        for i in range(len(srt)):
            if new_cell[i] or srt[i, 2] > last_z + gap:
                keep[i] = True
                last_z = srt[i, 2]
        pts = srt[keep]
        # Each sample's area goes to the nearest support point (height counts double,
        # so stacked overhangs don't share).
        scale = np.array([1.0, 1.0, 2.0])
        _, nearest = cKDTree(pts * scale).query(samples * scale)
        loads = np.bincount(nearest, minlength=len(pts)) * (area / count)

    # Local low points: vertices lower than all their neighbours (islands start there).
    v = model.vertices
    z = v[:, 2]
    e = model.edges  # both directions of every face edge
    lowest_nbr = np.full(len(v), np.inf)
    np.minimum.at(lowest_nbr, e[:, 0], z[e[:, 1]])
    np.minimum.at(lowest_nbr, e[:, 1], z[e[:, 0]])
    lows = v[z < lowest_nbr]
    for p in lows:
        if len(pts) == 0 or np.min(np.hypot(*(pts[:, :2] - p[:2]).T) + 2 * np.abs(pts[:, 2] - p[2])) > s.spacing_mm / 2:
            pts = np.vstack([pts, p])
            loads = np.append(loads, 0.0)
    return pts, loads


class Columns:
    """Where the model is along vertical lines: intersections of (x, y) columns with
    the surface. Triangles are binned on a 2 mm grid so each query looks at a few."""

    CELL = 2.0

    def __init__(self, model: trimesh.Trimesh):
        t = np.asarray(model.triangles)
        self.t = t
        self.nz = model.face_normals[:, 2]
        lo = np.floor(t[:, :, :2].min(axis=1) / self.CELL).astype(np.int64)
        hi = np.floor(t[:, :, :2].max(axis=1) / self.CELL).astype(np.int64)
        nx, ny = hi[:, 0] - lo[:, 0] + 1, hi[:, 1] - lo[:, 1] + 1
        n = nx * ny
        tri = np.repeat(np.arange(len(t)), n)
        k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)  # index within each triangle's cells
        cx = lo[tri, 0] + k % nx[tri]
        cy = lo[tri, 1] + k // nx[tri]
        key = cx * 1_000_003 + cy
        order = np.argsort(key, kind="stable")
        self.keys, self.tris = key[order], tri[order]

    def column(self, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
        """Heights where the column at (x, y) crosses the surface, and each face's normal z."""
        cx, cy = math.floor(x / self.CELL), math.floor(y / self.CELL)
        key = cx * 1_000_003 + cy
        i0, i1 = np.searchsorted(self.keys, [key, key + 1])
        idx = self.tris[i0:i1]
        if len(idx) == 0:
            return np.empty(0), np.empty(0)
        t = self.t[idx]
        nz = self.nz[idx]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        ok = np.abs(det) > 1e-12
        a, b, c, det, nz = a[ok], b[ok], c[ok], det[ok], nz[ok]
        l1 = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (y - a[:, 1])) / det
        l2 = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / det
        inside = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
        zs = (a[:, 2] + l1 * (b[:, 2] - a[:, 2]) + l2 * (c[:, 2] - a[:, 2]))[inside]
        return zs, nz[inside]

    def hit_below(self, x: float, y: float, z: float) -> tuple[float, float] | None:
        """(height, normal z) of the first surface straight below (x, y, z), or None."""
        zs, nz = self.column(x, y)
        below = zs < z - 1e-6
        if not below.any():
            return None
        i = np.argmax(np.where(below, zs, -np.inf))
        return float(zs[i]), float(nz[i])

    def bottom(self, x: float, y: float) -> float:
        """The model's lowest point in this column (inf if the column misses it)."""
        zs, _ = self.column(x, y)
        return float(zs.min()) if len(zs) else math.inf

    def clear(self, a: np.ndarray, b: np.ndarray, margin: float = 0.5, step: float = 0.5) -> bool:
        """True if the segment a-b stays at least `margin` below the model everywhere."""
        n = max(2, int(np.linalg.norm(b[:2] - a[:2]) / step) + 2)
        for t in np.linspace(0, 1, n):
            p = a + t * (b - a)
            if p[2] > self.bottom(p[0], p[1]) - margin:
                return False
        return True


@dataclass
class _Support:
    x: float
    y: float
    z: float  # contact point on the model
    q: float  # bottom of the contact tip
    r_tip: float
    r_pillar: float
    trunk: int = -1  # index of the trunk carrying it (branching), or -1


REMOVE_RADIUS_MM = 1.5  # a removed point takes away automatic points this close


def island_points(model: trimesh.Trimesh, islands, layer_height: float) -> list[list[float]]:
    """Support points for islands the layer checks found: where the model's
    underside is at each island point. Points that aren't on a downward-facing
    surface of the model (an island in the supports themselves) are left out."""
    cols = Columns(model)
    out = []
    for issue in islands:
        z_top = (issue.layer + 1) * layer_height
        for x, y in issue.points or [(issue.x_mm, issue.y_mm)]:
            zs, nz = cols.column(x, y)
            ok = (nz < 0) & (zs <= z_top + 1e-6) & (zs >= issue.layer * layer_height - 2 * layer_height)
            if ok.any():
                out.append([float(x), float(y), float(zs[ok].min())])
    return out


def generate(model: trimesh.Trimesh, s: SupportSettings, avoid=None,
             added=(), removed=()) -> SupportResult:
    """Supports for a model that has already been lifted (its lowest point at s.lift_mm).

    `avoid(point) -> bool` drops support points (for example inside drain holes,
    which will be cut away). `added` and `removed` are points edited by hand:
    added points get a support (they are moved onto the model's surface if
    clicked slightly off it); automatic points near a removed point are dropped.
    """
    s.check()
    rb = s.base_diameter_mm / 2
    cols = Columns(model)
    parts: list[trimesh.Trimesh] = []
    plate: list[_Support] = []
    on_model = skipped = 0
    contacts: list = []
    floor = s.floor
    pts, loads = support_points(model, s)
    if len(removed) and len(pts):
        near = cKDTree(np.asarray(removed, float)).query(pts, distance_upper_bound=REMOVE_RADIUS_MM)[0]
        keep = ~np.isfinite(near)
        pts, loads = pts[keep], loads[keep]
    if len(added):
        extra = np.asarray(added, float).reshape(-1, 3)
        pts = np.vstack([pts, extra]) if len(pts) else extra
        loads = np.concatenate([loads, np.zeros(len(extra))])
    for p, load in zip(pts, loads):
        if avoid is not None and avoid(p):
            continue
        x, y, z = p
        k = math.sqrt(load) / s.spacing_mm if s.load_sizing else 1.0
        rt = s.tip_diameter_mm / 2 * min(max(k, 1.0), 1.5)
        rp = s.pillar_diameter_mm / 2 * min(max(k, 1.0), 1.75)
        hit = cols.hit_below(x, y, z - 1e-3)
        if hit is None:  # nothing below: stand on the raft or plate
            q = z - s.tip_length_mm
            if q < floor + s.base_height_mm:
                skipped += 1
                continue
            plate.append(_Support(x, y, z, q, rt, rp))
            continue
        z_hit, nz_hit = hit
        gap = z - z_hit
        if nz_hit <= 0 or gap < 0.6:
            # Below is another underside (overlapping shells), or the surfaces nearly touch.
            skipped += 1
            continue
        anchor = np.array([x, y, z_hit - s.penetration_mm])
        contacts.append((float(x), float(y), float(z)))
        if gap < 2 * s.tip_length_mm + 0.5:  # short strut: a tip at each end
            mid = np.array([x, y, (z + z_hit) / 2])
            pieces = [frustum(anchor, mid, rt, rp), *contact(mid, z, rp, rt, s)]
        else:
            q = np.array([x, y, z - s.tip_length_mm])
            foot = np.array([x, y, z_hit + s.tip_length_mm])
            pieces = [*contact(q, z, rp, rt, s), frustum(foot, q, rp, rp), frustum(anchor, foot, rt, rp)]
        on_model += 1
        parts += [m for m in pieces if m is not None]

    trunks = _branch(plate, cols, s) if s.branching else []
    # Contact tips for every plate support; pillars for those not on a trunk.
    columns: list[tuple[float, float, float, float]] = []  # x, y, top z, radius of each pillar
    for sp in plate:
        q = np.array([sp.x, sp.y, sp.q])
        parts += contact(q, sp.z, sp.r_pillar, sp.r_tip, s)
        if sp.trunk < 0:
            columns.append((sp.x, sp.y, sp.q, sp.r_pillar))
    for t in trunks:
        columns.append((t["x"], t["y"], t["z"], t["r"]))
        j = np.array([t["x"], t["y"], t["z"]])
        parts.append(trimesh.creation.icosphere(1, radius=t["r"]).apply_translation(j))
        for sp in t["members"]:
            parts.append(frustum(j, np.array([sp.x, sp.y, sp.q]), t["r"] * 0.8, sp.r_pillar))
    for x, y, ztop, r in columns:
        base_top = np.array([x, y, floor + s.base_height_mm])
        parts.append(frustum(base_top, np.array([x, y, ztop]), r, r))
        parts.append(frustum(np.array([x, y, floor]), base_top, max(rb, 2 * r), r))

    braces = _braces(columns, cols, s, parts) if s.bracing else 0
    rafts = _rafts(columns, s, parts) if s.raft and columns else 0
    labelled = bool(rafts and s.label and _label_tab(columns, s, parts))
    parts = [m for m in parts if m is not None]
    mesh = trimesh.util.concatenate(parts) if parts else None
    contacts += [(sp.x, sp.y, sp.z) for sp in plate]
    return SupportResult(mesh, len(plate), on_model, skipped, braces=braces, trunks=len(trunks),
                         branched=sum(len(t["members"]) for t in trunks), rafts=rafts, contacts=contacts,
                         labelled=labelled)


def _branch(plate: list[_Support], cols: Columns, s: SupportSettings) -> list[dict]:
    """Group nearby plate supports onto shared trunks. Branches lean at most 45 degrees."""
    groups: dict[tuple[int, int], list[int]] = {}
    for i, sp in enumerate(plate):
        groups.setdefault((math.floor(sp.x / s.branch_cell_mm), math.floor(sp.y / s.branch_cell_mm)), []).append(i)
    lowest_join = s.floor + s.base_height_mm + 2.0
    trunks = []
    for members in groups.values():
        for _ in range(2):  # second pass after dropping members whose branch hits the model
            if len(members) < 2:
                break
            xs = np.array([plate[i].x for i in members])
            ys = np.array([plate[i].y for i in members])
            cx, cy = xs.mean(), ys.mean()
            run = np.hypot(xs - cx, ys - cy)
            join = min(plate[i].q - r for i, r in zip(members, run)) - 0.5
            if join < lowest_join:
                members = []
                break
            j = np.array([cx, cy, join])
            ok = [i for i in members if cols.clear(j, np.array([plate[i].x, plate[i].y, plate[i].q]))]
            if len(ok) == len(members):
                break
            members = ok
        if len(members) >= 2:
            r = max(plate[i].r_pillar for i in members) * 1.4
            trunk = {"x": float(cx), "y": float(cy), "z": float(join), "r": r, "members": [plate[i] for i in members]}
            for i in members:
                plate[i].trunk = len(trunks)
            trunks.append(trunk)
    return trunks


def _braces(columns, cols: Columns, s: SupportSettings, parts: list) -> int:
    """45-degree braces between each tall pillar and its nearest neighbour, one every
    brace_interval_mm of height, alternating direction."""
    start = s.floor + s.base_height_mm + 1.0
    tall = [c for c in columns if c[2] - start > s.brace_min_height_mm]
    if len(tall) < 2:
        return 0
    xy = np.array([(c[0], c[1]) for c in tall])
    tree = cKDTree(xy)
    dist, nbr = tree.query(xy, k=2)
    edges = set()
    for i in range(len(tall)):
        for d, j in zip(dist[i][1:], nbr[i][1:]):
            if 0 < d <= s.brace_max_span_mm:
                edges.add((min(i, j), max(i, j)))
    r = s.brace_diameter_mm / 2
    count = 0
    for i, j in sorted(edges):
        a, b = tall[i], tall[j]
        span = math.hypot(a[0] - b[0], a[1] - b[1])
        top = min(a[2], b[2]) - 1.0
        z, frm, to = start, a, b
        while z + span <= top:
            p0 = np.array([frm[0], frm[1], z])
            p1 = np.array([to[0], to[1], z + span])
            if not cols.clear(p0, p1):
                break
            parts.append(frustum(p0, p1, r, r, sections=8))
            count += 1
            z += max(span, s.brace_interval_mm)
            frm, to = to, frm
    return count


def _label_tab(columns, s: SupportSettings, parts: list) -> bool:
    """A tab sticking out of the raft's front (or back) edge, with the label raised on it.
    The tab is outside the support pads, so the text stays readable."""
    from .label import text_mesh, text_size_mm
    xy = np.array([(c[0], c[1]) for c in columns])
    pad = max(s.base_diameter_mm / 2, 2 * max(c[3] for c in columns)) + s.raft_margin_mm
    tw, th = text_size_mm(s.label, s.label_height_mm)
    tab_w, tab_h = tw + 2.0, th + 2.0
    lo, hi = xy.min(axis=0) - pad, xy.max(axis=0) + pad
    cx = float(np.clip((lo[0] + hi[0]) / 2, *sorted([lo[0] + tab_w / 2, hi[0] - tab_w / 2])))
    if s.plate_xy_mm:
        half_x, half_y = s.plate_xy_mm[0] / 2 - 0.5, s.plate_xy_mm[1] / 2 - 0.5
        cx = float(np.clip(cx, -half_x + tab_w / 2, half_x - tab_w / 2))
    else:
        half_y = float("inf")
    # Front (-Y) edge if there's room on the plate, else the back.
    near = xy[:, 1].min() - pad + 0.5  # overlap the raft a little
    if near - tab_h >= -half_y:
        y0, y1 = near - tab_h, near + 0.5
    else:
        far = xy[:, 1].max() + pad - 0.5
        if far + tab_h > half_y:
            return False
        y0, y1 = far - 0.5, far + tab_h
    t = s.raft_thickness_mm
    tab = trimesh.creation.box(extents=[tab_w, y1 - y0, t])
    tab.apply_translation([cx, (y0 + y1) / 2, t / 2])
    text = text_mesh(s.label, s.label_height_mm, t - 0.01, t + 0.4, (cx, (y0 + y1) / 2 - 0.25))
    parts += [tab] + ([text] if text is not None else [])
    return True


def _rafts(columns, s: SupportSettings, parts: list) -> int:
    """One raft per cluster of pillars: the convex hull of their pads plus a margin,
    with a sloped top edge."""
    xy = np.array([(c[0], c[1]) for c in columns])
    pad = max(s.base_diameter_mm / 2, 2 * max(c[3] for c in columns))
    pairs = cKDTree(xy).query_pairs(r=2 * pad + 2 * s.raft_margin_mm + 6.0, output_type="ndarray")
    n = len(xy)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
    count, label = connected_components(graph, directed=False)
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    circle = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    r_bottom = pad + s.raft_margin_mm
    r_top = max(r_bottom - s.raft_chamfer_mm, pad * 0.5)
    for k in range(count):
        c = xy[label == k]
        bottom = (c[:, None, :] + r_bottom * circle[None]).reshape(-1, 2)
        top = (c[:, None, :] + r_top * circle[None]).reshape(-1, 2)
        pts = np.vstack([np.c_[bottom, np.zeros(len(bottom))], np.c_[top, np.full(len(top), s.raft_thickness_mm)]])
        parts.append(trimesh.convex.convex_hull(pts))
    return count


def lift(model: trimesh.Trimesh, s: SupportSettings) -> trimesh.Trimesh:
    m = model.copy()
    m.apply_translation([0, 0, s.lift_mm - m.bounds[0][2]])
    return m


def settings_dict(s: SupportSettings) -> dict:
    return asdict(s)
