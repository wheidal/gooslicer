"""Shaded pictures of models: thumbnails in print files, and the window's 3D view.

An orthographic, flat-shaded renderer in numpy. Every triangle is expanded into
the pixels of its bounding box, the pixels inside it are kept, and triangles are
written far to near so each pixel shows the nearest. The same pass records which triangle
each pixel shows, so the window can tell what was clicked.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import trimesh

BACKGROUND = (12, 12, 14)
BASE_COLOR = np.array([40, 110, 220], dtype=np.float64)  # blue, like CHITUBOX's previews
SUPPORT_COLOR = np.array([150, 150, 160], dtype=np.float64)
MAX_PAIRS = 20_000_000  # triangle-pixel pairs per pass, to bound memory


def view_matrix(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """World -> view rotation: x right, y up on screen, z towards the viewer.

    yaw turns the model about the vertical; pitch > 0 looks down on it, < 0 up
    at its underside.
    """
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    world_to_view = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])  # a viewer standing at -Y
    tilt = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    return tilt @ world_to_view @ rz


@dataclass
class View:
    image: np.ndarray  # (h, w, 3) uint8
    part: np.ndarray  # (h, w) int: which part each pixel shows, -1 for background
    face: np.ndarray  # (h, w) int: which face of that part
    rotation: np.ndarray  # world -> view
    center: np.ndarray  # view-space point at the image center
    scale: float  # pixels per mm
    parts: list

    def project(self, point) -> tuple[float, float]:
        """Image position of a world point."""
        h, w = self.part.shape
        v = self.rotation @ np.asarray(point, float)
        return w / 2 + (v[0] - self.center[0]) * self.scale, h / 2 - (v[1] - self.center[1]) * self.scale

    def pick(self, x: int, y: int) -> tuple[int, int, np.ndarray] | None:
        """(part, face, point on the surface in world mm) under image pixel (x, y)."""
        h, w = self.part.shape
        if not (0 <= x < w and 0 <= y < h) or self.part[y, x] < 0:
            return None
        p, f = int(self.part[y, x]), int(self.face[y, x])
        tri = np.asarray(self.parts[p][0].triangles[f]) @ self.rotation.T
        vx = self.center[0] + (x + 0.5 - w / 2) / self.scale
        vy = self.center[1] - (y + 0.5 - h / 2) / self.scale
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        vz = tri[0][2] - (n[0] * (vx - tri[0][0]) + n[1] * (vy - tri[0][1])) / n[2] if abs(n[2]) > 1e-12 \
            else tri[:, 2].mean()
        return p, f, self.rotation.T @ np.array([vx, vy, vz])


def _expand(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For counts [2, 0, 3]: owners [0, 0, 2, 2, 2] and positions [0, 1, 0, 1, 2]."""
    owner = np.repeat(np.arange(len(counts)), counts)
    pos = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    return owner, pos


def _zbuffer(xy: np.ndarray, depth: np.ndarray, W: int, H: int) -> np.ndarray:
    """Index of the triangle shown at each pixel (-1: none). xy (T, 3, 2) in pixels.

    Painter's order: triangles are drawn far to near (by their mean depth), so
    the nearest one is written last. numpy assignment with repeated indices
    keeps the last value written. Each triangle is cut into one span of pixels
    per row it crosses (pixel centers inside the triangle).
    """
    out = np.full(H * W, -1, dtype=np.int64)
    order = np.argsort(depth.mean(axis=1), kind="stable")  # far (small z) first
    xy = xy[order]
    ys = xy[:, :, 1]
    r0 = np.clip(np.ceil(ys.min(axis=1) - 0.5).astype(np.int64), 0, H)
    r1 = np.clip(np.floor(ys.max(axis=1) - 0.5).astype(np.int64), -1, H - 1)
    rows = np.maximum(r1 - r0 + 1, 0)
    start = 0
    csum = np.cumsum(rows)
    while start < len(xy):  # batches in drawing order, to bound memory
        stop = int(np.searchsorted(csum, (csum[start - 1] if start else 0) + MAX_PAIRS // 8, side="right"))
        stop = max(stop, start + 1)
        idx = np.arange(start, stop)
        tri, k = _expand(rows[idx])
        tri = idx[tri]
        y = (r0[tri] + k) + 0.5
        lo = np.full(len(tri), np.inf)
        hi = np.full(len(tri), -np.inf)
        for e0, e1 in ((0, 1), (1, 2), (2, 0)):
            a, b = xy[tri, e0], xy[tri, e1]
            dy = b[:, 1] - a[:, 1]
            crosses = (np.minimum(a[:, 1], b[:, 1]) <= y) & (y <= np.maximum(a[:, 1], b[:, 1])) & (dy != 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                x = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / dy
            lo = np.where(crosses, np.minimum(lo, x), lo)
            hi = np.where(crosses, np.maximum(hi, x), hi)
        c0 = np.clip(np.ceil(lo - 0.5), 0, W).astype(np.int64)
        c1 = np.clip(np.floor(hi - 0.5), -1, W - 1).astype(np.int64)
        width = np.where(np.isfinite(lo), np.maximum(c1 - c0 + 1, 0), 0)
        span, pos = _expand(width)
        row = (r0[tri] + k)[span]
        out[row * W + c0[span] + pos] = order[tri[span]]
        start = stop
    return out.reshape(H, W)


def render(parts: list[tuple[trimesh.Trimesh, np.ndarray]], size: tuple[int, int],
           yaw_deg: float = 35.0, pitch_deg: float = 25.0, ss: int = 2,
           frame: tuple[np.ndarray, float] | None = None, background=BACKGROUND) -> View:
    """Draw meshes, each in its own color. ss: supersampling for smooth edges.

    frame: (world center, radius) to keep the framing fixed while turning the
    view; by default the picture is fitted to the meshes.
    """
    W, H = size[0] * ss, size[1] * ss
    rot = view_matrix(yaw_deg, pitch_deg)
    tris, owner, local, colors = [], [], [], []
    light = np.array([-0.4, 0.6, 0.7])
    light /= np.linalg.norm(light)
    for p, (mesh, color) in enumerate(parts):
        t = np.asarray(mesh.triangles) @ rot.T
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        length = np.linalg.norm(n, axis=1)
        front = (n[:, 2] > 0) & (length > 0)
        shade = 0.25 + 0.75 * np.clip((n[front] / length[front, None]) @ light, 0, 1)
        tris.append(t[front])
        owner.append(np.full(front.sum(), p))
        local.append(np.flatnonzero(front))
        colors.append(np.clip(np.asarray(color, float)[None, :] * shade[:, None] * 1.1, 0, 255))
    tris = np.concatenate(tris) if tris else np.empty((0, 3, 3))
    if frame is not None:
        center = rot @ np.asarray(frame[0], float)
        scale = 0.9 * min(W, H) / (2 * max(frame[1], 1e-9))
    elif len(tris):
        lo, hi = tris[:, :, :2].reshape(-1, 2).min(axis=0), tris[:, :, :2].reshape(-1, 2).max(axis=0)
        center = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0])
        scale = 0.9 * min(W / max(hi[0] - lo[0], 1e-9), H / max(hi[1] - lo[1], 1e-9))
    else:
        center, scale = np.zeros(3), 1.0

    xy = np.empty(tris.shape[:2] + (2,))
    xy[..., 0] = W / 2 + (tris[..., 0] - center[0]) * scale
    xy[..., 1] = H / 2 - (tris[..., 1] - center[1]) * scale
    ids = _zbuffer(xy, tris[..., 2], W, H) if len(tris) else np.full((H, W), -1)

    img = np.empty((H, W, 3), dtype=np.uint8)
    img[:] = background
    hit = ids >= 0
    if len(tris):
        all_colors = np.concatenate(colors).astype(np.uint8)
        img[hit] = all_colors[ids[hit]]
    part = np.full((H, W), -1)
    face = np.full((H, W), -1)
    if len(tris):
        part[hit] = np.concatenate(owner)[ids[hit]]
        face[hit] = np.concatenate(local)[ids[hit]]
    if ss > 1:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        part, face = part[ss // 2::ss, ss // 2::ss], face[ss // 2::ss, ss // 2::ss]
    return View(img, part, face, rot, center, scale / ss, parts)


def render_thumbnail(mesh: trimesh.Trimesh, size: tuple[int, int],
                     yaw_deg: float = 35.0, pitch_deg: float = 25.0) -> np.ndarray:
    """Orthographic view from the front-left and above, flat-shaded. Returns (h, w, 3) uint8."""
    return render([(mesh, BASE_COLOR)], size, yaw_deg, pitch_deg, ss=3).image
