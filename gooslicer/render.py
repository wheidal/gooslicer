"""Small shaded pictures of a model, for the thumbnails stored in print files."""

from __future__ import annotations

import numpy as np
import trimesh
from PIL import Image, ImageDraw

BACKGROUND = (12, 12, 14)
BASE_COLOR = np.array([40, 110, 220], dtype=np.float64)  # blue, like CHITUBOX's previews


def render_thumbnail(mesh: trimesh.Trimesh, size: tuple[int, int],
                     yaw_deg: float = 35.0, pitch_deg: float = 25.0) -> np.ndarray:
    """Orthographic view from the front-left and above, flat-shaded. Returns (h, w, 3) uint8.

    Painter's algorithm: back faces are dropped and the rest are drawn far to near.
    Drawn at 3x size and scaled down for smooth edges.
    """
    ss = 3
    W, H = size[0] * ss, size[1] * ss
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    # World -> view (x right, y = world up, z toward a viewer standing at -Y) ...
    world_to_view = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    # ... then tilt the model's top toward the viewer, so we look down on it.
    tilt = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    to_view = tilt @ world_to_view @ rz

    tris = np.asarray(mesh.triangles) @ to_view.T
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    front = (normals[:, 2] > 0) & (lengths > 0)
    tris, normals = tris[front], normals[front] / lengths[front, None]

    img = Image.new("RGB", (W, H), BACKGROUND)
    if len(tris):
        lo = tris[:, :, :2].reshape(-1, 2).min(axis=0)
        hi = tris[:, :, :2].reshape(-1, 2).max(axis=0)
        scale = 0.9 * min(W / max(hi[0] - lo[0], 1e-9), H / max(hi[1] - lo[1], 1e-9))
        mid = (lo + hi) / 2
        xy = np.empty(tris[:, :, :2].shape)
        xy[..., 0] = W / 2 + (tris[..., 0] - mid[0]) * scale
        xy[..., 1] = H / 2 - (tris[..., 1] - mid[1]) * scale

        light = np.array([-0.4, 0.6, 0.7])
        light /= np.linalg.norm(light)
        shade = 0.25 + 0.75 * np.clip(normals @ light, 0, 1)
        colors = np.clip(BASE_COLOR[None, :] * shade[:, None] * 1.1, 0, 255).astype(np.uint8)

        draw = ImageDraw.Draw(img)
        for i in np.argsort(tris[:, :, 2].mean(axis=1)):  # far to near
            draw.polygon([tuple(p) for p in xy[i]], fill=tuple(colors[i]))
    return np.asarray(img.resize(size, Image.Resampling.LANCZOS))
