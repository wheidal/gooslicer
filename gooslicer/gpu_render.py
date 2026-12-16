"""The window's 3D view drawn by the graphics card (OpenGL 3.3, through moderngl).

The same picture as render.render (orthographic, flat-shaded, the same light and
colors), but fast enough to turn and zoom big models with their supports
smoothly. The meshes go to the graphics card once, when they change; each frame
then only sends the view. A frame is drawn into an off-screen picture and read
back for Tk to show.

Clicking (pick) draws the same view once more, writing which part and triangle
each pixel shows instead of a color, and reads the one pixel clicked.

If there is no usable graphics card (no OpenGL 3.3, a remote session, a test
machine), Renderer falls back to render.render, which needs none.
"""

from __future__ import annotations

import numpy as np
import trimesh

from . import render as cpu
from .render import BACKGROUND, view_matrix

VERTEX = """
#version 330
uniform mat3 rot;
uniform vec3 center;     // view-space point at the picture's center
uniform vec2 scale;      // view mm -> clip space, x and y
uniform float depth;     // view-space depth range (half)
in vec3 pos;
in vec3 normal;
out vec3 v_normal;
void main() {
    vec3 v = rot * pos;
    v_normal = rot * normal;
    gl_Position = vec4((v.x - center.x) * scale.x, (v.y - center.y) * scale.y,
                       -(v.z - center.z) / depth, 1.0);
}
"""

COLOR_FRAGMENT = """
#version 330
uniform vec3 color;
uniform vec3 light;
in vec3 v_normal;
out vec4 frag;
void main() {
    if (v_normal.z <= 0.0) discard;  // back faces show the background, as in render.py
    float shade = 0.25 + 0.75 * clamp(dot(normalize(v_normal), light), 0.0, 1.0);
    frag = vec4(min(color * shade * 1.1, vec3(255.0)) / 255.0, 1.0);
}
"""

ID_FRAGMENT = """
#version 330
uniform int part;
in vec3 v_normal;
out ivec2 frag;
void main() {
    if (v_normal.z <= 0.0) discard;
    frag = ivec2(part, gl_PrimitiveID);
}
"""

LIGHT = np.array([-0.4, 0.6, 0.7]) / np.linalg.norm([-0.4, 0.6, 0.7])


def _context():
    import moderngl
    errors = []
    # EGL first: it doesn't touch X. The X11 (GLX) way replaces Xlib's error handler
    # for the whole program, and Tk 8.6 needs its own to survive harmless X errors.
    for kw in ({"backend": "egl"}, {}):
        try:
            ctx = moderngl.create_standalone_context(**kw)
            if ctx.version_code >= 330:
                return ctx
            ctx.release()
            errors.append("OpenGL 3.3 is needed")
        except Exception as e:  # no display, no driver: try the next way
            errors.append(str(e).splitlines()[0] if str(e) else type(e).__name__)
    raise RuntimeError("; ".join(errors))


class GpuView(cpu.View):
    """A View whose part and face maps are drawn only when something is clicked."""

    def __init__(self, image, rotation, center, scale, parts, renderer, frame_args):
        self.image, self.rotation, self.center, self.scale, self.parts = image, rotation, center, scale, parts
        self._renderer, self._args = renderer, frame_args

    @property
    def part(self) -> np.ndarray:  # only its shape is needed outside pick
        h, w = self.image.shape[:2]
        return np.broadcast_to(np.int64(-1), (h, w))

    def pick(self, x: int, y: int):
        h, w = self.image.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return None
        p, f = self._renderer.ids_at(x, y, *self._args)
        if p < 0:
            return None
        tri = np.asarray(self.parts[p][0].triangles[f]) @ self.rotation.T
        vx = self.center[0] + (x + 0.5 - w / 2) / self.scale
        vy = self.center[1] - (y + 0.5 - h / 2) / self.scale
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        vz = tri[0][2] - (n[0] * (vx - tri[0][0]) + n[1] * (vy - tri[0][1])) / n[2] if abs(n[2]) > 1e-12 \
            else tri[:, 2].mean()
        return p, f, self.rotation.T @ np.array([vx, vy, vz])


class Renderer:
    """render.render's arguments and result, drawn on the graphics card when there is one."""

    def __init__(self, use_gpu: bool = True):
        self.error = None
        self.ctx = None
        if use_gpu:
            try:
                self.ctx = _context()
            except Exception as e:  # moderngl missing or no OpenGL: the numpy renderer
                self.error = str(e)
        self._key = None
        self._parts: list = []
        self._vaos: list = []
        self._bounds = (np.zeros(3), 1.0)
        self._fbo = None
        self._fbo_size = None
        if self.ctx is not None:
            self.ctx.enable(self.ctx.DEPTH_TEST)
            self._color = self.ctx.program(vertex_shader=VERTEX, fragment_shader=COLOR_FRAGMENT)
            self._ids = self.ctx.program(vertex_shader=VERTEX, fragment_shader=ID_FRAGMENT)
            self.samples = min(4, self.ctx.max_samples)

    @property
    def gpu(self) -> bool:
        return self.ctx is not None

    @property
    def name(self) -> str:
        return self.ctx.info["GL_RENDERER"] if self.ctx else f"no graphics card ({self.error})"

    def _upload(self, parts) -> None:
        key = tuple((id(m), len(m.faces)) for m, _ in parts)
        if key == self._key:
            self._parts = parts  # same meshes; colors may differ
            return
        for (vao, ids, _), vbo in self._vaos:
            vao.release()
            ids.release()
            vbo.release()
        self._vaos = []
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for mesh, _ in parts:
            tri = np.asarray(mesh.triangles, dtype=np.float32)  # (F, 3, 3): flat shading, one normal per face
            normals = np.repeat(np.asarray(mesh.face_normals, dtype=np.float32)[:, None, :], 3, axis=1) \
                if len(tri) else np.empty((0, 3, 3), np.float32)
            data = np.concatenate([tri, normals], axis=2).reshape(-1, 6)
            if len(tri):
                lo, hi = np.minimum(lo, tri.reshape(-1, 3).min(0)), np.maximum(hi, tri.reshape(-1, 3).max(0))
            vbo = self.ctx.buffer(data.tobytes() if len(data) else np.zeros(6, np.float32).tobytes())
            vao = self.ctx.vertex_array(self._color, [(vbo, "3f 3f", "pos", "normal")])
            ids = self.ctx.vertex_array(self._ids, [(vbo, "3f 3f", "pos", "normal")])
            self._vaos.append(((vao, ids, len(data)), vbo))
        if np.isfinite(lo).all():
            self._bounds = ((lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2) + 1e-3)
        self._key, self._parts = key, parts

    def _framebuffers(self, w: int, h: int):
        if self._fbo_size != (w, h):
            for f in self._fbo or ():
                f.release()
            ms = self.ctx.framebuffer(self.ctx.renderbuffer((w, h), 4, samples=self.samples),
                                      self.ctx.depth_renderbuffer((w, h), samples=self.samples))
            plain = self.ctx.framebuffer(self.ctx.renderbuffer((w, h), 4))
            ids = self.ctx.framebuffer(self.ctx.renderbuffer((w, h), 2, dtype="i4"),
                                       self.ctx.depth_renderbuffer((w, h)))
            self._fbo, self._fbo_size = (ms, plain, ids), (w, h)
        return self._fbo

    def _setup(self, prog, rot, center, scale, w, h) -> None:
        prog["rot"].write(rot.astype("f4").T.tobytes())  # GLSL matrices are column-major
        prog["center"].value = tuple(center)
        prog["scale"].value = (2 * scale / w, 2 * scale / h)
        world_center, radius = self._bounds
        prog["depth"].value = abs(float((rot @ world_center)[2] - center[2])) + radius * 1.01

    def _view(self, size, yaw_deg, pitch_deg, frame):
        w, h = size
        rot = view_matrix(yaw_deg, pitch_deg)
        if frame is not None:
            center = rot @ np.asarray(frame[0], float)
            scale = 0.9 * min(w, h) / (2 * max(frame[1], 1e-9))
        else:
            pts = np.concatenate([np.asarray(m.vertices) for m, _ in self._parts]) @ rot.T \
                if self._parts else np.zeros((1, 3))
            lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
            center = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0])
            scale = 0.9 * min(w / max(hi[0] - lo[0], 1e-9), h / max(hi[1] - lo[1], 1e-9))
        return rot, center, scale

    def render(self, parts: list[tuple[trimesh.Trimesh, np.ndarray]], size: tuple[int, int],
               yaw_deg: float = 35.0, pitch_deg: float = 25.0, ss: int = 2,
               frame: tuple[np.ndarray, float] | None = None, background=BACKGROUND) -> cpu.View:
        if self.ctx is None:
            return cpu.render(parts, size, yaw_deg, pitch_deg, ss=ss, frame=frame, background=background)
        self._upload(parts)
        w, h = size
        rot, center, scale = self._view(size, yaw_deg, pitch_deg, frame)
        ms, plain, _ = self._framebuffers(w, h)
        ms.use()
        ms.clear(*(c / 255 for c in background), 1.0, depth=1.0)
        self._setup(self._color, rot, center, scale, w, h)
        self._color["light"].value = tuple(LIGHT)
        for (mesh, color), ((vao, _, n), _) in zip(parts, self._vaos):
            if n:
                self._color["color"].value = tuple(float(c) for c in color)
                vao.render(vertices=n)
        self.ctx.copy_framebuffer(plain, ms)  # resolves the multisampling: smooth edges
        img = np.frombuffer(plain.read(components=3), np.uint8).reshape(h, w, 3)[::-1].copy()
        return GpuView(img, rot, center, scale, parts, self, (rot, center, scale, w, h))

    def ids_at(self, x: int, y: int, rot, center, scale, w, h) -> tuple[int, int]:
        """(part, face) shown at pixel (x, y) of a frame drawn with these settings; (-1, -1): none."""
        _, _, fbo = self._framebuffers(w, h)
        fbo.use()
        fbo.clear(-1.0, -1.0, 0.0, 0.0, depth=1.0)  # (-1, -1): background
        self._setup(self._ids, rot, center, scale, w, h)
        for p, (_, (_, ids, n)) in enumerate(zip(self._parts, (v for v, _ in self._vaos))):
            if n:
                self._ids["part"].value = p
                ids.render(vertices=n)
        raw = fbo.read(viewport=(x, h - 1 - y, 1, 1), components=2, dtype="i4")
        p, f = np.frombuffer(raw, np.int32)
        return int(p), int(f)

    def release(self) -> None:
        if self.ctx is not None:
            self.ctx.release()
            self.ctx = None
