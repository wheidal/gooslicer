"""Putting goo slicer in the desktop's app menu, and opening model files with it.

Freedesktop standard files, for the current user only:
  ~/.local/share/applications/gooslicer.desktop   the launcher
  ~/.local/share/icons/hicolor/256x256/apps/gooslicer.png
Model file types that have no default app yet are set to open with goo slicer
(xdg-mime); types another app already opens are left alone.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

APP_ID = "gooslicer"
# MIME types of the model formats gooslicer reads.
MIME_TYPES = ["model/stl", "model/x.stl-ascii", "model/x.stl-binary", "application/sla",
              "model/3mf", "application/vnd.ms-package.3dmanufacturing-3dmodel+xml",
              "model/obj", "application/x-tgif", "text/x-ply", "application/x-ply", "model/x-off"]


def _data_home() -> Path:
    import os
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")


def launcher_path() -> Path:
    return _data_home() / "applications" / f"{APP_ID}.desktop"


def icon_path() -> Path:
    return _data_home() / "icons" / "hicolor" / "256x256" / "apps" / f"{APP_ID}.png"


def program() -> str:
    """The gooslicer command to put in the launcher (absolute, so it works from the menu)."""
    found = shutil.which("gooslicer")
    if found:
        return str(Path(found).resolve()) if not Path(found).is_absolute() else found
    return f"{sys.executable} -m gooslicer"


def launcher_text(command: str) -> str:
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=goo slicer\n"
        "GenericName=Resin slicer\n"
        "Comment=Slice 3D models for MSLA resin printers\n"
        f"Exec={command} gui %F\n"
        f"Icon={APP_ID}\n"
        "Terminal=false\n"
        "Categories=Graphics;3DGraphics;\n"
        "Keywords=3D;print;resin;slicer;STL;3MF;\n"
        f"MimeType={';'.join(MIME_TYPES)};\n"
    )


def make_icon(size: int = 256) -> np.ndarray:
    """An RGBA icon: a blue model on grey supports, drawn by the slicer's own renderer."""
    import trimesh

    from .render import BASE_COLOR, SUPPORT_COLOR, render
    from .supports import frustum
    model = trimesh.creation.icosphere(subdivisions=2, radius=5)
    model.apply_translation([0, 0, 9])
    legs = trimesh.util.concatenate([frustum(np.array([x, y, 0.0]), np.array([x * 0.6, y * 0.6, 5.5]), 1.0, 0.35)
                                     for x, y in ((3, 0), (-1.5, 2.6), (-1.5, -2.6))])
    raft = trimesh.creation.cylinder(radius=5.5, height=0.8)
    raft.apply_translation([0, 0, -0.4])
    supports = trimesh.util.concatenate([legs, raft])
    view = render([(model, BASE_COLOR), (supports, SUPPORT_COLOR)], (size, size), 30, 20, ss=3)
    alpha = np.where(view.part >= 0, 255, 0).astype(np.uint8)
    if alpha.shape != view.image.shape[:2]:
        import cv2
        alpha = cv2.resize(alpha, view.image.shape[1::-1], interpolation=cv2.INTER_AREA)
    return np.dstack([view.image, alpha])


def _run(cmd: list[str]) -> bool:
    if not shutil.which(cmd[0]):
        return False
    return subprocess.run(cmd, capture_output=True).returncode == 0


DEFAULT_TYPES = ("model/stl", "model/3mf", "model/obj", "text/x-ply", "model/x-off")


def _other_apps(mime: str, own: str) -> list[str]:
    """Other installed apps that say they open this type (from the desktop's mimeinfo.cache files)."""
    import os
    dirs = [_data_home()] + [Path(d) for d in (os.environ.get("XDG_DATA_DIRS")
                                                or "/usr/local/share:/usr/share").split(":") if d]
    apps = []
    for d in dirs:
        cache = d / "applications" / "mimeinfo.cache"
        try:
            for line in cache.read_text(errors="replace").splitlines():
                if line.startswith(mime + "="):
                    apps += [a for a in line.split("=", 1)[1].split(";") if a and a != own]
        except OSError:
            continue
    return apps


def install(set_defaults: bool = True) -> list[str]:
    """Write the launcher and icon. Returns what was done, for printing."""
    from PIL import Image
    done = []
    lp, ip = launcher_path(), icon_path()
    # Which app opens each type, asked before our launcher exists: once it lists a
    # type, the desktop may answer with it even where another app was opening it.
    before = {}
    if set_defaults and shutil.which("xdg-mime"):
        for t in DEFAULT_TYPES:
            current = subprocess.run(["xdg-mime", "query", "default", t], capture_output=True,
                                     text=True).stdout.strip()
            others = _other_apps(t, lp.name)
            if current == lp.name and lp.exists():
                before[t] = ""  # ours already
            else:
                before[t] = current if current and current != lp.name else (others[0] if others else "")
    lp.parent.mkdir(parents=True, exist_ok=True)
    ip.parent.mkdir(parents=True, exist_ok=True)
    lp.write_text(launcher_text(program()))
    done.append(f"launcher  {lp}")
    Image.fromarray(make_icon()).save(ip)
    done.append(f"icon      {ip}")
    _run(["update-desktop-database", str(lp.parent)])
    _run(["gtk-update-icon-cache", "-q", "-t", str(ip.parents[2])])
    if before:
        mine, others = [], []
        for t, current in before.items():
            if not current:
                if _run(["xdg-mime", "default", lp.name, t]):
                    mine.append(t)
            else:
                others.append(f"{t} ({current})")
        if mine:
            done.append(f"opens     {', '.join(mine)} files")
        if others:
            done.append(f"left as they are: {', '.join(others)}; use 'Open With' in the file manager")
    return done


def remove() -> list[str]:
    done = []
    for p in (launcher_path(), icon_path()):
        if p.exists():
            p.unlink()
            done.append(f"removed   {p}")
    _run(["update-desktop-database", str(launcher_path().parent)])
    if not done:
        done.append("nothing to remove")
    return done
