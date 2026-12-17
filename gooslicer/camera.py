"""Pictures from the printer's camera.

The Mars 5 Ultra streams H.264 over RTSP (rtsp://IP:554/video, over UDP), and a
picture from it needs ffmpeg. Other printers give an MJPEG stream (one JPEG
after another over HTTP), where a picture is the first complete JPEG in it."""

from __future__ import annotations

import shutil
import subprocess
import urllib.request
from pathlib import Path

from .printer import PrinterError

MAX_BYTES = 8 * 1024 * 1024


class CameraError(PrinterError):
    pass


def frame(url: str, timeout: float = 10.0) -> bytes:
    """One JPEG picture from the stream."""
    if url.startswith(("rtsp://", "rtsps://")):
        return _rtsp_frame(url, timeout)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            buf = b""
            while len(buf) < MAX_BYTES:
                chunk = r.read(16384)
                if not chunk:
                    break
                buf += chunk
                start = buf.find(b"\xff\xd8")
                end = buf.find(b"\xff\xd9", start + 2) if start >= 0 else -1
                if start >= 0 and end > start:
                    return buf[start:end + 2]
    except OSError as e:
        raise CameraError(f"can't read the camera at {url}: {e}") from e
    raise CameraError("no picture came from the camera")


def _rtsp_frame(url: str, timeout: float) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise CameraError(f"a picture from {url} needs ffmpeg: sudo apt install ffmpeg")
    errors = []
    # the Mars 5 Ultra refuses RTSP over TCP, so UDP comes first
    for transport in ("udp", "tcp"):
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
               "-rtsp_transport", transport, "-i", url,
               "-frames:v", "1", "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "2", "-"]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=timeout * 2)
        except subprocess.TimeoutExpired:
            errors.append(f"{transport}: no picture in {timeout * 2:.0f} s")
            continue
        if r.stdout.startswith(b"\xff\xd8"):
            return r.stdout
        last = r.stderr.decode(errors="replace").strip().splitlines()[-1:] or ["no picture"]
        errors.append(f"{transport}: {last[0]}")
    raise CameraError(f"can't read the camera at {url}: " + "; ".join(errors))


def snapshot(url: str, path: Path) -> Path:
    path = Path(path)
    path.write_bytes(frame(url))
    return path
