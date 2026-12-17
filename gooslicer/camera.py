"""Pictures from the printer's camera: its video is an MJPEG stream (one JPEG
after another over HTTP), so a picture is the first complete JPEG in it."""

from __future__ import annotations

import urllib.request
from pathlib import Path

from .printer import PrinterError

MAX_BYTES = 8 * 1024 * 1024


class CameraError(PrinterError):
    pass


def frame(url: str, timeout: float = 10.0) -> bytes:
    """One JPEG picture from the stream."""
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


def snapshot(url: str, path: Path) -> Path:
    path = Path(path)
    path.write_bytes(frame(url))
    return path
