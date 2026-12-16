"""Copying print files to a USB stick (the printer reads .goo files from USB).

Removable drives are found with lsblk: a mounted partition on a hot-pluggable or
removable disk. Files are copied under a temporary name, flushed to the stick,
then renamed, so a stick pulled out early never holds a half-written file under
the real name. Ejecting unmounts the partition and powers the stick off
(udisksctl, as the desktop's eject button does).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class UsbError(Exception):
    pass


@dataclass
class Drive:
    device: str  # e.g. /dev/sdb1
    disk: str | None  # e.g. /dev/sdb
    mountpoint: Path
    label: str
    free_bytes: int | None

    def describe(self) -> str:
        free = f", {self.free_bytes / 1e9:.1f} GB free" if self.free_bytes is not None else ""
        return f"{self.label or self.device} at {self.mountpoint}{free}"


def _lsblk() -> list[dict]:
    try:
        out = subprocess.run(["lsblk", "-J", "-l", "-b", "-o",
                              "NAME,PATH,PKNAME,TYPE,RM,HOTPLUG,TRAN,MOUNTPOINTS,FSTYPE,LABEL,FSAVAIL"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise UsbError(f"can't list drives with lsblk ({e})") from e
    return json.loads(out).get("blockdevices", [])


def _flag(v) -> bool:
    return v is True or v in ("1", 1, "true")


def find_drives(devices: list[dict] | None = None) -> list[Drive]:
    """Mounted partitions of removable (USB, card reader) disks."""
    devices = _lsblk() if devices is None else devices
    by_name = {d["name"]: d for d in devices}
    drives = []
    for d in devices:
        mounts = [m for m in (d.get("mountpoints") or []) if m]
        if not mounts or d.get("type") not in ("part", "disk"):
            continue
        parent = by_name.get(d.get("pkname") or "", {})
        removable = any(_flag(x.get(k)) for x in (d, parent) for k in ("rm", "hotplug")) \
            or "usb" in (d.get("tran"), parent.get("tran"))
        if not removable or any(m == "/" or m.startswith(("/boot", "/snap")) for m in mounts):
            continue
        free = d.get("fsavail")
        drives.append(Drive(d.get("path") or f"/dev/{d['name']}", parent.get("path"), Path(mounts[0]),
                            d.get("label") or "", int(free) if free not in (None, "") else None))
    return drives


def choose_drive(where: str | None = None) -> Drive:
    """The one USB drive; `where` (a mount point or label) picks one of several."""
    drives = find_drives()
    if where:
        drives = [d for d in drives if str(d.mountpoint) == where or d.label == where or d.device == where]
    if not drives:
        raise UsbError("no USB drive found" + (f" matching {where!r}" if where else
                                              ": plug one in and open it in the file manager so it's mounted"))
    if len(drives) > 1:
        raise UsbError("several USB drives found; pick one with --usb-drive: "
                       + "; ".join(d.describe() for d in drives))
    return drives[0]


def copy_to(file: Path, drive: Drive) -> Path:
    """Copy a file to the top folder of the drive; returns where it went."""
    size = file.stat().st_size
    if drive.free_bytes is not None and size > drive.free_bytes:
        raise UsbError(f"{file.name} needs {size / 1e6:.0f} MB; {drive.describe()}")
    dest = drive.mountpoint / file.name
    tmp = drive.mountpoint / (file.name + ".part")
    try:
        with open(file, "rb") as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp, dest)
        fd = os.open(drive.mountpoint, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise UsbError(f"copying {file.name} to {drive.mountpoint} failed: {e}") from e
    return dest


def eject(drive: Drive) -> None:
    """Unmount the drive and power it off, so it can be pulled out."""
    for cmd in (["udisksctl", "unmount", "-b", drive.device],
                ["udisksctl", "power-off", "-b", drive.disk or drive.device]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as e:
            raise UsbError(f"can't eject: {e}") from e
        if r.returncode != 0:
            raise UsbError(f"{' '.join(cmd)} failed: {(r.stderr or r.stdout).strip()}")
