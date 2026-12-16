"""A log of prints: what was sent to the printer, and how it came out.

One JSON object per line in ~/.local/share/gooslicer/prints.jsonl. Copying a
file to the USB stick (`gooslicer usb`, `--to-usb`) adds an entry with the
file's settings, read from its header; `gooslicer log result` records how the
print went, the resin temperature and a note. With a few results, `gooslicer
log` sums up which exposures worked for each resin.
"""

from __future__ import annotations

import datetime
import json
import os
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path

RESULTS = ("good", "partial", "failed")


def log_path() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "gooslicer" / "prints.jsonl"


@dataclass
class Entry:
    id: int
    sent: str  # ISO time the file was sent (or logged)
    file: str
    resin: str = ""
    exposure_s: float | None = None
    bottom_exposure_s: float | None = None
    layer_height_mm: float | None = None
    layers: int | None = None
    print_time_s: int | None = None
    volume_ml: float | None = None
    result: str | None = None  # good / partial / failed, once known
    temperature_c: float | None = None
    note: str = ""
    extra: dict = field(default_factory=dict)

    def describe(self) -> str:
        res = self.result or "not recorded yet"
        temp = f", {self.temperature_c:g} °C" if self.temperature_c is not None else ""
        exp = f"{self.exposure_s:g} s" if self.exposure_s is not None else "?"
        note = f"  ({self.note})" if self.note else ""
        return f"#{self.id:<3} {self.sent[:16].replace('T', ' ')}  {Path(self.file).name:24} {exp:>6}{temp}  {res}{note}"


def read(path: Path | None = None) -> list[Entry]:
    path = path or log_path()
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(Entry(**json.loads(line)))
            except (ValueError, TypeError):
                continue  # a damaged line doesn't stop the rest
    return out


def _write(entries: list[Entry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.part")
    tmp.write_text("".join(json.dumps(asdict(e)) + "\n" for e in entries))
    tmp.replace(path)


def entry_for_file(goo_file: Path) -> dict:
    """Settings of a print file, from its header."""
    from .formats import goo
    with open(goo_file, "rb") as f:
        h = goo.read_header(f).fields
    return {"resin": str(h.get("profile_name", "")).strip(), "exposure_s": round(float(h["exposure_s"]), 3),
            "bottom_exposure_s": round(float(h["bottom_exposure_s"]), 3),
            "layer_height_mm": round(float(h["layer_thickness_mm"]), 4), "layers": int(h["total_layers"]),
            "print_time_s": int(h["printing_time_s"]),
            "volume_ml": round(float(h["total_volume_mm3"]) / 1000, 2)}


def add(goo_file: Path, path: Path | None = None, **values) -> Entry:
    path = path or log_path()
    entries = read(path)
    e = Entry(id=max((x.id for x in entries), default=0) + 1,
              sent=datetime.datetime.now().isoformat(timespec="seconds"),
              file=str(Path(goo_file).resolve()), **entry_for_file(goo_file))
    for k, v in values.items():
        setattr(e, k, v)
    entries.append(e)
    _write(entries, path)
    return e


def record(which: str, result: str, temperature_c: float | None = None, note: str = "",
           path: Path | None = None) -> Entry:
    """Set how a print went. `which`: an id, or 'last'."""
    if result not in RESULTS:
        raise ValueError(f"result must be one of {', '.join(RESULTS)}")
    path = path or log_path()
    entries = read(path)
    if not entries:
        raise ValueError("the print log is empty: copy a file to the USB stick, or 'gooslicer log add FILE.goo'")
    if which == "last":
        e = entries[-1]
    else:
        try:
            e = next(x for x in entries if x.id == int(which.lstrip("#")))
        except (ValueError, StopIteration):
            raise ValueError(f"no print #{which} in the log") from None
    e.result = result
    if temperature_c is not None:
        e.temperature_c = temperature_c
    if note:
        e.note = note
    _write(entries, path)
    return e


def summary(entries: list[Entry]) -> list[str]:
    """Per resin and layer height: which exposures worked, and a suggestion."""
    lines = []
    groups: dict[tuple[str, float | None], list[Entry]] = {}
    for e in entries:
        if e.result:
            groups.setdefault((e.resin, e.layer_height_mm), []).append(e)
    for (resin, lh), es in groups.items():
        good = sorted({e.exposure_s for e in es if e.result == "good" and e.exposure_s is not None})
        bad = sorted({e.exposure_s for e in es if e.result == "failed" and e.exposure_s is not None})
        part = sorted({e.exposure_s for e in es if e.result == "partial" and e.exposure_s is not None})
        temps = [e.temperature_c for e in es if e.temperature_c is not None]
        head = resin or "unknown resin"
        if lh and f"{lh:g}" not in head:
            head += f" @ {lh:g} mm"
        lines.append(f"{head}: {len(es)} print{'s' if len(es) != 1 else ''} recorded"
                     + (f", {min(temps):g}-{max(temps):g} °C" if temps else ""))
        fmt = lambda v: ", ".join(f"{x:g} s" for x in v)  # noqa: E731
        if good:
            lines.append(f"  worked:  {fmt(good)}")
        if part:
            lines.append(f"  partly:  {fmt(part)}")
        if bad:
            lines.append(f"  failed:  {fmt(bad)}")
        if good:
            mid = statistics.median(good)
            lines.append(f"  suggestion: exposure.normal_s = {mid:g}"
                         + (" (the middle of what worked)" if len(good) > 1 else ""))
            if bad and all(b < min(good) for b in bad):
                lines.append("  everything below what worked failed: under-exposure; stay at or above "
                             f"{min(good):g} s")
            elif bad and all(b > max(good) for b in bad):
                lines.append(f"  everything above {max(good):g} s failed: over-exposure (or the plate let go)")
        elif bad:
            lines.append("  nothing has worked yet: check the temperature (20-30 °C), levelling and "
                         "bottom exposure before changing the normal exposure")
    return lines
