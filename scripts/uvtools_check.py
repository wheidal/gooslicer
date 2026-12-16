"""Check gooslicer's print files with UVtools (an independent reader of .goo files).

For a set of test prints that use the newer features (supports with necks and
a label, hollow with a lattice, split pieces, anti-aliasing, the calibration
part, the feature test plate, and Elegoo's Rook if reference/ROOK.stl is there), this:

  1. slices each with gooslicer,
  2. compares the header as UVtools reads it with what gooslicer meant to write,
  3. compares every layer's settings (Z, exposure) and pixels, as UVtools
     extracts them, with gooslicer's own decoder,
  4. runs UVtools' issue detection next to gooslicer's checks.

Needs `uvtoolscmd` on the PATH. Writes a Markdown report.

    python scripts/uvtools_check.py [--out docs/UVTOOLS_CHECK.md] [--work DIR]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gooslicer.calibrate import calibration_part  # noqa: E402
from gooslicer.cli import main as gooslicer  # noqa: E402
from gooslicer.config import load_printer  # noqa: E402
from gooslicer.formats import goo  # noqa: E402
from gooslicer.testplate import test_plate  # noqa: E402


def models(work: Path) -> list[tuple[str, str, list[str]]]:
    """(name, model file, slice options) of each test print."""
    post = trimesh.creation.box([3, 3, 10]).apply_translation([0, 0, 5])
    arm = trimesh.creation.box([12, 3, 2]).apply_translation([5, 0, 11])
    trimesh.util.concatenate([post, arm]).export(work / "tee.stl")
    trimesh.creation.box([24, 24, 20]).export(work / "block.stl")
    trimesh.creation.box([200, 40, 10]).export(work / "long.stl")
    trimesh.creation.icosphere(subdivisions=4, radius=8).export(work / "ball.stl")
    calibration_part("2.5").export(work / "calibration.stl")
    test_plate(load_printer("mars5ultra"))[0].export(work / "test-plate.stl")
    cases = [
        ("supports, label, necks", "tee.stl", ["--supports"]),
        ("hollow with lattice", "block.stl", ["--hollow", "2", "--lattice", "6"]),
        ("split piece", "long.stl", ["--split"]),
        ("anti-aliasing x4", "ball.stl", ["--aa", "4"]),
        ("calibration part", "calibration.stl", []),
        ("feature test plate", "test-plate.stl", ["--no-repair"]),
    ]
    rook = ROOT / "reference" / "ROOK.stl"
    if rook.exists():
        shutil.copy(rook, work / "ROOK.stl")
        cases.append(("Elegoo's Rook on supports", "ROOK.stl", ["--supports"]))
    return cases


def uvtools(*args: str) -> str:
    out = subprocess.run(["uvtoolscmd", *args], capture_output=True, text=True, timeout=1800)
    if out.returncode != 0:
        raise RuntimeError(f"uvtoolscmd {' '.join(args)} failed:\n{out.stdout}\n{out.stderr}")
    return out.stdout


def header_props(text: str) -> dict[str, str]:
    line = next(ln for ln in text.splitlines() if ln.startswith("Header: "))
    return dict(re.findall(r"(\w+): ([^,]*)", line[len("Header: "):]))


def layers_ini(path: Path) -> list[dict[str, str]]:
    layers, cur = [], None
    for ln in path.read_text().splitlines():
        if ln.startswith("["):
            cur = {}
            layers.append(cur)
        elif ": " in ln and cur is not None:
            k, v = ln.split(": ", 1)
            cur[k] = v
    return layers


HEADER_KEYS = [  # (UVtools name, gooslicer header field)
    ("LayerCount", "total_layers"), ("ResolutionX", "x_resolution"), ("ResolutionY", "y_resolution"),
    ("MirrorX", "x_mirror"), ("LayerHeight", "layer_thickness_mm"), ("ExposureTime", "exposure_s"),
    ("BottomExposureTime", "bottom_exposure_s"), ("BottomLayerCount", "bottom_layers"),
    ("TransitionLayerCount", "transition_layers"), ("LiftHeight", "lift_distance_mm"),
    ("LiftSpeed", "lift_speed"), ("RetractSpeed", "retract_speed"), ("WaitTimeBeforeCure", "after_retract_s"),
    ("PrintTime", "printing_time_s"), ("Volume", "total_volume_mm3"), ("AntiAliasingLevel", "anti_aliasing_level"),
]


PIXEL_MM2 = 0.018 ** 2
SPECK_MM2 = 0.05  # about 150 pixels, 0.2 mm across


def same(a: str, b) -> bool:
    if isinstance(b, bool):
        return a.strip().lower() == str(b).lower()
    try:
        return abs(float(a) - float(b)) <= 1e-3 * max(1.0, abs(float(b)))
    except ValueError:
        return a.strip() == str(b).strip()


def check(name: str, model: str, opts: list[str], work: Path) -> dict:
    out_dir = work / re.sub(r"\W+", "_", name).strip("_")
    out_dir.mkdir()
    rep = out_dir / "report.json"
    code = gooslicer(["slice", str(work / model), "-o", str(out_dir), "--report", str(rep), *opts])
    report = json.loads(rep.read_text())["models"]
    files = sorted(out_dir.glob("*.goo"))
    if code not in (0,) or not files:
        return {"name": name, "error": f"gooslicer exit code {code}"}
    path = files[0]
    ours = next((r for r in report if r.get("output") == str(path)), report[0])
    header, layers, _ = goo.read_file(path)
    h = header.fields
    result = {"name": name, "file": path.name, "layers": len(layers), "problems": []}

    props = header_props(uvtools("print-properties", str(path)))
    for uv, mine in HEADER_KEYS:
        if not same(props.get(uv, "?"), h[mine]):
            result["problems"].append(f"header {uv}: UVtools reads {props.get(uv)!r}, we wrote {h[mine]!r}")

    ex = out_dir / "uvtools"
    uvtools("extract", str(path), str(ex))
    per_layer = layers_ini(ex / "Layers.ini")
    if len(per_layer) != len(layers):
        result["problems"].append(f"UVtools lists {len(per_layer)} layers, the file has {len(layers)}")
    w, hgt = h["x_resolution"], h["y_resolution"]
    differing = []
    for i, layer in enumerate(layers):
        d = layer.definition
        u = per_layer[i] if i < len(per_layer) else {}
        if not same(u.get("PositionZ", "nan"), d["position_z_mm"]) or not same(u.get("ExposureTime", "nan"),
                                                                                 d["exposure_s"]):
            result["problems"].append(f"layer {i}: UVtools reads z={u.get('PositionZ')} exposure="
                                      f"{u.get('ExposureTime')}, we wrote {d['position_z_mm']:g} / {d['exposure_s']:g}")
        theirs = np.asarray(Image.open(ex / f"layer{i:0{len(str(len(layers) - 1))}d}.png").convert("L"))
        if not np.array_equal(theirs, goo.decode_image(layer.data, w, hgt)):
            differing.append(i)
    result["pixels"] = "identical in every layer" if not differing else f"{len(differing)} layers differ"
    if differing:
        result["problems"].append(f"pixels differ in layers {differing[:10]}")

    text = uvtools("print-issues", str(path), "-i", "-r", "-s", "-t", "-e")
    found = re.findall(r"^(Island|ResinTrap|SuctionCup|TouchingBound|EmptyLayer), ([\d-]+)[^,]*, (\d+)px",
                       text, re.M)
    big = [(k, lyr, int(px) * PIXEL_MM2) for k, lyr, px in found if int(px) * PIXEL_MM2 >= SPECK_MM2]
    result["uvtools_issues"] = [f"{k} at layer {lyr}, {a:.2f} mm²" for k, lyr, a in big]
    result["uvtools_specks"] = len(found) - len(big)
    result["our_issues"] = [f"{i['kind']} at layer {i['layer']}, {i['area_mm2']:.2f} mm²" for i in ours["issues"]]
    shutil.rmtree(ex)
    return result


NOTE = """\
**About UVtools' islands.** UVtools calls a part of a layer an island when less than a
quarter of it rests on the layer below (tested: a 10 mm slab on a 4 mm post is an
"island", on a 5 mm post it isn't). So where a model starts on its support tips, which
touch far less than a quarter of it, UVtools reports an island that is really held by
the supports. gooslicer's checks only call a part an island when nothing at all holds
it; those UVtools islands are expected, as long as each one sits on support tips (the
layer the model starts at, above the raft and lift).

**About specks.** UVtools reports every enclosed pocket and every loose pixel, however
small; a pixel is 18 µm across. gooslicer's checks leave out pockets under 0.25 mm²,
which light bleed closes as it prints. The report counts UVtools' findings under
0.05 mm² (about 0.2 mm across) as specks rather than listing them."""


def write_report(results: list[dict], out: Path) -> None:
    from gooslicer import __version__
    version = subprocess.run(["uvtoolscmd", "--version"], capture_output=True, text=True).stdout.strip()
    lines = ["# gooslicer's print files, read by UVtools", "",
             f"Checked with UVtools {version} and gooslicer {__version__} by `scripts/uvtools_check.py`.",
             "Each print is sliced by gooslicer, then UVtools reads it: the header, every layer's settings",
             "and pixels (compared with gooslicer's own decoder), and its issue detection.", "",
             NOTE, ""]
    for r in results:
        lines.append(f"## {r['name']}")
        if "error" in r:
            lines += ["", f"**Error:** {r['error']}", ""]
            continue
        verdict = "no differences" if not r["problems"] else f"{len(r['problems'])} difference(s)"
        lines += ["", f"- {r['file']}, {r['layers']} layers: header and layer settings: {verdict}; "
                      f"pixels {r['pixels']}"]
        lines += [f"  - {p}" for p in r["problems"][:10]]
        lines.append(f"- gooslicer's checks: {', '.join(r['our_issues']) or 'nothing found'}")
        lines.append(f"- UVtools' issues: {', '.join(r['uvtools_issues'][:8]) or 'nothing found'}"
                     + (f" (and {len(r['uvtools_issues']) - 8} more)" if len(r["uvtools_issues"]) > 8 else "")
                     + (f"; and {r['uvtools_specks']} specks under {SPECK_MM2} mm²" if r["uvtools_specks"] else ""))
        lines.append("")
    out.write_text("\n".join(lines) + "\n")


def run() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "UVTOOLS_CHECK.md")
    ap.add_argument("--work", type=Path, help="keep the files here (default: a temporary folder)")
    ap.add_argument("--only", help="check only the prints whose name contains this")
    args = ap.parse_args()
    if not shutil.which("uvtoolscmd"):
        print("uvtoolscmd not found on the PATH", file=sys.stderr)
        return 1
    work = args.work or Path(tempfile.mkdtemp(prefix="uvtools_check_"))
    work.mkdir(parents=True, exist_ok=True)
    results = []
    for name, model, opts in models(work):
        if args.only and args.only not in name:
            continue
        print(f"== {name}", flush=True)
        results.append(check(name, model, opts, work))
        r = results[-1]
        print("   ", r.get("error") or (r["problems"] or "no differences"), "|", r.get("pixels", ""), flush=True)
    write_report(results, args.out)
    print(f"report: {args.out}")
    return 0 if all("error" not in r and not r["problems"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(run())
