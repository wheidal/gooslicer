"""Command-line interface."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import __version__
from .checks import Issue
from .compensate import bleed_layers
from .config import ProfileError, list_profiles, load_printer, load_resin
from .estimate import format_duration
from .formats import goo
from .hollow import HollowError
from .job import SupportEdits, frame_of, prepare, slice_prepared
from .mesh import MeshError
from .pipeline import default_workers
from .preview import parse_layer_spec
from .supports import SupportSettings

DEFAULT_PRINTER = "mars5ultra"
DEFAULT_RESIN = "elegoo-standard-grey-0.05"


def _floats(text: str, n: tuple[int, ...], what: str) -> tuple[float, ...]:
    try:
        vals = tuple(float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{what}: expected numbers separated by commas")
    if len(vals) not in n:
        raise argparse.ArgumentTypeError(f"{what}: expected {' or '.join(map(str, n))} values")
    return vals


def _scale(text: str) -> tuple[float, float, float]:
    v = _floats(text, (1, 3), "--scale")
    return (v[0],) * 3 if len(v) == 1 else v  # type: ignore[return-value]


def _drain_holes(text: str):
    if text in ("auto", "none"):
        return text
    try:
        return [_floats(part, (3,), "--drain-holes") for part in text.split(";") if part.strip()]
    except argparse.ArgumentTypeError:
        raise argparse.ArgumentTypeError("--drain-holes: use auto, none, or X,Y,Z;X,Y,Z") from None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gooslicer", description="Slicer for MSLA resin printers.")
    p.add_argument("--version", action="version", version=f"gooslicer {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # Options shared by `slice` and `watch`.
    s = argparse.ArgumentParser(add_help=False)
    s.add_argument("-o", "--output", type=Path, metavar="OUT",
                   help="output .goo file, or a folder (default: MODEL.goo in the current folder)")
    s.add_argument("--no-goo", action="store_true", help="don't write a .goo file (previews only)")
    s.add_argument("-p", "--printer", default=DEFAULT_PRINTER)
    s.add_argument("-r", "--resin", default=DEFAULT_RESIN)
    s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a resin setting, e.g. exposure.normal_s=2.4 (repeatable)")
    s.add_argument("--layer-height", type=float, metavar="MM")
    s.add_argument("--anti-alias", "--aa", type=int, choices=(1, 2, 4, 8), default=1, metavar="N",
                   help="anti-aliasing: N x N sub-pixels per pixel give gray edge pixels (1 = off, 2, 4, 8)")
    s.add_argument("--rotate", type=lambda t: _floats(t, (3,), "--rotate"), default=(0.0, 0.0, 0.0),
                   metavar="X,Y,Z", help="rotation in degrees, applied X then Y then Z")
    s.add_argument("--scale", type=_scale, default=(1.0, 1.0, 1.0), metavar="F|X,Y,Z")
    s.add_argument("--move", type=lambda t: _floats(t, (2,), "--move"), default=(0.0, 0.0),
                   metavar="X,Y", help="model center relative to plate center, mm (default: centered)")
    s.add_argument("--hollow", type=float, metavar="MM", help="hollow the model, leaving walls this thick")
    s.add_argument("--lattice", type=float, nargs="?", const=8.0, metavar="CELL_MM",
                   help="with --hollow: a light lattice inside the cavity, holding the walls and roof "
                        "(default cell 8 mm)")
    s.add_argument("--lattice-strut", type=float, default=1.0, metavar="MM",
                   help="lattice strut thickness (default 1.0)")
    s.add_argument("--drain-holes", type=_drain_holes, default="auto", metavar="auto|none|X,Y,Z;...",
                   help="drain holes when hollowing (default auto: two near the bottom of each cavity); "
                        "or points on the surface, in plate mm after placement")
    s.add_argument("--drain-diameter", type=float, default=3.0, metavar="MM")
    s.add_argument("--hollow-voxel", type=float, metavar="MM",
                   help="grid size for hollowing (default: automatic, 0.1-0.25 mm)")
    s.add_argument("--supports", action="store_true",
                   help="lift the model and add supports under overhangs and low points")
    s.add_argument("--lift", type=float, default=SupportSettings.lift_mm, metavar="MM",
                   help=f"height of the model above the plate with --supports (default {SupportSettings.lift_mm})")
    s.add_argument("--support-angle", type=float, default=SupportSettings.overhang_deg, metavar="DEG",
                   help=f"support surfaces flatter than this, from horizontal (default {SupportSettings.overhang_deg:g})")
    s.add_argument("--support-spacing", type=float, default=SupportSettings.spacing_mm, metavar="MM",
                   help=f"distance between supports (default {SupportSettings.spacing_mm:g})")
    s.add_argument("--tip-diameter", type=float, default=SupportSettings.tip_diameter_mm, metavar="MM",
                   help=f"where a support touches the model (default {SupportSettings.tip_diameter_mm:g})")
    s.add_argument("--support-diameter", type=float, default=SupportSettings.pillar_diameter_mm, metavar="MM",
                   help=f"pillar thickness (default {SupportSettings.pillar_diameter_mm:g})")
    s.add_argument("--neck", type=float, default=0.75, metavar="RATIO",
                   help="support tips narrow to this share of their width just under the model, "
                        "so they snap off there (1 = no neck; default 0.75)")
    s.add_argument("--orient", action="store_true",
                   help="with --supports: turn the model to need fewer supports and smaller peel areas")
    s.add_argument("--no-raft", action="store_true", help="supports stand on the plate, without a raft")
    s.add_argument("--no-bracing", action="store_true", help="no diagonal braces between tall supports")
    s.add_argument("--branching", action="store_true",
                   help="nearby supports share a trunk (less resin, fewer marks on the plate)")
    s.add_argument("--label", metavar="TEXT",
                   help="text raised on a tab at the raft's edge (default: name, exposure and date)")
    s.add_argument("--no-label", action="store_true", help="no label tab on the raft")
    s.add_argument("--keep-islands", action="store_true",
                   help="with --supports: only report islands the checks find, don't add supports under them")
    s.add_argument("--to-usb", action="store_true", help="copy each print file to the USB stick")
    s.add_argument("--usb-drive", metavar="MOUNT|LABEL", help="which USB drive, if several are plugged in")
    s.add_argument("--eject", action="store_true", help="with --to-usb: eject the stick afterwards")
    s.add_argument("--support-edits", type=Path, metavar="FILE.json",
                   help="support points added/removed by hand (saved by the window)")
    s.add_argument("--no-repair", action="store_true", help="don't try to fix the mesh")
    s.add_argument("--remesh", type=float, nargs="?", const=0.0, metavar="MM",
                   help="rebuild a broken mesh as a closed one on a voxel grid (default 0.1 mm; "
                        "loses smaller details)")
    s.add_argument("--no-checks", action="store_true",
                   help="skip the island / suction cup / resin trap checks (faster)")
    s.add_argument("--threads", type=int, default=default_workers(), metavar="N",
                   help=f"layers worked on at once (default {default_workers()})")
    s.add_argument("--report", type=Path, metavar="FILE.json", help="write a JSON report of the results")
    s.add_argument("--strict", action="store_true",
                   help="exit with code 2 if any check finds a problem")
    s.add_argument("--split", action="store_true",
                   help="cut models that are too big into pieces that fit, with pegs to line them up "
                        "(pieces are saved as STL files too)")
    s.add_argument("--plate", action="store_true",
                   help="put all the models on one plate, in one .goo file (arranged automatically)")
    s.add_argument("--copies", type=int, default=1, metavar="N", help="print N copies of each model")
    s.add_argument("--spacing", type=float, default=3.0, metavar="MM",
                   help="gap between models on a shared plate (default 3)")
    s.add_argument("--preview", type=Path, metavar="DIR",
                   help="write a contact sheet (and --preview-layers PNGs) here")
    s.add_argument("--preview-layers", default="", metavar="SPEC",
                   help="full-size PNGs of these layers: e.g. 0,10,100-120 or every:50 or all")

    sl = sub.add_parser("slice", parents=[s], help="slice model files (STL, 3MF, OBJ, ...) into .goo print files")
    sl.add_argument("models", nargs="+", type=Path, metavar="MODEL")
    w = sub.add_parser("watch", parents=[s],
                       help="slice every model saved into a folder, as it arrives",
                       description="Watches FOLDER and slices each model file saved there (and any "
                       "already there without an up-to-date print file). Print files go to FOLDER/sliced "
                       "unless -o names another folder. Stop with Ctrl+C.")
    w.add_argument("folder", type=Path)
    w.add_argument("--interval", type=float, default=2.0, metavar="S", help="seconds between checks (default 2)")
    w.add_argument("--once", action="store_true", help="slice what's there now, then stop")
    i = sub.add_parser("info", help="show what's in a .goo file")
    i.add_argument("file", type=Path, metavar="FILE.goo")
    i.add_argument("--check", action="store_true", help="decode every layer and verify checksums")
    i.add_argument("--export", type=Path, metavar="DIR",
                   help="save the thumbnails (and --layers PNGs) to this folder")
    i.add_argument("--layers", default="", metavar="SPEC", help="layers to export as PNG, e.g. 0,100,every:250")

    sub.add_parser("profiles", help="list printer and resin profiles")
    c = sub.add_parser("calibrate", help="make calibration prints, or turn their measurements into settings",
                       description="Without measurements: writes the calibration part at several exposure "
                       "times, ready to print. With --square/--base/--bar: computes compensation settings.")
    c.add_argument("-o", "--output", type=Path, default=Path("calibration"), metavar="DIR",
                   help="folder for the prints (default ./calibration)")
    c.add_argument("-p", "--printer", default="mars5ultra")
    c.add_argument("-r", "--resin", default="elegoo-standard-grey-0.05")
    c.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    c.add_argument("--exposures", type=lambda t: [float(v) for v in t.split(",")], metavar="S,S,...",
                   help="exposure times to print (default: five from -20%% to +30%% of the profile's)")
    c.add_argument("--aa", type=int, choices=(1, 2, 4, 8), default=1, dest="anti_alias")
    c.add_argument("--square", type=lambda t: tuple(float(v) for v in t.split(",")), metavar="X[,Y]",
                   help="measured size of the 10 mm square (mm)")
    c.add_argument("--base", type=float, metavar="MM", help="measured length of the 44 mm base at its bottom edge")
    c.add_argument("--bar", type=float, metavar="MM", help="measured thickness of the 1 mm bridge bar")
    c.add_argument("--test-plate", action="store_true",
                   help="make the feature test plate instead (peg fit, support necks, lattice struts, "
                        "text size), with the profile's exposure")
    c.add_argument("--base-top", type=float, metavar="MM",
                   help="measured length of the 44 mm base near its top edge (with --square: shrinkage)")
    c.add_argument("--height", type=float, metavar="MM",
                   help="measured height of the square's block above the plate (6 mm nominal)")
    u = sub.add_parser("usb", help="list USB drives, or copy print files to one")
    u.add_argument("files", nargs="*", type=Path, metavar="FILE.goo")
    u.add_argument("--usb-drive", metavar="MOUNT|LABEL", help="which drive, if several are plugged in")
    u.add_argument("--eject", action="store_true", help="eject the drive afterwards")
    lg = sub.add_parser("log", help="the print log: what was printed and how it came out",
                        description="Without a command: list the log and sum up which exposures worked. "
                        "Files copied to the USB stick are logged automatically.")
    lsub = lg.add_subparsers(dest="log_command")
    la = lsub.add_parser("add", help="log a print file by hand")
    la.add_argument("file", type=Path, metavar="FILE.goo")
    lr = lsub.add_parser("result", help="record how a print went")
    for p_ in (la, lr):
        p_.add_argument("--temp", type=float, metavar="°C", help="resin / room temperature")
        p_.add_argument("--note", default="", help="what you saw")
    la.add_argument("--result", choices=("good", "partial", "failed"))
    lr.add_argument("which", metavar="ID|last", help="the print's number from the log, or 'last'")
    lr.add_argument("result", choices=("good", "partial", "failed"))
    d = sub.add_parser("desktop", help="add goo slicer to the app menu and open model files with it")
    d.add_argument("--remove", action="store_true", help="take the launcher and icon out again")
    d.add_argument("--no-defaults", action="store_true",
                   help="don't make it the app that opens model files")
    pr = sub.add_parser("printer", help="the printer over the network: status, send, start, camera",
                        description="Talks to the printer over the network (Elegoo's SDCP). Set it up once "
                        "with `printer find`. Nothing starts or stops a print without asking first.")
    prs = pr.add_subparsers(dest="printer_command")
    pf = prs.add_parser("find", help="look for printers on the network and remember the one found")
    pf.add_argument("address", nargs="?", help="ask this address only")
    pu = prs.add_parser("use", help="remember the printer at this address")
    pu.add_argument("address")
    pst = prs.add_parser("status", help="what the printer is doing (the default)")
    pst.add_argument("--watch", action="store_true", help="keep showing it until Ctrl+C")
    pst.add_argument("--details", action="store_true",
                     help="everything the printer reports: hardware checks, release film wear, "
                          "temperatures, storage, camera, the last print")
    pfl = prs.add_parser("files", help="the print files in the printer's memory")
    pfl.add_argument("--usb", action="store_true", help="the USB stick's files instead")
    psd = prs.add_parser("send", help="send print files to the printer's memory")
    psd.add_argument("files", nargs="+", type=Path, metavar="FILE.goo")
    psd.add_argument("--start", action="store_true", help="then start printing the (last) file")
    pss = prs.add_parser("start", help="start printing a file in the printer's memory")
    pss.add_argument("name", metavar="NAME.goo")
    for p_ in (psd, pss):
        p_.add_argument("--yes", action="store_true", help="don't ask before starting")
    prs.add_parser("pause", help="pause the print")
    prs.add_parser("resume", help="carry on after a pause")
    pso = prs.add_parser("stop", help="stop the print (it can't be resumed)")
    pso.add_argument("--yes", action="store_true", help="don't ask first")
    pdl = prs.add_parser("delete", help="delete files from the printer's memory")
    pdl.add_argument("names", nargs="+", metavar="NAME.goo")
    pcm = prs.add_parser("camera", help="turn the camera on and show its address")
    pcm.add_argument("--snapshot", type=Path, metavar="FILE.jpg", help="save one picture from it")
    for p_ in (pst, pfl, psd, pss, pso, pdl, pcm):
        p_.add_argument("--printer-ip", metavar="ADDRESS", help="this printer instead of the remembered one")
    for name in ("pause", "resume"):
        prs.choices[name].add_argument("--printer-ip", metavar="ADDRESS",
                                       help="this printer instead of the remembered one")
    g = sub.add_parser("gui", help="open the goo slicer window")
    g.add_argument("models", nargs="*", type=Path, metavar="MODEL.stl")
    g.add_argument("--light", action="store_true", help="the light theme instead of the dark one")
    return p


def cmd_profiles() -> int:
    for kind in ("printers", "resins"):
        print(f"{kind}:")
        for name, path in list_profiles(kind).items():
            print(f"  {name:24} {path}")
    return 0


def _progress(done: int, total: int) -> None:
    if sys.stderr.isatty():
        print(f"\r  slicing layer {done}/{total}", end="", file=sys.stderr, flush=True)


def output_path(stem: str, args: argparse.Namespace, jobs: int) -> Path:
    out = args.output
    if out is None:
        return Path.cwd() / f"{stem}.goo"
    if out.suffix.lower() == ".goo" and jobs == 1:
        return out
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{stem}.goo"


def _round(v: float, n: int = 3) -> float:
    return round(float(v), n)


def slice_job(name: str, models: list[Path], out_path: Path | None, args: argparse.Namespace,
              printer, resin, preview_dir: Path | None) -> dict:
    """Slice one print: a single model, or several arranged on one plate.
    Prints a summary; returns the job's report entry."""
    t0 = time.perf_counter()
    result: dict = {"model": name} if len(models) == 1 else {"plate": name, "models": [str(m) for m in models]}
    edits = SupportEdits.load(args.support_edits) if getattr(args, "support_edits", None) else None
    if edits and edits.frame:
        frame = frame_of(models, args)
        if edits.frame.get("models") != frame["models"]:
            edits = None  # made for another of the print files in this run
        elif edits.frame != frame:
            raise MeshError(f"{args.support_edits}: the support edits were made with other settings "
                            "(scale, rotation, orientation, lift or plate layout changed)")
    job = prepare(models, args, printer, resin, edits, result)
    mesh, model_only, lh = job.combined(), job.mesh, job.layer_height
    supports, sset, hollowing = job.supports, job.support_settings, job.hollowing
    progress = getattr(args, "on_progress", None) or _progress
    done = slice_prepared(job, args, printer, resin, out_path, preview_dir, progress)
    # Islands the automatic supports missed: support them and slice again (twice at most).
    island_rounds = []
    if job.supports and not args.no_checks and not args.keep_islands:
        for _ in range(2):
            islands = [i for i in done.issues if i.kind == "island"]
            added = job.add_island_supports(islands)
            if not added:
                break
            island_rounds.append((len(islands), added))
            if sys.stderr.isatty():
                print(f"\r{len(islands)} island(s) found: added {added} support(s), slicing again", file=sys.stderr)
            done = slice_prepared(job, args, printer, resin, out_path, preview_dir, progress)
    if sys.stderr.isatty():
        print(file=sys.stderr)
    mesh, supports = job.combined(), job.supports
    n, volume_mm3, seconds, areas = done.layers, done.volume_mm3, done.print_time_s, done.areas
    empty_layers, issues = done.empty_layers, done.issues
    bleed = bleed_layers(resin, lh)
    compensating = resin.xy_offset_mm != 0 or resin.elephant_foot_mm != 0
    sheet = preview_dir is not None
    writer_path = done.output

    size = mesh.bounds[1] - mesh.bounds[0]
    volume_ml = volume_mm3 / 1000
    resin_use = resin_breakdown(volume_ml, job, resin)
    warnings = []
    if not model_only.is_watertight and not getattr(args, "composite", False):
        warnings.append("mesh is not watertight; filled with the nonzero rule, check the preview "
                        "(--remesh rebuilds it closed)")
    if empty_layers:
        warnings.append(f"{empty_layers} empty layer(s)")
    peel = area_analysis(areas, resin.bottom_layers + resin.transition_layers)
    if peel["largest_increase_mm2"] >= LARGE_AREA_JUMP_MM2:
        warnings.append(f"layer {peel['largest_increase_layer']} adds {peel['largest_increase_mm2']:.0f} mm² at once: "
                        "a large flat area peels hard"
                        + ("; turning the model (--orient, or a 20-45° tilt) spreads it over many layers"
                           if not args.orient else ""))
    result.update({
        "output": str(writer_path) if writer_path else None,
        "size_mm": [_round(v) for v in size],
        "layers": n,
        "layer_height_mm": lh,
        "volume_ml": _round(volume_ml),
        "weight_g": _round(volume_ml * resin.density_g_ml),
        "resin": resin_use,
        "print_time_s": round(seconds),
        "layer_area": peel,
        "layer_areas_mm2": [round(float(a), 1) for a in areas],
        "compensation": {"xy_mm": resin.xy_offset_mm, "elephant_foot_mm": resin.elephant_foot_mm,
                         "shrink_xy_percent": resin.shrink_xy_percent, "shrink_z_percent": resin.shrink_z_percent,
                         "z_bleed_mm": resin.z_bleed_mm, "z_bleed_layers": bleed},
        "checked": not args.no_checks,
        "issues": [{k: (_round(v) if isinstance(v, float) else v) for k, v in i.to_dict().items()} for i in issues],
        "warnings": warnings,
    })

    print(f"{name}:")
    if "placements" in result:
        print(f"  plate       {len(models)} models")
        for pl in result["placements"]:
            turned = f", turned {pl['rotation_deg']}°" if pl["rotation_deg"] else ""
            print(f"                {pl['model']} at x={pl['x_mm']:.1f} y={pl['y_mm']:.1f} mm{turned}")
    print(f"  size        {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} mm")
    print(f"  layers      {n} @ {lh} mm")
    print(f"  resin       {volume_ml:.2f} ml, {volume_ml * resin.density_g_ml:.1f} g"
          + (f" ({_percent(resin_use['bottle_percent'])} of a {resin.bottle_g:g} g bottle)"
             if "bottle_percent" in resin_use else ""))
    if "model_ml" in resin_use:
        print(f"              model {resin_use['model_ml']:.2f} ml, supports and raft {resin_use['supports_ml']:.2f} ml")
    print(f"  print time  {format_duration(seconds)} (estimate)")
    if peel["largest_mm2"]:
        print(f"  layer area  largest {peel['largest_mm2']:.0f} mm² (layer {peel['largest_layer']}), "
              f"biggest increase +{peel['largest_increase_mm2']:.0f} mm² (layer {peel['largest_increase_layer']})")
    if resin.shrink_xy_percent or resin.shrink_z_percent:
        print(f"  shrinkage   scaled up for {resin.shrink_xy_percent:g} % across, "
              f"{resin.shrink_z_percent:g} % in height")
    if compensating or bleed:
        print(f"  compensated XY {resin.xy_offset_mm:+.3f} mm, elephant foot {resin.elephant_foot_mm:.3f} mm, "
              f"light bleed {resin.z_bleed_mm:.3f} mm ({bleed} layer{'s' if bleed != 1 else ''})")
    if supports:
        extra = f", {supports.skipped} point(s) too close above the model to support" if supports.skipped else ""
        print(f"  supports    {supports.on_plate} on the {'raft' if sset.raft else 'plate'}, "
              f"{supports.on_model} on the model (model lifted {args.lift} mm){extra}")
        details = []
        if supports.trunks:
            details.append(f"{supports.branched} on {supports.trunks} shared trunks")
        if supports.braces:
            details.append(f"{supports.braces} braces")
        if supports.rafts:
            details.append(f"{supports.rafts} raft{'s' if supports.rafts > 1 else ''}"
                           + (f", labelled \"{sset.label}\"" if supports.labelled else ""))
        if details:
            print(f"              {', '.join(details)}")
        if island_rounds:
            print(f"              {sum(a for _, a in island_rounds)} added under islands the checks found "
                  f"({island_rounds[0][0]} island{'s' if island_rounds[0][0] != 1 else ''}), then sliced again")
    if args.hollow:
        if hollowing:
            lattice = (f", lattice inside ({hollowing.lattice_cell_mm:g} mm cells, "
                       f"{hollowing.lattice_strut_mm:g} mm struts)" if hollowing.lattice_cell_mm else "")
            print(f"  hollowed    {hollowing.cavities} cavit{'y' if hollowing.cavities == 1 else 'ies'}, "
                  f"{hollowing.cavity_volume_mm3 / 1000:.2f} ml cavity, {args.hollow} mm walls{lattice}")
            for hole in hollowing.holes:
                print(f"  drain hole  {hole.describe()}")
            if not hollowing.holes:
                print("  warning     no drain holes: the cavity will trap liquid resin")
        else:
            print(f"  hollowed    no: nothing is thicker than 2 x {args.hollow} mm walls")
    for label, o in result.get("orientation", {}).items():
        a, b = o["original"], o["chosen"]
        who = f"{Path(label).name}: " if len(result["orientation"]) > 1 else ""
        if o["changed"]:
            print(f"  oriented    {who}overhangs {a['overhang_mm2']:.0f} -> {b['overhang_mm2']:.0f} mm², "
                  f"largest layer {a['peel_mm2']:.0f} -> {b['peel_mm2']:.0f} mm², "
                  f"height {a['height_mm']:.1f} -> {b['height_mm']:.1f} mm")
        else:
            print(f"  oriented    {who}kept as it is (no orientation was clearly better)")
        if o.get("note"):
            print(f"              {o['note']}")
    for label, text in result.get("remesh", {}).items():
        print(f"  remeshed    {(Path(label).name + ': ') if len(result['remesh']) > 1 else ''}{text}")
    repairs = result.get("repair", {})
    for label, r in ([(None, repairs)] if "summary" in repairs else list(repairs.items())):
        if r["summary"] != "nothing to fix":
            print(f"  repaired    {(Path(label).name + ': ') if label else ''}{r['summary']}")
    for w in warnings:
        print(f"  warning     {w}")
    _print_issues(issues, supports=job.supports is not None)
    if sheet and issues:
        pictures = save_issue_pictures(job, args, printer, issues, preview_dir / "issues")
        result["issue_pictures"] = [str(p) for p in pictures]
    if sheet:
        print(f"  preview     {preview_dir}" + (f" (close-ups of problems in {preview_dir / 'issues'})"
                                                  if issues else ""))
    if writer_path:
        print(f"  wrote       {writer_path}")
    print(f"  took        {time.perf_counter() - t0:.1f} s")
    return result


def _percent(p: float) -> str:
    return "under 0.1 %" if p < 0.1 else f"{p:.1f} %"


# A layer that adds this much area over the one below gets a warning (peel force).
LARGE_AREA_JUMP_MM2 = 600.0


def resin_breakdown(volume_ml: float, job, resin) -> dict:
    """How the print's resin divides up. The total comes from the exposed pixels;
    the model's share from its mesh volume (less any hollowed cavity), so the
    supports' share is the difference (overlaps between the two count once)."""
    out: dict = {"total_ml": _round(volume_ml), "weight_g": _round(volume_ml * resin.density_g_ml)}
    if resin.bottle_g:
        out["bottle_percent"] = _round(100 * volume_ml * resin.density_g_ml / resin.bottle_g, 2)
    if job.supports and job.supports.mesh is not None and job.mesh.is_watertight:
        model = job.mesh.volume / 1000
        if job.hollowing:
            model -= job.hollowing.cavity_volume_mm3 / 1000
        model = min(max(model, 0.0), volume_ml)
        out["model_ml"], out["supports_ml"] = _round(model), _round(volume_ml - model)
    return out


def area_analysis(areas: list[float], skip: int) -> dict:
    """Largest layer and largest layer-to-layer increase (after the first `skip` layers).

    Peel force grows with the area that has to come off the film; a sudden jump
    in area is where a print is most likely to fail or shift.
    """
    a = np.asarray(areas, dtype=float)
    if len(a) == 0 or a.max() == 0:
        return {"largest_mm2": 0.0, "largest_layer": None, "largest_increase_mm2": 0.0,
                "largest_increase_layer": None}
    big = int(a.argmax())
    inc = np.diff(a)
    inc[: max(0, skip - 1)] = 0  # bottom and transition layers grow by design
    j = int(inc.argmax()) if len(inc) else 0
    return {"largest_mm2": _round(a[big], 1), "largest_layer": big,
            "largest_increase_mm2": _round(max(inc[j], 0.0) if len(inc) else 0.0, 1),
            "largest_increase_layer": j + 1 if len(inc) else None}


def save_issue_pictures(job, args, printer, issues: list[Issue], folder: Path, limit: int = 12) -> list[Path]:
    """A close-up of the layer where each of the biggest problems starts."""
    from .issues import picture
    from .job import layer_shapes
    chosen = sorted(issues, key=lambda i: -i.area_mm2)[:limit]
    at = {id(i): i.layer if i.peak_layer is None else i.peak_layer for i in chosen}
    shapes = layer_shapes(job, args, printer, [*at.values()] + [v - 1 for v in at.values()])
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    paths = []
    for n, issue in enumerate(sorted(chosen, key=lambda i: i.layer), 1):
        img = picture(issue, shapes[at[id(issue)]], shapes.get(at[id(issue)] - 1), printer)
        p = folder / f"{n:02d}_{issue.kind}_layer{issue.layer}.png"
        Image.fromarray(img).save(p)
        paths.append(p)
    return paths


def _print_issues(issues: list[Issue], limit: int = 5, supports: bool = False) -> None:
    from .issues import advice
    for kind in ("resin_trap", "suction_cup", "island"):
        found = [i for i in issues if i.kind == kind]
        if not found:
            continue
        name = kind.replace("_", " ") + ("s" if len(found) != 1 else "")
        print(f"  check       {len(found)} {name}:")
        for i in sorted(found, key=lambda i: -i.area_mm2)[:limit]:
            print(f"                {i.describe()}")
        if len(found) > limit:
            print(f"                ... and {len(found) - limit} more (see --report)")
        print(f"                fix: {advice(found[0], supports)}")


def plan_jobs(args: argparse.Namespace) -> list[tuple[str, list[Path]]]:
    """(name, models) of each print file: one per model, or one plate for all."""
    if args.plate:
        stem = args.models[0].stem if len(set(args.models)) == 1 else f"{args.models[0].stem}_plate"
        return [(stem, [m for m in args.models for _ in range(args.copies)])]
    return [(m.stem, [m] * args.copies) for m in args.models]


def split_jobs(jobs, args: argparse.Namespace, printer) -> list:
    """--split: models too big for the printer become their pieces (saved as STL
    files), sliced on one plate if they fit together, else one print file each."""
    import copy

    from .arrange import arrange
    from .mesh import load_mesh, repair, transform
    from .split import needs_split, split

    folder = args.output if args.output and args.output.suffix.lower() != ".goo" else Path.cwd()
    z_reserved = args.lift + 1.0 if args.supports else 0.0
    out = []
    for stem, models, job_args in jobs:
        if len(set(models)) != 1:  # a plate of several models: split each by itself first
            out.append((stem, models, job_args))
            continue
        path = models[0]
        try:
            mesh = load_mesh(path)
            if not args.no_repair:
                mesh, _ = repair(mesh)
            mesh = transform(mesh, args.scale, args.rotate)
            if not needs_split(mesh, printer, z_reserved):
                out.append((stem, models, job_args))
                continue
            res = split(mesh, printer, z_reserved)
        except MeshError as e:
            print(f"error: {e}", file=sys.stderr)
            out.append((stem, models, job_args))  # sliced as it is: it fails with the size message
            continue
        parts_dir = folder / f"{stem}_parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for i, piece in enumerate(res.pieces, 1):
            f = parts_dir / f"{stem}_part{i}.stl"
            piece.export(f)
            files.append(f)
        print(f"{path}: split into {len(files)} pieces in {parts_dir}"
              + (" (turned 90° to need fewer)" if res.turned else ""))
        for c in res.cuts:
            print(f"  {c.describe()}")
        # The pieces are saved already scaled and turned.
        piece_args = copy.copy(job_args)
        piece_args.scale, piece_args.rotate = (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)
        copies = models.count(path)
        try:
            if args.orient:
                raise MeshError("oriented one by one")  # turning changes the footprints: slice each alone
            arrange([p for p in res.pieces for _ in range(copies)], [f.name for f in files for _ in range(copies)],
                    printer, args.spacing)
            out.append((f"{stem}_parts", [f for f in files for _ in range(copies)], piece_args))
            print(f"  all pieces fit on one plate: {stem}_parts.goo")
        except MeshError:
            out += [(f.stem, [f] * copies, piece_args) for f in files]
            print(f"  one print file per piece ({', '.join(f.stem + '.goo' for f in files)})")
    return out


def cmd_slice(args: argparse.Namespace) -> int:
    printer = load_printer(args.printer)
    resin = load_resin(args.resin, args.set)
    if resin.placeholder:
        print(f"warning: resin profile {resin.key!r} is a placeholder; its settings are not "
              "verified for any resin", file=sys.stderr)
    if args.copies < 1:
        raise ProfileError("--copies must be at least 1")
    if args.orient and not args.supports:
        raise ProfileError("--orient needs --supports (it tilts models, which then can't stand on the plate)")
    if args.orient and args.rotate != (0.0, 0.0, 0.0):
        raise ProfileError("use either --orient or --rotate, not both")
    if (args.plate or args.copies > 1) and args.move != (0.0, 0.0):
        raise ProfileError("--move can't be used with --plate or --copies (models are arranged automatically)")

    jobs = [(stem, models, args) for stem, models in plan_jobs(args)]
    if args.split:
        jobs = split_jobs(jobs, args, printer)

    results = []
    for stem, models, args in jobs:
        preview_dir = args.preview
        if preview_dir and len(jobs) > 1:
            preview_dir = preview_dir / stem
        name = str(models[0]) if len(models) == 1 else stem
        out_path = None if args.no_goo else output_path(stem, args, len(jobs))
        try:
            results.append(slice_job(name, models, out_path, args, printer, resin, preview_dir))
            if getattr(args, "on_result", None):
                args.on_result(results[-1])
        except (MeshError, HollowError, ValueError, goo.GooError, OSError) as e:
            key = "model" if len(models) == 1 else "plate"
            results.append({key: name, "error": str(e)})
            named = any(str(e).startswith(str(m)) for m in models)  # the message names the file already
            print(f"error: {e}" if named else f"error: {name}: {e}", file=sys.stderr)

    if args.report:
        profile_hash = hashlib.sha256(json.dumps(
            {"printer": printer.key, "resin": resin.data}, sort_keys=True, default=str).encode()).hexdigest()
        report = {
            "gooslicer": __version__,
            "printer": printer.key,
            "resin": resin.key,
            "overrides": args.set,
            "profile_sha256": profile_hash,
            "models": results,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")

    if args.to_usb:
        written = [Path(r["output"]) for r in results if r.get("output")]
        if written and send_to_usb(written, args.usb_drive, args.eject):
            return 1
    if any("error" in r for r in results):
        return 1
    if args.strict and any(r.get("issues") for r in results):
        return 2
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from . import calibrate as cal

    resin = load_resin(args.resin, args.set)
    if args.square or any(v is not None for v in (args.base, args.bar, args.base_top, args.height)):
        r = cal.compute(args.square, args.base, args.bar, resin.layer_height_mm, args.base_top, args.height)
        for note in r.notes:
            print(note)
        lines = []
        if r.xy_mm is not None:
            lines.append(f"xy_mm = {r.xy_mm}")
        if r.elephant_foot_mm is not None:
            lines.append(f"elephant_foot_mm = {r.elephant_foot_mm}")
        if r.bleed_mm is not None:
            lines.append(f"z_bleed_mm = {max(r.bleed_mm, 0.0)}")
        if r.shrink_xy_percent is not None:
            lines.append(f"shrink_xy_percent = {r.shrink_xy_percent}")
        if r.shrink_z_percent is not None:
            lines.append(f"shrink_z_percent = {r.shrink_z_percent}")
        if lines:
            print("\nAdd to the resin profile:\n\n[compensation]\n" + "\n".join(lines))
        return 0

    if args.test_plate:
        from .testplate import README, test_plate
        printer = load_printer(args.printer)
        out = args.output
        out.mkdir(parents=True, exist_ok=True)
        plate, placements = test_plate(printer)
        stl = out / "test-plate.stl"
        plate.export(stl)
        argv = ["slice", str(stl), "-p", args.printer, "-r", args.resin, "-o", str(out / "test-plate.goo"),
                "--aa", str(args.anti_alias), "--no-repair", *[a for kv in args.set for a in ("--set", kv)]]
        plate_args = build_parser().parse_args(argv)
        plate_args.composite = True  # overlapping parts on purpose: no "not watertight" warning
        code = cmd_slice(plate_args)
        (out / "README-test-plate.txt").write_text(README)
        print(f"\nThe test plate: {out / 'test-plate.goo'} ({', '.join(p.name for p in placements)}).")
        print(f"What to look at: {out / 'README-test-plate.txt'}")
        return code

    exposures = args.exposures or cal.exposure_series(resin.exposure_s)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    code = 0
    for e in exposures:
        stl = out / f"calibration-{e:.1f}s.stl"
        cal.calibration_part(f"{e:.1f}").export(stl)
        argv = ["slice", str(stl), "-p", args.printer, "-r", args.resin, "-o", str(out),
                "--aa", str(args.anti_alias), *[a for kv in args.set for a in ("--set", kv)],
                "--set", f"exposure.normal_s={e}",
                "--set", "compensation.xy_mm=0", "--set", "compensation.elephant_foot_mm=0",
                "--set", "compensation.z_bleed_mm=0", "--set", "compensation.shrink_xy_percent=0",
                "--set", "compensation.shrink_z_percent=0"]
        code = max(code, cmd_slice(build_parser().parse_args(argv)))
    (out / "README.txt").write_text(cal.INSTRUCTIONS)
    print(f"\n{len(exposures)} calibration prints in {out}/ ({', '.join(f'{e:.1f} s' for e in exposures)}).")
    print(f"What to do with them: {out / 'README.txt'}")
    return code


def cmd_log(args: argparse.Namespace) -> int:
    from . import printlog
    try:
        if args.log_command == "add":
            e = printlog.add(args.file, result=args.result, temperature_c=args.temp, note=args.note)
            print(e.describe())
            return 0
        if args.log_command == "result":
            e = printlog.record(args.which, args.result, args.temp, args.note)
            print(e.describe())
            return 0
    except (ValueError, OSError, goo.GooError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    entries = printlog.read()
    if not entries:
        print(f"no prints logged yet ({printlog.log_path()}); files copied with 'gooslicer usb' "
              "or --to-usb are logged")
        return 0
    for e in entries[-30:]:
        print(e.describe())
    lines = printlog.summary(entries)
    if lines:
        print()
        print("\n".join(lines))
    return 0


def send_to_usb(files: list[Path], where: str | None, eject_after: bool) -> int:
    from . import usb

    try:
        drive = usb.choose_drive(where)
        for f in files:
            dest = usb.copy_to(f, drive)
            print(f"copied      {f.name} -> {dest}")
            try:
                from . import printlog
                e = printlog.add(f)
                print(f"logged      print #{e.id}; afterwards: gooslicer log result {e.id} good|partial|failed")
            except Exception as err:  # the log is a convenience: never fail the copy over it
                print(f"warning     not logged ({err})", file=sys.stderr)
        if eject_after:
            usb.eject(drive)
            print(f"ejected     {drive.label or drive.device}: you can pull it out")
    except usb.UsbError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def confirm(question: str, yes: bool) -> bool:
    """Ask on the terminal; without one, only --yes says yes."""
    if yes:
        return True
    if not sys.stdin.isatty():
        print(f"{question} Not asked (no terminal): add --yes.", file=sys.stderr)
        return False
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


START_QUESTION = ("Start printing {name} now? Check first: the plate is fitted and tightened, the vat "
                  "has enough resin, the lid is on.")


def cmd_printer(args: argparse.Namespace) -> int:
    from . import printer as pr

    what = args.printer_command or "status"
    try:
        if what == "find":
            found = pr.discover(args.address or "255.255.255.255")
            for f in found:
                print(f"found       {f.describe()}")
            if not found:
                print("no printer answered: is it on, and on the same network?", file=sys.stderr)
                return 1
            if len(found) > 1:
                print("several printers: remember one with `gooslicer printer use ADDRESS`")
                return 0
            print(f"remembered  in {pr.remember(found[0])}")
            return 0
        if what == "use":
            found = pr.discover(args.address)
            if not found:
                print(f"error: no printer answers at {args.address}", file=sys.stderr)
                return 1
            print(f"found       {found[0].describe()}\nremembered  in {pr.remember(found[0])}")
            return 0
        with pr.connect_remembered(getattr(args, "printer_ip", None)) as p:
            if what == "status" and getattr(args, "details", False):
                from .printer_info import details, format_details
                st = p.status()
                attributes = p.attributes()
                files = p.files()
                usb = p.files("/usb/") if attributes.get("UsbDiskStatus") else None
                try:
                    last = p.last_print()
                except pr.PrinterError:
                    last = None
                print(format_details(details(st.raw, attributes, files, usb, last)))
                if not args.watch:
                    return 0
                time.sleep(5)
            if what == "status":
                while True:
                    st = p.status()
                    temp = f", UV light {st.uv_temp_c:.0f} °C" if st.uv_temp_c is not None else ""
                    print(f"{time.strftime('%H:%M:%S')}  {st.describe()}{temp}", flush=True)
                    if not args.watch:
                        return 0
                    time.sleep(5)
            if what == "files":
                for f in p.files("/usb/" if args.usb else "/local/"):
                    name = f.get("name", "?").replace("//", "/")
                    print(name + ("/" if f.get("type") == 0 else ""))
                return 0
            if what == "send":
                missing = [f for f in args.files if not f.is_file()]
                if missing:
                    print(f"error: not found: {', '.join(map(str, missing))}", file=sys.stderr)
                    return 1
                name = None
                for f in args.files:
                    def progress(done, total, f=f):
                        print(f"\rsending     {f.name}: {100 * done // max(total, 1)} %", end="", flush=True)
                    name = p.upload(f, progress)
                    print(f"\rsent        {f.name} to the printer's memory      ")
                    try:
                        from . import printlog
                        e = printlog.add(f)
                        print(f"logged      print #{e.id}; afterwards: gooslicer log result {e.id} good|partial|failed")
                    except Exception as err:  # the log is a convenience
                        print(f"warning     not logged ({err})", file=sys.stderr)
                if args.start and name:
                    if not confirm(START_QUESTION.format(name=name), args.yes):
                        print(f"not started; later: gooslicer printer start {name}")
                        return 0
                    p.start(name)
                    print(f"started     {name}")
                return 0
            if what == "start":
                if not confirm(START_QUESTION.format(name=args.name), args.yes):
                    return 0
                p.start(args.name)
                print(f"started     {args.name}")
                return 0
            if what == "pause":
                p.pause()
                print("pausing")
                return 0
            if what == "resume":
                p.resume()
                print("resuming")
                return 0
            if what == "stop":
                st = p.status()
                if not st.busy:
                    print("the printer isn't printing")
                    return 0
                if not confirm(f"Stop {st.filename}? A stopped print can't be resumed.", args.yes):
                    return 0
                p.stop()
                print("stopping")
                return 0
            if what == "delete":
                p.delete(args.names)
                print(f"deleted     {', '.join(args.names)}")
                return 0
            if what == "camera":
                url = p.camera_url()
                player = "a video player such as VLC" if url.startswith("rtsp") else "a browser"
                print(f"camera      {url}  (open it in {player})")
                if args.snapshot:
                    from .camera import snapshot
                    snapshot(url, args.snapshot)
                    print(f"saved       {args.snapshot}")
                return 0
    except pr.PrinterError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_usb(args: argparse.Namespace) -> int:
    from . import usb

    if not args.files:
        try:
            drives = usb.find_drives()
        except usb.UsbError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        for d in drives:
            print(d.describe())
        if not drives:
            print("no USB drives found")
        return 0
    missing = [f for f in args.files if not f.is_file()]
    if missing:
        print(f"error: not found: {', '.join(map(str, missing))}", file=sys.stderr)
        return 1
    return send_to_usb(args.files, args.usb_drive, args.eject)


def cmd_watch(args: argparse.Namespace) -> int:
    from .mesh import FORMATS

    folder = args.folder
    if not folder.is_dir():
        raise ProfileError(f"{folder}: not a folder")
    if args.output is not None and args.output.suffix.lower() == ".goo":
        raise ProfileError("-o must be a folder when watching")
    out = args.output or folder / "sliced"
    out.mkdir(parents=True, exist_ok=True)
    load_resin(args.resin, args.set)  # stop now on a bad profile, not on the first file
    load_printer(args.printer)
    print(f"watching {folder} -> {out} (Ctrl+C to stop)")

    def signature(p: Path):
        st = p.stat()
        return st.st_mtime_ns, st.st_size

    done: dict[Path, tuple] = {}
    seen: dict[Path, tuple] = {}
    code = 0
    first = True
    while True:
        models = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in FORMATS)
        for m in models:
            try:
                sig = signature(m)
            except OSError:
                continue  # removed meanwhile
            target = out / f"{m.stem}.goo"
            if first and target.exists() and target.stat().st_mtime_ns >= sig[0]:
                done[m] = sig  # sliced earlier and unchanged
            if done.get(m) == sig:
                continue
            # Slice once the file has stopped changing (not while it's still being saved).
            if not (first and args.once) and seen.get(m) != sig:
                seen[m] = sig
                continue
            job = argparse.Namespace(**vars(args))
            job.models, job.output, job.preview, job.report = [m], out, None, None
            code = max(code, cmd_slice(job))
            done[m] = sig
        first = False
        if args.once:
            return code
        time.sleep(args.interval)


def cmd_info(args: argparse.Namespace) -> int:
    with open(args.file, "rb") as f:
        header = goo.read_header(f)
        h = header.fields
        print(f"{args.file}:")
        for key in ("software_info", "printer_name", "profile_name", "file_time"):
            print(f"  {key:22} {h[key]}")
        print(f"  {'resolution':22} {h['x_resolution']} x {h['y_resolution']} (mirror x={h['x_mirror']}, y={h['y_mirror']})")
        print(f"  {'layers':22} {h['total_layers']} @ {h['layer_thickness_mm']:.4g} mm")
        print(f"  {'exposure':22} {h['exposure_s']:.4g} s, bottom {h['bottom_exposure_s']:.4g} s x {h['bottom_layers']} layers, "
              f"{h['transition_layers']} transition")
        print(f"  {'lift / retract':22} {h['lift_distance_mm']:.4g} mm @ {h['lift_speed']:.4g} / "
              f"{h['retract_distance_mm']:.4g} mm @ {h['retract_speed']:.4g} mm/min")
        print(f"  {'print time':22} {format_duration(h['printing_time_s'])}")
        print(f"  {'resin':22} {h['total_volume_mm3'] / 1000:.2f} ml, {h['total_weight_g']:.1f} g")

        want = set(parse_layer_spec(args.layers, h["total_layers"])) if args.layers else set()
        if args.export:
            args.export.mkdir(parents=True, exist_ok=True)
            Image.fromarray(header.small_preview).save(args.export / "thumbnail_small.png")
            Image.fromarray(header.big_preview).save(args.export / "thumbnail_big.png")
        if args.check or want:
            W, H = h["x_resolution"], h["y_resolution"]
            lit = 0
            for layer in goo.iter_layers(f, header):
                if args.check or layer.index in want:
                    img = goo.decode_image(layer.data, W, H)
                    lit += int(np.count_nonzero(img))
                    if layer.index in want and args.export:
                        Image.fromarray(img).save(args.export / f"layer_{layer.index:05d}.png", optimize=True)
            ending = f.read()
            if args.check:
                if ending != goo.ENDING:
                    raise goo.GooError("file doesn't end with the GOO ending bytes")
                print(f"  {'check':22} ok: all layers decode, checksums match, {lit} lit pixels")
        if args.export:
            print(f"  {'exported to':22} {args.export}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "profiles":
            return cmd_profiles()
        if args.command == "info":
            return cmd_info(args)
        if args.command == "watch":
            return cmd_watch(args)
        if args.command == "usb":
            return cmd_usb(args)
        if args.command == "calibrate":
            return cmd_calibrate(args)
        if args.command == "log":
            return cmd_log(args)
        if args.command == "printer":
            return cmd_printer(args)
        if args.command == "desktop":
            from .desktop import install, remove
            for line in (remove() if args.remove else install(not args.no_defaults)):
                print(line)
            return 0
        if args.command == "gui":
            from .gui import run
            return run([str(m) for m in args.models], theme="light" if args.light else "dark")
        return cmd_slice(args)
    except (ProfileError, goo.GooError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
