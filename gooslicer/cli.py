"""Command-line interface."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from . import __version__
from .config import ProfileError, list_profiles, load_printer, load_resin
from .estimate import format_duration, layer_settings, print_time_s
from .export import encode_layer, header_fields, layer_definition
from .formats import goo
from .arrange import arrange
from .checks import Checker, Issue, analyze
from .compensate import bleed_layers, compensate, z_compensate
from .hollow import HollowError, hollow, inside_hole
from .mesh import MeshError, load_mesh, place, repair, transform
from .orient import auto_orient
from .pipeline import default_workers, in_order
from .preview import ContactSheet, contact_sheet_indices, parse_layer_spec, save_layer_png
from .render import render_thumbnail
from .slice import Slicer
from .supports import SupportSettings, generate as generate_supports, lift as lift_model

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

    s = sub.add_parser("slice", help="slice STL files into .goo print files")
    s.add_argument("models", nargs="+", type=Path, metavar="MODEL.stl")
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
    s.add_argument("--orient", action="store_true",
                   help="with --supports: turn the model to need fewer supports and smaller peel areas")
    s.add_argument("--no-raft", action="store_true", help="supports stand on the plate, without a raft")
    s.add_argument("--no-bracing", action="store_true", help="no diagonal braces between tall supports")
    s.add_argument("--branching", action="store_true",
                   help="nearby supports share a trunk (less resin, fewer marks on the plate)")
    s.add_argument("--no-repair", action="store_true", help="don't try to fix the mesh")
    s.add_argument("--no-checks", action="store_true",
                   help="skip the island / suction cup / resin trap checks (faster)")
    s.add_argument("--threads", type=int, default=default_workers(), metavar="N",
                   help=f"layers worked on at once (default {default_workers()})")
    s.add_argument("--report", type=Path, metavar="FILE.json", help="write a JSON report of the results")
    s.add_argument("--strict", action="store_true",
                   help="exit with code 2 if any check finds a problem")
    s.add_argument("--plate", action="store_true",
                   help="put all the models on one plate, in one .goo file (arranged automatically)")
    s.add_argument("--copies", type=int, default=1, metavar="N", help="print N copies of each model")
    s.add_argument("--spacing", type=float, default=3.0, metavar="MM",
                   help="gap between models on a shared plate (default 3)")
    s.add_argument("--preview", type=Path, metavar="DIR",
                   help="write a contact sheet (and --preview-layers PNGs) here")
    s.add_argument("--preview-layers", default="", metavar="SPEC",
                   help="full-size PNGs of these layers: e.g. 0,10,100-120 or every:50 or all")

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
    g = sub.add_parser("gui", help="open the goo slicer window")
    g.add_argument("models", nargs="*", type=Path, metavar="MODEL.stl")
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
    prepared: dict[Path, trimesh.Trimesh] = {}
    for path in dict.fromkeys(models):  # each file once, even with --copies
        mesh = load_mesh(path)
        if not args.no_repair:
            mesh, rep = repair(mesh)
            result.setdefault("repair", {})[str(path)] = {**rep.__dict__, "summary": rep.summary()}
        mesh = transform(mesh, args.scale, args.rotate)
        if args.orient:
            o = auto_orient(mesh, printer, args.support_angle)
            mesh = mesh.copy()
            mesh.apply_transform(o.rotation)
            result.setdefault("orientation", {})[str(path)] = o.summary()
        prepared[path] = mesh
    if len(models) == 1:
        mesh = place(prepared[models[0]], printer, args.move)
        if "repair" in result:
            result["repair"] = result["repair"][str(models[0])]
    else:
        parts, placements = arrange([prepared[m] for m in models], [m.name for m in models],
                                    printer, args.spacing)
        mesh = place(trimesh.util.concatenate(parts), printer)
        result["placements"] = [pl.to_dict() for pl in placements]
    lh = args.layer_height or resin.layer_height_mm
    lo_lh, hi_lh = printer.layer_height_range_mm
    if not lo_lh <= lh <= hi_lh:
        raise MeshError(f"layer height {lh} mm is outside the printer's range {lo_lh}-{hi_lh} mm")

    supports = sset = None
    if args.supports:
        sset = SupportSettings(overhang_deg=args.support_angle, spacing_mm=args.support_spacing,
                               lift_mm=args.lift, tip_diameter_mm=args.tip_diameter,
                               pillar_diameter_mm=args.support_diameter, raft=not args.no_raft,
                               bracing=not args.no_bracing, branching=args.branching)
        sset.check()
        mesh = lift_model(mesh, sset)
        if mesh.bounds[1][2] > printer.build_volume_mm[2]:
            raise MeshError(f"with a {args.lift} mm lift the model is {mesh.bounds[1][2]:.1f} mm tall; "
                            f"the printer can do {printer.build_volume_mm[2]} mm")

    hollowing = None
    if args.hollow:
        # On a lifted model, holes slope at most 35 degrees so they don't open up
        # the bottom, where the supports hold the model.
        hollowing = hollow(mesh, printer, args.hollow, args.drain_holes, args.drain_diameter, args.hollow_voxel,
                           max_slope_deg=35.0 if sset else 65.0)
        result["hollow"] = hollowing.summary() if hollowing else None

    if sset:
        avoid = inside_hole(hollowing.holes, sset.tip_diameter_mm) if hollowing and hollowing.holes else None
        supports = generate_supports(mesh, sset, avoid)
        result["supports"] = {**supports.summary(), "settings": sset.__dict__}

    model_only = mesh
    if supports and supports.mesh is not None:
        mesh = trimesh.util.concatenate([mesh, supports.mesh])
    slicer = Slicer(mesh, printer, lh, antialias=args.anti_alias)
    n = slicer.num_layers
    full_png = set(parse_layer_spec(args.preview_layers, n)) if preview_dir and args.preview_layers else set()
    sheet = sheet_idx = None
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)
        (x0, y0, _), (x1, y1, _) = mesh.bounds
        sheet = ContactSheet(printer, (x0, y0, x1, y1))
        sheet_idx = set(contact_sheet_indices(n))
    checker = None if args.no_checks else Checker(printer)

    writer = None if args.no_goo or out_path is None else goo.GooWriter(out_path)
    lit = 0.0
    empty_layers = 0
    areas: list[float] = []  # exposed area of each layer, mm^2
    px, py = printer.pixel_size_mm
    compensating = resin.xy_offset_mm != 0 or resin.elephant_foot_mm != 0
    bleed = bleed_layers(resin, lh)

    @functools.lru_cache(maxsize=4 * max(1, args.threads) + bleed + 8)
    def geometry(i: int):
        """Layer i of the model, hollowed (shared by neighbouring layers' work)."""
        layer = slicer.layer(i)
        return hollowing.apply(layer, printer) if hollowing else layer

    def work(i: int):
        """Everything for one layer (runs on a thread)."""
        layer = shape = geometry(i)
        if bleed:
            below = [geometry(j) if j >= 0 else None for j in range(i - 1, i - bleed - 1, -1)]
            layer = z_compensate(layer, below, geometry(i + 1) if i + 1 < n else None)
        if compensating:
            layer = compensate(layer, resin, printer)
        data = encode_layer(layer, printer) if writer else None
        # Checks look at the shape before compensation: compensation adjusts the
        # exposure so the print comes out as that shape.
        analysis = analyze(shape.mask) if checker else None
        return layer, shape, data, analysis

    with writer if writer else _NullContext():
        for layer, shape, data, analysis in in_order(n, work, max(1, args.threads)):
            lit += layer.lit_pixels
            areas.append(layer.lit_pixels * px * py)
            empty_layers += layer.pixel_count == 0
            if writer:
                z_top = (layer.index + 1) * lh
                settings = layer_settings(layer.index, resin, areas[-1])
                writer.add_encoded_layer(layer_definition(z_top, settings), data)
            if checker:
                checker.add(shape, analysis)
            if sheet is not None and layer.index in sheet_idx:
                sheet.add(layer)
            if layer.index in full_png:
                save_layer_png(layer, printer, preview_dir / f"layer_{layer.index:05d}.png")
            if layer.index % 25 == 0 or layer.index == n - 1:
                (getattr(args, "on_progress", None) or _progress)(layer.index + 1, n)
        if sys.stderr.isatty():
            print(file=sys.stderr)

        volume_mm3 = lit * px * py * lh
        seconds = print_time_s(n, resin, printer, areas)
        if writer:
            fields = header_fields(printer, resin, lh, n, seconds, volume_mm3, args.anti_alias)
            big = render_thumbnail(mesh, goo.BIG_PREVIEW)
            small = np.asarray(Image.fromarray(big).resize(goo.SMALL_PREVIEW, Image.Resampling.LANCZOS))
            writer.finish(fields, small, big)
    issues: list[Issue] = checker.finish() if checker else []

    size = mesh.bounds[1] - mesh.bounds[0]
    volume_ml = volume_mm3 / 1000
    warnings = []
    if not model_only.is_watertight:
        warnings.append("mesh is not watertight; filled with the nonzero rule, check the preview")
    if empty_layers:
        warnings.append(f"{empty_layers} empty layer(s)")
    peel = area_analysis(areas, resin.bottom_layers + resin.transition_layers)
    result.update({
        "output": str(writer.path) if writer else None,
        "size_mm": [_round(v) for v in size],
        "layers": n,
        "layer_height_mm": lh,
        "volume_ml": _round(volume_ml),
        "weight_g": _round(volume_ml * resin.density_g_ml),
        "cost": _round(volume_ml / 1000 * resin.price_per_liter, 2),
        "price_unit": resin.price_unit,
        "print_time_s": round(seconds),
        "layer_area": peel,
        "compensation": {"xy_mm": resin.xy_offset_mm, "elephant_foot_mm": resin.elephant_foot_mm,
                         "z_bleed_mm": resin.z_bleed_mm, "z_bleed_layers": bleed},
        "checked": checker is not None,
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
    print(f"  resin       {volume_ml:.2f} ml, {volume_ml * resin.density_g_ml:.1f} g")
    print(f"  print time  {format_duration(seconds)} (estimate)")
    if peel["largest_mm2"]:
        print(f"  layer area  largest {peel['largest_mm2']:.0f} mm² (layer {peel['largest_layer']}), "
              f"biggest increase +{peel['largest_increase_mm2']:.0f} mm² (layer {peel['largest_increase_layer']})")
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
            details.append(f"{supports.rafts} raft{'s' if supports.rafts > 1 else ''}")
        if details:
            print(f"              {', '.join(details)}")
    if args.hollow:
        if hollowing:
            print(f"  hollowed    {hollowing.cavities} cavit{'y' if hollowing.cavities == 1 else 'ies'}, "
                  f"{hollowing.cavity_volume_mm3 / 1000:.2f} ml of resin saved, {args.hollow} mm walls")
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
    repairs = result.get("repair", {})
    for label, r in ([(None, repairs)] if "summary" in repairs else list(repairs.items())):
        if r["summary"] != "nothing to fix":
            print(f"  repaired    {(Path(label).name + ': ') if label else ''}{r['summary']}")
    for w in warnings:
        print(f"  warning     {w}")
    _print_issues(issues)
    if sheet is not None:
        sheet.save(preview_dir / "contact_sheet.png")
        print(f"  preview     {preview_dir}")
    if writer:
        print(f"  wrote       {writer.path}")
    print(f"  took        {time.perf_counter() - t0:.1f} s")
    return result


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


def _print_issues(issues: list[Issue], limit: int = 5) -> None:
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


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return None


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

    if args.plate:
        stem = args.models[0].stem if len(set(args.models)) == 1 else f"{args.models[0].stem}_plate"
        jobs = [(stem, [m for m in args.models for _ in range(args.copies)])]
    else:
        jobs = [(m.stem, [m] * args.copies) for m in args.models]

    results = []
    for stem, models in jobs:
        preview_dir = args.preview
        if preview_dir and len(jobs) > 1:
            preview_dir = preview_dir / stem
        name = str(models[0]) if len(models) == 1 else stem
        out_path = None if args.no_goo else output_path(stem, args, len(jobs))
        try:
            results.append(slice_job(name, models, out_path, args, printer, resin, preview_dir))
        except (MeshError, HollowError, ValueError, goo.GooError, OSError) as e:
            key = "model" if len(models) == 1 else "plate"
            results.append({key: name, "error": str(e)})
            print(f"error: {name}: {e}", file=sys.stderr)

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

    if any("error" in r for r in results):
        return 1
    if args.strict and any(r.get("issues") for r in results):
        return 2
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from . import calibrate as cal

    resin = load_resin(args.resin, args.set)
    if args.square or args.base is not None or args.bar is not None:
        r = cal.compute(args.square, args.base, args.bar, resin.layer_height_mm)
        for note in r.notes:
            print(note)
        lines = []
        if r.xy_mm is not None:
            lines.append(f"xy_mm = {r.xy_mm}")
        if r.elephant_foot_mm is not None:
            lines.append(f"elephant_foot_mm = {r.elephant_foot_mm}")
        if r.bleed_mm is not None:
            lines.append(f"z_bleed_mm = {max(r.bleed_mm, 0.0)}")
        if lines:
            print("\nAdd to the resin profile:\n\n[compensation]\n" + "\n".join(lines))
        return 0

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
                "--set", "compensation.z_bleed_mm=0"]
        code = max(code, cmd_slice(build_parser().parse_args(argv)))
    (out / "README.txt").write_text(cal.INSTRUCTIONS)
    print(f"\n{len(exposures)} calibration prints in {out}/ ({', '.join(f'{e:.1f} s' for e in exposures)}).")
    print(f"What to do with them: {out / 'README.txt'}")
    return code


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
        if args.command == "calibrate":
            return cmd_calibrate(args)
        if args.command == "gui":
            from .gui import run
            return run([str(m) for m in args.models])
        return cmd_slice(args)
    except (ProfileError, goo.GooError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
