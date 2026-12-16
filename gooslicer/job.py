"""One print job: preparing the models (load, repair, turn, arrange, lift,
hollow, support) and slicing them into layers, a print file and checks.

The command line and the window both use these; they only differ in how they
show the results.
"""

from __future__ import annotations

import argparse
import functools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from .arrange import arrange
from .checks import Checker, Issue, analyze
from .compensate import bleed_layers, compensate, z_compensate
from .estimate import layer_settings, print_time_s
from .export import encode_layer, header_fields, layer_definition
from .formats import goo
from .hollow import Hollowing, hollow, inside_hole
from .mesh import MeshError, load_mesh, place, repair, transform
from .orient import auto_orient
from .pipeline import in_order
from .preview import ContactSheet, contact_sheet_indices, parse_layer_spec, save_layer_png
from .render import render_thumbnail
from .slice import Slicer
from .supports import (SupportResult, SupportSettings, generate as generate_supports, island_points,
                       lift as lift_model)

# Settings that decide where the model ends up; support edits are only valid
# for the same values.
FRAME_KEYS = ("printer", "scale", "rotate", "move", "orient", "support_angle", "lift", "copies",
              "plate", "spacing", "no_repair")


def frame_of(models: list[Path], args: argparse.Namespace) -> dict:
    frame = {k: getattr(args, k, None) for k in FRAME_KEYS}
    frame = {k: list(v) if isinstance(v, tuple) else v for k, v in frame.items()}
    frame["models"] = [str(Path(m).resolve()) for m in models]
    return frame


@dataclass
class SupportEdits:
    """Support points added or removed by hand, in the prepared model's coordinates."""
    added: list[list[float]] = field(default_factory=list)
    removed: list[list[float]] = field(default_factory=list)
    frame: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"added": self.added, "removed": self.removed, "frame": self.frame},
                                   indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "SupportEdits":
        try:
            d = json.loads(Path(path).read_text())
            return cls([list(map(float, p)) for p in d.get("added", [])],
                       [list(map(float, p)) for p in d.get("removed", [])], d.get("frame", {}))
        except (OSError, ValueError, TypeError) as e:
            raise MeshError(f"{path}: can't read support edits ({e})") from e


@dataclass
class Prepared:
    mesh: trimesh.Trimesh  # the model(s), placed (and lifted, with supports)
    layer_height: float
    supports: SupportResult | None = None
    support_settings: SupportSettings | None = None
    hollowing: Hollowing | None = None
    result: dict = field(default_factory=dict)  # report entries so far
    edits: SupportEdits | None = None
    island_supports: list = field(default_factory=list)  # points added for islands the checks found

    def add_island_supports(self, islands: list[Issue]) -> int:
        """Regenerate the supports with extra points under these islands.
        Returns how many points were added (0: nothing to do)."""
        if self.supports is None or not islands:
            return 0
        new = island_points(self.mesh, islands, self.layer_height)
        if not new:
            return 0
        before = self.supports.on_plate + self.supports.on_model
        self.island_supports += new
        self.supports = self._generate()
        self.result["supports"] = {**self.supports.summary(), "settings": self.support_settings.__dict__,
                                   "for_islands": len(self.island_supports)}
        return self.supports.on_plate + self.supports.on_model - before

    def _generate(self) -> SupportResult:
        h, sset, e = self.hollowing, self.support_settings, self.edits
        avoid = inside_hole(h.holes, sset.tip_diameter_mm) if h and h.holes else None
        return generate_supports(self.mesh, sset, avoid, added=(list(e.added) if e else []) + self.island_supports,
                                 removed=e.removed if e else ())

    def combined(self) -> trimesh.Trimesh:
        if self.supports and self.supports.mesh is not None:
            return trimesh.util.concatenate([self.mesh, self.supports.mesh])
        return self.mesh


def default_label(models: list[Path], resin) -> str:
    """Name, exposure and date: enough to tell test prints apart."""
    import datetime
    names = list(dict.fromkeys(Path(m).stem for m in models))
    name = names[0] if len(names) == 1 else f"{names[0]}+{len(names) - 1}"
    return f"{name[:14]} {resin.exposure_s:g}s {datetime.date.today():%m-%d}"


def support_settings(args: argparse.Namespace) -> SupportSettings:
    s = SupportSettings(overhang_deg=args.support_angle, spacing_mm=args.support_spacing,
                        lift_mm=args.lift, tip_diameter_mm=args.tip_diameter,
                        pillar_diameter_mm=args.support_diameter, raft=not args.no_raft,
                        bracing=not args.no_bracing, branching=args.branching,
                        neck_ratio=getattr(args, "neck", 0.75))
    s.check()
    return s


def prepare(models: list[Path], args: argparse.Namespace, printer, resin,
            edits: SupportEdits | None = None, result: dict | None = None) -> Prepared:
    """Everything before slicing. `result` collects report entries."""
    result = {} if result is None else result
    prepared: dict[Path, trimesh.Trimesh] = {}
    for path in dict.fromkeys(models):  # each file once, even with --copies
        mesh = load_mesh(path)
        if not args.no_repair:
            mesh, rep = repair(mesh)
            result.setdefault("repair", {})[str(path)] = {**rep.__dict__, "summary": rep.summary()}
        mesh = transform(mesh, args.scale, args.rotate)
        if getattr(args, "remesh", None) is not None:
            from .remesh import choose_pitch, describe, remesh
            pitch = choose_pitch(mesh, args.remesh or None)
            rebuilt = remesh(mesh, printer, pitch)
            result.setdefault("remesh", {})[str(path)] = describe(mesh, rebuilt, pitch)
            mesh = rebuilt
        if resin.shrink_xy_percent or resin.shrink_z_percent:  # make up for curing shrinkage
            sxy, sz = 1 / (1 - resin.shrink_xy_percent / 100), 1 / (1 - resin.shrink_z_percent / 100)
            mesh = mesh.copy()
            mesh.apply_transform(np.diag([sxy, sxy, sz, 1.0]))
        # Too big however it's turned: say so now, before working on it.
        longest, reach = float(mesh.extents.max()), float(np.linalg.norm(printer.build_volume_mm))
        if longest > reach:
            e = mesh.extents
            raise MeshError(f"{path}: model is {e[0]:.1f} x {e[1]:.1f} x {e[2]:.1f} mm, too big for the "
                            f"printer in any direction (check the file's units; try --scale)")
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
    if getattr(args, "lattice", None) and not args.hollow:
        raise MeshError("--lattice goes with --hollow (it fills the cavity)")
    if not lo_lh <= lh <= hi_lh:
        raise MeshError(f"layer height {lh} mm is outside the printer's range {lo_lh}-{hi_lh} mm")

    sset = None
    if args.supports:
        sset = support_settings(args)
        sset.plate_xy_mm = tuple(printer.build_volume_mm[:2])
        if not getattr(args, "no_label", False):
            sset.label = getattr(args, "label", None) or default_label(models, resin)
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
        lattice = getattr(args, "lattice", None)
        if hollowing and lattice:
            strut = getattr(args, "lattice_strut", 1.0)
            if not 0.3 <= strut <= lattice / 3:
                raise MeshError("lattice struts must be at least 0.3 mm and at most a third of the cell")
            hollowing.lattice_cell_mm, hollowing.lattice_strut_mm = float(lattice), float(strut)
        result["hollow"] = hollowing.summary() if hollowing else None

    job = Prepared(mesh, lh, None, sset, hollowing, result, edits)
    if sset:
        job.supports = job._generate()
        result["supports"] = {**job.supports.summary(), "settings": sset.__dict__}
    return job


@dataclass
class Sliced:
    layers: int
    volume_mm3: float
    print_time_s: float
    areas: list[float]
    empty_layers: int
    issues: list[Issue]
    output: Path | None


def _no_progress(done: int, total: int) -> None:
    pass


def slice_prepared(job: Prepared, args: argparse.Namespace, printer, resin, out_path: Path | None,
                   preview_dir: Path | None, progress=_no_progress) -> Sliced:
    """Slice a prepared job: write the print file, previews and checks."""
    mesh, lh, hollowing = job.combined(), job.layer_height, job.hollowing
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
                progress(layer.index + 1, n)

        volume_mm3 = lit * px * py * lh
        seconds = print_time_s(n, resin, printer, areas)
        if writer:
            fields = header_fields(printer, resin, lh, n, seconds, volume_mm3, args.anti_alias)
            big = render_thumbnail(mesh, goo.BIG_PREVIEW)
            small = np.asarray(Image.fromarray(big).resize(goo.SMALL_PREVIEW, Image.Resampling.LANCZOS))
            writer.finish(fields, small, big)
    issues: list[Issue] = checker.finish() if checker else []
    if sheet is not None:
        sheet.save(preview_dir / "contact_sheet.png")
    return Sliced(n, volume_mm3, seconds, areas, empty_layers, issues, writer.path if writer else None)


def layer_shapes(job: Prepared, args: argparse.Namespace, printer, indices) -> dict[int, object]:
    """Some layers' shapes again (as the checks saw them), for pictures of issues."""
    slicer = Slicer(job.combined(), printer, job.layer_height, antialias=args.anti_alias)
    out = {}
    for i in sorted(set(indices)):
        if 0 <= i < slicer.num_layers:
            layer = slicer.layer(i)
            out[i] = job.hollowing.apply(layer, printer) if job.hollowing else layer
    return out


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return None
