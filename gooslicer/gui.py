"""A small desktop window for gooslicer (Tkinter).

The window builds the same command line the CLI takes (options_to_argv), so
both check options the same way, and runs it on a background thread. Its
output goes to the log pane. After slicing, or with "Open .goo...", the layer
viewer shows any layer of the file.
"""

from __future__ import annotations

import contextlib
import io
import queue
import shlex
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import list_profiles, load_printer
from .formats import goo

DEFAULT_PRINTER = "mars5ultra"
DEFAULT_RESIN = "elegoo-standard-grey-0.05"


@dataclass
class Options:
    """Everything the window lets you set. Blank strings mean "use the default"."""
    models: list[str] = field(default_factory=list)
    printer: str = DEFAULT_PRINTER
    resin: str = DEFAULT_RESIN
    layer_height: str = ""
    anti_alias: int = 1
    copies: int = 1
    plate: bool = False
    hollow: bool = False
    wall: str = "2"
    supports: bool = False
    lift: str = "5"
    support_angle: str = "45"
    support_spacing: str = "3"
    orient: bool = False
    raft: bool = True
    bracing: bool = True
    branching: bool = False
    xy_mm: str = ""  # compensation; blank = the resin profile's
    elephant_foot_mm: str = ""
    z_bleed_mm: str = ""
    overrides: str = ""  # KEY=VALUE KEY=VALUE ...
    output_dir: str = ""
    checks: bool = True
    split: bool = False
    remesh: bool = False


def calibrate_argv(o: Options) -> list[str]:
    """The `gooslicer calibrate ...` arguments: prints go to <output>/calibration."""
    out = Path(o.output_dir.strip() or ".") / "calibration"
    argv = ["calibrate", "-o", str(out), "-p", o.printer, "-r", o.resin]
    for kv in shlex.split(o.overrides.replace(",", " ")):
        argv += ["--set", kv]
    return argv


def options_to_argv(o: Options) -> list[str]:
    """The `gooslicer slice ...` arguments for these options (without the program name)."""
    if not o.models:
        raise ValueError("add a model first")
    argv = ["slice", *o.models, "-p", o.printer, "-r", o.resin]
    if o.layer_height.strip():
        argv += ["--layer-height", o.layer_height.strip()]
    if o.anti_alias != 1:
        argv += ["--aa", str(o.anti_alias)]
    if o.copies != 1:
        argv += ["--copies", str(o.copies)]
    if o.plate and (len(o.models) > 1 or o.copies > 1):
        argv.append("--plate")
    if o.hollow:
        argv += ["--hollow", o.wall.strip() or "2"]
    if o.supports:
        argv += ["--supports", "--lift", o.lift.strip() or "5",
                 "--support-angle", o.support_angle.strip() or "45",
                 "--support-spacing", o.support_spacing.strip() or "3"]
        if o.orient:
            argv.append("--orient")
        if not o.raft:
            argv.append("--no-raft")
        if not o.bracing:
            argv.append("--no-bracing")
        if o.branching:
            argv.append("--branching")
    for key, value in (("xy_mm", o.xy_mm), ("elephant_foot_mm", o.elephant_foot_mm), ("z_bleed_mm", o.z_bleed_mm)):
        if value.strip():
            argv += ["--set", f"compensation.{key}={value.strip()}"]
    for kv in shlex.split(o.overrides.replace(",", " ")):
        argv += ["--set", kv]
    if o.output_dir.strip():
        argv += ["-o", o.output_dir.strip()]
    if not o.checks:
        argv.append("--no-checks")
    if o.split:
        argv.append("--split")
    if o.remesh:
        argv.append("--remesh")
    return argv


class LayerFile:
    """A .goo file opened for viewing: layers are decoded only when shown."""

    def __init__(self, path: Path):
        self.path = path
        self.header, self.layers, _ = goo.read_file(path)
        h = self.header.fields
        self.width, self.height = h["x_resolution"], h["y_resolution"]

    def __len__(self) -> int:
        return len(self.layers)

    def image(self, i: int) -> np.ndarray:
        return goo.decode_image(self.layers[i].data, self.width, self.height)

    def describe(self, i: int) -> str:
        d = self.layers[i].definition
        return f"layer {i + 1} / {len(self)}   z = {d['position_z_mm']:.2f} mm   exposure {d['exposure_s']:g} s"

    def bounds(self) -> tuple[int, int, int, int] | None:
        """Row/column bounding box of all lit pixels, from a few sample layers."""
        boxes = []
        for i in np.unique(np.linspace(0, len(self) - 1, min(len(self), 24)).astype(int)):
            rows, cols = np.nonzero(self.image(i)[::8, ::8])
            if len(rows):
                boxes.append((rows.min() * 8, rows.max() * 8 + 8, cols.min() * 8, cols.max() * 8 + 8))
        if not boxes:
            return None
        b = np.array(boxes)
        return int(b[:, 0].min()), int(b[:, 1].max()), int(b[:, 2].min()), int(b[:, 3].max())


def fit_image(img: np.ndarray, box_w: int, box_h: int, crop=None, mirror_x: bool = False) -> np.ndarray:
    """Scale an LCD image down to fit a box (area-averaged, so thin features stay visible)."""
    if crop:
        r0, r1, c0, c1 = crop
        pad = 40
        img = img[max(0, r0 - pad):r1 + pad, max(0, c0 - pad):c1 + pad]
    if mirror_x:
        img = img[:, ::-1]
    h, w = img.shape
    scale = min(box_w / w, box_h / h, 1.0)
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def fit_point(row: float, col: float, shape: tuple[int, int], box_w: int, box_h: int,
              crop=None, mirror_x: bool = False) -> tuple[float, float]:
    """Where LCD pixel (row, col) lands in fit_image's result: (x, y)."""
    h, w = shape
    r_off = c_off = 0
    if crop:
        r0, r1, c0, c1 = crop
        pad = 40
        r_off, c_off = max(0, r0 - pad), max(0, c0 - pad)
        h, w = min(h, r1 + pad) - r_off, min(w, c1 + pad) - c_off
    r, c = row - r_off, col - c_off
    if mirror_x:
        c = w - 1 - c
    scale = min(box_w / w, box_h / h, 1.0)
    sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
    return (c + 0.5) * sw / w, (r + 0.5) * sh / h


class EditHistory:
    """Undo and redo for hand edits of supports: snapshots of the edit lists."""

    def __init__(self) -> None:
        self.undo_stack: list[tuple[list, list]] = []
        self.redo_stack: list[tuple[list, list]] = []

    @staticmethod
    def _snap(edits) -> tuple[list, list]:
        return [list(p) for p in edits.added], [list(p) for p in edits.removed]

    def record(self, edits) -> None:
        """Call before changing `edits`."""
        self.undo_stack.append(self._snap(edits))
        self.redo_stack.clear()

    def forget_last(self) -> None:
        """The change after the last record() was taken back (it couldn't be done)."""
        if self.undo_stack:
            self.undo_stack.pop()

    def undo(self, edits) -> bool:
        if not self.undo_stack:
            return False
        self.redo_stack.append(self._snap(edits))
        edits.added, edits.removed = self.undo_stack.pop()
        return True

    def redo(self, edits) -> bool:
        if not self.redo_stack:
            return False
        self.undo_stack.append(self._snap(edits))
        edits.added, edits.removed = self.redo_stack.pop()
        return True


def chart_points(areas, width: int, height: int, pad: int = 4) -> list[float]:
    """Polyline coordinates (x0, y0, x1, y1, ...) of layer area against layer number."""
    a = np.asarray(areas, float)
    if len(a) == 0:
        return []
    n = len(a)
    if n > width:  # one point per pixel column: the largest area in it (peaks matter)
        edges = np.linspace(0, n, width + 1).astype(int)
        a = np.maximum.reduceat(a, edges[:-1])
        n = len(a)
    top = max(float(a.max()), 1.0)
    xs = pad + np.arange(n) * (width - 2 * pad) / max(n - 1, 1)
    ys = height - pad - a / top * (height - 2 * pad)
    return np.column_stack([xs, ys]).ravel().tolist()


def jump_layers(areas, threshold: float) -> list[int]:
    """Layers whose area grows by at least `threshold` over the layer below."""
    a = np.asarray(areas, float)
    if len(a) < 2:
        return []
    return (np.flatnonzero(np.diff(a) >= threshold) + 1).tolist()


SANS = ("Ubuntu", "Cantarell", "Noto Sans", "DejaVu Sans", "Liberation Sans", "Nimbus Sans L", "Helvetica")
MONO = ("Ubuntu Mono", "Noto Sans Mono", "DejaVu Sans Mono", "Liberation Mono", "Nimbus Mono L", "Courier")
SMOOTH_FONT_HINT = (
    "note: this Python's Tk can't use your desktop's fonts (it was built without Xft), so text\n"
    "looks rough. Install goo slicer with the system's Python instead:\n"
    "  sudo apt install python3-tk\n"
    "  uv tool install --reinstall --python /usr/bin/python3 git+https://github.com/wheidal/gooslicer\n")


def smooth_fonts(root) -> bool:
    """Whether Tk sees the desktop's fonts (Xft); without it only old X bitmap fonts."""
    import tkinter.font as tkfont
    families = {f.lower() for f in tkfont.families(root)}
    return any(f.lower() in families for f in SANS[:5])


def match_screen_scaling(root) -> None:
    """Tk 8.6 sizes the window for the X server's 96 dpi while its fonts follow the
    desktop's Xft.dpi (192 on a doubled screen): fonts too big for the window. Use
    Xft.dpi for Tk's sizes too (Tk 9 already does)."""
    import subprocess
    if float(root.tk.call("info", "patchlevel")[:3]) >= 9:
        return
    try:
        out = subprocess.run(["xrdb", "-query"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return
    for line in out.splitlines():
        if line.startswith("Xft.dpi:"):
            try:
                dpi = float(line.split(":", 1)[1])
            except ValueError:
                return
            if 50 <= dpi <= 600:
                root.tk.call("tk", "scaling", dpi / 72)
            return


def _linux_fonts(root) -> None:
    """sv-ttk asks for Windows' Segoe UI in pixel sizes: tiny, in a fallback font,
    on a Linux screen with scaling. Use the desktop's font, in points."""
    import tkinter.font as tkfont
    families = {f.lower(): f for f in tkfont.families(root)}
    sans = next((families[f.lower()] for f in SANS if f.lower() in families), None)
    mono = next((families[f.lower()] for f in MONO if f.lower() in families), None)
    for name in root.tk.call("font", "names"):
        name = str(name)
        font = tkfont.nametofont(name, root=root)
        if name.startswith("SunValley"):
            size = font.cget("size")
            semibold = "Semibold" in font.cget("family")
            font.configure(family=sans or "TkDefaultFont", size=round(abs(size) * 0.75) if size < 0 else size,
                           weight="bold" if semibold else "normal")
        elif name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkCaptionFont") and sans:
            font.configure(family=sans, size=10)
        elif name == "TkFixedFont" and mono:
            font.configure(family=mono, size=10)


def apply_theme(root, theme: str) -> dict:
    """The Sun Valley theme (sv-ttk) for the ttk widgets, and matching colors for
    the plain Tk ones (lists, the log), which no ttk theme reaches. Returns those
    colors as widget options. Without sv-ttk, Tk's own look and colors."""
    try:
        import sv_ttk
    except ImportError:
        return {"list": {}, "text": {}}
    sv_ttk.set_theme(theme)
    _linux_fonts(root)
    dark = theme == "dark"
    bg, fg = ("#2b2b2b", "#e6e6e6") if dark else ("#ffffff", "#1c1c1c")
    sel = "#2f60d8" if dark else "#4a7cf0"
    common = {"background": bg, "foreground": fg, "highlightthickness": 0, "borderwidth": 1,
              "relief": "flat"}
    root.option_add("*TCombobox*Listbox.background", bg)  # the dropdowns' lists
    root.option_add("*TCombobox*Listbox.foreground", fg)
    return {"list": {**common, "selectbackground": sel, "selectforeground": "#ffffff"},
            "text": {**common, "insertbackground": fg, "selectbackground": sel}}


def run(models: list[str] | None = None, theme: str = "dark") -> int:
    import os
    import tkinter as tk
    from tkinter import ttk
    from PIL import Image, ImageTk

    from .cli import build_parser, cmd_calibrate, cmd_slice, plan_jobs
    from .config import load_resin
    from .hollow import inside_hole
    from .job import SupportEdits, frame_of, prepare
    from .mesh import FORMATS, load_mesh
    from .gpu_render import Renderer
    from .cli import START_QUESTION
    from .pickers import message, pick, question
    from .render import BASE_COLOR, SUPPORT_COLOR
    from .supports import generate as generate_supports

    root = tk.Tk()
    root.title("goo slicer")
    match_screen_scaling(root)
    colors = apply_theme(root, theme)
    # The 3D view is drawn by the graphics card when there is one (GOOSLICER_NO_GPU=1: never).
    renderer = Renderer(use_gpu=not os.environ.get("GOOSLICER_NO_GPU"))
    render = renderer.render
    # Size in points (scaled for HiDPI screens), at most 90% of the screen.
    pt = float(root.tk.call("tk", "scaling"))
    w = min(int(1000 * pt), int(root.winfo_screenwidth() * 0.9))
    h = min(int(700 * pt), int(root.winfo_screenheight() * 0.9))
    root.geometry(f"{w}x{h}")
    root.minsize(int(760 * pt * 0.75), int(560 * pt * 0.75))

    opts = Options(models=[str(Path(m).resolve()) for m in (models or [])])
    events: queue.Queue = queue.Queue()
    state: dict = {"file": None, "photo": None, "crop": None, "busy": False, "outputs": [],
                   # 3D view
                   "mode": "model", "parts": [], "frame": None, "yaw": 35.0, "pitch": 25.0, "zoom": 1.0,
                   "view": None, "offset": (0, 0), "drag": None, "pending": False,
                   # prepared job and hand edits of its supports
                   "job": None, "job_name": "", "edits": SupportEdits(), "history": EditHistory(),
                   "paint": None,  # shift-drag: points added so far in this stroke
                   # problems the checks found in the last slice, and the one picked
                   "issues": [], "issue_marker": None, "issue_supports": False}

    printers = list(list_profiles("printers")) or [DEFAULT_PRINTER]
    resins = list(list_profiles("resins")) or [DEFAULT_RESIN]

    # ---- layout ---------------------------------------------------------
    left = ttk.Frame(root, padding=8)
    left.pack(side="left", fill="y")
    right = ttk.Frame(root, padding=8)
    right.pack(side="left", fill="both", expand=True)

    def row(parent, label, widget_fn, **grid):
        f = ttk.Frame(parent)
        f.pack(fill="x", pady=2)
        ttk.Label(f, text=label, width=16).pack(side="left")
        w = widget_fn(f)
        w.pack(side="left", fill="x", expand=True)
        return w

    mbox = ttk.LabelFrame(left, text="Models", padding=6)
    mbox.pack(fill="x")
    model_list = tk.Listbox(mbox, height=4, width=36, selectmode="extended", **colors["list"])
    model_list.pack(fill="x")
    mbtn = ttk.Frame(mbox)
    mbtn.pack(fill="x", pady=(4, 0))

    v = {
        "printer": tk.StringVar(value=opts.printer if opts.printer in printers else printers[0]),
        "resin": tk.StringVar(value=opts.resin if opts.resin in resins else resins[0]),
        "layer_height": tk.StringVar(), "anti_alias": tk.StringVar(value="1"),
        "copies": tk.StringVar(value="1"), "plate": tk.BooleanVar(value=True),
        "hollow": tk.BooleanVar(), "wall": tk.StringVar(value="2"),
        "supports": tk.BooleanVar(), "lift": tk.StringVar(value="5"),
        "support_angle": tk.StringVar(value="45"), "support_spacing": tk.StringVar(value="3"),
        "overrides": tk.StringVar(), "output_dir": tk.StringVar(value=str(Path.cwd())),
        "checks": tk.BooleanVar(value=True), "layer": tk.IntVar(value=0), "zoom": tk.BooleanVar(value=True),
        "orient": tk.BooleanVar(), "raft": tk.BooleanVar(value=True), "bracing": tk.BooleanVar(value=True),
        "branching": tk.BooleanVar(), "split": tk.BooleanVar(), "remesh": tk.BooleanVar(),
        "xy_mm": tk.StringVar(), "elephant_foot_mm": tk.StringVar(), "z_bleed_mm": tk.StringVar(),
    }

    sbox = ttk.LabelFrame(left, text="Settings", padding=6)
    sbox.pack(fill="x", pady=(8, 0))
    row(sbox, "Printer", lambda f: ttk.Combobox(f, textvariable=v["printer"], values=printers, state="readonly"))
    resin_box = row(sbox, "Resin", lambda f: ttk.Combobox(f, textvariable=v["resin"], values=resins,
                                                         state="readonly", width=24))
    resin_edit_btn = ttk.Button(resin_box.master, text="Edit...", width=6)
    resin_edit_btn.pack(side="left", padx=(4, 0))
    row(sbox, "Layer height (mm)", lambda f: ttk.Entry(f, textvariable=v["layer_height"]))
    ttk.Label(sbox, text="blank = the resin profile's", foreground="gray").pack(anchor="e")
    row(sbox, "Anti-aliasing", lambda f: ttk.Combobox(f, textvariable=v["anti_alias"],
                                                     values=["1", "2", "4", "8"], state="readonly"))
    row(sbox, "Copies", lambda f: ttk.Spinbox(f, from_=1, to=50, textvariable=v["copies"]))
    ttk.Checkbutton(sbox, text="All models on one plate", variable=v["plate"]).pack(anchor="w")
    ttk.Checkbutton(sbox, text="Split models that are too big (with pegs)", variable=v["split"]).pack(anchor="w")
    ttk.Checkbutton(sbox, text="Rebuild broken meshes (slower, loses tiny details)",
                    variable=v["remesh"]).pack(anchor="w")
    row(sbox, "Resin overrides", lambda f: ttk.Entry(f, textvariable=v["overrides"]))
    ttk.Label(sbox, text="e.g. exposure.normal_s=2.4", foreground="gray").pack(anchor="e")

    hbox = ttk.LabelFrame(left, text="Hollowing and supports", padding=6)
    hbox.pack(fill="x", pady=(8, 0))
    hf = ttk.Frame(hbox)
    hf.pack(fill="x")
    ttk.Checkbutton(hf, text="Hollow, walls (mm)", variable=v["hollow"]).pack(side="left")
    ttk.Entry(hf, textvariable=v["wall"], width=6).pack(side="left", padx=4)
    ttk.Checkbutton(hbox, text="Supports", variable=v["supports"]).pack(anchor="w")
    sf = ttk.Frame(hbox)
    sf.pack(fill="x")
    for label, key in (("lift", "lift"), ("angle", "support_angle"), ("spacing", "support_spacing")):
        ttk.Label(sf, text=label).pack(side="left", padx=(8, 2))
        ttk.Entry(sf, textvariable=v[key], width=5).pack(side="left")
    sf2 = ttk.Frame(hbox)
    sf2.pack(fill="x")
    for label, key in (("Orient", "orient"), ("Raft", "raft"), ("Bracing", "bracing"), ("Branching", "branching")):
        ttk.Checkbutton(sf2, text=label, variable=v[key]).pack(side="left", padx=(8, 0))

    cbox = ttk.LabelFrame(left, text="Compensation (mm, blank = resin profile's)", padding=6)
    cbox.pack(fill="x", pady=(8, 0))
    cf = ttk.Frame(cbox)
    cf.pack(fill="x")
    for label, key in (("XY", "xy_mm"), ("elephant foot", "elephant_foot_mm"), ("light bleed", "z_bleed_mm")):
        ttk.Label(cf, text=label).pack(side="left", padx=(4, 2))
        ttk.Entry(cf, textvariable=v[key], width=6).pack(side="left")

    obox = ttk.LabelFrame(left, text="Output", padding=6)
    obox.pack(fill="x", pady=(8, 0))
    of = ttk.Frame(obox)
    of.pack(fill="x")
    ttk.Entry(of, textvariable=v["output_dir"]).pack(side="left", fill="x", expand=True)
    ttk.Checkbutton(obox, text="Check for islands, suction cups and resin traps",
                    variable=v["checks"]).pack(anchor="w")

    act = ttk.Frame(left)
    act.pack(fill="x", pady=(10, 0))
    slice_btn = ttk.Button(act, text="Slice")
    slice_btn.pack(side="left")
    cal_btn = ttk.Button(act, text="Calibration prints")
    cal_btn.pack(side="left", padx=(4, 0))
    howto_btn = ttk.Button(act, text="How did it go?")
    howto_btn.pack(side="left", padx=(4, 0))
    progress = ttk.Progressbar(act, mode="determinate", maximum=1.0)
    progress.pack(side="left", fill="x", expand=True, padx=8)
    pbar = ttk.Frame(left)
    pbar.pack(fill="x", pady=(8, 0))
    send_btn = ttk.Button(pbar, text="Send to printer")
    send_btn.pack(side="left", anchor="n")
    printer_var = tk.StringVar(value="")
    printer_label = ttk.Label(left, textvariable=printer_var, foreground="gray", justify="left")
    printer_label.pack(fill="x", pady=(4, 0))
    left.bind("<Configure>", lambda e: printer_label.configure(wraplength=max(100, e.width - 20)), add="+")


    title = ttk.Label(right, text="", font="TkHeadingFont")
    title.pack(fill="x")
    top = ttk.Frame(right)
    top.pack(fill="x", pady=(4, 0))
    view3d_btn = ttk.Button(top, text="3D preview")
    view3d_btn.pack(side="right", padx=(4, 0))
    clear_btn = ttk.Button(top, text="Clear support edits", state="disabled")
    clear_btn.pack(side="right", padx=(4, 0))
    redo_btn = ttk.Button(top, text="Redo", width=5, state="disabled")
    redo_btn.pack(side="right", padx=(4, 0))
    undo_btn = ttk.Button(top, text="Undo", width=5, state="disabled")
    undo_btn.pack(side="right", padx=(4, 0))
    uv_btn = ttk.Button(top, text="Open in UVtools", state="disabled")
    uv_btn.pack(side="right")
    open_btn = ttk.Button(top, text="Open .goo...")
    open_btn.pack(side="right", padx=4)
    ttk.Checkbutton(top, text="Zoom to model", variable=v["zoom"]).pack(side="right", padx=8)
    canvas = tk.Canvas(right, background="#202020", highlightthickness=0)
    canvas.pack(fill="both", expand=True, pady=6)
    bottom = ttk.Frame(right)
    bottom.pack(fill="x")
    slider = ttk.Scale(bottom, from_=0, to=0, orient="horizontal")
    slider.pack(side="left", fill="x", expand=True)
    layer_label = ttk.Label(bottom, text="", width=48)
    layer_label.pack(side="left", padx=8)
    chart = tk.Canvas(right, height=int(56 * pt), background="#181818", highlightthickness=0)
    chart.pack(fill="x", pady=(2, 0))
    lower = ttk.Frame(right)
    lower.pack(fill="x", pady=(6, 0))
    log = tk.Text(lower, height=9, wrap="word", font="TkFixedFont", width=60, **colors["text"])
    log.pack(side="left", fill="both", expand=True)
    log.configure(state="disabled")
    pbox = ttk.LabelFrame(lower, text="Problems (click to see)", padding=4)
    pbox.pack(side="left", fill="y", padx=(6, 0))
    problem_list = tk.Listbox(pbox, height=8, width=34, exportselection=False, **colors["list"])
    problem_list.pack(fill="both", expand=True)

    # ---- behaviour ------------------------------------------------------
    def write_log(text: str) -> None:
        log.configure(state="normal")
        log.insert("end", text)
        log.see("end")
        log.configure(state="disabled")

    def show_array(img: np.ndarray) -> None:
        cw, ch = max(canvas.winfo_width(), 50), max(canvas.winfo_height(), 50)
        pil = Image.fromarray(img)
        state["photo"] = ImageTk.PhotoImage(pil)
        canvas.delete("all")
        canvas.create_image(cw // 2, ch // 2, image=state["photo"])

    # ---- 3D view: drag to turn, wheel to zoom, click to edit supports ----
    def set_parts(parts) -> None:
        state["parts"] = parts
        allb = np.vstack([m.bounds for m, _ in parts])
        lo, hi = allb.min(axis=0), allb.max(axis=0)
        state["frame"] = ((lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2)

    def show_3d(fast: bool = False) -> None:
        if not state["parts"]:
            return
        cw, ch = max(canvas.winfo_width(), 200), max(canvas.winfo_height(), 200)
        center, radius = state["frame"]
        view = render(state["parts"], (cw, ch), state["yaw"], state["pitch"], ss=1 if fast else 2,
                      frame=(center, radius / state["zoom"]), background=(32, 32, 32))
        state["view"] = view
        show_array(view.image)
        state["offset"] = (0, 0)
        if state["mode"] == "3d":
            for pt in state["edits"].added:
                x, y = view.project(pt)
                canvas.create_oval(x - 5, y - 5, x + 5, y + 5, outline="#40e040", width=2)
            for pt in state["edits"].removed:
                x, y = view.project(pt)
                canvas.create_line(x - 5, y - 5, x + 5, y + 5, fill="#f04040", width=2)
                canvas.create_line(x - 5, y + 5, x + 5, y - 5, fill="#f04040", width=2)

    def show_model() -> None:
        sel = model_list.curselection()
        if not opts.models:
            canvas.delete("all")
            title.configure(text="Add a model file to start")
            return
        path = opts.models[sel[0] if sel else 0]
        title.configure(text=f"{Path(path).name}  (drag to turn, wheel to zoom)")
        try:
            mesh = load_mesh(Path(path))
        except Exception as e:  # show any load problem in the window
            write_log(f"error: {path}: {e}\n")
            return
        state["mode"] = "model"
        set_parts([(mesh, BASE_COLOR)])
        show_3d()

    def redraw(*_):
        if state["mode"] == "layers":
            show_layer()
        else:
            show_3d()

    def on_press(e) -> None:
        if e.state & 0x1 and state["mode"] == "3d" and can_edit():  # Shift: paint supports
            state["history"].record(state["edits"])
            state["paint"] = []
            paint_at(e.x, e.y)
            return
        state["drag"] = (e.x, e.y, state["yaw"], state["pitch"], False)

    def on_motion(e) -> None:
        if state["paint"] is not None:
            paint_at(e.x, e.y)
            return
        d = state["drag"]
        if d is None or state["mode"] == "layers":
            return
        x0, y0, yaw0, pitch0, moved = d
        if not moved and abs(e.x - x0) + abs(e.y - y0) < 4:
            return
        state["drag"] = (x0, y0, yaw0, pitch0, True)
        state["yaw"] = yaw0 + (e.x - x0) * 0.4
        state["pitch"] = max(-89.0, min(89.0, pitch0 + (e.y - y0) * 0.4))
        if not state["pending"]:  # render at most one frame at a time while dragging
            state["pending"] = True

            def frame():
                state["pending"] = False
                show_3d(fast=True)
            root.after(15, frame)

    def on_release(e) -> None:
        if state["paint"] is not None:
            stroke, state["paint"] = state["paint"], None
            if stroke:
                write_log(f"added {len(stroke)} support point{'s' if len(stroke) != 1 else ''}\n")
                regenerate(check_last=False)
            else:
                state["history"].forget_last()
            return
        d, state["drag"] = state["drag"], None
        if d is None or state["mode"] == "layers":
            return
        if d[4]:
            show_3d()  # full quality after turning
        elif state["mode"] == "3d":
            edit_support(e.x, e.y)

    def on_wheel(e) -> None:
        if state["mode"] == "layers":
            return
        up = getattr(e, "delta", 0) > 0 or getattr(e, "num", 0) == 4
        state["zoom"] = max(0.5, min(20.0, state["zoom"] * (1.2 if up else 1 / 1.2)))
        # Wheel notches come faster than frames: draw the latest zoom once per frame,
        # roughly while it turns (without a graphics card), in full once it stops.
        if not state["pending"]:
            state["pending"] = True

            def frame():
                state["pending"] = False
                show_3d(fast=not renderer.gpu)
            root.after(10, frame)
        if not renderer.gpu:
            if state.get("settle"):
                root.after_cancel(state["settle"])
            state["settle"] = root.after(300, lambda: (state.update(settle=None), show_3d()))

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_motion)
    canvas.bind("<ButtonRelease-1>", on_release)
    canvas.bind("<MouseWheel>", on_wheel)
    canvas.bind("<Button-4>", on_wheel)
    canvas.bind("<Button-5>", on_wheel)

    def show_job() -> None:
        job = state["job"]
        parts = [(job.mesh, BASE_COLOR)]
        if job.supports and job.supports.mesh is not None:
            parts.append((job.supports.mesh, SUPPORT_COLOR))
        state["mode"] = "3d"
        set_parts(parts)
        if job.supports:
            sp = job.supports
            hint = ("click the model to add a support (shift-drag: several), a support to remove it"
                    if job.support_settings else "")
            title.configure(text=f"{state['job_name']}: {sp.on_plate + sp.on_model} supports  ({hint})")
        else:
            title.configure(text=f"{state['job_name']}  (no supports: tick Supports to add them)")
        update_edit_buttons()
        show_3d()

    def prepare_worker(argv: list[str], selected: str | None) -> None:
        pipe = _Pipe()
        try:
            args = build_parser().parse_args(argv)
            with contextlib.redirect_stdout(pipe), contextlib.redirect_stderr(pipe):
                printer, resin = load_printer(args.printer), load_resin(args.resin, args.set)
                jobs = plan_jobs(args)
                name, models = next(((n, m) for n, m in jobs if selected and str(m[0]) == selected), jobs[0])
                frame = frame_of(models, args)
                edits = state["edits"] if state["edits"].frame == frame else SupportEdits(frame=frame)
                if edits is not state["edits"]:
                    state["history"] = EditHistory()
                job = prepare(models, args, printer, resin, edits)
            events.put(("prepared", (name, job, edits)))
        except SystemExit:
            events.put(("log", "error: bad settings\n"))
        except Exception as e:  # report anything in the window
            events.put(("log", f"error: {e}\n"))
        events.put(("done", None))

    def start_preview() -> None:
        if state["busy"]:
            return
        try:
            o = current_options()
            argv = options_to_argv(o)
        except ValueError as e:
            message(root, "error", str(e))
            return
        sel = model_list.curselection()
        selected = opts.models[sel[0]] if sel else None
        set_busy(True)
        write_log("preparing the 3D preview...\n")
        threading.Thread(target=prepare_worker, args=(argv, selected), daemon=True).start()

    def can_edit() -> bool:
        job = state["job"]
        return (job is not None and state["view"] is not None and job.support_settings is not None
                and not state["busy"])

    def paint_at(cx: int, cy: int) -> None:
        """Shift-drag: a support point on the model's underside about every support spacing."""
        hit = state["view"].pick(cx, cy)
        if hit is None or hit[0] != 0:
            return
        _, face, point = hit
        job = state["job"]
        if job.mesh.face_normals[face][2] > -0.05:  # only surfaces facing down can take a support
            return
        stroke = state["paint"]
        if stroke and np.linalg.norm(np.array(stroke[-1]) - point) < job.support_settings.spacing_mm:
            return
        p = [round(float(c), 3) for c in point]
        stroke.append(p)
        state["edits"].added.append(p)
        x, y = state["view"].project(point)
        canvas.create_oval(x - 5, y - 5, x + 5, y + 5, outline="#40e040", width=2)

    def edit_support(cx: int, cy: int) -> None:
        job, view = state["job"], state["view"]
        if not can_edit():
            return
        hit = view.pick(cx, cy)
        if hit is None:
            return
        part, _, point = hit
        edits = state["edits"]
        state["history"].record(edits)
        if part == 0:
            edits.added.append([round(float(c), 3) for c in point])
        else:
            contacts = np.array(job.supports.contacts) if job.supports.contacts else np.empty((0, 3))
            if not len(contacts):
                state["history"].forget_last()
                return
            d = np.hypot(contacts[:, 0] - point[0], contacts[:, 1] - point[1])
            k = int(np.argmin(d))
            if d[k] > 2.5:
                state["history"].forget_last()
                return
            c = contacts[k]
            near_added = [a for a in edits.added if np.linalg.norm(np.array(a) - c) < 0.5]
            if near_added:
                edits.added.remove(near_added[0])
            else:
                edits.removed.append([round(float(v), 3) for v in c])
        regenerate(check_last=part == 0)

    def regenerate(check_last: bool = False) -> None:
        """New supports for the current edits. check_last: the last added point was
        just clicked; take it back if it can't hold a support."""
        job = state["job"]
        set_busy(True)

        def work():
            try:
                h = job.hollowing
                avoid = inside_hole(h.holes, job.support_settings.tip_diameter_mm) if h and h.holes else None
                before = job.supports.skipped
                new = generate_supports(job.mesh, job.support_settings, avoid,
                                        added=state["edits"].added, removed=state["edits"].removed)
                if check_last and new.skipped > before:
                    events.put(("log", "that spot can't take a support (only surfaces facing down can)\n"))
                    state["edits"].added.pop()
                    state["history"].forget_last()
                    new = generate_supports(job.mesh, job.support_settings, avoid,
                                            added=state["edits"].added, removed=state["edits"].removed)
                job.supports = new
                events.put(("prepared", (state["job_name"], job, state["edits"])))
            except Exception as e:  # report anything in the window
                events.put(("log", f"error: {e}\n"))
            events.put(("done", None))
        threading.Thread(target=work, daemon=True).start()

    def clear_edits() -> None:
        if not can_edit():
            return
        state["history"].record(state["edits"])
        state["edits"].added, state["edits"].removed = [], []
        regenerate()

    def undo(*_) -> None:
        if can_edit() and state["history"].undo(state["edits"]):
            regenerate()

    def redo(*_) -> None:
        if can_edit() and state["history"].redo(state["edits"]):
            regenerate()

    def update_edit_buttons() -> None:
        edits, h = state["edits"], state["history"]
        clear_btn.configure(state="normal" if edits.added or edits.removed else "disabled")
        undo_btn.configure(state="normal" if h.undo_stack else "disabled")
        redo_btn.configure(state="normal" if h.redo_stack else "disabled")

    view3d_btn.configure(command=start_preview)
    clear_btn.configure(command=clear_edits)
    undo_btn.configure(command=undo)
    redo_btn.configure(command=redo)
    root.bind("<Control-z>", undo)
    root.bind("<Control-y>", redo)
    root.bind("<Control-Z>", redo)  # Ctrl+Shift+Z

    def refresh_models() -> None:
        model_list.delete(0, "end")
        for m in opts.models:
            model_list.insert("end", Path(m).name)
        if state["file"] is None:
            show_model()

    def ask(kind: str, title: str, done, filters=None, start=None) -> None:
        """The desktop's file picker; one at a time."""
        if state.get("picking"):
            return
        state["picking"] = True

        def finished(paths) -> None:
            state["picking"] = False
            done(paths)
        pick(root, kind, title, finished, filters, start)

    def add_models() -> None:
        def added(paths) -> None:
            if paths:
                opts.models += [str(Path(p)) for p in paths]
                state["model_dir"] = str(Path(paths[0]).parent)
                state["file"] = None
                refresh_models()
        patterns = [f"*{e}" for e in FORMATS] + [f"*{e.upper()}" for e in FORMATS]
        ask("files", "Add model files", added, [("Models", patterns), ("All files", ["*"])],
            state.get("model_dir"))

    def remove_models() -> None:
        for i in sorted(model_list.curselection(), reverse=True):
            del opts.models[i]
        refresh_models()

    ttk.Button(mbtn, text="Add...", command=add_models).pack(side="left")
    ttk.Button(mbtn, text="Remove", command=remove_models).pack(side="left", padx=4)
    model_list.bind("<<ListboxSelect>>", lambda e: (state.update(file=None), show_model()))
    ttk.Button(of, text="...", width=3, command=lambda: ask(
        "dir", "Where to put the print files",
        lambda paths: paths and v["output_dir"].set(paths[0]), start=v["output_dir"].get())).pack(side="left")

    def show_layer(*_):
        lf: LayerFile | None = state["file"]
        if lf is None or state["mode"] != "layers":
            return
        i = int(float(slider.get()))
        crop = state["crop"] if v["zoom"].get() else None
        try:
            printer = load_printer(v["printer"].get())
        except Exception:
            printer = None
        mirror = printer.mirror_x if printer else False
        box_w, box_h = canvas.winfo_width() - 10, canvas.winfo_height() - 10
        img = fit_image(lf.image(i), box_w, box_h, crop, mirror)
        show_array(img)
        layer_label.configure(text=lf.describe(i))
        draw_chart()
        issue = state["issue_marker"]
        if issue is not None and printer is not None:  # circle the problem picked in the list
            from .issues import plate_to_pixel
            r, c = plate_to_pixel(issue["x_mm"], issue["y_mm"], printer)
            if printer.mirror_x:  # the file holds the screen image, which is mirrored
                c = lf.width - 1 - c
            x, y = fit_point(r, c, (lf.height, lf.width), box_w, box_h, crop, mirror)
            ih, iw = img.shape[:2]
            x += canvas.winfo_width() // 2 - iw / 2
            y += canvas.winfo_height() // 2 - ih / 2
            rad = 22
            canvas.create_oval(x - rad, y - rad, x + rad, y + rad, outline="#ff3030", width=3)

    def draw_chart(*_) -> None:
        """Layer area against layer: problems in red, big jumps in orange, the shown layer in white."""
        chart.delete("all")
        areas = state.get("areas") or []
        w, h = chart.winfo_width(), chart.winfo_height()
        if not areas or w < 20:
            chart.create_text(8, h // 2, anchor="w", fill="#808080",
                              text="layer area: slice a model or open a .goo file")
            return
        n = len(areas)
        x_of = lambda i: 4 + i * (w - 8) / max(n - 1, 1)  # noqa: E731
        from .cli import LARGE_AREA_JUMP_MM2
        for i in jump_layers(areas, LARGE_AREA_JUMP_MM2):
            chart.create_line(x_of(i), 0, x_of(i), h, fill="#d08020", width=2)
        for d in state["issues"]:
            chart.create_line(x_of(d["layer"]), 0, x_of(d["layer"]), h, fill="#e03030")
        pts = chart_points(areas, w, h)
        if len(pts) >= 4:
            chart.create_line(*pts, fill="#60a0ff")
        if state["file"] is not None:
            x = x_of(int(float(slider.get())))
            chart.create_line(x, 0, x, h, fill="#ffffff")
        chart.create_text(w - 6, 4, anchor="ne", fill="#a0a0a0",
                          text=f"largest {max(areas):.0f} mm²")

    def chart_click(e) -> None:
        areas = state.get("areas") or []
        if not areas or state["file"] is None:
            return
        n = min(len(areas), len(state["file"]))
        i = round((e.x - 4) / max(chart.winfo_width() - 8, 1) * (n - 1))
        state["mode"] = "layers"
        slider.set(max(0, min(n - 1, i)))
        show_layer()

    chart.bind("<Button-1>", chart_click)
    chart.bind("<B1-Motion>", chart_click)
    chart.bind("<Configure>", draw_chart)

    def load_areas(lf) -> None:
        """Layer areas of an opened file (decoded on a thread; slicing gives them directly)."""
        def work():
            try:
                px, py = load_printer(v["printer"].get()).pixel_size_mm
                areas = [float(np.count_nonzero(lf.image(i))) * px * py for i in range(len(lf))]
                events.put(("areas", (lf.path, areas)))
            except Exception:  # no chart is no harm
                pass
        threading.Thread(target=work, daemon=True).start()

    def show_results(result: dict) -> None:
        """Fill the problem list from a slice's report entry."""
        state["issues"] = result.get("issues", [])
        state["areas"] = result.get("layer_areas_mm2", [])
        state["areas_for"] = result.get("output")
        state["issue_supports"] = "supports" in result
        state["issue_marker"] = None
        problem_list.delete(0, "end")
        for d in state["issues"]:
            problem_list.insert("end", f"{d['kind'].replace('_', ' ')}, layer {d['layer']}, "
                                       f"{d['area_mm2']:.2f} mm²")
        if not state["issues"] and result.get("checked"):
            problem_list.insert("end", "none found")

    def pick_problem(_=None) -> None:
        from .checks import Issue
        from .issues import advice
        sel = problem_list.curselection()
        if not sel or sel[0] >= len(state["issues"]):
            return
        d = state["issues"][sel[0]]
        issue = Issue(**d)
        write_log(f"{issue.describe()}\n  {advice(issue, state['issue_supports'])}\n")
        if state["file"] is None:
            return
        state["issue_marker"] = d
        state["mode"] = "layers"
        layer = d["peak_layer"] if d.get("peak_layer") is not None else d["layer"]
        slider.set(min(layer, len(state["file"]) - 1))
        show_layer()

    problem_list.bind("<<ListboxSelect>>", pick_problem)

    def edit_resin() -> None:
        """A small editor for the selected resin profile; saves a profile of your own."""
        from .config import _find
        from .profile_edit import RESIN_FIELDS, USER_DIR, read_values, save_resin
        base = v["resin"].get()
        try:
            path = _find("resins", base)
            current = read_values(path.read_text())
        except Exception as e:  # show any problem with the file
            message(root, "error", str(e))
            return
        win = tk.Toplevel(root)
        win.title(f"Resin profile: {base}")
        win.transient(root)
        frm = ttk.Frame(win, padding=10)
        frm.pack(fill="both", expand=True)
        builtin = path.is_relative_to(Path(__file__).parent)
        where = "the built-in profile" if builtin else str(path)
        ttk.Label(frm, text=f"From {where}", foreground="gray").grid(row=0, column=0, columnspan=2, sticky="w")
        fields = {}
        for n, (section, key, label, _) in enumerate(RESIN_FIELDS, 1):
            ttk.Label(frm, text=label).grid(row=n, column=0, sticky="w", pady=1)
            var = tk.StringVar(value=current[(section, key)])
            ttk.Entry(frm, textvariable=var, width=28 if key == "name" else 10).grid(row=n, column=1, sticky="w")
            fields[(section, key)] = var
        n = len(RESIN_FIELDS) + 1
        ttk.Label(frm, text="Save as (file name)").grid(row=n, column=0, sticky="w", pady=(8, 0))
        name_var = tk.StringVar(value=base)
        ttk.Entry(frm, textvariable=name_var, width=28).grid(row=n, column=1, sticky="w", pady=(8, 0))
        note = (f"Saved in {USER_DIR / 'resins'}\n"
                + ("The built-in profile stays as it is; with the same name, yours is used instead.\n"
                   if builtin else "")
                + "Other settings (lift and retract speeds): edit the file itself.")
        ttk.Label(frm, text=note, foreground="gray").grid(row=n + 1, column=0, columnspan=2,
                                                                           sticky="w", pady=(4, 0))

        def save() -> None:
            try:
                dest = save_resin(base, name_var.get().strip(), {k: var.get() for k, var in fields.items()})
            except Exception as e:  # bad values: say which, keep the dialog open
                message(root, "error", str(e), parent=win)
                return
            names = list(list_profiles("resins"))
            resin_box.configure(values=names)
            v["resin"].set(dest.stem)
            write_log(f"saved resin profile {dest}\n")
            win.destroy()

        btns = ttk.Frame(frm)
        btns.grid(row=n + 2, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
        ttk.Button(btns, text="Save", command=save).pack(side="right", padx=4)

    resin_edit_btn.configure(command=edit_resin)

    def how_did_it_go() -> None:
        """Record a print's result in the print log (and log the open file if it isn't yet)."""
        from . import printlog
        entries = printlog.read()
        open_file_path = str(state["file"].path.resolve()) if state["file"] is not None else None
        choices = [(e, e.describe()) for e in reversed(entries[-15:])]
        if open_file_path and not any(e.file == open_file_path for e in entries):
            choices.insert(0, (None, f"{Path(open_file_path).name} (the open file; not logged yet)"))
        if not choices:
            message(root, "info", "Nothing to record yet: open or slice a .goo file, or copy one "
                                       "to the USB stick (it's logged then).")
            return
        win = tk.Toplevel(root)
        win.title("How did the print go?")
        win.transient(root)
        frm = ttk.Frame(win, padding=10)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text="Print").grid(row=0, column=0, sticky="w")
        pick = ttk.Combobox(frm, values=[c[1] for c in choices], state="readonly", width=70)
        pick.current(0)
        pick.grid(row=0, column=1, sticky="w")
        result = tk.StringVar(value="good")
        rf = ttk.Frame(frm)
        rf.grid(row=1, column=1, sticky="w", pady=6)
        ttk.Label(frm, text="Result").grid(row=1, column=0, sticky="w")
        for r_ in printlog.RESULTS:
            ttk.Radiobutton(rf, text=r_, value=r_, variable=result).pack(side="left", padx=(0, 10))
        temp, note = tk.StringVar(), tk.StringVar()
        ttk.Label(frm, text="Temperature (°C)").grid(row=2, column=0, sticky="w")
        ttk.Entry(frm, textvariable=temp, width=8).grid(row=2, column=1, sticky="w")
        ttk.Label(frm, text="Note").grid(row=3, column=0, sticky="w")
        ttk.Entry(frm, textvariable=note, width=70).grid(row=3, column=1, sticky="w", pady=4)

        def save() -> None:
            try:
                t = float(temp.get()) if temp.get().strip() else None
                entry = choices[pick.current()][0]
                if entry is None:
                    entry = printlog.add(Path(open_file_path))
                e = printlog.record(str(entry.id), result.get(), t, note.get().strip())
            except Exception as err:  # bad number, unreadable file: say so, keep the dialog
                message(root, "error", str(err), parent=win)
                return
            write_log(f"logged: {e.describe()}\n")
            for line in printlog.summary(printlog.read()):
                write_log(line + "\n")
            win.destroy()

        btns = ttk.Frame(frm)
        btns.grid(row=4, column=0, columnspan=2, sticky="e", pady=(8, 0))
        ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
        ttk.Button(btns, text="Save", command=save).pack(side="right", padx=4)

    howto_btn.configure(command=how_did_it_go)

    def open_file(path: Path) -> None:
        try:
            lf = LayerFile(path)
        except (goo.GooError, OSError) as e:
            message(root, "error", f"Can't open {path}:\n{e}")
            return
        state["file"] = lf
        state["mode"] = "layers"
        state["crop"] = lf.bounds()
        title.configure(text=path.name)
        slider.configure(to=max(len(lf) - 1, 0))
        slider.set(0)
        uv_btn.configure(state="normal" if shutil.which("uvtools") else "disabled")
        show_layer()
        if state.get("areas_for") != str(path):
            state["areas"], state["issues"] = [], []
            problem_list.delete(0, "end")
            load_areas(lf)
        draw_chart()

    def open_dialog() -> None:
        ask("file", "Open a .goo file", lambda paths: paths and open_file(Path(paths[0])),
            [("Print files", ["*.goo", "*.GOO"]), ("All files", ["*"])], v["output_dir"].get())

    def open_uvtools() -> None:
        if state["file"] is not None and shutil.which("uvtools"):
            subprocess.Popen(["uvtools", str(state["file"].path)], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    slider.configure(command=show_layer)
    v["zoom"].trace_add("write", show_layer)
    open_btn.configure(command=open_dialog)
    uv_btn.configure(command=open_uvtools)
    slider.bind("<ButtonPress-1>", lambda e: state.update(mode="layers") if state["file"] else None)
    root.bind("<Left>", lambda e: slider.set(max(0, slider.get() - 1)) or show_layer())
    root.bind("<Right>", lambda e: slider.set(slider.get() + 1) or show_layer())

    class _Pipe(io.TextIOBase):
        def write(self, s: str) -> int:
            if s.strip("\r"):
                events.put(("log", s))
            return len(s)

    def worker(argv: list[str]) -> None:
        pipe = _Pipe()
        code = 1
        try:
            args = build_parser().parse_args(argv)
            args.on_progress = lambda done, total: events.put(("progress", done / total))
            args.on_result = lambda result: events.put(("result", result))
            with contextlib.redirect_stdout(pipe), contextlib.redirect_stderr(pipe):
                code = cmd_slice(args) if args.command == "slice" else cmd_calibrate(args)
        except SystemExit:  # argparse rejected an option; its message went to the log
            code = 2
        except Exception as e:  # report anything else in the window
            events.put(("log", f"error: {e}\n"))
        events.put(("done", code))

    def current_options() -> Options:
        return Options(
            models=list(opts.models), printer=v["printer"].get(), resin=v["resin"].get(),
            layer_height=v["layer_height"].get(), anti_alias=int(v["anti_alias"].get()),
            copies=int(v["copies"].get() or 1), plate=v["plate"].get(), hollow=v["hollow"].get(),
            wall=v["wall"].get(), supports=v["supports"].get(), lift=v["lift"].get(),
            support_angle=v["support_angle"].get(), support_spacing=v["support_spacing"].get(),
            overrides=v["overrides"].get(), output_dir=v["output_dir"].get(), checks=v["checks"].get(),
            orient=v["orient"].get(), raft=v["raft"].get(), bracing=v["bracing"].get(),
            branching=v["branching"].get(), xy_mm=v["xy_mm"].get(),
            elephant_foot_mm=v["elephant_foot_mm"].get(), z_bleed_mm=v["z_bleed_mm"].get(),
            split=v["split"].get(), remesh=v["remesh"].get())

    def set_busy(busy: bool) -> None:
        state["busy"] = busy
        for b in (slice_btn, cal_btn, view3d_btn):
            b.configure(state="disabled" if busy else "normal")

    def start(make_argv) -> None:
        if state["busy"]:
            return
        try:
            o = current_options()
            argv = make_argv(o)
            edits = state["edits"]
            if make_argv is options_to_argv and o.supports and (edits.added or edits.removed):
                out = Path(o.output_dir.strip() or ".")
                out.mkdir(parents=True, exist_ok=True)
                path = out / f"{state['job_name'] or 'supports'}.supports.json"
                edits.save(path)
                argv += ["--support-edits", str(path)]
        except (ValueError, OSError) as e:
            message(root, "error", str(e))
            return
        set_busy(True)
        progress["value"] = 0
        write_log("$ gooslicer " + shlex.join(argv) + "\n")
        threading.Thread(target=worker, args=(argv,), daemon=True).start()

    slice_btn.configure(command=lambda: start(options_to_argv))
    cal_btn.configure(command=lambda: start(calibrate_argv))

    def poll() -> None:
        try:
            while True:
                kind, value = events.get_nowait()
                if kind == "log":
                    write_log(value)
                    for line in value.splitlines():
                        if line.strip().startswith("wrote"):
                            state["outputs"].append(Path(line.split("wrote", 1)[1].strip()))
                elif kind == "progress":
                    progress["value"] = value
                elif kind == "result":
                    show_results(value)
                elif kind == "areas":
                    path_, areas = value
                    if state["file"] is not None and state["file"].path == path_:
                        state["areas"], state["areas_for"] = areas, str(path_)
                        draw_chart()
                elif kind == "prepared":
                    state["job_name"], state["job"], state["edits"] = value
                    state["file"] = None
                    show_job()
                    sp = state["job"].supports
                    write_log("3D preview ready" + (f": {sp.on_plate + sp.on_model} supports, "
                                                   f"{len(state['edits'].added)} added and "
                                                   f"{len(state['edits'].removed)} removed by hand\n" if sp else "\n"))
                elif kind == "done" and value is None:  # a preview or support edit finished
                    set_busy(False)
                elif kind == "done":
                    set_busy(False)
                    progress["value"] = 1.0 if value == 0 else progress["value"]
                    write_log("done\n\n" if value == 0 else f"finished with problems (exit code {value})\n\n")
                    if state["outputs"]:
                        open_file(state["outputs"][-1])
                    state["outputs"] = []
        except queue.Empty:
            pass
        root.after(50, poll)

    canvas.bind("<Configure>", redraw)
    root.after(50, poll)
    root.after(200, refresh_models)
    # ---- the printer over the network ------------------------------------
    from . import printer as pr
    stopping = threading.Event()

    def watch_printer() -> None:
        """Every few seconds, what the printer is doing (a short connection each time)."""
        while not stopping.is_set():
            if pr.remembered() is None:
                state["printer_text"] = "Printer: not set up yet (Send to printer looks for it)"
            else:
                try:
                    with pr.connect_remembered() as p:
                        st = p.status()
                    state["printer_text"] = f"Printer: {st.describe()}"
                except Exception as e:  # off, asleep, another network: just say so
                    state["printer_text"] = f"Printer: not reachable ({e})"
            stopping.wait(5)

    def show_printer() -> None:
        sending = state.get("send_progress")
        text = state.get("printer_text", "")
        if sending is not None:
            text = f"Sending {sending[0]}: {sending[1]:.0%}"
        if printer_var.get() != text:
            printer_var.set(text)
        result = state.pop("printer_result", None)
        if result is not None:
            handle_printer_result(*result)
        root.after(500, show_printer)

    def in_background(job) -> None:
        def run_job() -> None:
            try:
                state["printer_result"] = job()
            except Exception as e:  # any network or printer problem: say it in the window
                state["printer_result"] = ("error", str(e))
            finally:
                state["send_progress"] = None
        threading.Thread(target=run_job, daemon=True).start()

    def send_to_printer() -> None:
        lf = state["file"]
        if lf is None:
            message(root, "info", "Slice a model or open a .goo file first: the open file is what's sent.")
            return
        if state.get("send_progress") is not None:
            return
        path = Path(lf.path)
        state["send_progress"] = (path.name, 0.0)

        def job():
            if pr.remembered() is None:
                found = pr.discover()
                if not found:
                    raise pr.PrinterError("no printer found on the network: is it on? "
                                          "(or: gooslicer printer use ADDRESS)")
                if len(found) > 1:
                    raise pr.PrinterError("several printers found: choose one with "
                                          "gooslicer printer use ADDRESS")
                pr.remember(found[0])
            with pr.connect_remembered() as p:
                name = p.upload(path, lambda d, t: state.update(send_progress=(path.name, d / max(t, 1))))
            try:
                from . import printlog
                entry = printlog.add(path)
                logged = f" (print #{entry.id} in the log)"
            except Exception:  # the log is a convenience
                logged = ""
            return ("sent", name, logged)
        write_log(f"sending {path.name} to the printer...\n")
        in_background(job)

    def handle_printer_result(kind, value, extra="") -> None:
        if kind == "error":
            write_log(f"printer: {value}\n")
            message(root, "error", value)
        elif kind == "sent":
            write_log(f"sent {value} to the printer{extra}\n")

            def answer(yes: bool) -> None:
                if not yes:
                    write_log(f"not started; it's in the printer's memory as {value}\n")
                    return

                def job():
                    with pr.connect_remembered() as p:
                        p.start(value)
                    return ("started", value)
                in_background(job)
            question(root, START_QUESTION.format(name=value), answer, yes="Start printing", no="Not now")
        elif kind == "started":
            write_log(f"started printing {value}\n")

    send_btn.configure(command=send_to_printer)
    threading.Thread(target=watch_printer, daemon=True).start()
    show_printer()

    write_log(f"3D view: {renderer.name}\n")
    if not smooth_fonts(root):
        write_log(SMOOTH_FONT_HINT)
    root.mainloop()
    stopping.set()
    renderer.release()
    return 0
