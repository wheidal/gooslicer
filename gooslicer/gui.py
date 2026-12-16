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


def run(models: list[str] | None = None) -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import Image, ImageTk

    from .cli import build_parser, cmd_calibrate, cmd_slice
    from .mesh import load_mesh
    from .render import render_thumbnail

    root = tk.Tk()
    root.title("goo slicer")
    # Size in points (scaled for HiDPI screens), at most 90% of the screen.
    pt = float(root.tk.call("tk", "scaling"))
    w = min(int(1000 * pt), int(root.winfo_screenwidth() * 0.9))
    h = min(int(700 * pt), int(root.winfo_screenheight() * 0.9))
    root.geometry(f"{w}x{h}")
    root.minsize(int(760 * pt * 0.75), int(560 * pt * 0.75))

    opts = Options(models=[str(Path(m).resolve()) for m in (models or [])])
    events: queue.Queue = queue.Queue()
    state: dict = {"file": None, "photo": None, "crop": None, "busy": False, "outputs": []}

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
    model_list = tk.Listbox(mbox, height=4, width=36, selectmode="extended")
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
        "branching": tk.BooleanVar(),
        "xy_mm": tk.StringVar(), "elephant_foot_mm": tk.StringVar(), "z_bleed_mm": tk.StringVar(),
    }

    sbox = ttk.LabelFrame(left, text="Settings", padding=6)
    sbox.pack(fill="x", pady=(8, 0))
    row(sbox, "Printer", lambda f: ttk.Combobox(f, textvariable=v["printer"], values=printers, state="readonly"))
    row(sbox, "Resin", lambda f: ttk.Combobox(f, textvariable=v["resin"], values=resins, state="readonly"))
    row(sbox, "Layer height (mm)", lambda f: ttk.Entry(f, textvariable=v["layer_height"]))
    ttk.Label(sbox, text="blank = the resin profile's", foreground="gray").pack(anchor="e")
    row(sbox, "Anti-aliasing", lambda f: ttk.Combobox(f, textvariable=v["anti_alias"],
                                                     values=["1", "2", "4", "8"], state="readonly"))
    row(sbox, "Copies", lambda f: ttk.Spinbox(f, from_=1, to=50, textvariable=v["copies"]))
    ttk.Checkbutton(sbox, text="All models on one plate", variable=v["plate"]).pack(anchor="w")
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
    progress = ttk.Progressbar(act, mode="determinate", maximum=1.0)
    progress.pack(side="left", fill="x", expand=True, padx=8)


    top = ttk.Frame(right)
    top.pack(fill="x")
    title = ttk.Label(top, text="", font="TkHeadingFont")
    title.pack(side="left")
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
    log = tk.Text(right, height=9, wrap="word", font="TkFixedFont")
    log.pack(fill="x", pady=(6, 0))
    log.configure(state="disabled")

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

    def show_model() -> None:
        sel = model_list.curselection()
        if not opts.models:
            canvas.delete("all")
            title.configure(text="Add an STL file to start")
            return
        path = opts.models[sel[0] if sel else 0]
        title.configure(text=Path(path).name)
        try:
            mesh = load_mesh(Path(path))
        except Exception as e:  # show any load problem in the window
            write_log(f"error: {path}: {e}\n")
            return
        cw, ch = max(canvas.winfo_width(), 400), max(canvas.winfo_height(), 400)
        side = min(cw, ch, 700)
        show_array(render_thumbnail(mesh, (side, side)))

    def refresh_models() -> None:
        model_list.delete(0, "end")
        for m in opts.models:
            model_list.insert("end", Path(m).name)
        if state["file"] is None:
            show_model()

    def add_models() -> None:
        paths = filedialog.askopenfilenames(title="Add STL files", filetypes=[("STL", "*.stl *.STL"), ("All", "*")])
        opts.models += [str(Path(p)) for p in paths]
        state["file"] = None
        refresh_models()

    def remove_models() -> None:
        for i in sorted(model_list.curselection(), reverse=True):
            del opts.models[i]
        refresh_models()

    ttk.Button(mbtn, text="Add...", command=add_models).pack(side="left")
    ttk.Button(mbtn, text="Remove", command=remove_models).pack(side="left", padx=4)
    model_list.bind("<<ListboxSelect>>", lambda e: (state.update(file=None), show_model()))
    ttk.Button(of, text="...", width=3, command=lambda: v["output_dir"].set(
        filedialog.askdirectory(initialdir=v["output_dir"].get()) or v["output_dir"].get())).pack(side="left")

    def show_layer(*_):
        lf: LayerFile | None = state["file"]
        if lf is None:
            return
        i = int(float(slider.get()))
        crop = state["crop"] if v["zoom"].get() else None
        try:
            mirror = load_printer(v["printer"].get()).mirror_x
        except Exception:
            mirror = False
        img = fit_image(lf.image(i), canvas.winfo_width() - 10, canvas.winfo_height() - 10, crop, mirror)
        show_array(img)
        layer_label.configure(text=lf.describe(i))

    def open_file(path: Path) -> None:
        try:
            lf = LayerFile(path)
        except (goo.GooError, OSError) as e:
            messagebox.showerror("goo slicer", f"Can't open {path}:\n{e}")
            return
        state["file"] = lf
        state["crop"] = lf.bounds()
        title.configure(text=path.name)
        slider.configure(to=max(len(lf) - 1, 0))
        slider.set(0)
        uv_btn.configure(state="normal" if shutil.which("uvtools") else "disabled")
        show_layer()

    def open_dialog() -> None:
        p = filedialog.askopenfilename(title="Open a .goo file", filetypes=[("GOO", "*.goo"), ("All", "*")])
        if p:
            open_file(Path(p))

    def open_uvtools() -> None:
        if state["file"] is not None and shutil.which("uvtools"):
            subprocess.Popen(["uvtools", str(state["file"].path)], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    slider.configure(command=show_layer)
    v["zoom"].trace_add("write", show_layer)
    open_btn.configure(command=open_dialog)
    uv_btn.configure(command=open_uvtools)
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
            elephant_foot_mm=v["elephant_foot_mm"].get(), z_bleed_mm=v["z_bleed_mm"].get())

    def start(make_argv) -> None:
        if state["busy"]:
            return
        try:
            argv = make_argv(current_options())
        except ValueError as e:
            messagebox.showerror("goo slicer", str(e))
            return
        state["busy"] = True
        slice_btn.configure(state="disabled")
        cal_btn.configure(state="disabled")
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
                elif kind == "done":
                    state["busy"] = False
                    slice_btn.configure(state="normal")
                    cal_btn.configure(state="normal")
                    progress["value"] = 1.0 if value == 0 else progress["value"]
                    write_log("done\n\n" if value == 0 else f"finished with problems (exit code {value})\n\n")
                    if state["outputs"]:
                        open_file(state["outputs"][-1])
                    state["outputs"] = []
        except queue.Empty:
            pass
        root.after(50, poll)

    canvas.bind("<Configure>", lambda e: show_layer() if state["file"] else None)
    root.after(50, poll)
    root.after(200, refresh_models)
    root.mainloop()
    return 0
