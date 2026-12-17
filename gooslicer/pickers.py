"""The desktop's own file picker: GNOME's (through zenity) or KDE's (kdialog).

Tk's file dialog looks nothing like the rest of the desktop. The picker runs as a
separate program; the window polls it, so it keeps drawing meanwhile, and the
answer comes back through a callback. Without zenity or kdialog (or if the
picker can't start), Tk's own dialog is used.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable

# (name, ["*.stl", ...]) filters, the first is the default.
Filters = list[tuple[str, list[str]]]


def _tool() -> str | None:
    if os.environ.get("GOOSLICER_TK_DIALOGS"):
        return None
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").upper()
    order = ("kdialog", "zenity") if "KDE" in desktop else ("zenity", "kdialog")
    return next((t for t in order if shutil.which(t)), None)


def command(tool: str, kind: str, title: str, filters: Filters, start: str | None) -> list[str]:
    """The picker's command line. kind: "files" (several), "file" or "dir"."""
    if tool == "zenity":
        cmd = ["zenity", "--file-selection", f"--title={title}"]
        if kind == "dir":
            cmd.append("--directory")
        if kind == "files":
            cmd += ["--multiple", "--separator=\n"]
        if kind != "dir":
            cmd += [f"--file-filter={name} | {' '.join(pats)}" for name, pats in filters]
        if start:
            cmd.append(f"--filename={str(Path(start)) + os.sep}")
        return cmd
    # kdialog
    where = start or str(Path.home())
    if kind == "dir":
        return ["kdialog", "--title", title, "--getexistingdirectory", where]
    spec = "\n".join(f"{' '.join(pats)}|{name}" for name, pats in filters)
    cmd = ["kdialog", "--title", title, "--getopenfilename", where, spec]
    if kind == "files":
        cmd += ["--multiple", "--separate-output"]
    return cmd


def _tk(kind: str, title: str, filters: Filters, start: str | None) -> list[str]:
    from tkinter import filedialog
    types = [(name, " ".join(pats)) for name, pats in filters]
    if kind == "dir":
        p = filedialog.askdirectory(title=title, initialdir=start)
        return [p] if p else []
    if kind == "files":
        return list(filedialog.askopenfilenames(title=title, filetypes=types, initialdir=start))
    p = filedialog.askopenfilename(title=title, filetypes=types, initialdir=start)
    return [p] if p else []


def pick(root, kind: str, title: str, done: Callable[[list[str]], None],
         filters: Filters | None = None, start: str | None = None) -> None:
    """Ask for files or a folder; calls done(paths) afterwards, [] when cancelled."""
    filters = filters or []
    if start and not Path(start).is_dir():
        start = None
    tool = _tool()
    if tool is None:
        done(_tk(kind, title, filters, start))
        return
    try:
        proc = subprocess.Popen(command(tool, kind, title, filters, start), stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True)
    except OSError:
        done(_tk(kind, title, filters, start))
        return

    def poll() -> None:
        if proc.poll() is None:
            root.after(100, poll)
            return
        out = proc.stdout.read() if proc.stdout else ""
        if proc.returncode == 0:
            done([line for line in out.splitlines() if line.strip()])
        elif proc.returncode == 1 or proc.returncode < 0:  # cancelled, or closed by a signal
            done([])
        else:  # the picker failed: Tk's own
            done(_tk(kind, title, filters, start))
    root.after(100, poll)


def message_command(tool: str, kind: str, title: str, text: str) -> list[str]:
    """A message box's command line. kind: "error" or "info"."""
    if tool == "zenity":
        return ["zenity", f"--{kind}", f"--title={title}", f"--text={text}", "--no-markup", "--width=420"]
    return ["kdialog", "--title", title, "--error" if kind == "error" else "--msgbox", text]


def message(root, kind: str, text: str, title: str = "goo slicer", parent=None) -> None:
    """Show an error or a note in the desktop's own message box (Tk's without one).
    Doesn't wait: the window carries on, and the box goes away when it's closed."""
    tool = _tool()
    if tool is not None:
        try:
            proc = subprocess.Popen(message_command(tool, kind, title, text),
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            proc = None
        if proc is not None:
            def reap() -> None:  # collect the finished process
                if proc.poll() is None:
                    root.after(200, reap)
            root.after(200, reap)
            return
    from tkinter import messagebox
    show = messagebox.showerror if kind == "error" else messagebox.showinfo
    show(title, text, **({"parent": parent} if parent is not None else {}))


def question_command(tool: str, title: str, text: str, yes: str, no: str) -> list[str]:
    if tool == "zenity":
        return ["zenity", "--question", f"--title={title}", f"--text={text}", "--no-markup", "--width=460",
                f"--ok-label={yes}", f"--cancel-label={no}"]
    return ["kdialog", "--title", title, "--yes-label", yes, "--no-label", no, "--yesno", text]


def question(root, text: str, done: Callable[[bool], None], yes: str = "Yes", no: str = "No",
             title: str = "goo slicer") -> None:
    """Ask yes or no in the desktop's own box; calls done(True) only for yes."""
    tool = _tool()
    if tool is not None:
        try:
            proc = subprocess.Popen(question_command(tool, title, text, yes, no),
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            proc = None
        if proc is not None:
            def poll() -> None:
                if proc.poll() is None:
                    root.after(100, poll)
                else:
                    done(proc.returncode == 0)
            root.after(100, poll)
            return
    from tkinter import messagebox
    done(bool(messagebox.askyesno(title, text)))
