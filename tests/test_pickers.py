import os
import stat

import pytest

from gooslicer import pickers


def test_zenity_command():
    cmd = pickers.command("zenity", "files", "Add model files", [("Models", ["*.stl", "*.3mf"])], "/tmp")
    assert cmd[:2] == ["zenity", "--file-selection"]
    assert "--multiple" in cmd and "--file-filter=Models | *.stl *.3mf" in cmd
    assert "--filename=/tmp/" in cmd
    d = pickers.command("zenity", "dir", "Output", [("Models", ["*.stl"])], None)
    assert "--directory" in d and not any(c.startswith("--file-filter") for c in d)


def test_kdialog_command():
    cmd = pickers.command("kdialog", "files", "Add", [("Models", ["*.stl"]), ("All files", ["*"])], "/tmp")
    assert cmd[:5] == ["kdialog", "--title", "Add", "--getopenfilename", "/tmp"]
    assert cmd[5] == "*.stl|Models\n*|All files" and "--multiple" in cmd
    assert pickers.command("kdialog", "dir", "Out", [], "/tmp")[-2:] == ["--getexistingdirectory", "/tmp"]


class FakeRoot:
    """root.after with a tiny event loop."""

    def __init__(self):
        self.queue = []

    def after(self, ms, fn):
        self.queue.append(fn)

    def run(self):
        import time
        while self.queue:
            time.sleep(0.01)
            self.queue.pop(0)()


@pytest.fixture
def fake_zenity(tmp_path, monkeypatch):
    def make(code: int, output: str = ""):
        script = tmp_path / "zenity"
        script.write_text(f"#!/bin/sh\nprintf '{output}'\nexit {code}\n")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("XDG_CURRENT_DESKTOP", "GNOME")
        monkeypatch.delenv("GOOSLICER_TK_DIALOGS", raising=False)
    return make


def run_pick(kind="files"):
    got, root = [], FakeRoot()
    pickers.pick(root, kind, "t", got.append, [("Models", ["*.stl"])])
    root.run()
    return got


def test_picked_files_come_back(fake_zenity):
    fake_zenity(0, "/a/one.stl\\n/b/two.stl\\n")
    assert run_pick() == [["/a/one.stl", "/b/two.stl"]]


def test_cancel_gives_nothing(fake_zenity):
    fake_zenity(1)
    assert run_pick() == [[]]


def test_a_failing_picker_falls_back_to_tk(fake_zenity, monkeypatch):
    fake_zenity(5)
    monkeypatch.setattr(pickers, "_tk", lambda *a: ["/from/tk.stl"])
    assert run_pick() == [["/from/tk.stl"]]


def test_tk_dialogs_when_asked(monkeypatch):
    monkeypatch.setenv("GOOSLICER_TK_DIALOGS", "1")
    monkeypatch.setattr(pickers, "_tk", lambda *a: ["/from/tk.stl"])
    assert run_pick() == [["/from/tk.stl"]]
