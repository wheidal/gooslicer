import os
import subprocess
import sys
import time

import trimesh

from gooslicer.cli import main


def cube(path, size=5):
    trimesh.creation.box([size, size, 1]).export(path)


def test_once_slices_what_is_there_and_skips_up_to_date(tmp_path, capsys):
    cube(tmp_path / "a.stl")
    trimesh.Scene([trimesh.creation.box([4, 4, 1])]).export(tmp_path / "b.3mf")
    (tmp_path / "notes.txt").write_text("not a model")
    assert main(["watch", str(tmp_path), "--once", "--no-checks"]) == 0
    out = tmp_path / "sliced"
    assert sorted(p.name for p in out.iterdir()) == ["a.goo", "b.goo"]
    capsys.readouterr()
    assert main(["watch", str(tmp_path), "--once", "--no-checks"]) == 0
    assert "wrote" not in capsys.readouterr().out  # nothing changed: nothing sliced again


def test_live_watch(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.getcwd())
    proc = subprocess.Popen([sys.executable, "-m", "gooslicer", "watch", str(tmp_path), "--interval", "0.2",
                             "--no-checks"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        time.sleep(1.5)
        cube(tmp_path / "late.stl")
        target = tmp_path / "sliced" / "late.goo"
        deadline = time.time() + 60
        while not target.exists() and time.time() < deadline:
            time.sleep(0.2)
        assert target.exists()
    finally:
        proc.terminate()
        proc.wait(timeout=10)
