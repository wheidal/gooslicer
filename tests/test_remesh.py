import numpy as np
import pytest
import trimesh

from gooslicer.config import load_printer
from gooslicer.mesh import MeshError
from gooslicer.remesh import remesh


def _holey_sphere():
    ball = trimesh.creation.icosphere(subdivisions=3, radius=5)
    keep = np.ones(len(ball.faces), bool)
    keep[[3, 100, 400, 900]] = False  # small holes, as in a scan or a sloppy export
    ball.update_faces(keep)
    return ball


def test_holey_sphere_comes_back_closed():
    ball = _holey_sphere()
    assert not ball.is_watertight
    out = remesh(ball, load_printer("mars5ultra"), 0.1)
    full = trimesh.creation.icosphere(subdivisions=3, radius=5).volume
    assert out.is_watertight and abs(out.volume - full) / full < 0.03
    assert np.allclose(out.bounds, ball.bounds, atol=0.2)


def test_too_small_is_refused():
    with pytest.raises(MeshError):
        remesh(trimesh.creation.box([0.02, 0.02, 0.02]), load_printer("mars5ultra"), 0.1)


def test_slice_with_remesh(tmp_path):
    import json
    from gooslicer.cli import main
    _holey_sphere().export(tmp_path / "open.stl")
    rep = tmp_path / "r.json"
    assert main(["slice", str(tmp_path / "open.stl"), "--no-repair", "--remesh", "--no-goo",
                 "--report", str(rep)]) == 0
    r = json.loads(rep.read_text())["models"][0]
    assert "closed" in r["remesh"][str(tmp_path / "open.stl")]
