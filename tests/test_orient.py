import numpy as np
import pytest
import trimesh

from gooslicer.cli import main
from gooslicer.config import load_printer
from gooslicer.orient import auto_orient, cupped_volume


@pytest.fixture(scope="module")
def printer():
    return load_printer("mars5ultra")


def test_cube_goes_on_a_corner(printer):
    o = auto_orient(trimesh.creation.box([10, 10, 10]), printer)
    assert o.changed and o.best.overhang_mm2 < 1 and o.current.overhang_mm2 == pytest.approx(100)
    # After turning, no face points down more steeply than 45 degrees.
    m = trimesh.creation.box([10, 10, 10])
    m.apply_transform(o.rotation)
    assert (m.face_normals[:, 2] < -np.cos(np.radians(45)) + 1e-6).sum() == 0


def test_open_cup_avoids_suction(printer):
    outer = trimesh.creation.box([12, 12, 8])
    inner = trimesh.creation.box([10, 10, 8])
    inner.apply_translation([0, 0, 1.5])
    cup = trimesh.boolean.difference([outer, inner], engine="manifold")  # open at the top
    assert cupped_volume(cup, np.array([0, 0, -1.0])) > 100  # upright: the cup opens towards the film
    o = auto_orient(cup, printer)
    assert o.best.cups_mm3 < 1


def test_orient_needs_supports(tmp_path):
    stl = tmp_path / "c.stl"
    trimesh.creation.box([5, 5, 5]).export(stl)
    assert main(["slice", str(stl), "--orient", "--no-goo"]) == 1


def test_tiny_and_huge_models(tmp_path):
    import trimesh
    from gooslicer.cli import main
    tiny = trimesh.creation.box([0.1, 0.1, 0.1])
    tiny.export(tmp_path / "tiny.stl")
    assert main(["slice", str(tmp_path / "tiny.stl"), "--supports", "--orient", "--no-goo"]) == 0
    huge = trimesh.creation.box([3000, 300, 2000])  # a file in the wrong units
    huge.export(tmp_path / "huge.stl")
    assert main(["slice", str(tmp_path / "huge.stl"), "--orient", "--no-goo"]) == 1


def test_flat_bottom_not_left_landing_at_once(tmp_path):
    import json
    import trimesh
    from gooslicer.cli import main
    trimesh.creation.cylinder(radius=15, height=4).export(tmp_path / "disc.stl")
    rep = tmp_path / "r.json"
    assert main(["slice", str(tmp_path / "disc.stl"), "--supports", "--no-goo", "--no-checks",
                 "--report", str(rep)]) == 0
    assert any("peels hard" in w for w in json.loads(rep.read_text())["models"][0]["warnings"])
    assert main(["slice", str(tmp_path / "disc.stl"), "--supports", "--orient", "--no-goo", "--no-checks",
                 "--report", str(rep)]) == 0
    r = json.loads(rep.read_text())["models"][0]
    assert r["orientation"][str(tmp_path / "disc.stl")]["changed"]
    assert not any("peels hard" in w for w in r["warnings"])
