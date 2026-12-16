import numpy as np
import pytest
import trimesh

from gooslicer.checks import Checker
from gooslicer.config import load_printer
from gooslicer.mesh import place
from gooslicer.slice import Slicer
from gooslicer.supports import SupportSettings, frustum, generate, lift

LH = 0.1


@pytest.fixture(scope="module")
def printer():
    return load_printer("mars5ultra")


def supported(mesh, printer, **kw):
    s = SupportSettings(**kw)
    model = lift(place(mesh, printer), s)
    res = generate(model, s)
    combined = trimesh.util.concatenate([model] + ([res.mesh] if res.mesh else []))
    sl = Slicer(combined, printer, LH)
    c = Checker(printer)
    for layer in sl:
        c.add(layer)
    return model, res, c.finish()


def box(size, at):
    b = trimesh.creation.box(size)
    b.apply_translation(at)
    return b


def test_frustum_is_closed_and_outward():
    m = frustum(np.zeros(3), np.array([0, 0, 2.0]), 1.0, 0.5, sections=24)
    assert m.is_watertight and m.volume > 0
    assert m.volume == pytest.approx(np.pi * 2 / 3 * (1 + 0.5 + 0.25), rel=0.02)


def test_lifted_cube_without_supports_is_an_island(printer):
    model = lift(place(trimesh.creation.box([10, 10, 5]), printer), SupportSettings())
    sl = Slicer(model, printer, LH)
    c = Checker(printer)
    for layer in sl:
        c.add(layer)
    assert [i.kind for i in c.finish()] == ["island"]


def test_supported_cube_has_no_islands(printer):
    model, res, issues = supported(trimesh.creation.box([12, 12, 5]), printer)
    assert model.bounds[0][2] == pytest.approx(5.0)
    assert res.on_plate >= 16 and res.on_model == 0  # about one per 3 x 3 mm
    assert [i for i in issues if i.kind == "island"] == []


def test_overhang_above_a_lower_part_stands_on_the_model(printer):
    # A low block, and a shelf floating 6 mm above its right half.
    low = box([20, 10, 4], [0, 0, 2])
    pillar = box([4, 10, 12], [-8, 0, 6])  # holds the shelf up on the left
    shelf = box([20, 10, 2], [0, 0, 13])
    model, res, issues = supported(trimesh.util.concatenate([low, pillar, shelf]), printer, lift_mm=5)
    assert res.on_model > 0  # under the shelf there's the low block, not the plate
    assert [i for i in issues if i.kind == "island"] == []


def test_sphere_low_point_is_supported(printer):
    model, res, issues = supported(trimesh.creation.icosphere(3, radius=6), printer)
    assert res.on_plate > 0
    assert [i for i in issues if i.kind == "island"] == []


def test_steep_walls_need_no_supports(printer):
    # A cylinder standing upright: only the flat bottom needs support, not the sides.
    model, res, _ = supported(trimesh.creation.cylinder(radius=3, height=10, sections=64), printer)
    pts = res.on_plate
    assert 2 <= pts <= 12


def test_short_gap_gets_a_strut(printer):
    # A shelf 2 mm above a lower block: too short for a full support, gets a strut.
    low = box([12, 10, 4], [0, 0, 2])
    pillar = box([3, 10, 8], [-7.5, 0, 4])
    shelf = box([12, 10, 2], [0, 0, 7])
    model, res, issues = supported(trimesh.util.concatenate([low, pillar, shelf]), printer)
    assert res.on_model > 0
    assert [i for i in issues if i.kind == "island"] == []


def test_cli_supports_with_hollowing(tmp_path, printer):
    from gooslicer.cli import main
    stl = tmp_path / "ball.stl"
    trimesh.creation.icosphere(3, radius=8).export(stl)
    report = tmp_path / "r.json"
    code = main(["slice", str(stl), "--supports", "--hollow", "2", "--layer-height", "0.1",
                 "-o", str(tmp_path / "ball.goo"), "--report", str(report), "--strict"])
    import json
    r = json.loads(report.read_text())["models"][0]
    assert code == 0, r.get("issues")
    assert r["supports"]["on_plate"] > 0 and len(r["hollow"]["drain_holes"]) == 2
