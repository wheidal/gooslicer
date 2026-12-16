import numpy as np
import pytest
import trimesh

from gooslicer.checks import Checker
from gooslicer.config import load_printer
from gooslicer.hollow import hollow
from gooslicer.mesh import place
from gooslicer.slice import Slicer

LH = 0.1  # thicker layers keep these tests quick


@pytest.fixture(scope="module")
def printer():
    return load_printer("mars5ultra")


def slice_hollow(mesh, printer, **kw):
    mesh = place(mesh, printer)
    h = hollow(mesh, printer, **kw)
    s = Slicer(mesh, printer, LH)
    checker = Checker(printer)
    px, py = printer.pixel_size_mm
    volume = 0.0
    for layer in s:
        if h:
            layer = h.apply(layer, printer)
        volume += layer.pixel_count * px * py * LH
        checker.add(layer)
    return h, volume, checker.finish()


def test_hollow_cube_volume(printer):
    h, vol, _ = slice_hollow(trimesh.creation.box([20, 20, 20]), printer, wall_mm=2.0, holes="none")
    assert h.cavities == 1
    assert vol == pytest.approx(20**3 - 16**3, rel=0.03)


def test_closed_cavity_without_holes_is_a_resin_trap(printer):
    _, _, issues = slice_hollow(trimesh.creation.box([20, 20, 20]), printer, wall_mm=2.0, holes="none")
    assert [i.kind for i in issues if i.kind != "island"] == ["resin_trap"]


def test_auto_drain_holes_vent_the_cavity(printer):
    h, vol, issues = slice_hollow(trimesh.creation.box([20, 20, 20]), printer, wall_mm=2.0,
                                  holes="auto", hole_diameter_mm=3.0)
    assert len(h.holes) == 2
    for hole in h.holes:
        assert hole.start[2] == pytest.approx(2 + 0.75, abs=0.5)  # just above the cavity floor
        # Flat floor on the plate: sideways through a side wall (sloping would hit the plate).
        assert abs(hole.start[2] - hole.end[2]) < 1e-9
        assert np.abs(hole.end[:2]).max() > 10
    angle = lambda hl: np.arctan2(*(hl.end - hl.start)[1::-1])
    diff = abs((angle(h.holes[0]) - angle(h.holes[1]) + np.pi) % (2 * np.pi) - np.pi)
    assert diff >= np.pi / 2 - 1e-6
    assert not [i for i in issues if i.kind == "resin_trap"]
    # Each hole removes about pi * 1.5^2 * 2 mm^3 of wall, plus a shallow groove (at most
    # half the hole radius deep) along the cavity floor from the cavity's lowest point.
    _, vol_no_holes, _ = slice_hollow(trimesh.creation.box([20, 20, 20]), printer, wall_mm=2.0, holes="none")
    removed = vol_no_holes - vol
    wall_part = 2 * np.pi * 1.5**2 * 2
    assert 0.8 * wall_part < removed < 2 * wall_part


def test_manual_hole(printer):
    h, _, issues = slice_hollow(trimesh.creation.box([20, 20, 20]), printer, wall_mm=2.0,
                                holes=[(10.0, 0.0, 5.0)], hole_diameter_mm=2.0)
    assert len(h.holes) == 1 and not h.holes[0].auto
    assert h.holes[0].end[0] > 10
    assert not [i for i in issues if i.kind == "resin_trap"]


def test_thin_model_is_not_hollowed(printer):
    h, _, _ = slice_hollow(trimesh.creation.box([30, 30, 3]), printer, wall_mm=2.0)
    assert h is None


def test_sphere_shell_thickness(printer):
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=10)
    h, vol, _ = slice_hollow(mesh, printer, wall_mm=2.0, holes="none")
    shell = mesh.volume - 4 / 3 * np.pi * 8**3
    assert vol == pytest.approx(shell, rel=0.05)


def _cavity_issues(issues):
    return [i for i in issues if i.kind in ("resin_trap", "suction_cup")]


def test_sphere_on_plate_holes_drain_the_bowl(printer):
    h, _, issues = slice_hollow(trimesh.creation.icosphere(subdivisions=4, radius=12), printer,
                                wall_mm=2.0, holes="auto")
    assert len(h.holes) == 2
    assert all(hole.end[2] > 1.5 for hole in h.holes)  # openings above the plate
    assert all(i.area_mm2 < 1 for i in _cavity_issues(issues)), [i.describe() for i in _cavity_issues(issues)]


def test_raised_sphere_gets_sloping_holes(printer):
    ball = trimesh.creation.icosphere(subdivisions=4, radius=12)
    ball.apply_translation([0, 0, 12 + 5])
    legs = []
    for a in (0.3, 2.4, 4.5):
        leg = trimesh.creation.box([2, 2, 8])
        leg.apply_translation([9 * np.cos(a), 9 * np.sin(a), 4])
        legs.append(leg)
    h, _, issues = slice_hollow(trimesh.util.concatenate([ball] + legs), printer, wall_mm=2.0, holes="auto")
    assert len(h.holes) == 2
    assert all(hole.end[2] < hole.start[2] - 1 for hole in h.holes)  # sloping down and out
    assert all(i.area_mm2 < 1 for i in _cavity_issues(issues)), [i.describe() for i in _cavity_issues(issues)]


def test_lattice_inside_has_no_islands_and_drains(tmp_path):
    import json

    import numpy as np
    import trimesh

    from gooslicer.cli import main
    from gooslicer.hollow import lattice_mask
    # One cell: pillars at the corners, struts crossing the cell's edges at 45 degrees.
    xs = ys = np.arange(0, 8, 0.05)
    assert lattice_mask(xs, ys, 0.0, 8.0, 0.5)[0, 0]
    m = lattice_mask(xs, ys, 2.0, 8.0, 0.5)
    assert m[0, int(2 / 0.05)] and m[0, int(6 / 0.05)] and not m[0, int(4 / 0.05)]

    trimesh.creation.box([24, 24, 20]).export(tmp_path / "block.stl")
    rep = tmp_path / "r.json"
    for extra in ([], ["--lattice", "6"]):
        assert main(["slice", str(tmp_path / "block.stl"), "--hollow", "2", *extra, "--no-goo",
                     "--report", str(rep)]) == 0
        r = json.loads(rep.read_text())["models"][0]
        assert not [i for i in r["issues"] if i["kind"] in ("island", "resin_trap")]
    assert r["hollow"]["lattice_cell_mm"] == 6
    assert main(["slice", str(tmp_path / "block.stl"), "--lattice", "--no-goo"]) == 1  # needs --hollow
