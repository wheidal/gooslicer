import numpy as np
import pytest
import trimesh

from gooslicer.checks import Checker
from gooslicer.config import load_printer
from gooslicer.mesh import place
from gooslicer.slice import Slicer

LH = 0.05


@pytest.fixture(scope="module")
def printer():
    return load_printer("mars5ultra")


def run_checks(mesh, printer, offset=(0.0, 0.0)):
    s = Slicer(place(mesh, printer, offset), printer, LH)
    c = Checker(printer)
    for layer in s:
        c.add(layer)
    return c.finish()


def kinds(issues):
    return sorted(i.kind for i in issues)


def box(size, at):
    b = trimesh.creation.box(size)
    b.apply_translation(at)
    return b


def test_cube_is_clean(printer):
    assert run_checks(trimesh.creation.box([10, 10, 10]), printer) == []


def test_floating_part_is_an_island(printer):
    base = box([10, 10, 2], [0, 0, 1])
    floating = box([4, 4, 2], [20, 0, 5])  # starts at z=4, nothing under it
    issues = run_checks(trimesh.util.concatenate([base, floating]), printer)
    assert kinds(issues) == ["island"]
    isl = issues[0]
    assert isl.layer == 80  # z = 4.0 mm
    assert isl.area_mm2 == pytest.approx(16, rel=0.02)
    # Model is centered as a whole: the floating box is at the +X end.
    assert isl.x_mm > 5


def hollow_box(outer, wall, open_top=False, open_bottom=False):
    """A box with a box-shaped cavity, built from wall slabs (no booleans needed)."""
    ox, oy, oz = outer
    parts = [
        box([wall, oy, oz], [-(ox - wall) / 2, 0, oz / 2]),
        box([wall, oy, oz], [(ox - wall) / 2, 0, oz / 2]),
        box([ox - 2 * wall, wall, oz], [0, -(oy - wall) / 2, oz / 2]),
        box([ox - 2 * wall, wall, oz], [0, (oy - wall) / 2, oz / 2]),
    ]
    if not open_bottom:
        parts.append(box([ox - 2 * wall, oy - 2 * wall, wall], [0, 0, wall / 2]))
    if not open_top:
        parts.append(box([ox - 2 * wall, oy - 2 * wall, wall], [0, 0, oz - wall / 2]))
    return trimesh.util.concatenate(parts)


def test_closed_hollow_box_is_a_resin_trap(printer):
    issues = run_checks(hollow_box([12, 12, 8], 1.5), printer)
    traps = [i for i in issues if i.kind == "resin_trap"]
    assert len(traps) == 1
    assert traps[0].layer == 30  # cavity starts at z = 1.5 mm
    assert traps[0].area_mm2 == pytest.approx(81, rel=0.02)
    # The lid joins the walls in its first layer, so it's a bridge, not an island.
    assert kinds(issues) == ["resin_trap"]


def test_cup_open_toward_vat_is_a_suction_cup(printer):
    # Closed at the bottom (plate side), open at the top: the cavity faces the vat floor.
    issues = run_checks(hollow_box([12, 12, 8], 1.5, open_top=True), printer)
    assert kinds(issues) == ["suction_cup"]
    assert issues[0].layer == 30 and issues[0].last_layer == 159


def test_cup_open_toward_plate_sits_sealed_on_the_plate(printer):
    # Open at the bottom, standing on the plate: the plate seals it for the whole print.
    issues = run_checks(hollow_box([12, 12, 8], 1.5, open_bottom=True), printer)
    assert kinds(issues) == ["resin_trap"]


def test_tube_on_the_plate_is_a_suction_cup(printer):
    # Plate below, vat floor above: a real cause of failed prints.
    issues = run_checks(trimesh.creation.annulus(r_min=3, r_max=6, height=5), printer)
    assert kinds(issues) == ["suction_cup"]
    assert issues[0].layer == 0 and issues[0].last_layer == 99


def test_tube_on_legs_is_clean(printer):
    tube = trimesh.creation.annulus(r_min=3, r_max=6, height=5)
    tube.apply_translation([0, 0, 2.5 + 2])
    legs = [box([1, 1, 2], [4.5 * np.cos(a), 4.5 * np.sin(a), 1]) for a in (0, 2.1, 4.2)]
    assert run_checks(trimesh.util.concatenate([tube] + legs), printer) == []


def test_tiny_islands_are_ignored(printer):
    base = box([10, 10, 2], [0, 0, 1])
    speck = box([0.05, 0.05, 0.5], [12, 0, 5])  # 0.0025 mm^2 (under the 0.01 mm^2 limit)
    real = box([0.2, 0.2, 0.5], [-12, 0, 5])  # 0.04 mm^2: reported
    issues = run_checks(trimesh.util.concatenate([base, speck, real]), printer)
    assert [i.kind for i in issues] == ["island"] and issues[0].x_mm < 0
