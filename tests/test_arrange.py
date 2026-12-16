import numpy as np
import pytest
import trimesh

from gooslicer.arrange import arrange
from gooslicer.config import load_printer
from gooslicer.mesh import MeshError, place
from gooslicer.slice import Slicer


@pytest.fixture(scope="module")
def printer():
    return load_printer("mars5ultra")


def boxes(n, size=(20, 20, 10)):
    return [trimesh.creation.box(size) for _ in range(n)], [f"box{i}" for i in range(n)]


def footprint(m):
    return m.bounds[0][:2], m.bounds[1][:2]


def test_eighteen_cubes_fit_nineteen_dont(printer):
    # 6 per row (6 * 20 + 5 * 3 = 135 <= 153.36), 3 rows (3 * 20 + 2 * 3 = 66 <= 77.76).
    meshes, names = boxes(18)
    out, places = arrange(meshes, names, printer, 3.0)
    bx, by, _ = printer.build_volume_mm
    for m in out:
        lo, hi = footprint(m)
        assert lo[0] >= -bx / 2 - 1e-6 and hi[0] <= bx / 2 + 1e-6
        assert lo[1] >= -by / 2 - 1e-6 and hi[1] <= by / 2 + 1e-6
        assert m.bounds[0][2] == pytest.approx(0)
    for i in range(len(out)):
        for j in range(i + 1, len(out)):
            (alo, ahi), (blo, bhi) = footprint(out[i]), footprint(out[j])
            gap = np.maximum(alo - bhi, blo - ahi).max()
            assert gap >= 3.0 - 1e-6
    meshes, names = boxes(19)
    with pytest.raises(MeshError, match="18 of 19"):
        arrange(meshes, names, printer, 3.0)


def test_layout_is_centered(printer):
    out, _ = arrange(*boxes(2), printer, 4.0)
    allb = np.vstack([m.bounds for m in out])
    assert allb[:, 0].min() == pytest.approx(-allb[:, 0].max())
    assert allb[:, 1].min() == pytest.approx(-allb[:, 1].max())


def test_long_part_is_turned_to_fit(printer):
    long_part = trimesh.creation.box([10, 120, 5])  # deeper than the plate, fits sideways
    out, places = arrange([long_part], ["rail"], printer)
    size = out[0].bounds[1] - out[0].bounds[0]
    assert places[0].rotated and size[0] == pytest.approx(120)


def test_plate_slices_all_parts(printer):
    out, _ = arrange(*boxes(3, (10, 10, 2)), printer)
    combined = place(trimesh.util.concatenate(out), printer)
    s = Slicer(combined, printer, 0.05)
    px, py = printer.pixel_size_mm
    vol = sum(l.pixel_count for l in s) * px * py * 0.05
    assert vol == pytest.approx(3 * 200, rel=0.01)


def test_l_shapes_nest(printer):
    # Two L shapes whose bounding boxes (60 x 60) can't sit side by side on the
    # 77.76 mm deep plate in a 2 x 1 grid... but they interlock.
    def ell():
        a = trimesh.creation.box([60, 12, 5]); a.apply_translation([30, 6, 2.5])
        b = trimesh.creation.box([12, 60, 5]); b.apply_translation([6, 30, 2.5])
        return trimesh.boolean.union([a, b], engine="manifold")
    out, places = arrange([ell(), ell(), ell()], ["a", "b", "c"], printer, 2.0)
    assert len(out) == 3
    for i in range(3):
        for j in range(i + 1, 3):
            # No overlap of the actual solids (check by footprint cells, finer than spacing).
            from gooslicer.arrange import footprint
            ai, aj = out[i], out[j]
            lo = np.minimum(ai.bounds[0], aj.bounds[0])
            grid = 0.25
            def cells(m):
                fp = footprint(m, grid)
                r0, c0 = ((m.bounds[0][:2] - lo[:2]) / grid).round().astype(int)[::-1]
                return {(r0 + r, c0 + c) for r, c in zip(*np.nonzero(fp))}
            assert len(cells(ai) & cells(aj)) < 50  # only the 1-cell margins of the footprints may touch
