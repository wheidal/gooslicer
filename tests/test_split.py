import numpy as np
import pytest
import trimesh

from gooslicer.cli import main
from gooslicer.config import load_printer
from gooslicer.mesh import MeshError
from gooslicer.split import needs_split, plan, split


@pytest.fixture
def printer():
    return load_printer("mars5ultra")


def test_plan(printer):
    assert plan((100, 60, 30), printer) == (False, (1, 1, 1))
    assert plan((60, 100, 30), printer) == (True, (1, 1, 1))  # turning is enough
    assert plan((200, 60, 30), printer) == (False, (2, 1, 1))
    assert plan((50, 50, 300), printer) == (False, (1, 1, 2))
    assert plan((50, 50, 150), printer, z_reserved=7)[1] == (1, 1, 1)
    assert plan((50, 50, 160), printer, z_reserved=7)[1] == (1, 1, 2)


def test_split_box_with_pegs(printer):
    box = trimesh.creation.box([200, 60, 30])
    r = split(box, printer)
    assert len(r.pieces) == 2 and len(r.cuts) == 1
    assert all(p.is_watertight for p in r.pieces)
    assert all(not needs_split(p, printer) for p in r.pieces)
    cut = r.cuts[0]
    assert len(cut.pegs) == 2 and cut.peg_diameter_mm == 3.0 and abs(cut.from_end_mm - 100) < 1e-6
    # The peg piece sticks out past the cut; the other has holes (less volume than half).
    lens = sorted(p.extents[0] for p in r.pieces)
    assert abs(lens[0] - 100) < 1e-6 and lens[1] > 103
    vols = sorted(abs(p.volume) for p in r.pieces)
    assert vols[0] < 100 * 60 * 30 < vols[1]


def test_thin_wall_gets_no_pegs(printer):
    tube = trimesh.creation.annulus(r_min=20, r_max=23, height=200)
    r = split(tube, printer)
    assert len(r.pieces) == 2 and not r.cuts[0].pegs and "no pegs" in r.cuts[0].describe()


def test_open_mesh_refused(printer):
    box = trimesh.creation.box([200, 60, 30])
    box.update_faces(np.arange(len(box.faces)) != 0)
    with pytest.raises(MeshError, match="closed"):
        split(box, printer)


def test_slice_split(tmp_path):
    trimesh.creation.box([200, 60, 30]).export(tmp_path / "long.stl")
    out = tmp_path / "out"
    assert main(["slice", str(tmp_path / "long.stl"), "--split", "-o", str(out), "--no-checks"]) == 0
    assert sorted(p.name for p in out.glob("*.goo")) == ["long_part1.goo", "long_part2.goo"]
    assert len(list((out / "long_parts").glob("*.stl"))) == 2
    # Without --split it's refused.
    assert main(["slice", str(tmp_path / "long.stl"), "-o", str(tmp_path / "x"), "--no-checks"]) == 1
