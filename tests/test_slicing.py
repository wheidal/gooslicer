
import numpy as np
import pytest
import trimesh

from gooslicer.config import load_printer
from gooslicer.mesh import MeshError, place, transform
from gooslicer.slice import Slicer

LH = 0.05


@pytest.fixture(scope="module")
def printer():
    return load_printer("mars5ultra")


def sliced_volume(mesh, printer, lh=LH):
    s = Slicer(place(mesh, printer), printer, lh)
    px, py = printer.pixel_size_mm
    return sum(layer.pixel_count for layer in s) * px * py * lh, s


def assert_close(actual, expected, rel=0.01):
    assert actual == pytest.approx(expected, rel=rel), f"{actual} vs {expected}"


def test_cube_volume_and_layer_count(printer):
    vol, s = sliced_volume(trimesh.creation.box([10, 10, 10]), printer)
    assert s.num_layers == 200
    assert_close(vol, 1000)


def test_cube_every_layer_is_a_square(printer):
    s = Slicer(place(trimesh.creation.box([10, 10, 10]), printer), printer, LH)
    side = 10 / 0.018  # 555.6 px
    for i in (0, 100, 199):
        layer = s.layer(i)
        h, w = layer.mask.shape
        assert abs(h - side) <= 1 and abs(w - side) <= 1
        assert layer.mask.all()


def test_sphere_volume(printer):
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=10)
    vol, _ = sliced_volume(mesh, printer)
    assert_close(vol, mesh.volume)


def test_tube_has_hole(printer):
    mesh = trimesh.creation.annulus(r_min=4, r_max=8, height=6)
    vol, s = sliced_volume(mesh, printer)
    assert_close(vol, mesh.volume)
    layer = s.layer(s.num_layers // 2)
    h, w = layer.mask.shape
    assert not layer.mask[h // 2, w // 2]  # center is empty


def test_overlapping_shells_are_a_union(printer):
    a = trimesh.creation.box([10, 10, 10])
    b = trimesh.creation.box([10, 10, 10])
    b.apply_translation([5, 0, 0])
    both = trimesh.util.concatenate([a, b])  # two overlapping shells, no boolean union
    vol, _ = sliced_volume(both, printer)
    assert_close(vol, 15 * 10 * 10)


def test_inverted_normals_still_fill(printer):
    mesh = trimesh.creation.box([10, 10, 10])
    mesh.invert()
    vol, _ = sliced_volume(mesh, printer)
    assert_close(vol, 1000)


def test_vertices_exactly_on_cutting_planes(printer):
    # Height 1.025 puts vertices at z values that coincide with layer cuts.
    mesh = trimesh.creation.box([5, 5, 1.025])
    vol, s = sliced_volume(mesh, printer)
    assert s.num_layers == 20  # cuts at 0.025 ... 0.975; a cut at 1.025 would hit the very top
    assert all(layer.mask.all() for layer in s)


def test_rotation_swaps_extents():
    mesh = trimesh.creation.box([20, 10, 5])
    rotated = transform(mesh, rotate_deg=(0, 0, 90))
    size = rotated.bounds[1] - rotated.bounds[0]
    assert np.allclose(size, [10, 20, 5])


def test_scale():
    mesh = transform(trimesh.creation.box([10, 10, 10]), scale=(2, 1, 0.5))
    assert np.allclose(mesh.bounds[1] - mesh.bounds[0], [20, 10, 5])


def test_place_centers_and_drops_to_plate(printer):
    mesh = trimesh.creation.box([10, 10, 10])
    mesh.apply_translation([30, -12, 7])
    placed = place(mesh, printer)
    assert np.allclose(placed.bounds[0], [-5, -5, 0])
    moved = place(mesh, printer, offset_xy=(20, 10))
    assert np.allclose(moved.bounds.mean(axis=0)[:2], [20, 10])


def test_too_big_is_rejected(printer):
    with pytest.raises(MeshError):
        place(trimesh.creation.box([100, 100, 10]), printer)


def test_off_plate_is_rejected(printer):
    with pytest.raises(MeshError):
        place(trimesh.creation.box([10, 10, 10]), printer, offset_xy=(75, 0))


def test_lcd_orientation(printer):
    # A model moved to +X, +Y must light pixels right of center and above it (low rows).
    s = Slicer(place(trimesh.creation.box([4, 4, 1]), printer, offset_xy=(30, 20)), printer, LH)
    layer = s.layer(0)
    assert layer.col0 > printer.width / 2
    assert layer.row0 + layer.mask.shape[0] < printer.height / 2


def test_sliver_on_top_adds_no_layer(printer):
    # Like Elegoo's ROOK.stl: 50.0003 mm tall must give 1000 layers, not 1001.
    s = Slicer(place(trimesh.creation.box([5, 5, 50.0003]), printer), printer, LH)
    assert s.num_layers == 1000
    assert s.layer(999).mask.all()


@pytest.mark.parametrize("ext", ["stl", "3mf", "obj", "ply"])
def test_model_formats(tmp_path, ext):
    from gooslicer.mesh import load_mesh
    a = trimesh.creation.box([10, 10, 10])
    b = trimesh.creation.box([4, 4, 4])
    b.apply_translation([20, 0, 0])
    path = tmp_path / f"two.{ext}"
    trimesh.Scene([a, b]).export(path) if ext != "stl" else trimesh.util.concatenate([a, b]).export(path)
    m = load_mesh(path)
    assert m.volume == pytest.approx(1000 + 64, rel=1e-6)
    assert m.bounds[1][0] == pytest.approx(22)


def test_3mf_in_centimetres(tmp_path):
    import re
    import zipfile
    from gooslicer.mesh import load_mesh
    mm = tmp_path / "mm.3mf"
    trimesh.Scene([trimesh.creation.box([1, 2, 3])]).export(mm)
    cm = tmp_path / "cm.3mf"
    with zipfile.ZipFile(mm) as src, zipfile.ZipFile(cm, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename.endswith(".model"):
                text = data.decode()
                text = re.sub(r'unit="[a-z]+"', 'unit="centimeter"', text) if "unit=" in text else \
                    text.replace("<model ", '<model unit="centimeter" ', 1)
                data = text.encode()
            dst.writestr(item, data)
    assert load_mesh(cm).extents == pytest.approx([10, 20, 30])


def test_unknown_format(tmp_path):
    from gooslicer.mesh import MeshError, load_mesh
    p = tmp_path / "x.step"
    p.write_text("nope")
    with pytest.raises(MeshError, match="supported: STL, 3MF"):
        load_mesh(p)
