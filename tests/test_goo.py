import dataclasses
from pathlib import Path

import numpy as np
import pytest
import trimesh

from gooslicer.config import load_printer, load_resin
from gooslicer.estimate import layer_settings, print_time_s
from gooslicer.export import header_fields, layer_definition, lcd_image
from gooslicer.formats import goo
from gooslicer.mesh import load_mesh, place
from gooslicer.render import render_thumbnail
from gooslicer.slice import Slicer

REF = Path(__file__).parent.parent / "reference"
needs_ref = pytest.mark.skipif(not (REF / "ROOK.goo").is_file(), reason="Elegoo reference files not present")


def test_rle_roundtrip_binary_and_gray():
    rng = np.random.default_rng(1)
    img = np.zeros((300, 700), dtype=np.uint8)
    img[50:250, 100:600] = 255
    img[100:110, :] = rng.integers(0, 256, size=(10, 700), dtype=np.uint8)  # gray noise
    img[-1, -1] = 7
    assert np.array_equal(goo.decode_image(goo.encode_image(img), 700, 300), img)


@pytest.mark.parametrize("run", [1, 15, 16, 4095, 4096, (1 << 20) - 1, 1 << 20, 3_000_000])
def test_run_length_boundaries(run):
    img = np.zeros(run + 3, dtype=np.uint8)
    img[1 : run + 1] = 255
    data = goo.encode_image(img.reshape(1, -1))
    assert np.array_equal(goo.decode_image(data, run + 3, 1).ravel(), img)


def test_checksum_mismatch_is_detected():
    data = bytearray(goo.encode_image(np.full((4, 4), 255, dtype=np.uint8)))
    data[-1] ^= 1
    with pytest.raises(goo.GooError):
        goo.decode_image(bytes(data), 4, 4)


def test_version_field_is_full_width():
    p, r = load_printer("mars5ultra"), load_resin("elegoo-test-0.05")
    thumb_s = np.zeros((116, 116, 3), dtype=np.uint8)
    thumb_b = np.zeros((290, 290, 3), dtype=np.uint8)
    data = goo.pack_header(dict(header_fields(p, r, 0.05, 1, 1.0, 1.0), layer_content_offset=goo.HEADER_SIZE),
                           thumb_s, thumb_b)
    assert data[:4] == b"V3.0" and data[4:12] == goo.MAGIC


def test_write_then_read(tmp_path):
    p, r = load_printer("mars5ultra"), load_resin("elegoo-test-0.05")
    mesh = place(trimesh.creation.box([10, 6, 0.5]), p, offset_xy=(20, 10))
    s = Slicer(mesh, p, 0.05)
    out = tmp_path / "box.goo"
    with goo.GooWriter(out) as w:
        images = []
        for layer in s:
            img = lcd_image(layer, p)
            images.append(img)
            w.add_layer(layer_definition((layer.index + 1) * 0.05, layer_settings(layer.index, r)), img)
        w.finish(header_fields(p, r, 0.05, s.num_layers, print_time_s(s.num_layers, r, p), 30.0),
                 render_thumbnail(mesh, goo.SMALL_PREVIEW), render_thumbnail(mesh, goo.BIG_PREVIEW))
    assert not (tmp_path / "box.goo.part").exists()
    header, layers, ending = goo.read_file(out)
    assert ending == goo.ENDING
    assert header.fields["total_layers"] == s.num_layers == 10
    assert header.fields["version"] == "V3.0" and header.fields["x_mirror"] is True
    for img, layer in zip(images, layers):
        assert np.array_equal(goo.decode_image(layer.data, p.width, p.height), img)
    # Model is at +X on the plate; with X mirrored it must appear in the left half of the image.
    ys, xs = np.nonzero(images[0])
    assert xs.max() < p.width / 2


def test_unfinished_file_is_removed(tmp_path):
    out = tmp_path / "x.goo"
    with pytest.raises(RuntimeError):
        with goo.GooWriter(out) as w:
            w.add_layer(layer_definition(0.05, layer_settings(0, load_resin("elegoo-test-0.05"))),
                        np.zeros((4, 4), dtype=np.uint8))
            raise RuntimeError("interrupted")
    assert not out.exists() and not (tmp_path / "x.goo.part").exists()


@needs_ref
def test_reference_reencodes_byte_identical():
    header, layers, ending = goo.read_file(REF / "ROOK.goo")
    assert ending == goo.ENDING
    W, H = header.fields["x_resolution"], header.fields["y_resolution"]
    for layer in layers[::97]:
        assert goo.encode_image(goo.decode_image(layer.data, W, H)) == layer.data


@needs_ref
def test_reference_settings_reproduced():
    header, layers, _ = goo.read_file(REF / "ROOK.goo")
    p, r = load_printer("mars5ultra"), load_resin("elegoo-test-0.05")
    for i, layer in enumerate(layers[:12]):
        assert layer_settings(i, r).exposure_s == pytest.approx(layer.definition["exposure_s"], abs=1e-4)
    # CHITUBOX's estimate: our formula with its per-layer constant and no start time
    chitubox = dataclasses.replace(p, extra_layer_time_s=2.6637, start_time_s=0.0)
    assert round(print_time_s(len(layers), r, chitubox)) == header.fields["printing_time_s"]
    # the real print took 2 h 12 min (7930 s) on firmware V1.5.1
    assert print_time_s(len(layers), r, p) == pytest.approx(7930, abs=60)
    ours = header_fields(p, r, 0.05, 1000, 5881, header.fields["total_volume_mm3"])
    skip = {"software_info", "software_version", "file_time", "profile_name", "layer_content_offset",
            "total_price", "total_weight_g"}
    for k, v in header.fields.items():
        if k not in skip:
            assert ours[k] == pytest.approx(v, rel=1e-5) if isinstance(v, float) else ours[k] == v, k


@needs_ref
def test_slicing_matches_chitubox():
    p = load_printer("mars5ultra")
    header, layers, _ = goo.read_file(REF / "ROOK.goo")
    s = Slicer(place(load_mesh(REF / "ROOK.stl"), p), p, header.fields["layer_thickness_mm"])
    assert s.num_layers == len(layers)
    for i in (0, 250, 500, 999):
        theirs = goo.decode_image(layers[i].data, p.width, p.height)
        ours = lcd_image(s.layer(i), p)
        lit = np.count_nonzero(theirs)
        assert abs(np.count_nonzero(ours) - lit) / lit < 0.001
        assert np.count_nonzero(ours != theirs) / lit < 0.02  # edge pixels only


def test_encode_region_matches_full_image():
    rng = np.random.default_rng(7)
    W, H = 300, 120
    cases = [(0, 0, 120, 300), (10, 0, 30, 300), (0, 250, 20, 50), (40, 37, 50, 80), (119, 299, 1, 1)]
    for row0, col0, h, w in cases:
        region = np.where(rng.random((h, w)) < 0.5, 255, 0).astype(np.uint8)
        region[: h // 2, : w // 2] = 255  # long runs, including across row ends when w == W
        full = np.zeros((H, W), dtype=np.uint8)
        full[row0 : row0 + h, col0 : col0 + w] = region
        assert goo.encode_region(region, row0, col0, W, H) == goo.encode_image(full), (row0, col0, h, w)
    empty = np.zeros((H, W), dtype=np.uint8)
    assert goo.encode_region(np.zeros((0, 0), np.uint8), 0, 0, W, H) == goo.encode_image(empty)


def test_slicer_layers_encode_like_full_images():
    p = load_printer("mars5ultra")
    from gooslicer.export import encode_layer
    s = Slicer(place(trimesh.creation.annulus(r_min=3, r_max=7, height=1), p, offset_xy=(30, -10)), p, 0.05)
    for layer in (s.layer(0), s.layer(10)):
        assert encode_layer(layer, p) == goo.encode_image(lcd_image(layer, p))


@needs_ref
def test_reference_reencodes_from_region():
    header, layers, _ = goo.read_file(REF / "ROOK.goo")
    W, H = header.fields["x_resolution"], header.fields["y_resolution"]
    for layer in layers[::111]:
        img = goo.decode_image(layer.data, W, H)
        ys, xs = np.nonzero(img)
        r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        assert goo.encode_region(img[r0:r1, c0:c1], r0, c0, W, H) == layer.data
