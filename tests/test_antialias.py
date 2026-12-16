import numpy as np
import pytest
import trimesh

from gooslicer.config import load_printer
from gooslicer.export import encode_layer, lcd_image
from gooslicer.formats import goo
from gooslicer.hollow import hollow
from gooslicer.mesh import place
from gooslicer.raster import rasterize, rasterize_aa
from gooslicer.slice import Slicer


@pytest.fixture(scope="module")
def printer():
    return load_printer("mars5ultra")


def test_ss1_threshold_matches_the_plain_fill(printer):
    # With one sample per row, "at least half covered" is "center inside" except on exact ties.
    s = Slicer(place(trimesh.creation.icosphere(3, radius=8), printer, (11.3, -4.7)), printer, 0.05)
    for z in (0.33, 4.0, 7.9):
        segs = s.segments(z)
        mask, r0, c0 = rasterize(segs, printer)
        gray, gr0, gc0 = rasterize_aa(segs, printer, 1)
        full_a = np.zeros((printer.height, printer.width), bool)
        full_a[r0 : r0 + mask.shape[0], c0 : c0 + mask.shape[1]] = mask
        full_b = np.zeros((printer.height, printer.width), bool)
        full_b[gr0 : gr0 + gray.shape[0], gc0 : gc0 + gray.shape[1]] = gray >= 128
        assert np.count_nonzero(full_a != full_b) <= 0.001 * np.count_nonzero(full_a)


def test_aa_exact_on_axis_aligned_square(printer):
    # A 1.009 mm square placed off the pixel grid: total coverage must equal its area.
    sq = trimesh.creation.box([1.009, 1.009, 1])
    s = Slicer(place(sq, printer, (0.0047, 0.0031)), printer, 0.05, antialias=8)
    px, py = printer.pixel_size_mm
    area = s.layer(3).lit_pixels * px * py
    assert area == pytest.approx(1.009**2, rel=0.002)


@pytest.mark.parametrize("ss", [2, 4, 8])
def test_aa_volume_and_gray_edges(printer, ss):
    mesh = trimesh.creation.cylinder(radius=6, height=2, sections=256)
    s = Slicer(place(mesh, printer), printer, 0.05, antialias=ss)
    px, py = printer.pixel_size_mm
    vol = sum(layer.lit_pixels for layer in s) * px * py * 0.05
    assert vol == pytest.approx(mesh.volume, rel=0.003)
    g = s.layer(10).gray
    levels = np.unique(g)
    assert 0 in levels and 255 in levels
    assert len(levels) > min(ss * ss, 10)  # in-between grays on the round edge


def test_aa_edges_are_more_accurate(printer):
    # A circle of radius 6.0005 mm: the binary fill is off by up to a pixel; AA should be closer.
    mesh = trimesh.creation.cylinder(radius=6, height=1, sections=512)
    errs = {}
    for ss in (1, 4):
        s = Slicer(place(mesh, printer), printer, 0.05, antialias=ss)
        px, py = printer.pixel_size_mm
        errs[ss] = abs(s.layer(5).lit_pixels * px * py - mesh.volume / 1.0)
    assert errs[4] <= errs[1]


def test_aa_layer_encodes_and_decodes(printer):
    s = Slicer(place(trimesh.creation.icosphere(3, radius=5), printer, (-20, 10)), printer, 0.05, antialias=4)
    layer = s.layer(100)
    data = encode_layer(layer, printer)
    assert data == goo.encode_image(lcd_image(layer, printer))
    assert np.array_equal(goo.decode_image(data, printer.width, printer.height), lcd_image(layer, printer))


def test_hollowing_clears_gray_pixels(printer):
    mesh = place(trimesh.creation.box([16, 16, 16]), printer)
    h = hollow(mesh, printer, wall_mm=2.0, holes="none")
    s = Slicer(mesh, printer, 0.1, antialias=4)
    layer = h.apply(s.layer(80), printer)
    rows, cols = layer.gray.shape
    center = layer.gray[rows // 2 - 50 : rows // 2 + 50, cols // 2 - 50 : cols // 2 + 50]
    assert not center.any() and not layer.mask[rows // 2, cols // 2]
    assert (layer.gray[layer.mask] >= 128).all()
