import json

import numpy as np
import pytest
import trimesh

from gooslicer.calibrate import compute, exposure_series, calibration_part
from gooslicer.cli import area_analysis, main
from gooslicer.compensate import compensate, offset_layer, offset_px
from gooslicer.config import load_printer, load_resin
from gooslicer.estimate import layer_settings, print_time_s
from gooslicer.formats import goo
from gooslicer.mesh import place
from gooslicer.slice import Slicer

PX = 0.018


@pytest.fixture(scope="module")
def printer():
    return load_printer("mars5ultra")


def resin(*sets):
    return load_resin("elegoo-standard-grey-0.05", list(sets))


def square_layer(printer, aa=1, index=20):
    m = place(trimesh.creation.box([10, 10, 2]), printer)
    return Slicer(m, printer, 0.05, antialias=aa).layer(index)


def width_px(layer):
    return np.count_nonzero(layer.mask.any(axis=0))


def test_offset_grows_and_shrinks_by_whole_pixels(printer):
    layer = square_layer(printer)
    w = width_px(layer)
    assert width_px(offset_layer(layer, 3, printer)) == w + 6
    assert width_px(offset_layer(layer, -3, printer)) == w - 6
    # Holes: growing the part shrinks a hole.
    ring = trimesh.creation.annulus(r_min=2, r_max=5, height=2, sections=128)
    lay = Slicer(place(ring, printer), printer, 0.05).layer(20)
    grown = offset_layer(lay, 5, printer)
    hole = lambda l: np.count_nonzero(~l.mask[l.mask.shape[0] // 2, :] & (np.cumsum(l.mask[l.mask.shape[0] // 2, :]) > 0)
                                       & (np.cumsum(l.mask[l.mask.shape[0] // 2, ::-1])[::-1] > 0))
    assert hole(grown) == hole(lay) - 10


def test_offset_with_anti_aliasing(printer):
    layer = square_layer(printer, aa=4)
    out = offset_layer(layer, -2, printer)
    assert out.gray is not None and width_px(out) == width_px(layer) - 4


def test_offset_px_and_elephant_foot(printer):
    r = resin("compensation.xy_mm=-0.036", "compensation.elephant_foot_mm=0.09")
    assert offset_px(50, r, printer) == -2
    assert offset_px(0, r, printer) == -7  # bottom layers: -0.036 - 0.09 = -0.126 mm
    tr = [offset_px(i, r, printer) for i in range(r.bottom_layers, r.bottom_layers + r.transition_layers + 1)]
    assert tr == sorted(tr) and -7 < tr[0] and tr[-1] == -2  # fades out over the transition layers


def test_no_compensation_by_default(printer):
    layer = square_layer(printer)
    assert compensate(layer, resin(), printer) is layer


def test_dynamic_settings():
    r = resin()
    assert r.dynamic is None
    assert layer_settings(30, r, 5000).after_retract_s == r.wait["after_retract_s"]
    with pytest.raises(Exception):
        resin("dynamic.area_low_mm2=10")  # [dynamic] isn't in the profile: rejected as a typo
    from gooslicer.config import Dynamic
    from dataclasses import replace
    r = replace(r, dynamic=Dynamic(200, 2000, 1.0, 0.5))
    small, mid, big = (layer_settings(30, r, a) for a in (100, 1100, 9000))
    assert small.after_retract_s == r.wait["after_retract_s"]
    assert mid.after_retract_s == pytest.approx(r.wait["after_retract_s"] + 0.5)
    assert big.lift.speed_mm_min[0] == pytest.approx(r.lift.speed_mm_min[0] * 0.5)
    assert layer_settings(0, r, 9000).after_retract_s == r.wait["bottom_after_retract_s"]  # bottom layers unchanged
    assert print_time_s(100, r, load_printer("mars5ultra"), [9000] * 100) > print_time_s(100, r, load_printer("mars5ultra"))


def test_area_analysis():
    a = area_analysis([100, 100, 100, 100, 150, 900, 900, 400], skip=2)
    assert a["largest_mm2"] == 900 and a["largest_layer"] == 5
    assert a["largest_increase_mm2"] == 750 and a["largest_increase_layer"] == 5
    assert area_analysis([], 2)["largest_layer"] is None


def test_slice_applies_compensation(tmp_path, printer):
    stl = tmp_path / "cube.stl"
    trimesh.creation.box([10, 10, 1]).export(stl)
    sizes = {}
    for name, sets in (("plain", []), ("comp", ["compensation.xy_mm=-0.054", "compensation.elephant_foot_mm=0.054"])):
        out = tmp_path / f"{name}.goo"
        args = ["slice", str(stl), "-o", str(out), "--no-checks"] + [a for s in sets for a in ("--set", s)]
        assert main(args) == 0
        header, layers, _ = goo.read_file(out)
        w = lambda i: np.count_nonzero(goo.decode_image(layers[i].data, printer.width, printer.height).any(axis=0))
        sizes[name] = (w(0), w(19))
    assert sizes["comp"][1] == sizes["plain"][1] - 6  # 3 px each side
    assert sizes["comp"][0] == sizes["plain"][0] - 12  # bottom: 6 px each side


def test_calibration_part():
    m = calibration_part("2.5")
    assert m.is_watertight
    assert m.bounds[1][2] == pytest.approx(7.0)
    assert exposure_series(2.5) == [2.0, 2.3, 2.6, 2.9, 3.2]


def test_compute_results():
    r = compute((10.08, 10.06), 44.31, 1.18, 0.05)
    assert r.xy_mm == pytest.approx(-0.035)
    assert r.elephant_foot_mm == pytest.approx(0.12)
    assert r.bleed_mm == pytest.approx(0.18)
    assert compute(base_mm=43.9).elephant_foot_mm == 0  # never negative


def test_calibrate_command(tmp_path, capsys):
    out = tmp_path / "cal"
    assert main(["calibrate", "-o", str(out), "--exposures", "2.4"]) == 0
    assert (out / "calibration-2.4s.goo").exists() and (out / "README.txt").exists()
    header, layers, _ = goo.read_file(out / "calibration-2.4s.goo")
    assert layers[-1].definition["exposure_s"] == pytest.approx(2.4)
    capsys.readouterr()
    assert main(["calibrate", "--square", "10.04", "--base", "44.2"]) == 0
    text = capsys.readouterr().out
    assert "xy_mm = -0.02" in text and "elephant_foot_mm = 0.08" in text
