"""The parts of the window that don't need a display."""

import numpy as np
import pytest
import trimesh

from gooslicer.cli import build_parser, main
from gooslicer.gui import LayerFile, Options, fit_image, options_to_argv


def test_default_options_give_a_plain_slice():
    argv = options_to_argv(Options(models=["a.stl"]))
    assert argv == ["slice", "a.stl", "-p", "mars5ultra", "-r", "elegoo-standard-grey-0.05"]
    build_parser().parse_args(argv)


def test_all_options_parse():
    o = Options(models=["a.stl", "b.stl"], layer_height="0.03", anti_alias=4, copies=2, plate=True,
                hollow=True, wall="1.5", supports=True, lift="6", overrides="exposure.normal_s=2.4, bottom_layers=3",
                output_dir="/tmp/x", checks=False)
    args = build_parser().parse_args(options_to_argv(o))
    assert args.plate and args.copies == 2 and args.anti_alias == 4 and args.hollow == 1.5
    assert args.supports and args.lift == 6 and args.no_checks
    assert args.set == ["exposure.normal_s=2.4", "bottom_layers=3"]


def test_plate_only_when_more_than_one_part():
    assert "--plate" not in options_to_argv(Options(models=["a.stl"], plate=True))


def test_no_models_is_an_error():
    with pytest.raises(ValueError):
        options_to_argv(Options())


def test_layer_file_viewer(tmp_path):
    stl = tmp_path / "cube.stl"
    trimesh.creation.box([10, 10, 1]).export(stl)
    out = tmp_path / "cube.goo"
    assert main(["slice", str(stl), "-o", str(out), "--layer-height", "0.1", "--no-checks"]) == 0
    lf = LayerFile(out)
    assert len(lf) == 10 and "layer 1 / 10" in lf.describe(0)
    r0, r1, c0, c1 = lf.bounds()
    assert 500 <= r1 - r0 <= 580 and 500 <= c1 - c0 <= 580  # 10 mm = 556 px, sampled every 8
    img = fit_image(lf.image(0), 400, 300, (r0, r1, c0, c1), mirror_x=True)
    assert img.shape[0] <= 300 and img.shape[1] <= 400 and img.max() == 255


def test_support_and_compensation_options_parse():
    o = Options(models=["a.stl"], supports=True, orient=True, raft=False, bracing=False, branching=True,
                xy_mm="-0.03", z_bleed_mm="0.1")
    args = build_parser().parse_args(options_to_argv(o))
    assert args.orient and args.no_raft and args.no_bracing and args.branching
    assert "compensation.xy_mm=-0.03" in args.set and "compensation.z_bleed_mm=0.1" in args.set
    assert not any("elephant" in kv for kv in args.set)


def test_calibrate_argv():
    from gooslicer.gui import calibrate_argv
    args = build_parser().parse_args(calibrate_argv(Options(output_dir="/tmp/out")))
    assert args.command == "calibrate" and str(args.output) == "/tmp/out/calibration"
