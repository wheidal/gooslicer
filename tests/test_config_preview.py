import pytest

from gooslicer.config import ProfileError, apply_overrides, load_printer, load_resin
from gooslicer.preview import contact_sheet_indices, parse_layer_spec


def test_builtin_profiles_load():
    p = load_printer("mars5ultra")
    assert p.resolution == (8520, 4320)
    assert p.build_volume_mm[0] == pytest.approx(8520 * 0.018)
    r = load_resin("elegoo-test-0.05")
    assert not r.placeholder and r.layer_height_mm == 0.05
    assert r.bottom_layers == 2 and r.transition_layers == 5


def test_unknown_profile():
    with pytest.raises(ProfileError):
        load_printer("nope")


def test_overrides():
    d = {"layer_height_mm": 0.05, "exposure": {"normal_s": 2.5}, "lift": {"distance_mm": [3, 4]}}
    out = apply_overrides(d, ["exposure.normal_s=2.4", "lift.distance_mm=[2, 5]", "layer_height_mm=0.03"])
    assert out["exposure"]["normal_s"] == 2.4
    assert out["lift"]["distance_mm"] == [2, 5]
    assert out["layer_height_mm"] == 0.03
    assert d["exposure"]["normal_s"] == 2.5  # original untouched


@pytest.mark.parametrize("bad", ["exposure.nope=1", "nosection.x=1", "noequals"])
def test_bad_overrides(bad):
    with pytest.raises(ProfileError):
        apply_overrides({"exposure": {"normal_s": 1}}, [bad])


def test_layer_spec():
    assert parse_layer_spec("0,3-5,every:10", 25) == [0, 3, 4, 5, 10, 20]
    assert parse_layer_spec("all", 3) == [0, 1, 2]
    assert parse_layer_spec("999", 10) == []
    with pytest.raises(ValueError):
        parse_layer_spec("x", 10)


def test_contact_sheet_indices():
    idx = contact_sheet_indices(1000)
    assert idx[0] == 0 and idx[-1] == 999 and len(idx) == 12
    assert contact_sheet_indices(5) == [0, 1, 2, 3, 4]
