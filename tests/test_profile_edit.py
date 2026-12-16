import pytest

from gooslicer.config import ProfileError, _find, resin_from_file
from gooslicer.profile_edit import read_values, save_resin, update_text

BASE = "elegoo-standard-grey-0.05"


def test_update_keeps_comments_and_adds_keys():
    text = 'name = "x"  # the name\n\n[exposure]\nnormal_s = 2.5   # seconds\n\n[wait]\nafter_retract_s = 0.5\n'
    out = update_text(text, {("exposure", "normal_s"): 2.3, ("", "bottle_g"): 500.0,
                             ("wait", "before_lift_s"): 1.0, ("compensation", "xy_mm"): -0.02})
    assert "normal_s = 2.3   # seconds" in out
    assert 'name = "x"  # the name' in out
    assert out.index("bottle_g = 500.0") < out.index("[exposure]")
    assert out.index("before_lift_s = 1.0") > out.index("[wait]")
    assert "[compensation]\nxy_mm = -0.02" in out


def test_save_resin(tmp_path):
    dest = save_resin(BASE, "mine", {("exposure", "normal_s"): "2.3", ("", "name"): "Mine"}, tmp_path)
    r = resin_from_file(dest, "mine")
    assert r.exposure_s == 2.3 and r.name == "Mine"
    assert "STARTING POINT" in dest.read_text()  # the original comments are kept
    assert read_values(dest.read_text())[("exposure", "normal_s")] == "2.3"
    assert _find("resins", BASE).read_text().count("normal_s = 2.5") == 1  # built-in untouched


def test_save_resin_refuses_bad_values(tmp_path):
    with pytest.raises(ProfileError):
        save_resin(BASE, "bad", {("exposure", "normal_s"): "-1"}, tmp_path)
    with pytest.raises(ProfileError):
        save_resin(BASE, "bad", {("exposure", "normal_s"): "fast"}, tmp_path)
    with pytest.raises(ProfileError):
        save_resin(BASE, "../escape", {}, tmp_path)
    assert not list(tmp_path.rglob("*.toml*"))
