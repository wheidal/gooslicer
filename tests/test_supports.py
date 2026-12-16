import numpy as np
import pytest
import trimesh

from gooslicer.checks import Checker
from gooslicer.config import load_printer
from gooslicer.mesh import place
from gooslicer.slice import Slicer
from gooslicer.supports import SupportSettings, frustum, generate, lift

LH = 0.1


@pytest.fixture(scope="module")
def printer():
    return load_printer("mars5ultra")


def supported(mesh, printer, **kw):
    s = SupportSettings(**kw)
    model = lift(place(mesh, printer), s)
    res = generate(model, s)
    combined = trimesh.util.concatenate([model] + ([res.mesh] if res.mesh else []))
    sl = Slicer(combined, printer, LH)
    c = Checker(printer)
    for layer in sl:
        c.add(layer)
    return model, res, c.finish()


def box(size, at):
    b = trimesh.creation.box(size)
    b.apply_translation(at)
    return b


def test_frustum_is_closed_and_outward():
    m = frustum(np.zeros(3), np.array([0, 0, 2.0]), 1.0, 0.5, sections=24)
    assert m.is_watertight and m.volume > 0
    assert m.volume == pytest.approx(np.pi * 2 / 3 * (1 + 0.5 + 0.25), rel=0.02)


def test_lifted_cube_without_supports_is_an_island(printer):
    model = lift(place(trimesh.creation.box([10, 10, 5]), printer), SupportSettings())
    sl = Slicer(model, printer, LH)
    c = Checker(printer)
    for layer in sl:
        c.add(layer)
    assert [i.kind for i in c.finish()] == ["island"]


def test_supported_cube_has_no_islands(printer):
    model, res, issues = supported(trimesh.creation.box([12, 12, 5]), printer)
    assert model.bounds[0][2] == pytest.approx(5.0)
    assert res.on_plate >= 16 and res.on_model == 0  # about one per 3 x 3 mm
    assert [i for i in issues if i.kind == "island"] == []


def test_overhang_above_a_lower_part_stands_on_the_model(printer):
    # A low block, and a shelf floating 6 mm above its right half.
    low = box([20, 10, 4], [0, 0, 2])
    pillar = box([4, 10, 12], [-8, 0, 6])  # holds the shelf up on the left
    shelf = box([20, 10, 2], [0, 0, 13])
    model, res, issues = supported(trimesh.util.concatenate([low, pillar, shelf]), printer, lift_mm=5)
    assert res.on_model > 0  # under the shelf there's the low block, not the plate
    assert [i for i in issues if i.kind == "island"] == []


def test_sphere_low_point_is_supported(printer):
    model, res, issues = supported(trimesh.creation.icosphere(3, radius=6), printer)
    assert res.on_plate > 0
    assert [i for i in issues if i.kind == "island"] == []


def test_steep_walls_need_no_supports(printer):
    # A cylinder standing upright: only the flat bottom needs support, not the sides.
    model, res, _ = supported(trimesh.creation.cylinder(radius=3, height=10, sections=64), printer)
    pts = res.on_plate
    assert 2 <= pts <= 12


def test_short_gap_gets_a_strut(printer):
    # A shelf 2 mm above a lower block: too short for a full support, gets a strut.
    low = box([12, 10, 4], [0, 0, 2])
    pillar = box([3, 10, 8], [-7.5, 0, 4])
    shelf = box([12, 10, 2], [0, 0, 7])
    model, res, issues = supported(trimesh.util.concatenate([low, pillar, shelf]), printer)
    assert res.on_model > 0
    assert [i for i in issues if i.kind == "island"] == []


def test_cli_supports_with_hollowing(tmp_path, printer):
    from gooslicer.cli import main
    stl = tmp_path / "ball.stl"
    trimesh.creation.icosphere(3, radius=8).export(stl)
    report = tmp_path / "r.json"
    code = main(["slice", str(stl), "--supports", "--hollow", "2", "--layer-height", "0.1",
                 "-o", str(tmp_path / "ball.goo"), "--report", str(report), "--strict"])
    import json
    r = json.loads(report.read_text())["models"][0]
    assert code == 0, r.get("issues")
    assert r["supports"]["on_plate"] > 0 and len(r["hollow"]["drain_holes"]) == 2


def tall_model():
    shelf = box([30, 20, 3], [0, 0, 25])
    post = trimesh.creation.cylinder(radius=2, height=25, sections=48)
    post.apply_translation([-13, 0, 12.5])
    return trimesh.util.concatenate([shelf, post])


def test_raft_is_under_all_pillars(printer):
    s = SupportSettings(lift_mm=8)
    model = lift(place(tall_model(), printer), s)
    res = generate(model, s)
    assert res.rafts == 1
    sl = Slicer(trimesh.util.concatenate([model, res.mesh]), printer, LH)
    first = sl.layer(0)
    # The raft covers every pillar's footprint, so layer 0 is one solid region.
    import cv2
    n, _ = cv2.connectedComponents(first.mask.view(np.uint8))
    assert n == 2


def test_braces_and_branches(printer):
    s = SupportSettings(lift_mm=8)
    model = lift(place(tall_model(), printer), s)
    plain = generate(model, s)
    assert plain.braces > 0 and plain.trunks == 0
    s_branch = SupportSettings(lift_mm=8, branching=True)
    branched = generate(model, s_branch)
    assert branched.trunks > 0 and branched.branched >= 2 * branched.trunks
    assert branched.mesh.volume < plain.mesh.volume  # less resin
    combined = trimesh.util.concatenate([model, branched.mesh])
    c = Checker(printer)
    for layer in Slicer(combined, printer, LH):
        c.add(layer)
    assert [i for i in c.finish() if i.kind == "island"] == []


def test_no_raft_no_bracing(printer):
    s = SupportSettings(lift_mm=8, raft=False, bracing=False)
    res = generate(lift(place(tall_model(), printer), s), s)
    assert res.rafts == 0 and res.braces == 0 and res.on_plate > 0


def test_load_sizing_thickens_busy_supports(printer):
    s = SupportSettings(spacing_mm=3)
    big = generate(lift(place(trimesh.creation.box([12, 12, 3]), printer), s), s)
    s2 = SupportSettings(spacing_mm=3, load_sizing=False)
    flat = generate(lift(place(trimesh.creation.box([12, 12, 3]), printer), s2), s2)
    assert big.mesh.volume >= flat.mesh.volume


def test_hand_edits(printer):
    s = SupportSettings()
    model = lift(place(trimesh.creation.box([12, 12, 3]), printer), s)
    auto = generate(model, s)
    victim = auto.contacts[0]
    fewer = generate(model, s, removed=[victim])
    assert fewer.on_plate < auto.on_plate
    assert all(np.linalg.norm(np.array(c) - victim) > 1.0 for c in fewer.contacts)
    extra_point = [5.9, 5.9, model.bounds[0][2]]  # a corner of the underside
    more = generate(model, s, added=[extra_point])
    assert more.on_plate == auto.on_plate + 1


def test_edits_file_and_frame_check(tmp_path, printer):
    import json
    from gooslicer.cli import main
    stl = tmp_path / "b.stl"
    trimesh.creation.box([10, 10, 2]).export(stl)
    rep = tmp_path / "r.json"
    assert main(["slice", str(stl), "--supports", "--no-goo", "--no-checks", "--report", str(rep)]) == 0
    auto = json.loads(rep.read_text())["models"][0]["supports"]["on_plate"]
    from gooslicer.cli import build_parser
    from gooslicer.job import SupportEdits, frame_of
    args = build_parser().parse_args(["slice", str(stl), "--supports"])
    model = lift(place(trimesh.creation.box([10, 10, 2]), printer), SupportSettings())
    victim = generate(model, SupportSettings()).contacts[0]
    edits = SupportEdits(removed=[list(victim)], frame=frame_of([stl], args))
    edits.save(tmp_path / "e.json")
    assert main(["slice", str(stl), "--supports", "--no-goo", "--no-checks", "--report", str(rep),
                 "--support-edits", str(tmp_path / "e.json")]) == 0
    assert json.loads(rep.read_text())["models"][0]["supports"]["on_plate"] < auto
    # Other settings than the edits were made with: refused.
    assert main(["slice", str(stl), "--supports", "--lift", "7", "--no-goo", "--no-checks",
                 "--support-edits", str(tmp_path / "e.json")]) == 1


def _ridge():
    """A wedge pointing down: steep sides and a horizontal bottom edge, which the
    automatic points (overhangs and single low vertices) don't catch."""
    m = trimesh.Trimesh([[-5, -3, 0], [5, -3, 0], [-5, 0, -6], [5, 0, -6], [-5, 3, 0], [5, 3, 0]],
                        [[0, 2, 1], [1, 2, 3], [2, 4, 3], [3, 4, 5], [0, 1, 4], [1, 5, 4], [0, 4, 2], [1, 3, 5]])
    m.fix_normals()
    return m


def test_islands_get_supports(tmp_path):
    import json
    from gooslicer.cli import main
    stl, rep = tmp_path / "ridge.stl", tmp_path / "r.json"
    _ridge().export(stl)
    assert main(["slice", str(stl), "--supports", "--no-goo", "--report", str(rep)]) == 0
    r = json.loads(rep.read_text())["models"][0]
    assert r["supports"]["for_islands"] >= 3  # one about every 3 mm along the 10 mm edge
    assert not [i for i in r["issues"] if i["kind"] == "island"]
    assert main(["slice", str(stl), "--supports", "--keep-islands", "--no-goo", "--report", str(rep)]) == 0
    r = json.loads(rep.read_text())["models"][0]
    assert "for_islands" not in r["supports"]
    island = [i for i in r["issues"] if i["kind"] == "island"]
    assert len(island) == 1 and len(island[0]["points"]) >= 3


def test_issue_pictures_and_resin_detail(tmp_path):
    import json
    from gooslicer.cli import main
    stl, rep = tmp_path / "ridge.stl", tmp_path / "r.json"
    _ridge().export(stl)
    assert main(["slice", str(stl), "--supports", "--keep-islands", "--no-goo", "--report", str(rep),
                 "--preview", str(tmp_path / "prev")]) == 0
    r = json.loads(rep.read_text())["models"][0]
    pics = list((tmp_path / "prev" / "issues").glob("*.png"))
    assert len(pics) == 1 and "island" in pics[0].name and r["issue_pictures"]
    assert main(["slice", str(stl), "--supports", "--no-goo", "--report", str(rep)]) == 0
    r = json.loads(rep.read_text())["models"][0]
    use = r["resin"]
    assert "cost" not in r and use["bottle_percent"] > 0
    assert abs(use["model_ml"] + use["supports_ml"] - use["total_ml"]) < 0.002
    assert abs(use["model_ml"] - 0.18) < 0.01  # 10 x 6 x 6 / 2 mm³


def test_large_area_jump_warning(tmp_path):
    import json
    from gooslicer.cli import main
    shelf = trimesh.util.concatenate([trimesh.creation.box([4, 4, 10]).apply_translation([0, 0, 5]),
                                      trimesh.creation.box([40, 40, 2]).apply_translation([0, 0, 10])])
    shelf.export(tmp_path / "shelf.stl")
    rep = tmp_path / "r.json"
    assert main(["slice", str(tmp_path / "shelf.stl"), "--no-goo", "--no-checks", "--report", str(rep)]) == 0
    assert any("peels hard" in w for w in json.loads(rep.read_text())["models"][0]["warnings"])


def test_raft_label(tmp_path, printer):
    from gooslicer.label import _boxes, text_bitmap
    bm = text_bitmap("AB 12", 2.5)
    assert abs(bm.shape[0] * 0.1 - 2.5) < 0.6
    # The boxes cover exactly the lit pixels.
    cover = np.zeros_like(bm)
    for r0, r1, c0, c1 in _boxes(bm):
        assert not cover[r0:r1, c0:c1].any()
        cover[r0:r1, c0:c1] = True
    assert (cover == bm).all()
    s = SupportSettings(label="TEST 2.5s", plate_xy_mm=(153.36, 77.76))
    model = lift(place(trimesh.creation.box([12, 12, 3]), printer), s)
    r = generate(model, s)
    assert r.labelled
    lo, hi = r.mesh.bounds
    assert lo[1] < model.bounds[0][1] - 4  # the tab sticks out in front of the raft
    # At the plate's front edge the tab goes to the back instead.
    edge = lift(place(trimesh.creation.box([12, 12, 3]), printer, (0, -28)), s)
    r = generate(edge, s)
    assert r.labelled and r.mesh.bounds[0][1] > -77.76 / 2 - 0.01 and r.mesh.bounds[1][1] > edge.bounds[1][1] + 4
    assert not generate(model, SupportSettings()).labelled


def test_label_letters_have_no_enclosed_holes():
    import cv2
    from gooslicer.label import text_bitmap
    bm = text_bitmap("ROOK 2.5s 08-16 ABDPQ@", 2.5)
    empty = np.pad(~bm, 1, constant_values=True).astype(np.uint8)
    n, _ = cv2.connectedComponents(empty, connectivity=4)
    assert n == 2  # just the outside


def test_contact_neck():
    from gooslicer.supports import contact
    s = SupportSettings()
    pieces = contact(np.array([0, 0, 8.0]), 10.0, 0.6, 0.25, s)
    m = trimesh.util.concatenate(pieces)

    def width(z):
        sec = m.section([0, 0, 1], [0, 0, z])
        return float(np.ptp(sec.vertices[:, 0]))
    assert width(9.7) < width(9.4) and width(9.7) < width(10.2)  # narrowest just under the surface
    assert abs(width(9.7) - 2 * 0.25 * 0.75) < 0.02
    assert len(contact(np.array([0, 0, 8.0]), 10.0, 0.6, 0.25, SupportSettings(neck_ratio=1.0))) == 1
