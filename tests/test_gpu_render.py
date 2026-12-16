import numpy as np
import pytest
import trimesh

from gooslicer.gpu_render import Renderer
from gooslicer.render import BASE_COLOR, SUPPORT_COLOR, render


@pytest.fixture(scope="module")
def gpu():
    r = Renderer()
    if not r.gpu:
        pytest.skip(f"no graphics card here: {r.error}")
    yield r
    r.release()


def scene():
    ball = trimesh.creation.icosphere(subdivisions=3, radius=10).apply_translation([0, 0, 14])
    post = trimesh.creation.cylinder(radius=1, height=5).apply_translation([0, 0, 2.5])
    return [(ball, BASE_COLOR), (post, SUPPORT_COLOR)]


def test_gpu_picture_matches_numpy(gpu):
    parts = scene()
    frame = (np.array([0, 0, 12.0]), 15.0)
    g = gpu.render(parts, (400, 300), 30, 20, frame=frame)
    c = render(parts, (400, 300), 30, 20, frame=frame)
    assert g.image.shape == c.image.shape
    differ = np.abs(g.image.astype(int) - c.image.astype(int)).max(axis=2) > 30
    assert differ.mean() < 0.01  # only edge pixels differ
    assert g.project([3, 4, 5]) == pytest.approx(c.project([3, 4, 5]))


def test_gpu_pick_matches_numpy(gpu):
    parts = scene()
    g, c = gpu.render(parts, (400, 300), 30, 20), render(parts, (400, 300), 30, 20)
    hits = 0
    for y in range(20, 300, 20):
        for x in range(20, 400, 20):
            a, b = c.pick(x, y), g.pick(x, y)
            if a is None or b is None:
                continue
            hits += 1
            assert a[0] == b[0]
            assert np.linalg.norm(a[2] - b[2]) < 0.5
    assert hits > 50
    assert g.pick(0, 0) is None  # background
    assert g.pick(-5, 10) is None


def test_meshes_are_uploaded_once(gpu):
    parts = scene()
    gpu.render(parts, (200, 200))
    vaos = gpu._vaos
    gpu.render(parts, (200, 200), 80, 10)
    assert gpu._vaos is vaos
    gpu.render([(parts[0][0], SUPPORT_COLOR)], (200, 200))
    assert gpu._vaos is not vaos


def test_without_a_graphics_card_it_draws_with_numpy():
    r = Renderer(use_gpu=False)
    assert not r.gpu and "no graphics card" in r.name
    v = r.render(scene(), (120, 90))
    assert v.image.shape == (90, 120, 3)
    assert v.pick(60, 45) is not None
