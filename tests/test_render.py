import numpy as np
import trimesh

from gooslicer.render import BASE_COLOR, SUPPORT_COLOR, render, render_thumbnail


def test_thumbnail_shape_and_background():
    img = render_thumbnail(trimesh.creation.box([10, 10, 10]), (120, 100))
    assert img.shape == (100, 120, 3)
    assert tuple(img[0, 0]) == (12, 12, 14) and img[50, 60].sum() > 100


def test_nearest_part_wins_and_pick():
    # A box in front of another, seen straight from the front (yaw 0, pitch 0: viewer at -Y).
    front = trimesh.creation.box([4, 2, 4])
    front.apply_translation([0, -5, 0])
    back = trimesh.creation.box([10, 2, 10])
    v = render([(back, SUPPORT_COLOR), (front, BASE_COLOR)], (200, 200), 0, 0, ss=1)
    part, face, point = v.pick(100, 100)
    assert part == 1 and point[1] == np.float64(point[1]) and abs(point[1] - (-6)) < 1e-6  # front face of the front box
    x, y = v.project(point)
    assert abs(x - 100.5) < 1 and abs(y - 100.5) < 1
    corner = v.pick(15, 100)  # only the back box out there
    assert corner is not None and corner[0] == 0
    assert v.pick(0, 0) is None
