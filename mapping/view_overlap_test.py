"""Tests for choosing the image pairs that see the same part of a map."""

import numpy as np
import pycolmap
import pytest

from mapping import view_overlap
from mapping.view_overlap import overlapping_pairs

# x position and heading, in degrees, of each image looking at points 10 ahead.
SAME_VIEW, SHIFTED, OPPOSITE_SIDE, FACING_AWAY = (0, 0), (4, 0), (40, -76), (0, 180)


def model_of(*views):
    """A map of a wall of points at depth 10, every image observing all of them."""
    model = pycolmap.Reconstruction()
    camera = pycolmap.Camera.create_from_model_id(
        1, pycolmap.CameraModelId.PINHOLE, 500, 1000, 1000
    )
    model.add_camera_with_trivial_rig(camera)
    grid = np.linspace(-6, 6, 8)
    points = np.array([(x, y, 10.0) for x in grid for y in grid])
    for image_id, (x, heading) in enumerate(views, start=1):
        angle = np.radians(heading)
        rotation = pycolmap.Rotation3d(np.array([0.0, angle, 0.0]))
        image = pycolmap.Image(
            name=f"{image_id}.jpg", camera_id=1, image_id=image_id,
            points2D=pycolmap.Point2DList([pycolmap.Point2D(np.zeros(2)) for _ in points]),
        )
        model.add_image_with_trivial_frame(
            image, pycolmap.Rigid3d(rotation, -(rotation * np.array([x, 0.0, 0.0])))
        )
    for index, xyz in enumerate(points):
        track = pycolmap.Track()
        for image_id in range(1, len(views) + 1):
            track.add_element(image_id, index)
        model.add_point3D(xyz, track, np.zeros(3, np.uint8))
    return model


def test_pairs_seeing_the_same_points_from_nearby_come_first():
    model = model_of(SAME_VIEW, SAME_VIEW, SHIFTED, OPPOSITE_SIDE, FACING_AWAY)
    assert overlapping_pairs(model, [1], [2, 3, 4, 5], 1, set()) == {(1, 2)}
    # The last two never see the wall from within 45 degrees of the first.
    assert overlapping_pairs(model, [1], [2, 3, 4, 5], 9, set()) == {(1, 2), (1, 3)}
    assert overlapping_pairs(model, [1], [2, 3, 4, 5], 9, {(1, 2)}) == {(1, 3)}
    assert overlapping_pairs(model, [3], [1], 9, set()) == {(1, 3)}


def test_neighbouring_frames_enter_few_pairs(monkeypatch):
    monkeypatch.setattr(view_overlap, "_PAIRS_PER_STRETCH", 2)
    model = model_of(*[SAME_VIEW] * 12)
    # Frames 1-4, 5-9 and 10-12 are the stretches.
    pairs = overlapping_pairs(model, [1, 2, 3, 4], list(range(5, 13)), 99, set())
    assert len(pairs) == 2


@pytest.mark.parametrize("image_ids", [[], [1]])
def test_images_with_too_few_points_are_skipped(image_ids):
    model = model_of(SAME_VIEW, SAME_VIEW)
    for point3D_id in list(model.points3D)[10:]:
        model.delete_point3D(point3D_id)
    assert overlapping_pairs(model, image_ids, [2], 9, set()) == set()
