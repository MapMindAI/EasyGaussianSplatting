"""Image pairs worth matching because a map shows them viewing the same scene."""

from collections import Counter

import numpy as np

# Triangulated points standing for what an image sees; one with fewer is skipped.
_POINTS_PER_IMAGE = 20
# Degrees between two views of a point at which matching it is hopeless.
_MAX_VIEW_ANGLE = 45.0
# Neighbouring frames see the same thing, so each run of this many frames of one
# camera enters at most _PAIRS_PER_STRETCH pairs, spreading them over the scene.
_FRAMES_PER_STRETCH = 5
_PAIRS_PER_STRETCH = 3


def _with_seen_points(model, image_ids):
    """The images with enough points, and _POINTS_PER_IMAGE of each one's."""
    images, points = [], []
    for image_id in image_ids:
        image = model.image(image_id)
        point_ids = [point.point3D_id for point in image.points2D if point.has_point3D()]
        if len(point_ids) < _POINTS_PER_IMAGE:
            continue
        chosen = np.linspace(0, len(point_ids) - 1, _POINTS_PER_IMAGE).astype(int)
        images.append(image)
        points.append([model.point3D(point_ids[index]).xyz for index in chosen])
    return images, np.array(points).reshape(-1, _POINTS_PER_IMAGE, 3)


def _shared_view(images, points, others):
    """(images, others): the share of each image's points the other sees, each
    counting less the further apart the two view it from."""
    to_images = np.array([image.projection_center() for image in images])[:, None] - points
    to_images /= np.linalg.norm(to_images, axis=2, keepdims=True)
    shares = np.empty((len(images), len(others)), np.float32)
    for column, other in enumerate(others):
        camera = other.camera
        projected = (points @ other.cam_from_world().matrix()[:, :3].T
                     + other.cam_from_world().translation) @ camera.calibration_matrix().T
        depth = projected[..., 2]
        size = np.array([camera.width, camera.height])
        # Compared times the depth, which needs no division by one near zero.
        seen = (depth > 0) & (
            (projected[..., :2] > 0) & (projected[..., :2] < size * depth[..., None])
        ).all(axis=2)
        to_other = other.projection_center() - points
        to_other /= np.linalg.norm(to_other, axis=2, keepdims=True)
        angles = np.degrees(np.arccos(np.clip((to_images * to_other).sum(axis=2), -1, 1)))
        shares[:, column] = (seen * np.clip(1 - angles / _MAX_VIEW_ANGLE, 0, 1)).mean(axis=1)
    return shares


def overlapping_pairs(model, first_ids, second_ids, num_pairs, excluded):
    """The `num_pairs` pairs between the two image sets that see most of the same
    points of `model`, as a set of (smaller id, larger id) not in `excluded`."""
    first, first_points = _with_seen_points(model, first_ids)
    second, second_points = _with_seen_points(model, second_ids)
    if not first or not second:
        return set()
    # Both must see the other's points: a close-up lies wholly in a wide view.
    scores = (_shared_view(first, first_points, second)
              * _shared_view(second, second_points, first).T)

    def stretch(image):
        return image.camera_id, image.frame_id // _FRAMES_PER_STRETCH

    pairs, pairs_of_stretch = set(), Counter()
    for index in np.argsort(-scores, axis=None):
        row, column = np.unravel_index(index, scores.shape)
        if len(pairs) == num_pairs or scores[row, column] == 0:
            break
        images = first[row], second[column]
        pair = tuple(sorted(image.image_id for image in images))
        stretches = [stretch(image) for image in images]
        if pair in excluded or any(
            pairs_of_stretch[key] == _PAIRS_PER_STRETCH for key in stretches
        ):
            continue
        pairs.add(pair)
        pairs_of_stretch.update(stretches)
    return pairs
