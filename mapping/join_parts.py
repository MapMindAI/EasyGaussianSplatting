"""Joins the parts of a map that too few matches link for global mapping to
place against each other.

Global mapping solves each part well alone, but a few dozen linking pairs among
tens of thousands do not fix their relative scale and position. Those pairs'
matches between points both parts triangulated do: every one of them asks for
the same similarity, which RANSAC finds.
"""

import tempfile
from dataclasses import dataclass

import numpy as np
import pycolmap
from pycolmap import logging
from scipy import sparse

from .triton.matching import MIN_VERIFIED_MATCHES

_RANSAC_TRIALS = 5000
# Either side's point, carried into the other part's image, lands this close.
_MAX_REPROJECTION_ERROR = 20.0


@dataclass
class _Side:
    """One part's end of the linking matches, a row per match."""

    points: np.ndarray
    keypoints: np.ndarray
    projections: np.ndarray

    def __getitem__(self, rows):
        return _Side(self.points[rows], self.keypoints[rows], self.projections[rows])

    def reprojection_errors(self, points):
        """Pixels from each keypoint to its row of `points`; inf behind the camera."""
        homogeneous = np.column_stack([points, np.ones(len(points))])
        projected = np.einsum("nij,nj->ni", self.projections, homogeneous)
        in_front = projected[:, 2] > 0
        errors = np.full(len(points), np.inf)
        errors[in_front] = np.linalg.norm(
            projected[in_front, :2] / projected[in_front, 2:] - self.keypoints[in_front], axis=1
        )
        return errors


def verified_pairs(database_path):
    """The image pairs with enough inlier matches, as (image id, image id, matches)."""
    with pycolmap.Database.open(database_path) as database:
        pair_ids, geometries = database.read_two_view_geometries()
    return [
        (*pycolmap.pair_id_to_image_pair(pair_id), geometry.inlier_matches)
        for pair_id, geometry in zip(pair_ids, geometries)
        if len(geometry.inlier_matches) >= MIN_VERIFIED_MATCHES
    ]


def connected_parts(frame_of, pairs):
    """Sets of the frame ids in `frame_of`, by image id, that `pairs` connect."""
    frame_ids = sorted(set(frame_of.values()))
    index = {frame_id: i for i, frame_id in enumerate(frame_ids)}
    links = np.array([
        (index[frame_of[first]], index[frame_of[second]])
        for first, second, _ in pairs if first in frame_of and second in frame_of
    ], dtype=int).reshape(-1, 2)
    graph = sparse.coo_matrix(
        (np.ones(len(links)), links.T), shape=(len(frame_ids), len(frame_ids))
    )
    num_parts, labels = sparse.csgraph.connected_components(graph, directed=False)
    parts = [set() for _ in range(num_parts)]
    for frame_id, label in zip(frame_ids, labels):
        parts[label].add(frame_id)
    return parts


def _side(model, observations):
    images = {image_id: model.image(image_id) for image_id in {i for i, _ in observations}}
    projections = {
        image_id: image.camera.calibration_matrix() @ image.cam_from_world().matrix()
        for image_id, image in images.items()
    }
    points2D = [images[image_id].points2D[index] for image_id, index in observations]
    return _Side(
        np.array([model.point3D(point.point3D_id).xyz for point in points2D]),
        np.array([point.xy for point in points2D]),
        np.array([projections[image_id] for image_id, _ in observations]),
    )


def linking_matches(model, base_ids, part_ids, pairs):
    """The matches between the two image sets whose keypoints both have a 3D
    point, as the base's and the part's _Side; None when there are none. Two
    points matched in several pairs count once, not as separate evidence."""
    observations = {}
    for first, second, matches in pairs:
        if second in base_ids and first in part_ids:
            first, second, matches = second, first, matches[:, ::-1]
        elif first not in base_ids or second not in part_ids:
            continue
        first_points, second_points = model.image(first).points2D, model.image(second).points2D
        for i, j in matches.tolist():
            if first_points[i].has_point3D() and second_points[j].has_point3D():
                point_pair = (first_points[i].point3D_id, second_points[j].point3D_id)
                observations.setdefault(point_pair, ((first, i), (second, j)))
    if not observations:
        return None
    base, part = zip(*observations.values())
    return _side(model, base), _side(model, part)


def _agreeing(base_from_part, base, part):
    return (
        base.reprojection_errors(base_from_part * part.points) < _MAX_REPROJECTION_ERROR
    ) & (
        part.reprojection_errors(base_from_part.inverse() * base.points) < _MAX_REPROJECTION_ERROR
    )


def estimate_placement(base, part):
    """The similarity taking the part into the base's frame, and which matches
    agree with it; None when too few do."""
    rng = np.random.default_rng(0)
    placement, agreeing = None, np.zeros(len(base.points), bool)
    if len(agreeing) < MIN_VERIFIED_MATCHES:
        return None

    def keep_if_better(rows):
        nonlocal placement, agreeing
        candidate = pycolmap.estimate_sim3d(part.points[rows], base.points[rows])
        if candidate is None or not np.isfinite(candidate.matrix()).all() or candidate.scale <= 0:
            return False
        candidate_agreeing = _agreeing(candidate, base, part)
        # A sample need not agree with its own fit, and fewer than 3 cannot be refitted.
        if candidate_agreeing.sum() <= max(agreeing.sum(), 2):
            return False
        placement, agreeing = candidate, candidate_agreeing
        return True

    for _ in range(_RANSAC_TRIALS):
        if keep_if_better(rng.choice(len(agreeing), 3, replace=False)):
            while keep_if_better(agreeing):
                pass
    return (placement, agreeing) if agreeing.sum() >= MIN_VERIFIED_MATCHES else None


def refine(model, database_path):
    """Triangulates `model` again from its poses, so that matches between the
    joined parts become shared points, and adjusts poses and points."""
    logging.info("Refining the joined map")
    # As build_global_mapper_options: a cube-map rig's calibration is exact.
    triangulation = pycolmap.IncrementalPipelineOptions()
    triangulation.triangulation.ignore_two_view_tracks = False
    triangulation.extract_colors = False
    triangulation.ba_refine_focal_length = False
    triangulation.ba_refine_principal_point = False
    triangulation.ba_refine_extra_params = False
    adjustment = pycolmap.BundleAdjustmentOptions()
    adjustment.refine_focal_length = False
    adjustment.refine_principal_point = False
    adjustment.refine_extra_params = False
    adjustment.refine_sensor_from_rig = False
    adjustment.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY
    adjustment.ceres.solver_options.max_num_iterations = 50
    with tempfile.TemporaryDirectory() as no_images, tempfile.TemporaryDirectory() as unfinished:
        model = pycolmap.triangulate_points(
            model, database_path, no_images, unfinished, True, triangulation
        )
    pycolmap.bundle_adjustment(model, adjustment)
    model.update_point_3d_errors()
    return model


def place_parts(model, database_path, base_names):
    """Moves every part of `model` outside the images in `base_names`, with its
    points, to where its matches place it against them, and removes a part whose
    matches agree on no placement. Returns whether any part was placed."""
    images = [image for image in model.images.values() if image.has_pose]
    base_ids = {image.image_id for image in images if image.name in base_names}
    frame_of = {
        image.image_id: image.frame_id for image in images if image.image_id not in base_ids
    }
    pairs = verified_pairs(database_path)
    placements, unplaced = [], []
    for frame_ids in connected_parts(frame_of, pairs):
        part_ids = {image_id for image_id, frame_id in frame_of.items() if frame_id in frame_ids}
        matches = linking_matches(model, base_ids, part_ids, pairs)
        placed = estimate_placement(*matches) if matches is not None else None
        if placed is None:
            unplaced.append(frame_ids)
            continue
        placement, agreeing = placed
        logging.info(f"Placed {len(part_ids)} images at scale {placement.scale:.3f}, "
                     f"{agreeing.sum()} of {len(agreeing)} matched points agreeing")
        placements.append((frame_ids, part_ids, placement))
    if unplaced:
        logging.warning(f"Left out {sum(map(len, unplaced))} frames in {len(unplaced)} parts "
                        "whose matches agree on no placement")
    for frame_ids, part_ids, placement in placements:
        for frame_id in frame_ids:
            frame = model.frame(frame_id)
            frame.rig_from_world = placement.transform_camera_world(frame.rig_from_world)
        for point in model.points3D.values():
            if point.track.elements[0].image_id in part_ids:
                point.xyz = placement * point.xyz
    for frame_ids in unplaced:
        for frame_id in frame_ids:
            model.deregister_frame(frame_id)
    return bool(placements)
