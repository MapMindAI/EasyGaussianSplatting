"""Closest-observation scale of each initial Gaussian, the MCMC relocation prior.

A Gaussian's observation scale is sqrt(fx * fy) / z for the training camera
that sees it closest: image pixels per world unit. Visibility is approximated
by the frustum (in front of the camera, centre inside the image); occlusion is
ignored. See doc/observation_scale_mcmc.md.
"""

import time
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from gsplat_server.proto import gsplat_pb2

# Camera centres closer than this fraction of the scene scale are one capture position.
GROUP_TOLERANCE_FRACTION = 1e-4
CHUNK_SIZE = 100_000
LOW_PERCENTILE, HIGH_PERCENTILE = 10, 90
# Below this spread of log scale, the prior cannot tell close from far.
MINIMUM_LOG_RANGE = 1e-3
REPORTED_PERCENTILES = (1, 10, 50, 90, 99)
DIAGNOSTICS_NAME = "observation_scale.json"
VIEW_DEPTHS_NAME = "observation_scale_views.csv"
RELOCATION_LOG_NAME = "observation_scale_relocation.jsonl"
REFRESH_LOG_NAME = "observation_scale_refresh.jsonl"


def validate_observation_scale(parameters):
    if not parameters.mcmc_observation_scale_enabled:
        if parameters.mcmc_observation_scale_refresh:
            raise ValueError("mcmc_observation_scale_refresh requires mcmc_observation_scale_enabled")
        return
    if parameters.strategy != gsplat_pb2.STRATEGY_MCMC:
        raise ValueError("the observation-scale prior requires STRATEGY_MCMC")
    if not np.isfinite(parameters.mcmc_observation_scale_strength) \
            or parameters.mcmc_observation_scale_strength < 0:
        raise ValueError("mcmc_observation_scale_strength must be finite and nonnegative")
    if parameters.mcmc_observation_scale_candidate_groups < 1:
        raise ValueError("mcmc_observation_scale_candidate_groups must be positive")
    if parameters.pose_opt:
        raise ValueError("the observation-scale prior requires pose_opt off")
    if parameters.mcmc_prune_every:
        raise ValueError("the observation-scale prior does not support significance pruning")


def validate_observation_scale_configuration(configuration, world_size):
    if world_size != 1 or configuration.patch_size is not None:
        raise ValueError("the observation-scale prior requires one GPU and full training images")
    if configuration.init_type != "sfm" or configuration.data_type != "colmap":
        raise ValueError("the observation-scale prior requires COLMAP data and sfm initialization")
    if configuration.with_eval3d or configuration.with_ut or configuration.camera_model != "pinhole":
        raise ValueError("the observation-scale prior requires standard pinhole rasterization")


@dataclass
class Cameras:
    names: list
    world_to_camera: np.ndarray  # [V, 4, 4]
    intrinsics: np.ndarray  # [V, 3, 3]
    sizes: np.ndarray  # [V, 2] width, height
    centres: np.ndarray  # [V, 3]

    def __post_init__(self):
        # Packed so each (point, view) pair gathers only what the projection reads.
        self.rotations = np.ascontiguousarray(self.world_to_camera[:, :3, :3])
        self.translations = np.ascontiguousarray(self.world_to_camera[:, :3, 3])
        self.projection = np.column_stack([
            self.intrinsics[:, 0, 0], self.intrinsics[:, 1, 1], self.intrinsics[:, 0, 2],
            self.intrinsics[:, 1, 2], self.sizes])


def training_cameras(parser, indices):
    """The parser's cameras at `indices`, with the intrinsics and sizes of the images as loaded."""
    camera_ids = [parser.camera_ids[index] for index in indices]
    camera_to_world = np.asarray(parser.camtoworlds, dtype=np.float64)[indices]
    return Cameras(
        names=[parser.image_names[index] for index in indices],
        world_to_camera=np.linalg.inv(camera_to_world),
        intrinsics=np.stack([parser.Ks_dict[camera_id] for camera_id in camera_ids]).astype(np.float64),
        sizes=np.array([parser.imsize_dict[camera_id] for camera_id in camera_ids], dtype=np.float64),
        centres=camera_to_world[:, :3, 3],
    )


def capture_groups(centres, tolerance):
    """Label each camera with its capture position: centres chained within `tolerance`."""
    pairs = cKDTree(centres).query_pairs(tolerance, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(centres), len(centres)))
    return connected_components(graph, directed=False)[1]


def observation_scales(points, views, cameras, near_plane=0.0, far_plane=np.inf):
    """sqrt(fx * fy) / z and z of each point in each of its `views` [n, M], 0 and inf where
    the view is -1 or does not see the point."""
    valid = views >= 0
    views = np.where(valid, views, 0)
    camera_points = np.einsum("nmij,nj->nmi", cameras.rotations[views], points) \
        + cameras.translations[views]
    fx, fy, cx, cy, width, height = np.moveaxis(cameras.projection[views], -1, 0)
    x, y, z = np.moveaxis(camera_points, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * x / z + cx
        v = fy * y / z + cy
        scale = np.sqrt(fx * fy) / z
    valid &= (z > near_plane) & (z < far_plane) & np.isfinite(u) & np.isfinite(v) & np.isfinite(scale)
    valid &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return np.where(valid, scale, 0.0), np.where(valid, z, np.inf)


def closest_observations(points, cameras, labels, candidate_groups,
                         near_plane=0.0, far_plane=np.inf, chunk_size=CHUNK_SIZE):
    """Each point's largest observation scale and its depth over the cameras of its
    `candidate_groups` nearest capture positions; 0 and inf if none sees it.

    Also the rank of the position giving that scale, 1 for the nearest, 0 for unobserved.
    """
    group_count = labels.max() + 1
    members = [np.flatnonzero(labels == group) for group in range(group_count)]
    views_by_group = np.full((group_count, max(map(len, members))), -1)
    for group, views in enumerate(members):
        views_by_group[group, :len(views)] = views
    group_centres = np.stack([cameras.centres[views].mean(axis=0) for views in members])
    tree = cKDTree(group_centres)
    candidates = min(candidate_groups, group_count)

    scale = np.zeros(len(points))
    depth = np.full(len(points), np.inf)
    ranks = np.zeros(len(points), dtype=np.int32)
    for start in range(0, len(points), chunk_size):
        chunk = np.asarray(points[start:start + chunk_size], dtype=np.float64)
        neighbours = tree.query(chunk, k=candidates, workers=-1)[1].reshape(len(chunk), candidates)
        rows = np.arange(len(chunk))
        # Every candidate, not the first that sees the point: a farther camera can
        # have it at a smaller depth along its axis, or a longer focal length.
        for rank in range(candidates):
            scales, depths = observation_scales(chunk, views_by_group[neighbours[:, rank]], cameras,
                                                near_plane, far_plane)
            best = scales.argmax(axis=1)
            better = rows[scales[rows, best] > scale[start + rows]]
            scale[start + better] = scales[better, best[better]]
            depth[start + better] = depths[better, best[better]]
            ranks[start + better] = rank + 1
    return scale, depth, ranks


def close_scores(scale):
    """Log scale mapped from its 10th..90th percentile over observed points onto [0, 1].

    Unobserved points score 0. None, with the bounds, when the spread is too
    small to rank, which leaves MCMC unweighted.
    """
    observed = scale > 0
    if not observed.any():
        return None, np.nan, np.nan
    log_scale = np.log(scale[observed])
    low, high = np.percentile(log_scale, [LOW_PERCENTILE, HIGH_PERCENTILE])
    if not np.isfinite(high - low) or high - low < MINIMUM_LOG_RANGE:
        return None, low, high
    scores = np.zeros(len(scale), dtype=np.float32)
    scores[observed] = np.clip((log_scale - low) / (high - low), 0.0, 1.0)
    return scores, low, high


def relocation_weights(opacities, scores, strength):
    """MCMC's opacity weight times 1 + strength * score; numpy or torch."""
    return opacities * (1.0 + strength * scores)


def track_observation_scales(point_indices, points, cameras, near_plane=0.0, far_plane=np.inf):
    """Best scale of each point over the training images its COLMAP track lists, and the
    count of track observations the frustum test calls valid and in all."""
    best = np.zeros(len(points))
    valid = total = 0
    for view, name in enumerate(cameras.names):
        indices = point_indices.get(name)
        if indices is None or not len(indices):
            continue
        scales, _ = observation_scales(points[indices], np.full((len(indices), 1), view), cameras,
                                       near_plane, far_plane)
        # A track lists each image once, so the indices are unique.
        best[indices] = np.maximum(best[indices], scales[:, 0])
        valid += int((scales > 0).sum())
        total += len(indices)
    return best, valid, total


def view_depths(parser, world_scale):
    """Median depth of the SfM points each image's track lists, in COLMAP units, NaN if none:
    what the benchmark report splits views into close and far by."""
    cameras = training_cameras(parser, np.arange(len(parser.image_names)))
    medians = np.full(len(cameras.names), np.nan)
    for view, name in enumerate(cameras.names):
        indices = parser.point_indices.get(name)
        if indices is None or not len(indices):
            continue
        _, depths = observation_scales(parser.points[indices], np.full((len(indices), 1), view), cameras)
        depths = depths[np.isfinite(depths)]
        if len(depths):
            medians[view] = np.median(depths) / world_scale
    return dict(zip(cameras.names, medians))


def percentiles(values):
    if not len(values):
        return None
    return {f"p{p}": float(v) for p, v in zip(REPORTED_PERCENTILES,
                                               np.percentile(values, REPORTED_PERCENTILES))}


def capture_key(name):
    """The panorama a cube face belongs to by name: `<face>/<frame>.jpg` without the face."""
    return name.split("/", 1)[1] if "/" in name else None


def observation_scale_prior(parser, indices, points, candidate_groups, world_scale,
                            near_plane=0.0, far_plane=np.inf):
    """Close scores of `points` (None if unusable) and their diagnostics.

    `points` and the parser's cameras are in the parser's normalized frame;
    `world_scale` is its scale over the COLMAP frame, which the reported
    depths and scales are converted back to.
    """
    start = time.monotonic()
    cameras = training_cameras(parser, indices)
    tolerance = GROUP_TOLERANCE_FRACTION * parser.scene_scale
    labels = capture_groups(cameras.centres, tolerance)
    scale, depth, ranks = closest_observations(
        points, cameras, labels, candidate_groups, near_plane, far_plane)
    scores, low, high = close_scores(scale)
    seconds = time.monotonic() - start

    observed = scale > 0
    group_sizes = np.bincount(labels)
    keys = [capture_key(name) for name in cameras.names]
    track_scale, track_valid, track_total = track_observation_scales(
        parser.point_indices, points, cameras, near_plane, far_plane)
    tracked = track_scale > 0
    ratio = scale[tracked] / track_scale[tracked]
    diagnostics = {
        "gaussians": len(points),
        "images": len(parser.image_names),
        "training_cameras": len(indices),
        "capture_groups": int(len(group_sizes)),
        "capture_group_sizes": {str(size): int(count) for size, count in
                                zip(*np.unique(group_sizes, return_counts=True))},
        "group_tolerance": tolerance / world_scale,
        "filename_groups": None if None in keys else len(set(keys)),
        "position_and_filename_pairs": None if None in keys else len(set(zip(labels.tolist(), keys))),
        "observed": int(observed.sum()),
        "observed_fraction": float(observed.mean()),
        "best_capture_rank": {str(rank): int(count) for rank, count in
                              zip(*np.unique(ranks, return_counts=True))},
        "closest_depth": percentiles(depth[observed] / world_scale),
        "observation_scale": percentiles(scale[observed] * world_scale),
        "log_scale_bounds": [float(low), float(high)],
        "prior_enabled": scores is not None,
        "close_score_histogram": None if scores is None else
            np.histogram(scores[observed], bins=10, range=(0, 1))[0].tolist(),
        "seconds": round(seconds, 2),
        "track_check": {
            "sfm_points_with_training_tracks": int(tracked.sum()),
            "track_observations_in_frustum": track_valid / max(track_total, 1),
            "frustum_over_track_scale": percentiles(ratio),
            "frustum_at_least_track_fraction": float((ratio >= 1 - 1e-6).mean()) if len(ratio) else None,
            "frustum_unobserved_but_tracked": int((tracked & ~observed).sum()),
        },
    }
    return scores, diagnostics
