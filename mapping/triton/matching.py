"""Pair selection and matching into a COLMAP database.

Sequential pairs cover each cube face's own neighbourhood in capture order;
retrieval pairs cover revisits from elsewhere in the capture. A pair selected
by either is matched. See doc/panorama_mapping.md for why the faces are matched
only against themselves.
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap
from pycolmap import logging

from common.progress import map_with_progress

from ..panorama_database import parse_image_name
from .extraction import GLOBAL_FEATURES_FILENAME, read_global_features
from .clients import LocalFeatures, MatchImage


# Pairs written per database commit.
_PAIRS_PER_COMMIT = 500
# Rows of the retrieval similarity matrix scored at once.
_RETRIEVAL_ROWS_PER_BLOCK = 1024
# Verified matches below which COLMAP ignores a pair.
MIN_VERIFIED_MATCHES = pycolmap.TwoViewGeometryOptions().min_num_inliers


@dataclass
class PairSelection:
    num_sequential: int = 10
    num_retrieval: int = 5
    num_retrieval_excluded: int = 50
    max_retrieval_distance: float = 100.0  # metres


def _image_sequences(database, video_starts):
    """Each cube face's image ids of each video in capture order, keyed by
    (camera id, video index). One camera is one cube face, frame ids increase
    with capture order, and `video_starts` holds each video's first frame
    index."""
    images = {image.data_id: image for image in database.read_all_images()}
    sequences = defaultdict(list)
    for frame in sorted(database.read_all_frames(), key=lambda frame: frame.frame_id):
        for data_id in frame.data_ids:
            image = images[data_id]
            _, frame_index = parse_image_name(image.name)
            video = int(np.searchsorted(video_starts, frame_index, side="right")) - 1
            sequences[image.camera_id, video].append(image.image_id)
    return sequences


def _sequential_pairs(sequences, num_sequential):
    pairs = set()
    for sequence in sequences.values():
        for index, image_id in enumerate(sequence):
            for other_id in sequence[index + 1 : index + 1 + num_sequential]:
                pairs.add((min(image_id, other_id), max(image_id, other_id)))
    return pairs


def horizontal_positions(database):
    """Easting and northing by image id, for the images with a GPS prior."""
    return {
        prior.corr_data_id.id: prior.position[:2]
        for prior in database.read_all_pose_priors()
    }


def most_similar_pairs(query_ids, candidate_ids, global_features, positions, num_retrieval,
                       max_retrieval_distance, excluded=None):
    """Each query image paired with its `num_retrieval` most similar candidates by
    global descriptor, as a set of (smaller id, larger id).

    Skips candidates over `max_retrieval_distance` from the query by `positions`,
    and those `excluded(rows)` marks in its (rows, candidates) mask, given a
    slice of the queries.
    """
    from tqdm import tqdm

    pairs = set()
    if num_retrieval <= 0 or not query_ids or not candidate_ids:
        return pairs

    def descriptors_and_positions(image_ids):
        descriptors = np.stack([global_features[image_id] for image_id in image_ids])
        descriptors /= np.clip(
            np.linalg.norm(descriptors, axis=1, keepdims=True), 1e-12, None
        )
        # NaN without GPS, which compares false below and so excludes nothing.
        return descriptors, np.array(
            [positions.get(image_id, (np.nan, np.nan)) for image_id in image_ids],
            dtype=np.float32,
        )

    queries = descriptors_and_positions(query_ids)
    candidates = queries if candidate_ids is query_ids else descriptors_and_positions(candidate_ids)
    query_descriptors, query_positions = queries
    candidate_descriptors, candidate_positions = candidates

    # Similarities a block of rows at a time: the whole N x N matrix is
    # 4 N^2 bytes, 10 GB at 50k images.
    kth = min(num_retrieval, len(candidate_ids)) - 1
    for start in tqdm(range(0, len(query_ids), _RETRIEVAL_ROWS_PER_BLOCK),
                      desc="Selecting retrieval pairs", unit="block"):
        rows = slice(start, min(start + _RETRIEVAL_ROWS_PER_BLOCK, len(query_ids)))
        scores = query_descriptors[rows] @ candidate_descriptors.T
        if excluded is not None:
            scores[excluded(rows)] = -np.inf
        squared_distances = sum(
            (query_positions[rows, axis, None] - candidate_positions[:, axis]) ** 2
            for axis in range(2)
        )
        scores[squared_distances > max_retrieval_distance ** 2] = -np.inf
        nearest = np.argpartition(-scores, kth, axis=1)[:, :num_retrieval]
        for query_id, row_scores, others in zip(query_ids[rows], scores, nearest):
            for other in others[np.isfinite(row_scores[others])]:
                other_id = candidate_ids[other]
                pairs.add((min(query_id, other_id), max(query_id, other_id)))
    return pairs


def _retrieval_pairs(sequences, global_features, selection, positions):
    image_ids = sorted(global_features)
    sequence_of, index_of = {}, {}
    for sequence_number, sequence in enumerate(sequences.values()):
        for index, image_id in enumerate(sequence):
            sequence_of[image_id] = sequence_number
            index_of[image_id] = index
    sequence_numbers = np.array([sequence_of[image_id] for image_id in image_ids])
    indices = np.array([index_of[image_id] for image_id in image_ids])

    def sequential_neighbours(rows):
        return (sequence_numbers[rows, None] == sequence_numbers) & (
            np.abs(indices[rows, None] - indices) <= selection.num_retrieval_excluded
        )

    return most_similar_pairs(
        image_ids, image_ids, global_features, positions, selection.num_retrieval,
        selection.max_retrieval_distance, sequential_neighbours,
    )


def select_pairs(database, global_features, selection, video_starts):
    """The candidate image pairs to match, as sorted (image_id1, image_id2)."""
    sequences = _image_sequences(database, video_starts)
    sequential = _sequential_pairs(sequences, selection.num_sequential)
    positions = horizontal_positions(database)
    retrieval = _retrieval_pairs(sequences, global_features, selection, positions)
    pairs = sequential | retrieval
    logging.info(
        f"Selected {len(pairs)} pairs: {len(sequential)} sequential, "
        f"{len(retrieval - sequential)} retrieval-only; {len(positions)} images have GPS"
    )
    return sorted(pairs)


def _num_verified(matched):
    return 0 if matched is None else len(matched[1].inlier_matches)


def match_pairs(database, pairs, matcher, num_threads, fallback_matcher=None):
    """Matches `pairs`, which `database` must hold no matches for, and writes
    each one's matches and verified two-view geometry into it. A pair `matcher`
    leaves with too few verified matches for COLMAP to use is matched again with
    `fallback_matcher`, if given, and keeps whichever result verifies more.

    The features of every image in a pair are read up front, about 0.5 MB an
    image; matching and verification then run on `num_threads` worker threads,
    and only this thread touches the database, since COLMAP opens SQLite without
    a lock.

    Returns the number of pairs with enough verified matches for COLMAP to use.
    """
    from tqdm import tqdm

    two_view_geometry_options = pycolmap.TwoViewGeometryOptions()
    num_pairs_written = 0
    num_pairs_usable = 0
    num_pairs_from_fallback = 0
    logging.info("Reading cameras and images")
    cameras = {camera.camera_id: camera for camera in database.read_all_cameras()}
    images = {image.image_id: image for image in database.read_all_images()}

    # Read once rather than per pair from the worker threads: on a network
    # mount an image's read outside a transaction takes over 100 ms.
    match_images = {}
    with pycolmap.DatabaseTransaction(database):
        for image_id in tqdm(
            sorted({image_id for pair in pairs for image_id in pair}),
            desc="Reading features",
        ):
            image = images[image_id]
            camera = cameras[image.camera_id]
            match_images[image_id] = MatchImage(
                image.name,
                (camera.width, camera.height),
                LocalFeatures(
                    keypoints=database.read_keypoints(image_id)[:, :2].astype(np.float64),
                    descriptors=np.asarray(
                        database.read_descriptors(image_id).to_float().data
                    ),
                ),
            )

    def match_with(pair_matcher, pair):
        image1, image2 = (match_images[image_id] for image_id in pair)
        camera1, camera2 = (cameras[images[image_id].camera_id] for image_id in pair)
        matches = pair_matcher.match(image1, image2)
        if len(matches) == 0:
            return None
        two_view_geometry = pycolmap.estimate_two_view_geometry(
            camera1,
            image1.features.keypoints,
            camera2,
            image2.features.keypoints,
            matches,
            two_view_geometry_options,
        )
        return matches, two_view_geometry

    def match(pair):
        """The pair's matches and geometry, or None, and whether they are
        `fallback_matcher`'s."""
        matched = match_with(matcher, pair)
        if fallback_matcher is None or _num_verified(matched) >= MIN_VERIFIED_MATCHES:
            return matched, False
        # A tie keeps the first.
        return max(
            (matched, False),
            (match_with(fallback_matcher, pair), True),
            key=lambda result: _num_verified(result[0]),
        )

    results = zip(
        pairs, map_with_progress(match, pairs, "Matching", num_threads), strict=True
    )
    # Committed in batches: a commit per pair is a round trip to a network
    # mount each, while an interrupted run still resumes from the last batch.
    while batch := list(itertools.islice(results, _PAIRS_PER_COMMIT)):
        with pycolmap.DatabaseTransaction(database):
            for pair, (matched, from_fallback) in batch:
                if matched is None:
                    continue
                matches, two_view_geometry = matched
                database.write_matches(*pair, matches)
                database.write_two_view_geometry(*pair, two_view_geometry)
                num_pairs_written += 1
                num_pairs_usable += _num_verified(matched) >= MIN_VERIFIED_MATCHES
                num_pairs_from_fallback += from_fallback
    logging.info(f"Wrote matches for {num_pairs_written} of {len(pairs)} pairs, "
                 f"{num_pairs_usable} with enough verified matches")
    if fallback_matcher is not None:
        logging.info(f"{num_pairs_from_fallback} of them come from the fallback matcher")
    return num_pairs_usable


def match_features(workspace_path, matcher, selection, video_starts, num_threads=8,
                   fallback_matcher=None):
    """Matches the selected pairs of `<workspace_path>/database.db` with
    `match_pairs`; pairs stay within the video `video_starts` places each image in.

    Pairs the database already holds a two-view geometry for are left alone, so
    an interrupted run resumes rather than restarting.
    """
    workspace_path = Path(workspace_path)
    logging.info(f"Matching settings: num_threads={num_threads}, {selection}")

    from tqdm import tqdm

    logging.info(f"Opening {workspace_path / 'database.db'}")
    with pycolmap.Database.open(workspace_path / "database.db") as database:
        logging.info("Selecting pairs")
        selected = select_pairs(
            database,
            read_global_features(workspace_path / GLOBAL_FEATURES_FILENAME),
            selection,
            video_starts,
        )
        # Per pair rather than one bulk read: read_two_view_geometry_num_inliers
        # reports only the pairs whose geometry has a usable configuration, so
        # it would miss rows here and the re-write would hit a UNIQUE
        # constraint. One transaction takes SQLite's file lock once rather than
        # per read, which on a network mount is a round trip each.
        with pycolmap.DatabaseTransaction(database):
            pairs = [
                pair for pair in tqdm(selected, desc="Checking for matched pairs")
                if not database.exists_two_view_geometry(*pair)
            ]
        logging.info(f"{len(selected) - len(pairs)} pairs already matched, "
                     f"{len(pairs)} to match")

        match_pairs(database, pairs, matcher, num_threads, fallback_matcher)
        logging.info("Closing the database")
