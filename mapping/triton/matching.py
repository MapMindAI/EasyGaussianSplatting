"""Pair selection and LightGlue matching into a COLMAP database.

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

from .extraction import GLOBAL_FEATURES_FILENAME, read_global_features
from .progress import map_with_progress
from .clients import LocalFeatures


# Pairs written per database commit.
_PAIRS_PER_COMMIT = 500
# Rows of the retrieval similarity matrix scored at once.
_RETRIEVAL_ROWS_PER_BLOCK = 1024


@dataclass
class PairSelection:
    num_sequential: int = 10
    num_retrieval: int = 10
    num_retrieval_excluded: int = 50


def _image_sequences(database, video_starts):
    """Each camera's image ids in capture order, keyed by camera id, and each
    image's video. One camera is one cube face, frame ids increase with capture
    order, and `video_starts` holds each video's first frame index."""
    images = {image.data_id: image for image in database.read_all_images()}
    sequences = defaultdict(list)
    video_of = {}
    for frame in sorted(database.read_all_frames(), key=lambda frame: frame.frame_id):
        # build_database writes frame index i as frame id i + 1.
        video = int(np.searchsorted(video_starts, frame.frame_id - 1, side="right")) - 1
        for data_id in frame.data_ids:
            image = images[data_id]
            sequences[image.camera_id].append(image.image_id)
            video_of[image.image_id] = video
    return sequences, video_of


def _sequential_pairs(sequences, video_of, num_sequential):
    pairs = set()
    for sequence in sequences.values():
        for index, image_id in enumerate(sequence):
            for other_id in sequence[index + 1 : index + 1 + num_sequential]:
                if video_of[other_id] != video_of[image_id]:
                    break
                pairs.add((min(image_id, other_id), max(image_id, other_id)))
    return pairs


def _retrieval_pairs(sequences, video_of, global_features, selection):
    from tqdm import tqdm

    pairs = set()
    if selection.num_retrieval <= 0 or not global_features:
        return pairs

    image_ids = sorted(global_features)
    descriptors = np.stack([global_features[image_id] for image_id in image_ids])
    descriptors /= np.clip(
        np.linalg.norm(descriptors, axis=1, keepdims=True), 1e-12, None
    )

    camera_of, index_of = {}, {}
    for camera_id, sequence in sequences.items():
        for index, image_id in enumerate(sequence):
            camera_of[image_id] = camera_id
            index_of[image_id] = index
    cameras = np.array([camera_of[image_id] for image_id in image_ids])
    indices = np.array([index_of[image_id] for image_id in image_ids])
    videos = np.array([video_of[image_id] for image_id in image_ids])

    # Similarities a block of rows at a time: the whole N x N matrix is
    # 4 N^2 bytes, 10 GB at 50k images.
    num_images = len(image_ids)
    kth = min(selection.num_retrieval, num_images - 1)
    for start in tqdm(range(0, num_images, _RETRIEVAL_ROWS_PER_BLOCK),
                      desc="Selecting retrieval pairs", unit="block"):
        stop = min(start + _RETRIEVAL_ROWS_PER_BLOCK, num_images)
        scores = descriptors[start:stop] @ descriptors.T
        scores[(cameras[start:stop, None] == cameras)
               & (videos[start:stop, None] == videos)
               & (np.abs(indices[start:stop, None] - indices)
                  <= selection.num_retrieval_excluded)] = -np.inf
        nearest = np.argpartition(-scores, kth, axis=1)[:, :selection.num_retrieval]
        rows = np.repeat(np.arange(start, stop), nearest.shape[1])
        others = nearest.ravel()
        kept = np.isfinite(scores[rows - start, others])
        for row, other in zip(rows[kept].tolist(), others[kept].tolist()):
            image_id, other_id = image_ids[row], image_ids[other]
            pairs.add((min(image_id, other_id), max(image_id, other_id)))
    return pairs


def select_pairs(database, global_features, selection, video_starts):
    """The candidate image pairs to match, as sorted (image_id1, image_id2)."""
    sequences, video_of = _image_sequences(database, video_starts)
    sequential = _sequential_pairs(sequences, video_of, selection.num_sequential)
    retrieval = _retrieval_pairs(sequences, video_of, global_features, selection)
    pairs = sequential | retrieval
    logging.info(
        f"Selected {len(pairs)} pairs: {len(sequential)} sequential, "
        f"{len(retrieval - sequential)} retrieval-only"
    )
    return sorted(pairs)


def match_features(workspace_path, matcher, selection, video_starts, num_threads=8):
    """Matches the selected pairs of `<workspace_path>/database.db` and writes
    each pair's matches and verified two-view geometry back into it.
    `video_starts` holds each input video's first frame index.

    Pairs the database already holds a two-view geometry for are left alone, so
    an interrupted run resumes rather than restarting. The features of every
    image in a pair are read up front, about 0.5 MB an image; matching and
    verification then run on `num_threads` worker threads, and only this thread
    touches the database, since COLMAP opens SQLite without a lock.

    Returns the number of pairs written.
    """
    workspace_path = Path(workspace_path)
    two_view_geometry_options = pycolmap.TwoViewGeometryOptions()
    logging.info(f"Matching settings: num_threads={num_threads}, {selection}")

    from tqdm import tqdm

    num_pairs_written = 0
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

        logging.info("Reading cameras and images")
        cameras = {camera.camera_id: camera for camera in database.read_all_cameras()}
        images = {image.image_id: image for image in database.read_all_images()}

        # Read once rather than per pair from the worker threads: on a network
        # mount an image's read outside a transaction takes over 100 ms.
        features = {}
        with pycolmap.DatabaseTransaction(database):
            for image_id in tqdm(
                sorted({image_id for pair in pairs for image_id in pair}),
                desc="Reading features",
            ):
                features[image_id] = LocalFeatures(
                    keypoints=database.read_keypoints(image_id)[:, :2].astype(np.float64),
                    descriptors=np.asarray(
                        database.read_descriptors(image_id).to_float().data
                    ),
                )

        def match(pair):
            image_id1, image_id2 = pair
            features1 = features[image_id1]
            features2 = features[image_id2]
            camera1 = cameras[images[image_id1].camera_id]
            camera2 = cameras[images[image_id2].camera_id]
            matches = matcher.match(
                features1,
                (camera1.width, camera1.height),
                features2,
                (camera2.width, camera2.height),
            )
            if len(matches) == 0:
                return None
            two_view_geometry = pycolmap.estimate_two_view_geometry(
                camera1,
                features1.keypoints,
                camera2,
                features2.keypoints,
                matches,
                two_view_geometry_options,
            )
            return matches, two_view_geometry

        results = zip(
            pairs, map_with_progress(match, pairs, "Matching", num_threads), strict=True
        )
        # Committed in batches: a commit per pair is a round trip to a network
        # mount each, while an interrupted run still resumes from the last batch.
        while batch := list(itertools.islice(results, _PAIRS_PER_COMMIT)):
            with pycolmap.DatabaseTransaction(database):
                for pair, matched in batch:
                    if matched is None:
                        continue
                    matches, two_view_geometry = matched
                    database.write_matches(*pair, matches)
                    database.write_two_view_geometry(*pair, two_view_geometry)
                    num_pairs_written += 1
        logging.info("Closing the database")

    logging.info(f"Wrote matches for {num_pairs_written} of {len(pairs)} pairs")
    return num_pairs_written
