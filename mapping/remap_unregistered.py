#!/usr/bin/env python3
"""Link the images a finished mapping left out to its map, then map again.

Each image missing from sparse/0 is matched with FlexGlue against its most
similar registered images by SALAD descriptor. When any of these pairs verifies,
global mapping reruns over the whole database, and those matches place the added
images against the old map, which is copied aside first.

See doc/panorama_mapping.md.
"""

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import pycolmap
from pycolmap import logging

from . import gps
from .export_records import check_sampling
from .image_records import RECORDS_DIRECTORY, decode, image_records
from .join_parts import join_parts
from .mapping_pipeline import MATCH_THRESHOLDS, discover_required_videos, run_mapping_stage
from .panorama_database import sampled_videos
from .triton.clients import FlexGlueMatcher
from .triton.endpoint import add_endpoint_argument, optional_endpoint
from .triton.extraction import GLOBAL_FEATURES_FILENAME, read_global_features
from .triton.matching import (
    MIN_VERIFIED_MATCHES,
    PairSelection,
    horizontal_positions,
    match_pairs,
    most_similar_pairs,
)


class NothingJoinedError(Exception):
    """No added part could be placed against the old map."""


def registered_names(sparse_path):
    """The names of the images the model at `sparse_path` has poses for."""
    reconstruction = pycolmap.Reconstruction(sparse_path)
    return {image.name for image in reconstruction.images.values() if image.has_pose}


def drop_failed_pairs(database, pairs):
    """The `pairs` still to match, sorted: those the database holds no usable
    geometry for, whose failed matches are deleted to make room for new ones."""
    failed = []
    with pycolmap.DatabaseTransaction(database):
        for pair in sorted(pairs):
            if database.exists_two_view_geometry(*pair):
                geometry = database.read_two_view_geometry(*pair)
                if len(geometry.inlier_matches) >= MIN_VERIFIED_MATCHES:
                    continue
                database.delete_two_view_geometry(*pair)
                database.delete_matches(*pair)
            failed.append(pair)
    return failed


def link_unregistered(workspace_path, triton_url, registered, num_retrieval,
                      max_retrieval_distance, num_threads):
    """Matches the images not named in `registered` to those that are. Returns
    the number of pairs linking the two, counting those an earlier run matched."""
    global_features = read_global_features(workspace_path / GLOBAL_FEATURES_FILENAME)
    with pycolmap.Database.open(workspace_path / "database.db") as database, \
            image_records(workspace_path / RECORDS_DIRECTORY) as records:
        registered_ids, unregistered_ids = [], []
        for image in database.read_all_images():
            (registered_ids if image.name in registered else unregistered_ids).append(
                image.image_id
            )
        logging.info(f"{len(unregistered_ids)} of "
                     f"{len(registered_ids) + len(unregistered_ids)} images are not registered")
        if not unregistered_ids:
            return 0

        candidates = most_similar_pairs(
            unregistered_ids, registered_ids, global_features, horizontal_positions(database),
            num_retrieval, max_retrieval_distance,
        )
        matcher = FlexGlueMatcher(
            triton_url, lambda name: decode(records.read(name)), MATCH_THRESHOLDS["flexglue"]
        )
        pairs = drop_failed_pairs(database, candidates)
        num_linked = len(candidates) - len(pairs)
        logging.info(f"Selected {len(candidates)} pairs with registered images, "
                     f"{num_linked} already linked, {len(pairs)} to match")
        return num_linked + match_pairs(database, pairs, matcher, num_threads)


def back_up_model(workspace_path):
    """Copies sparse/ and its GPS transform into a new sparse_backup_<time>/."""
    backup_path = workspace_path / f"sparse_backup_{datetime.now():%Y%m%d_%H%M%S}"
    shutil.copytree(workspace_path / "sparse", backup_path)
    transform_path = workspace_path / gps.TRANSFORM_FILENAME
    if transform_path.exists():
        shutil.copy2(transform_path, backup_path)
    logging.info(f"Copied the old model to {backup_path}")
    return backup_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace_path", required=True, type=Path,
                        help="mapped workspace: its MP4 videos, records/, database.db, "
                             "global_features.npz, and sparse/0")
    add_endpoint_argument(parser, "FlexGlue models, else they run in-process")
    parser.add_argument("--frame-rate", type=float, default=2.0,
                        help="the frame rate mapping sampled the videos at (default: 2.0)")
    parser.add_argument("--num-retrieval", type=int, default=3,
                        help="registered images to match each unregistered one to (default: 3)")
    parser.add_argument("--max-retrieval-distance", type=float,
                        default=PairSelection.max_retrieval_distance,
                        help="metres apart, horizontally, beyond which two images that both "
                             "have GPS are not matched; inf disables it "
                             f"(default: {PairSelection.max_retrieval_distance})")
    parser.add_argument("--num-threads", type=int, default=8,
                        help="worker threads calling the models (default: 8)")
    args = parser.parse_args()
    logging.info(f"Parameters: {vars(args)}")

    workspace_path = args.workspace_path
    # Before the matching, as a wrong frame rate would misplace the GPS track.
    check_sampling(
        workspace_path / "database.db",
        sampled_videos(discover_required_videos(workspace_path), args.frame_rate),
    )
    registered = registered_names(workspace_path / "sparse" / "0")
    num_linked = link_unregistered(
        workspace_path, optional_endpoint(args.triton_url), registered, args.num_retrieval,
        args.max_retrieval_distance, args.num_threads,
    )
    if num_linked == 0:
        logging.info("No links to the map, so it is left as it is")
        return

    backup_path = None

    def join_to_old_map(model):
        nonlocal backup_path
        joined = join_parts(model, workspace_path / "database.db", registered)
        if joined is None:
            raise NothingJoinedError
        backup_path = back_up_model(workspace_path)
        return joined

    try:
        sparse_path = run_mapping_stage(workspace_path, args.frame_rate, join_to_old_map)
    except NothingJoinedError:
        logging.warning("The new matches agree on no placement, so the map is left as it is")
        return
    remapped = registered_names(sparse_path)
    logging.info(f"Registered images: {len(registered)} before, {len(remapped)} now, "
                 f"{len(remapped - registered)} of them new")
    if lost := registered - remapped:
        logging.warning(f"{len(lost)} images lost their pose; the old model is in {backup_path}")


if __name__ == "__main__":
    main()
