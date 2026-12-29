#!/usr/bin/env python3
"""Reconstruct a capture of one to four rigidly mounted cameras.

The panorama pipeline's four stages (mapping_pipeline.py) over the records of a
capture, one per camera under <capture>/records/images/: a rig database,
SuperPoint/SALAD extraction, matching, and global mapping. The map then gets a
final bundle adjustment that also refines the FULL_OPENCV intrinsics, and its
scale from the capture's GPS trajectory. It lands in <capture>/colmap/.

A fifth stage, undistortion, writes the mapped images as pinhole ones, and their
model, into <capture>/records_undistorted/. <capture>/colmap_undistorted/ links to
both as a workspace to train on.

See doc/multi_camera_mapping.md.
"""
import argparse
from pathlib import Path

import pycolmap
from pycolmap import logging

from .image_records import RECORDS_DIRECTORY, image_records
from .mapping_pipeline import (
    add_stage_arguments,
    build_global_mapper_options,
    pair_selection,
    parse_stage_arguments,
    run_extraction_stage,
    run_global_mapping,
    run_matching_stage,
)
from .multi_camera.trajectory import read_track
from .multi_camera.undistortion import undistort_capture
from .multi_camera_database import build_database
from .triton.endpoint import optional_endpoint

COLMAP_DIRECTORY = "colmap"
UNDISTORTED_RECORDS_DIRECTORY = "records_undistorted"
TRAINING_DIRECTORY = "colmap_undistorted"
UNDISTORTION_STAGE = "undistortion"
# Pixels beyond which the calibrated map drops an observation.
MAX_REPROJECTION_ERROR = 4.0


def link_beside(link_path, target):
    """Links `link_path` to `target`, a path from the directory above its own."""
    if not link_path.exists():
        link_path.symlink_to(Path("..") / target)


def prepare_workspace(capture_path):
    """`<capture_path>/colmap`, linked to the capture's records so that it is a
    workspace like the panorama's to every later stage."""
    if not (capture_path / RECORDS_DIRECTORY).is_dir():
        raise SystemExit(f"{capture_path} has no {RECORDS_DIRECTORY}/")
    workspace_path = capture_path / COLMAP_DIRECTORY
    workspace_path.mkdir(exist_ok=True)
    link_beside(workspace_path / RECORDS_DIRECTORY, RECORDS_DIRECTORY)
    return workspace_path


def build_rig_mapper_options():
    """The panorama's options, but refining the cameras' nominal mounting. The
    intrinsics wait for `calibrate`: freed while the poses are still rough, they
    absorb the poses' errors and cost almost half of the observations."""
    options = build_global_mapper_options()
    options.mapper.refine_sensor_from_rig = True
    return options


def calibrate(model):
    """`model` after a bundle adjustment with its intrinsics and extrinsics free."""
    mapper_options = build_rig_mapper_options().mapper
    options = mapper_options.bundle_adjustment
    options.refine_sensor_from_rig = True
    options.refine_focal_length = True
    options.refine_principal_point = True
    options.refine_extra_params = True
    pycolmap.bundle_adjustment(model, options)
    pycolmap.ObservationManager(model).filter_all_points3D(
        MAX_REPROJECTION_ERROR, mapper_options.min_tri_angle_deg
    )
    model.update_point_3d_errors()
    return model


def run_mapping_stage(workspace_path):
    logging.info("Stage 4/4: global mapping")
    with image_records(workspace_path / RECORDS_DIRECTORY) as records:
        track = read_track(workspace_path, records)
    if track is None:
        logging.warning("No trajectory.json, so the map keeps an arbitrary scale")
    run_global_mapping(workspace_path, build_rig_mapper_options(), track, calibrate)


def run_undistortion_stage(capture_path, workspace_path):
    logging.info("Undistorting the mapped images")
    output_path = capture_path / UNDISTORTED_RECORDS_DIRECTORY
    undistort_capture(
        workspace_path / "sparse" / "0", workspace_path / RECORDS_DIRECTORY,
        output_path, output_path / "sparse" / "0",
    )
    # Training looks for records/ and sparse/ side by side.
    training_path = capture_path / TRAINING_DIRECTORY
    training_path.mkdir(exist_ok=True)
    link_beside(training_path / RECORDS_DIRECTORY, UNDISTORTED_RECORDS_DIRECTORY)
    link_beside(training_path / "sparse", f"{UNDISTORTED_RECORDS_DIRECTORY}/sparse")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture_path", required=True, type=Path,
                        help="directory holding records/images/; receives colmap/, "
                             "records_undistorted/, and colmap_undistorted/")
    add_stage_arguments(parser, [UNDISTORTION_STAGE])
    args = parse_stage_arguments(parser)

    workspace_path = prepare_workspace(args.capture_path)
    triton_url = optional_endpoint(args.triton_url)
    if args.stage in ("all", "database"):
        logging.info("Stage 1/4: rig database")
        build_database(workspace_path)
    if args.stage in ("all", "extraction"):
        run_extraction_stage(workspace_path, triton_url, args.keypoint_threshold, args.num_threads)
    if args.stage in ("all", "matching"):
        # The whole capture is one sequence.
        run_matching_stage(
            workspace_path, triton_url, pair_selection(args), [0], args.matcher,
            args.match_threshold, args.num_threads,
        )
    if args.stage in ("all", "mapping"):
        run_mapping_stage(workspace_path)
    if args.stage in ("all", UNDISTORTION_STAGE):
        run_undistortion_stage(args.capture_path, workspace_path)


if __name__ == "__main__":
    main()
