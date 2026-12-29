#!/usr/bin/env python3
"""Reconstruct a panorama video with learned features and global SfM.

Four stages into one workspace: a cube-map rig database, SuperPoint/SALAD
extraction, LightGlue and/or FlexGlue matching, and `pycolmap.global_mapping`. The
first three pick up where a previous run stopped rather than redoing their work; the
mapping always reruns. `--stage` runs one stage alone, so each can run in its
own process. The result is a cube-map reconstruction gsplat can train on
directly.

See doc/panorama_mapping.md for the pipeline, the models it needs served, and
the pair-selection knobs.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pycolmap
from pycolmap import logging

from .triton.endpoint import add_endpoint_argument, optional_endpoint
from .triton.extraction import GLOBAL_FEATURES_FILENAME, extract_features
from .triton.matching import PairSelection, match_features
from .triton.clients import (
    FlexGlueMatcher,
    GlobalFeatureExtractor,
    LightGlueMatcher,
    LocalFeatureExtractor,
)
from . import gps
from .image_records import (
    RECORDS_DIRECTORY,
    decode,
    image_record_path,
    image_records,
    point_colors,
)
from .mapping_report import write_report
from .panorama_database import (
    DEFAULT_FACES,
    FACE_AXES,
    REFERENCE_FACE,
    RIG_DOWN,
    build_database,
    parse_faces,
    sampled_videos,
)


# Weight each relative-rotation edge by its inlier match count instead of
# treating every image pair equally, so well-matched pairs dominate poorly
# matched ones in rotation averaging.
_ROTATION_AVERAGING_REWEIGHTING = (
    pycolmap.RotationAveragingReweighting.INLIER_MATCH_COUNT
)


# Each matcher's default match score threshold.
MATCH_THRESHOLDS = {"lightglue": 0.2, "flexglue": 0.1}
# LightGlue, then FlexGlue on the pairs it fails, each at its default threshold.
MERGED_MATCHER = "merged"


def build_global_mapper_options():
    """Global-SfM options for a cube-map rig.

    The cube faces' intrinsics and their mounting on the rig are exact by
    construction -- they come from the reprojection, not from a calibration --
    so bundle adjustment holds both fixed. Two-view tracks are kept because
    retrieval pairs routinely see a point from exactly two images, and
    discarding those (the default) throws that coverage away.
    """
    options = pycolmap.GlobalPipelineOptions()
    options.mapper.refine_sensor_from_rig = False
    options.mapper.retriangulation.ignore_two_view_tracks = False
    options.mapper.rotation_averaging.reweighting = _ROTATION_AVERAGING_REWEIGHTING
    bundle_adjustment = options.mapper.bundle_adjustment
    bundle_adjustment.refine_focal_length = False
    bundle_adjustment.refine_principal_point = False
    bundle_adjustment.refine_extra_params = False
    bundle_adjustment.print_summary = True
    return options


_WORLD_DOWN = np.array([0.0, 0.0, -1.0])
# Half a turn about X, for a map solved upside down: the shortest arc has no
# determined axis there, and every horizontal one serves equally.
_HALF_TURN = pycolmap.Rotation3d(np.array([1.0, 0.0, 0.0, 0.0]))


def _rotation_to_world_down(down):
    """The shortest-arc rotation taking the unit vector `down` onto -Z."""
    cosine = float(np.dot(down, _WORLD_DOWN))
    if cosine < -1.0 + 1e-9:
        return _HALF_TURN
    quaternion = np.array([*np.cross(down, _WORLD_DOWN), 1.0 + cosine])
    return pycolmap.Rotation3d(quaternion / np.linalg.norm(quaternion))


def align_up_axis(reconstruction):
    """Rotates `reconstruction` in place so that +Z points up.

    Global SfM fixes the world frame on whichever image it starts from, leaving
    the map tilted arbitrarily. Every panorama here is captured upright, so the
    rig's own down axis is gravity: averaging it over the registered frames
    gives gravity in world axes, and one rotation takes that to -Z. Over a real
    capture that axis holds to half a degree per frame, which is what makes the
    average meaningful. Positions and scale are left as the mapper solved them.
    """
    down = np.zeros(3)
    for frame in reconstruction.frames.values():
        if frame.has_pose:
            down += frame.rig_from_world.rotation.inverse() * RIG_DOWN
    if np.linalg.norm(down) < 1e-9:
        logging.warning("No registered frames to read gravity from, leaving the map as solved")
        return
    down /= np.linalg.norm(down)
    reconstruction.transform(
        pycolmap.Sim3d(1.0, _rotation_to_world_down(down), np.zeros(3))
    )
    logging.info(f"Rotated {np.round(down, 3)} to -Z, so the map is +Z up")


def run_global_mapping(workspace_path, options, track=None, revise=None):
    """Reconstructs `<workspace_path>/database.db` into `sparse/` with the global
    mapper `options`. `revise` maps the solved main model to the one to finish,
    or raises to write nothing.

    Levelling runs before any GPS alignment, which is then restricted to a turn
    about the vertical so it keeps that levelling: the track's altitudes are far
    noisier than the gravity the rig itself reports.
    """
    workspace_path = Path(workspace_path)
    sparse_dir = workspace_path / "sparse"
    gps_source = ", ".join(map(str, track.sources)) if track is not None else None
    # The faces live in records, which point_colors reads; pycolmap requires an
    # existing image directory, so COLMAP gets an empty one and warns per image.
    # It writes its models elsewhere, as sparse/ takes only the finished ones.
    with tempfile.TemporaryDirectory() as no_images, tempfile.TemporaryDirectory() as unfinished:
        reconstructions = pycolmap.global_mapping(
            workspace_path / "database.db", no_images, unfinished, options
        )
    if not reconstructions:
        raise RuntimeError("Global mapping produced no reconstruction")
    if revise is not None:
        reconstructions[0] = revise(reconstructions[0])
    with image_records(workspace_path / RECORDS_DIRECTORY) as records:
        for model in reconstructions.values():
            point_colors(model, records)
        record_names = records.names()
    for index, model in sorted(reconstructions.items()):
        align_up_axis(model)
        residuals = None
        if track is not None:
            aligned = gps.align_to_track(model, track, REFERENCE_FACE, None)
            # Only the first model shares the workspace's transform file, and it
            # is the one the later stages read out of sparse/0.
            if aligned is not None and index == 0:
                local_to_world, residuals = aligned
                gps.save_transform(
                    workspace_path, local_to_world, track.epsg, residuals, gps_source
                )
        (sparse_dir / str(index)).mkdir(parents=True, exist_ok=True)
        model.write(sparse_dir / str(index))
        # As the transform file, for the model the later stages read.
        if index == 0:
            write_report(workspace_path, model, record_names, residuals, gps_source)
        logging.info(
            f"Wrote {sparse_dir / str(index)}: {model.num_reg_images()} images, "
            f"{model.num_points3D()} points"
        )


def discover_videos(workspace_path):
    """MP4 videos under the mapping workspace, in reproducible path order."""
    return sorted(
        path for path in Path(workspace_path).rglob("*")
        if path.is_file() and path.suffix.lower() == ".mp4"
    )


def capture_key(path):
    """The timestamp and sequence shared by a VID/LRV capture pair."""
    parts = Path(path).stem.split("_")
    if len(parts) != 5 or parts[0] not in {"VID", "LRV"}:
        return None
    return parts[1], parts[2], parts[4]


def find_lrv(video_path, search_path=None):
    """The matching LRV under `search_path`, or beside `video_path` by default."""
    key = capture_key(video_path)
    if key is None:
        return None
    search_path = Path(search_path) if search_path is not None else video_path.parent
    matches = [
        path for path in search_path.rglob("*")
        if path.is_file() and path.suffix.lower() == ".lrv" and capture_key(path) == key
    ]
    if len(matches) > 1:
        raise RuntimeError(f"Multiple LRV files match {video_path}: {matches}")
    return matches[0] if matches else None


def read_source_fixes(video_path, search_path):
    """The DJI SRT beside `video_path`, else its Insta360 LRV under
    `search_path`, with that file's fixes; None if it has neither."""
    for path in video_path.parent.iterdir():
        if path.is_file() and path.stem == video_path.stem and path.suffix.lower() == ".srt":
            return path, gps.read_srt_fixes(path)
    lrv_path = find_lrv(video_path, search_path)
    return (lrv_path, gps.read_fixes(lrv_path)) if lrv_path is not None else None


def source_frame_fixes(workspace_path, video):
    """The video's SRT or LRV, and its fix at each sampled frame by frame
    index; None without either."""
    found = read_source_fixes(video.path, workspace_path)
    if found is None:
        return None
    source, fixes = found
    return source, gps.sampled_fixes(video, fixes)


def merged_frame_fixes(video_fixes):
    """Every video's fixes by frame index, from source_frame_fixes results."""
    return {
        frame_index: fix
        for found in video_fixes if found is not None
        for frame_index, fix in found[1].items()
    }


def record_or_source_frame_fixes(workspace_path, video):
    """The video's reference-face record fixes by frame index, else its SRT or
    LRV's, with their source; None without any."""
    reference_record = image_record_path(workspace_path / RECORDS_DIRECTORY, REFERENCE_FACE)
    fixes = gps.read_record_fixes(
        reference_record, video.start_frame_index, video.stop_frame_index,
        video.seconds_per_frame,
    )
    return (reference_record, fixes) if fixes else source_frame_fixes(workspace_path, video)


def read_capture_tracks(workspace_path, videos):
    return capture_tracks(
        videos, [record_or_source_frame_fixes(workspace_path, video) for video in videos]
    )


def capture_tracks(videos, video_fixes):
    """The GPS tracks of `videos`, from each one's (source, fixes by frame
    index), or None for a video without GPS."""
    tracks = []
    for video, found in zip(videos, video_fixes, strict=True):
        if found is None:
            logging.warning(
                f"No image GPS, SRT or matching LRV for {video.path}; skipping GPS alignment"
            )
            continue
        source, fixes = found
        if not fixes:
            logging.warning(f"{source} has no fix near any frame of {video.path}")
            continue
        video_track = gps.GpsTrack(fixes.values())
        logging.info(
            f"Read {len(video_track)} GPS fixes over {video_track.duration:.1f} s "
            f"for {video.path}, projected to EPSG:{video_track.epsg}"
        )
        tracks.append((
            video.start_frame_index,
            video.stop_frame_index,
            video_track,
            video.seconds_per_frame,
            source,
        ))
    return gps.CaptureTracks(tracks) if tracks else None


def run_pipeline(workspace_path, triton_url, selection, frame_rate=2.0,
                 face_size=None, faces=DEFAULT_FACES, keypoint_threshold=0.015,
                 matcher="lightglue", match_threshold=None, num_threads=8, stage="all"):
    """Reconstructs all MP4 videos under `workspace_path` into `sparse/0/`,
    inferring on Triton at `triton_url`, or in-process when it is empty.
    `stage` "all" runs every stage, else only "database", "extraction",
    "matching", or "mapping"; only "database" builds the database.
    """
    workspace_path = Path(workspace_path)
    if stage in ("all", "database"):
        run_database_stage(workspace_path, frame_rate, face_size, faces)
    if stage in ("all", "extraction"):
        run_extraction_stage(workspace_path, triton_url, keypoint_threshold, num_threads)
    if stage in ("all", "matching"):
        videos = sampled_videos(discover_required_videos(workspace_path), frame_rate)
        run_matching_stage(
            workspace_path, triton_url, selection, [video.start_frame_index for video in videos],
            matcher, match_threshold, num_threads,
        )
    if stage in ("all", "mapping"):
        return run_mapping_stage(workspace_path, frame_rate)
    return None


def discover_required_videos(workspace_path):
    video_paths = discover_videos(workspace_path)
    if not video_paths:
        raise RuntimeError(f"No MP4 videos found under {workspace_path}")
    return video_paths


def run_database_stage(workspace_path, frame_rate, face_size, faces):
    video_paths = discover_required_videos(workspace_path)
    videos = sampled_videos(video_paths, frame_rate)
    # Read once, for both the faces' EXIF and the position priors.
    video_fixes = [source_frame_fixes(workspace_path, video) for video in videos]
    logging.info(f"Stage 1/4: cube-map database from {len(video_paths)} videos")
    build_database(
        video_paths, workspace_path, frame_rate, face_size, faces, merged_frame_fixes(video_fixes)
    )
    database_path = workspace_path / "database.db"
    with pycolmap.Database.open(database_path) as database:
        if database.num_pose_priors():
            logging.info(f"{database_path} already holds GPS priors, keeping them")
            return
    track = capture_tracks(videos, video_fixes)
    if track is not None:
        gps.write_pose_priors(database_path, track, None)


def run_extraction_stage(workspace_path, triton_url, keypoint_threshold, num_threads):
    # Skipped in the caller rather than in extract_features, so a finished
    # workspace never opens a connection to the inference server.
    logging.info("Stage 2/4: feature extraction")
    if (workspace_path / GLOBAL_FEATURES_FILENAME).exists():
        logging.info("Global-descriptor sidecar already exists, skipping extraction")
    else:
        extract_features(
            workspace_path,
            LocalFeatureExtractor(triton_url, keypoint_threshold),
            GlobalFeatureExtractor(triton_url),
            num_threads,
        )


def run_matching_stage(workspace_path, triton_url, selection, video_starts, matcher,
                       match_threshold, num_threads):
    logging.info(f"Stage 3/4: {matcher} matching")
    with image_records(workspace_path / RECORDS_DIRECTORY) as records:
        def threshold(name):
            return MATCH_THRESHOLDS[name] if match_threshold is None else match_threshold

        def flexglue():
            return FlexGlueMatcher(
                triton_url, lambda name: decode(records.read(name)), threshold("flexglue")
            )

        if matcher == "flexglue":
            feature_matcher = flexglue()
        else:
            feature_matcher = LightGlueMatcher(triton_url, threshold("lightglue"))
        fallback_matcher = None
        if matcher == MERGED_MATCHER:
            try:
                fallback_matcher = flexglue()
            # What the Triton client and the in-process models raise for a missing model,
            # and an EasyTensorRT checkout older than FlexGlue.
            except (ValueError, FileNotFoundError, ImportError) as error:
                logging.warning(f"FlexGlue is not available, matching with LightGlue only: {error}")
        match_features(
            workspace_path,
            feature_matcher,
            selection,
            video_starts,
            num_threads,
            fallback_matcher,
        )


def run_mapping_stage(workspace_path, frame_rate, revise=None):
    # The GPS the database stage wrote to the face records, read without
    # touching the database.
    videos = sampled_videos(discover_required_videos(workspace_path), frame_rate)
    logging.info("Reading GPS tracks")
    track = read_capture_tracks(workspace_path, videos)
    # Always resolved, unlike the stages above: it is the cheap one, and it is
    # where levelling and GPS alignment happen, so a rerun has to redo it for a
    # changed track or a changed alignment to reach the saved model.
    logging.info("Stage 4/4: global mapping")
    run_global_mapping(workspace_path, build_global_mapper_options(), track, revise)
    return workspace_path / "sparse" / "0"


def add_stage_arguments(parser, extra_stages=()):
    """The options every mapping pipeline shares: --stage, which also takes the
    pipeline's own `extra_stages`, and the features' and matching's."""
    add_endpoint_argument(
        parser, "features, else the EasyTensorRT ONNX models run in-process"
    )
    parser.add_argument("--keypoint-threshold", type=float, default=0.015,
                        help="SuperPoint detection score threshold (default: 0.015)")
    parser.add_argument("--matcher", choices=(*MATCH_THRESHOLDS, MERGED_MATCHER),
                        default="lightglue",
                        help="model matching the SuperPoint keypoints; merged runs LightGlue, "
                             "then FlexGlue, if available, on the pairs left with too few "
                             "matches; pairs already matched are kept, whichever matched "
                             "them (default: lightglue)")
    parser.add_argument("--match-threshold", type=float,
                        help="match score threshold (default: "
                             f"{MATCH_THRESHOLDS['lightglue']} for lightglue, "
                             f"{MATCH_THRESHOLDS['flexglue']} for flexglue; not used by merged)")
    parser.add_argument("--num-sequential", type=int, default=PairSelection.num_sequential,
                        help="same-face images ahead of each image to match "
                             f"(default: {PairSelection.num_sequential})")
    parser.add_argument("--num-retrieval", type=int, default=PairSelection.num_retrieval,
                        help="nearest images by SALAD descriptor to match "
                             f"(default: {PairSelection.num_retrieval})")
    parser.add_argument("--num-retrieval-excluded", type=int,
                        default=PairSelection.num_retrieval_excluded,
                        help="same-face frames on either side that retrieval skips "
                             f"(default: {PairSelection.num_retrieval_excluded})")
    parser.add_argument("--max-retrieval-distance", type=float,
                        default=PairSelection.max_retrieval_distance,
                        help="metres apart, horizontally, beyond which retrieval skips two "
                             "images that both have GPS; inf disables it "
                             f"(default: {PairSelection.max_retrieval_distance})")
    parser.add_argument("--num-threads", type=int, default=8,
                        help="worker threads calling the models (default: 8)")
    parser.add_argument("--stage", default="all",
                        choices=("all", "database", "extraction", "matching", "mapping", *extra_stages),
                        help="database: the rig database; "
                             "extraction: SuperPoint/SALAD features; "
                             "matching: pair selection and --matcher; "
                             "mapping: global mapping of a matched database "
                             "(default: all)")


def parse_stage_arguments(parser):
    args = parser.parse_args()
    if args.matcher == MERGED_MATCHER and args.match_threshold is not None:
        parser.error("--match-threshold needs --matcher lightglue or flexglue")
    logging.info(f"Parameters: {vars(args)}")
    return args


def pair_selection(args):
    return PairSelection(
        num_sequential=args.num_sequential,
        num_retrieval=args.num_retrieval,
        num_retrieval_excluded=args.num_retrieval_excluded,
        max_retrieval_distance=args.max_retrieval_distance,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace_path", required=True,
                        help="directory containing MP4 videos and reconstruction output")
    parser.add_argument("--frame-rate", type=float, default=2.0,
                        help="frames per second to sample from the video (default: 2.0)")
    parser.add_argument("--face-size", type=int, default=None,
                        help="width/height in pixels of each cube face "
                             "(default: a quarter of the video width, which keeps "
                             "the panorama's angular resolution)")
    parser.add_argument("--faces", default=",".join(DEFAULT_FACES),
                        help=f"comma-separated subset of {','.join(FACE_AXES)} "
                             f"(default: {','.join(DEFAULT_FACES)})")
    add_stage_arguments(parser)
    args = parse_stage_arguments(parser)

    model_dir = run_pipeline(
        args.workspace_path,
        optional_endpoint(args.triton_url),
        pair_selection(args),
        frame_rate=args.frame_rate,
        face_size=args.face_size,
        faces=parse_faces(args.faces),
        keypoint_threshold=args.keypoint_threshold,
        matcher=args.matcher,
        match_threshold=args.match_threshold,
        num_threads=args.num_threads,
        stage=args.stage,
    )
    if model_dir is not None:
        logging.info(f"Reconstruction written to {model_dir}")


if __name__ == "__main__":
    main()
