#!/usr/bin/env python3
"""Render a mapped workspace's cube faces again, into image records for training.

The faces are rendered from the panorama videos at any face size, and the
solved rig poses in sparse/0 still hold: every face size shares the panorama's
optical centre and 90-degree field of view. Only images the model registered
are written, in the database stage's record layout under --output.
"""

import argparse
import sys
from pathlib import Path

import pycolmap
from pycolmap import logging

from .mapping_pipeline import discover_required_videos, merged_frame_fixes, source_frame_fixes
from .panorama_database import (
    default_face_size,
    expected_image_count,
    sampled_videos,
    write_image_records,
)


def check_sampling(database_path, videos):
    """Exits unless `videos` sample as many panoramas as the database was built
    from, so a frame index names the same panorama in both."""
    with pycolmap.Database.open(database_path) as database:
        image_count, face_count = database.num_images(), database.num_cameras()
    if image_count != expected_image_count(videos, range(face_count)):
        sys.exit(
            f"{database_path} holds {image_count} images of {face_count} faces, which "
            "this frame rate does not sample; pass the frame rate mapping used"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace_path", required=True, type=Path,
                        help="mapped workspace: its MP4 videos, database.db, and sparse/0")
    parser.add_argument("--frame-rate", type=float, default=2.0,
                        help="the frame rate mapping sampled the videos at (default: 2.0)")
    parser.add_argument("--face-size", type=int, default=None,
                        help="width/height in pixels of each cube face "
                             "(default: a quarter of the first video's width)")
    parser.add_argument("--output", type=Path, default=None,
                        help="record directory (default: <workspace_path>/records_export, "
                             "beside the database stage's records/)")
    args = parser.parse_args()

    workspace_path = args.workspace_path
    video_paths = discover_required_videos(workspace_path)
    videos = sampled_videos(video_paths, args.frame_rate)
    check_sampling(workspace_path / "database.db", videos)
    face_size = args.face_size or default_face_size(video_paths[0])
    names = {image.name for image in pycolmap.Reconstruction(workspace_path / "sparse" / "0").images.values()}
    frame_fixes = merged_frame_fixes(
        [source_frame_fixes(workspace_path, video) for video in videos]
    )
    output_path = args.output or workspace_path / "records_export"
    written = write_image_records(videos, args.frame_rate, face_size, names, frame_fixes, output_path)
    logging.info(f"Wrote {len(written)} {face_size}x{face_size} registered images to {output_path}")


if __name__ == "__main__":
    main()
