#!/usr/bin/env python3
"""Render a mapped workspace's cube faces again, into image records for training.

The faces are rendered from the panorama videos at any face size, and the
solved rig poses in sparse/0 still hold: every face size shares the panorama's
optical centre and 90-degree field of view. Only images the model registered
are written, one record per face under <output>/images/<face>, each image with
its focal length in pixels and, when its video has one, its GPS fix.
"""

import argparse
import contextlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pycolmap
from pycolmap import logging

from common.proto import record_pb2
from common.record.recorder import RecordWriter

from .mapping_pipeline import discover_required_videos, merged_frame_fixes, source_frame_fixes
from .panorama_database import (
    default_face_size,
    expected_image_count,
    face_focal_length,
    image_name,
    iter_sampled_panoramas,
    parse_image_name,
    render_face,
    sampled_videos,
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


def image_message(jpeg, focal_length, fix):
    image = record_pb2.Image(jpeg=jpeg, focal_length_pixels=focal_length)
    if fix is not None:
        image.gps.CopyFrom(
            record_pb2.GpsFix(latitude=fix.latitude, longitude=fix.longitude, altitude=fix.altitude)
        )
    return image


def export_images(videos, frame_rate, face_size, names, frame_fixes, output_path):
    """Writes the images in `names` from `videos` into one record per face under
    `output_path`/images; returns how many it wrote."""
    parsed = [parse_image_name(name) for name in names]
    faces = sorted({face for face, _ in parsed})
    frame_indices = {frame_index for _, frame_index in parsed}
    # A video none of whose panoramas registered is not decoded at all.
    videos = [
        video for video in videos
        if any(video.start_frame_index <= index < video.stop_frame_index for index in frame_indices)
    ]
    focal_length = face_focal_length(face_size)
    pending = []

    def write_pending():
        for face, name, render, fix in pending:
            writers[face].write(name, image_message(render.result(), focal_length, fix))
        pending.clear()

    with contextlib.ExitStack() as stack:
        # cv2 releases the GIL, so the faces remap and encode in parallel.
        pool = stack.enter_context(ThreadPoolExecutor(len(faces)))
        writers = {
            face: stack.enter_context(RecordWriter(output_path / "images" / face))
            for face in faces
        }
        for frame_index, panorama, remaps in iter_sampled_panoramas(
            videos, frame_rate, face_size, faces
        ):
            # The previous panorama's faces encoded while FFmpeg decoded this one.
            write_pending()
            fix = frame_fixes.get(frame_index)
            for face in faces:
                name = image_name(face, frame_index)
                if name in names:
                    pending.append((face, name, pool.submit(render_face, panorama, remaps[face]), fix))
        write_pending()
    return len(names)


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
                        help="record directory (default: <workspace_path>/records)")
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
    output_path = args.output or workspace_path / "records"
    written = export_images(videos, args.frame_rate, face_size, names, frame_fixes, output_path)
    logging.info(f"Wrote {written} {face_size}x{face_size} registered images to {output_path / 'images'}")


if __name__ == "__main__":
    main()
