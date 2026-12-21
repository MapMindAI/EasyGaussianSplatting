#!/usr/bin/env python3
"""Predict per-image depth for a COLMAP model with VGGT-Omega, run locally.

The same stage as mapping/depth/generate_depth.py -- covisibility grouping,
scale fitting to COLMAP, cross-view fusion, and the depth and confidence
output -- with the ONNX model at --model in place of the Triton DA3 one. It
then merges every depth, filtered by --min-confidence, the depth range, and,
with --masks, the segmentation records, into <model_dir>/depth_points.ply, the
cloud gsplat seeds its Gaussians from (see mapping/depth/point_cloud.py),
rebuilding it whenever the depths were fused or the settings recorded beside
it in depth_points.json changed.
"""

import argparse
import json
import time
from pathlib import Path

from mapping.depth.generate_depth import depth_filter, generate_depths, parse_depth_arguments
from mapping.depth.point_cloud import POINT_CLOUD_NAME, write_depth_point_cloud
from mapping.vggt_omega.depth_estimator import DEFAULT_MODEL_PATH, VggtOmegaDepthEstimator

GROUP_SIZE = 12
# Two views already give the model a baseline to triangulate.
MINIMUM_GROUP_SIZE = 2
# Group consecutive frames of each face instead of covisible ones.
SEQUENTIAL_GROUPS = False
# The one session runs one group at a time, so a second thread only reads and
# filters while the first infers; more would queue on it.
NUM_THREADS = 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL_PATH, help="VGGT-Omega ONNX model"
    )
    parser.add_argument(
        "--voxel-factor",
        type=float,
        default=0.001,
        help="point cloud voxel edge as a fraction of the scene scale",
    )
    parser.add_argument(
        "--skip-point-cloud", action="store_true",
        help="write the depths only, without merging them into the point cloud",
    )
    parser.set_defaults(num_threads=NUM_THREADS)
    args = parse_depth_arguments(parser)
    fused = generate_depths(
        args, lambda: VggtOmegaDepthEstimator(args.model), GROUP_SIZE, MINIMUM_GROUP_SIZE,
        sequential=SEQUENTIAL_GROUPS,
    )

    if args.skip_point_cloud:
        return
    cloud_path = args.model_dir / POINT_CLOUD_NAME
    # What the cloud was built from, so a changed filter or voxel rebuilds it.
    settings_path = cloud_path.with_suffix(".json")
    settings = {
        "voxel_factor": args.voxel_factor,
        "depth_filter": depth_filter(args)._asdict(),
        "masks": args.masks,
    }
    if (
        not fused
        and cloud_path.exists()
        and settings_path.exists()
        and json.loads(settings_path.read_text()) == settings
    ):
        print(f"{cloud_path} is up to date; keeping it")
        return
    started = time.monotonic()
    count = write_depth_point_cloud(
        args.model_dir, cloud_path, args.voxel_factor, args.masks, depth_filter(args),
    )
    settings_path.write_text(json.dumps(settings, indent=2))
    print(
        f"Merged depth point cloud ({count} points) written to {cloud_path} "
        f"({time.monotonic() - started:.1f} s)"
    )


if __name__ == "__main__":
    main()
