#!/usr/bin/env python3
"""Seed training blocks from the sparse and depth points, and merge the trained blocks.

A point or Gaussian belongs to the block owning the SfM point nearest it in
XY, from the `<method>_points.npz` block_partition.py writes beside its
manifest. A block trains its expanded region and keeps only the Gaussians it
owns at merge, where the blocks are concatenated and then stitched across
their overlaps by block_stitching.OverlapStitching.

Usage: python3 -m mapping.block_gaussians <manifest.json> <blocks_dir> <output_dir>
"""
import argparse
import json
import os
import re

import numpy as np
from scipy import spatial

from mapping.block_stitching import OverlapStitching

# Share of a block's extent its trainable region reaches past it on each side.
EXPANSION = 0.1


def load_manifest(manifest_path):
    """The manifest, and every SfM point with its owning block."""
    with open(manifest_path) as file:
        manifest = json.load(file)
    owned = np.load(os.path.join(os.path.dirname(manifest_path), manifest["points"]))
    return manifest, owned["points"], owned["owners"]


def load_block(manifest_path, name):
    """The block's manifest entry and index, and every SfM point with its owner."""
    manifest, points, owners = load_manifest(manifest_path)
    index = [block["name"] for block in manifest["blocks"]].index(name)
    return manifest["blocks"][index], index, points, owners


def to_colmap(transform, means):
    """Means from gsplat's normalized frame to the COLMAP frame."""
    inverse = np.linalg.inv(transform)
    return means @ inverse[:3, :3].T + inverse[:3, 3]


def nearest_owners(positions, points, owners):
    _, nearest = spatial.cKDTree(points[:, :2]).query(positions[:, :2], workers=-1)
    return owners[nearest]


def expanded_region(positions, points, owners, block):
    """Positions the block owns, or within EXPANSION of its middle-90% extent of its points."""
    own = points[owners == block, :2]
    low, high = np.percentile(own, [5, 95], axis=0)
    distance, _ = spatial.cKDTree(own).query(positions[:, :2], workers=-1)
    return (distance <= EXPANSION * np.max(high - low)) | (nearest_owners(positions, points, owners) == block)


def thinned(indices, budget):
    """`indices`, randomly thinned to at most `budget` and kept in order."""
    if len(indices) <= budget:
        return indices
    return np.sort(np.random.default_rng(0).choice(indices, budget, replace=False))


def seed_point_indices(inside, sfm_count, maximum_points=None):
    """Seed SfM and depth point indices inside a region, of points ordered SfM then depth.

    Keeps every SfM point inside; with `maximum_points`, thins the depth points
    so the total stays within it.
    """
    sfm = np.flatnonzero(inside[:sfm_count])
    depth = sfm_count + np.flatnonzero(inside[sfm_count:])
    if maximum_points is not None:
        depth = thinned(depth, max(maximum_points - len(sfm), 0))
    return sfm, depth


def latest_checkpoint(result_dir):
    directory = os.path.join(result_dir, "ckpts")
    steps = {int(re.fullmatch(r"ckpt_(\d+)_rank0\.pt", name).group(1)): name
             for name in os.listdir(directory) if re.fullmatch(r"ckpt_(\d+)_rank0\.pt", name)}
    return os.path.join(directory, steps[max(steps)])


def export_ply(path, splats, transform):
    """Write `splats` from gsplat's normalized frame as a PLY in the COLMAP frame."""
    import torch
    from gsplat import export_splats

    from mapping.gsplat_world_frame import restore_colmap_coordinates

    means, scales, quats = restore_colmap_coordinates(
        transform, splats["means"].numpy(), splats["scales"].numpy(), splats["quats"].numpy()
    )
    export_splats(
        means=torch.from_numpy(means).float(),
        scales=torch.from_numpy(scales).float(),
        quats=torch.from_numpy(quats).float(),
        opacities=splats["opacities"],
        sh0=splats["sh0"],
        shN=splats["shN"],
        format="ply",
        save_to=path,
    )


def owned(splats, transform, points, owners, block):
    """Mask of the checkpoint Gaussians `block` owns."""
    return nearest_owners(to_colmap(transform, splats["means"].numpy()), points, owners) == block


def masked(splats, mask):
    import torch

    mask = torch.from_numpy(mask)
    return {key: value[mask] for key, value in splats.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", help="block_partition.py's <method>.json")
    parser.add_argument("blocks_dir", help="One trained result directory per block, by name.")
    parser.add_argument("output_dir")
    arguments = parser.parse_args()

    import torch

    manifest, points, owners = load_manifest(arguments.manifest)
    names = [block["name"] for block in manifest["blocks"]]
    ply_dir = os.path.join(arguments.output_dir, "ply")
    os.makedirs(os.path.join(arguments.output_dir, "ckpts"), exist_ok=True)
    os.makedirs(ply_dir, exist_ok=True)
    blocks, step = [], 0
    for index, name in enumerate(names):
        result_dir = os.path.join(arguments.blocks_dir, name)
        checkpoint = torch.load(latest_checkpoint(result_dir), map_location="cpu", weights_only=True)
        # Every run reads the full sparse model, so all share this transform.
        transform = np.load(os.path.join(result_dir, "scene_transform.npy"))
        mask = owned(checkpoint["splats"], transform, points, owners, index)
        blocks.append((checkpoint["splats"], mask))
        print(f"{name}: owns {int(mask.sum())} of {len(mask)} Gaussians", flush=True)
        export_ply(os.path.join(ply_dir, f"{name}.ply"), masked(checkpoint["splats"], mask), transform)
        step = max(step, checkpoint["step"])
    merged = {key: torch.cat([splats[key][torch.from_numpy(mask)] for splats, mask in blocks])
              for key in blocks[0][0]}
    merged = OverlapStitching().stitch(blocks, merged)

    # Named as simple_trainer names its own, so the merge evaluates like any run.
    torch.save({"step": step, "splats": merged},
               os.path.join(arguments.output_dir, "ckpts", f"ckpt_{step}_rank0.pt"))
    export_ply(os.path.join(ply_dir, "point_cloud_merged.ply"), merged, transform)
    print(f"merged {len(merged['means'])} Gaussians from {len(names)} blocks", flush=True)


if __name__ == "__main__":
    main()
