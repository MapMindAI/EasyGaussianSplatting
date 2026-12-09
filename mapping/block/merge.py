#!/usr/bin/env python3
"""Merge the trained blocks into one model of the scene.

A Gaussian belongs to the block owning the SfM point nearest it in XY, from
the `<method>_points.npz` partition.py writes beside its manifest. Each
block trained in its own workspace, so in the normalized frame gsplat solved
from its own model; its owned Gaussians are carried into the frame gsplat
solves from the whole scene, concatenated, and then stitched across the
block overlaps by stitching.OverlapStitching.

Usage: python3 -m mapping.block.merge <workspace> <manifest.json> <blocks_dir> <output_dir>
"""
import argparse
import json
import logging
import os
import re
import sys

import numpy as np
from scipy import spatial

from mapping.block.stitching import OverlapStitching
from mapping.backend.world_frame import GSPLAT_EXAMPLES_DIR, drop_unrepresentable, restore_colmap_coordinates

# Each block's training run, inside its workspace, as gsplat_train_blocks.sh names it.
RUN_NAME = "gsplat_output"


def load_manifest(manifest_path):
    """The manifest, and every SfM point with its owning block."""
    with open(manifest_path) as file:
        manifest = json.load(file)
    owned = np.load(os.path.join(os.path.dirname(manifest_path), manifest["points"]))
    return manifest, owned["points"], owned["owners"]


def to_colmap(transform, means):
    """Means from gsplat's normalized frame to the COLMAP frame."""
    inverse = np.linalg.inv(transform)
    return means @ inverse[:3, :3].T + inverse[:3, 3]


def nearest_owners(positions, points, owners):
    _, nearest = spatial.cKDTree(points[:, :2]).query(positions[:, :2], workers=-1)
    return owners[nearest]


def latest_checkpoint(result_dir):
    directory = os.path.join(result_dir, "ckpts")
    steps = {int(match.group(1)): name for name in os.listdir(directory)
             if (match := re.fullmatch(r"ckpt_(\d+)_rank0\.pt", name))}
    return os.path.join(directory, steps[max(steps)])


def workspace_transform(workspace):
    """The COLMAP-to-normalized similarity gsplat's parser solves from a workspace."""
    sys.path.insert(0, GSPLAT_EXAMPLES_DIR)
    from datasets.colmap import Parser

    return Parser(workspace, factor=1, normalize=True).transform


def block_to_scene(block_transform, scene_transform):
    """The similarity whose inverse restore_colmap_coordinates applies to carry a
    block's Gaussians from its normalized frame into the scene's."""
    return block_transform @ np.linalg.inv(scene_transform)


def transformed(splats, transform):
    """`splats` with the inverse of the similarity `transform` applied.

    View-dependent colors are not rotated with them.
    """
    import torch

    means, scales, quats = restore_colmap_coordinates(
        transform, splats["means"].numpy(), splats["scales"].numpy(), splats["quats"].numpy())
    return {**splats, "means": torch.from_numpy(means).float(), "scales": torch.from_numpy(scales).float(),
            "quats": torch.from_numpy(quats).float()}


def export_ply(path, splats, transform):
    """Write `splats` from gsplat's normalized frame `transform` as a PLY in the
    COLMAP frame, less the Gaussians `drop_unrepresentable` drops."""
    from gsplat import export_splats

    export_splats(**drop_unrepresentable(transformed(splats, transform)), format="ply", save_to=path)


def masked(splats, mask):
    import torch

    mask = torch.from_numpy(mask)
    return {key: value[mask] for key, value in splats.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workspace", help="The scene workspace the blocks were cut from.")
    parser.add_argument("manifest", help="partition.py's <method>.json")
    parser.add_argument("blocks_dir", help="One block workspace per block, by name, as workspaces.py writes.")
    parser.add_argument("output_dir")
    arguments = parser.parse_args()

    import torch

    manifest, points, owners = load_manifest(arguments.manifest)
    names = [block["name"] for block in manifest["blocks"]]
    scene = workspace_transform(arguments.workspace)
    ply_dir = os.path.join(arguments.output_dir, "ply")
    os.makedirs(os.path.join(arguments.output_dir, "ckpts"), exist_ok=True)
    os.makedirs(ply_dir, exist_ok=True)
    blocks, step = [], 0
    for index, name in enumerate(names):
        result_dir = os.path.join(arguments.blocks_dir, name, RUN_NAME)
        checkpoint = torch.load(latest_checkpoint(result_dir), map_location="cpu", weights_only=True)
        splats = checkpoint["splats"]
        transform = np.load(os.path.join(result_dir, "scene_transform.npy"))
        if splats["shN"].shape[1]:
            logging.warning("%s: view-dependent colors keep their block's orientation", name)
        mask = nearest_owners(to_colmap(transform, splats["means"].numpy()), points, owners) == index
        print(f"{name}: owns {int(mask.sum())} of {len(mask)} Gaussians", flush=True)
        owned = masked(splats, mask)
        export_ply(os.path.join(ply_dir, f"{name}.ply"), owned, transform)
        blocks.append(transformed(owned, block_to_scene(transform, scene)))
        step = max(step, checkpoint["step"])
        del checkpoint, splats
    merged = {key: torch.cat([splats[key] for splats in blocks]) for key in blocks[0]}
    merged = OverlapStitching().stitch(blocks, merged)

    # Named as simple_trainer names its own, so the merge evaluates like any run.
    torch.save({"step": step, "splats": merged},
               os.path.join(arguments.output_dir, "ckpts", f"ckpt_{step}_rank0.pt"))
    export_ply(os.path.join(ply_dir, "point_cloud_merged.ply"), merged, scene)
    print(f"merged {len(merged['means'])} Gaussians from {len(names)} blocks", flush=True)


if __name__ == "__main__":
    main()
