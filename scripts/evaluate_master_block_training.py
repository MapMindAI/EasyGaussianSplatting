#!/usr/bin/env python3
"""Temporary: per-block evaluation of a master block training run.

A master block checkpoint holds only the coarse Gaussians of its expanded region,
fine-tuned; training rendered the rest of the coarse model frozen around them.
`context` saves the block with that frozen rest, in the scene's normalized frame.
`evaluate` runs train_gsplat_with_masks.py on the scene workspace with the val
split replaced by every test_every-th of the block's images, as this branch's
block workspaces evaluate theirs.

Usage:
  python3 scripts/evaluate_master_block_training.py context <manifest> <coarse_ckpt> <block_dir> <output_ckpt>
  python3 scripts/evaluate_master_block_training.py evaluate <workspace> <manifest> <block> <scene_test_every>
      <test_every> -- <train_gsplat_with_masks.py arguments>
"""
import json
import os
import runpy
import sys

import numpy as np
from scipy import spatial

from mapping.block.merge import latest_checkpoint, load_manifest, nearest_owners, to_colmap
from mapping.block.workspaces import held_out
from mapping.gsplat_world_frame import GSPLAT_EXAMPLES_DIR

# master's block_gaussians.EXPANSION.
EXPANSION = 0.1


def expanded_region(positions, points, owners, block):
    """master's block_gaussians.expanded_region."""
    own = points[owners == block, :2]
    low, high = np.percentile(own, [5, 95], axis=0)
    distance, _ = spatial.cKDTree(own).query(positions[:, :2])
    return (distance <= EXPANSION * np.max(high - low)) | (nearest_owners(positions, points, owners) == block)


def block_index(manifest, name):
    return [block["name"] for block in manifest["blocks"]].index(name)


def context(manifest_path, coarse_path, block_dir, output_path):
    import torch

    manifest, points, owners = load_manifest(manifest_path)
    block = block_index(manifest, os.path.basename(block_dir.rstrip("/")))
    checkpoint = torch.load(latest_checkpoint(block_dir), map_location="cpu", weights_only=True)
    coarse = torch.load(coarse_path, map_location="cpu", weights_only=True)["splats"]
    transform = np.load(os.path.join(block_dir, "scene_transform.npy"))
    inside = expanded_region(to_colmap(transform, coarse["means"].numpy()), points, owners, block)
    outside = torch.from_numpy(~inside)
    splats = {name: torch.cat([value, coarse[name][outside]]) for name, value in checkpoint["splats"].items()}
    print(f"{len(checkpoint['splats']['means'])} block and {int(outside.sum())} frozen coarse Gaussians", flush=True)
    torch.save({"step": checkpoint["step"], "splats": splats}, output_path)


def evaluate(workspace, manifest_path, name, scene_test_every, test_every, trainer_arguments):
    import pycolmap

    with open(manifest_path) as file:
        manifest = json.load(file)
    reconstruction = pycolmap.Reconstruction(os.path.join(workspace, "sparse", "0"))
    scene_images = [reconstruction.images[image_id].name for image_id in reconstruction.reg_image_ids()]
    images = set(manifest["blocks"][block_index(manifest, name)]["training_images"])
    images -= held_out(scene_images, scene_test_every)
    evaluated = set(sorted(images)[::test_every])
    print(f"{name}: evaluating {len(evaluated)} of its {len(images)} images", flush=True)

    sys.path.insert(0, GSPLAT_EXAMPLES_DIR)
    from datasets.colmap import Dataset

    original_init = Dataset.__init__

    def __init__(self, parser, split="train", *args, **kwargs):
        original_init(self, parser, split, *args, **kwargs)
        if split == "val":
            self.indices = np.array([index for index, image in enumerate(parser.image_names) if image in evaluated])

    Dataset.__init__ = __init__
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mapping", "train_gsplat_with_masks.py")
    sys.argv = [script, *trainer_arguments]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    if sys.argv[1] == "context":
        context(*sys.argv[2:6])
    else:
        separator = sys.argv.index("--")
        workspace, manifest_path, name, scene_test_every, test_every = sys.argv[2:separator]
        evaluate(workspace, manifest_path, name, int(scene_test_every), int(test_every), sys.argv[separator + 1:])
