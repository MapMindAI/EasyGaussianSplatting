#!/usr/bin/env python3
"""One COLMAP workspace per training block (doc/block_training.md).

A block's workspace holds, in sparse/0, the poses of its training images and
the SfM points they observe, and links the scene workspace's records/, images/,
and excluded_images.txt. gsplat_train.sh then trains it like any workspace: its
segmentation and depth stages find every mask and depth already in the records,
and only merge the block's own depth_points.ply from its images' depths.

The scene's held-out images, every test_every-th by name as gsplat splits
them, are left out of every block, so the merged model is evaluated on images
no block trained on.

Usage: python3 -m mapping.block.workspaces <workspace> <manifest.json> <output_dir> <test_every>
"""
import argparse
import json
import os

import pycolmap

from mapping.image_records import RECORDS_DIRECTORY
from mapping.image_selection import EXCLUDED_IMAGES_NAME

LINKED_PATHS = (RECORDS_DIRECTORY, "images", EXCLUDED_IMAGES_NAME)


def held_out(image_names, test_every):
    """The images gsplat holds out for testing: every `test_every`-th by name."""
    return set(sorted(image_names)[::test_every])


def observed_points(reconstruction):
    """Each image id's list of the ids of the SfM points it observes."""
    observed = {}
    for point_id, point in reconstruction.points3D.items():
        for element in point.track.elements:
            observed.setdefault(element.image_id, []).append(point_id)
    return observed


def block_reconstruction(reconstruction, observed, image_names):
    """A model of the named registered images, each its own frame, and the points they observe.

    `observed` is observed_points(reconstruction). Tracks are left out, since
    gsplat reads only the points' positions and colors.
    """
    images = [reconstruction.images[image_id] for image_id in reconstruction.reg_image_ids()
              if reconstruction.images[image_id].name in image_names]
    block = pycolmap.Reconstruction()
    for camera_id in sorted({image.camera_id for image in images}):
        block.add_camera_with_trivial_rig(reconstruction.cameras[camera_id])
    for image in images:
        block.add_image_with_trivial_frame(
            pycolmap.Image(name=image.name, camera_id=image.camera_id, image_id=image.image_id),
            image.cam_from_world())
    for point_id in sorted({point_id for image in images for point_id in observed.get(image.image_id, [])}):
        point = reconstruction.points3D[point_id]
        block.add_point3D(point.xyz, pycolmap.Track(), point.color)
    return block


def write_block_workspace(workspace, reconstruction, observed, image_names, directory):
    model_dir = os.path.join(directory, "sparse", "0")
    os.makedirs(model_dir, exist_ok=True)
    block_reconstruction(reconstruction, observed, image_names).write(model_dir)
    for name in LINKED_PATHS:
        source, link = os.path.join(workspace, name), os.path.join(directory, name)
        if os.path.exists(source) and not os.path.lexists(link):
            # Relative, so the links hold wherever the output folder is mounted.
            os.symlink(os.path.relpath(source, directory), link)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workspace", help="Holds records/ or images/, and sparse/0.")
    parser.add_argument("manifest", help="partition.py's <method>.json")
    parser.add_argument("output_dir", help="Receives one workspace per block, by name.")
    parser.add_argument("test_every", type=int, help="The scene's held-out split, as gsplat takes it.")
    arguments = parser.parse_args()

    with open(arguments.manifest) as file:
        blocks = json.load(file)["blocks"]
    reconstruction = pycolmap.Reconstruction(os.path.join(arguments.workspace, "sparse", "0"))
    test_images = held_out([reconstruction.images[image_id].name for image_id in reconstruction.reg_image_ids()],
                           arguments.test_every)
    observed = observed_points(reconstruction)
    for block in blocks:
        directory = os.path.join(arguments.output_dir, block["name"])
        if os.path.exists(os.path.join(directory, "sparse", "0", "images.bin")):
            continue
        image_names = set(block["training_images"]) - test_images
        write_block_workspace(arguments.workspace, reconstruction, observed, image_names, directory)
        print(f"{block['name']}: {len(image_names)} images in {directory}", flush=True)


if __name__ == "__main__":
    main()
