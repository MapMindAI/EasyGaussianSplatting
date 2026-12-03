#!/usr/bin/env python3
"""List the images of a mapping workspace that training leaves out: those whose
points cover little of them, such as sky, and repeats of an earlier view.

Writes <workspace>/excluded_images.txt; see doc/panorama_mapping.md.
"""

import argparse
from pathlib import Path

import numpy as np

EXCLUDED_IMAGES_NAME = "excluded_images.txt"
COVERAGE_GRID = 8


def redundant_images(centres, view_directions, translation, rotation_degrees):
    """(N,) bool: true where an earlier kept image's centre is within
    `translation` and its unit view direction within `rotation_degrees`."""
    from scipy.spatial import cKDTree

    centres = np.asarray(centres, dtype=np.float64)
    view_directions = np.asarray(view_directions, dtype=np.float64)
    minimum_cosine = np.cos(np.radians(rotation_degrees))
    redundant = np.zeros(len(centres), dtype=bool)
    for index, neighbours in enumerate(cKDTree(centres).query_ball_point(centres, translation)):
        neighbours = np.asarray(neighbours, dtype=int)
        earlier = neighbours[(neighbours < index) & ~redundant[neighbours]]
        redundant[index] = bool((view_directions[earlier] @ view_directions[index] >= minimum_cosine).any())
    return redundant


def point_coverage(pixels, width, height):
    """Fraction of a COVERAGE_GRID x COVERAGE_GRID grid over the image that
    holds at least one of the (N, 2) `pixels`."""
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    columns = np.clip((pixels[:, 0] / width * COVERAGE_GRID).astype(int), 0, COVERAGE_GRID - 1)
    rows = np.clip((pixels[:, 1] / height * COVERAGE_GRID).astype(int), 0, COVERAGE_GRID - 1)
    return len(np.unique(rows * COVERAGE_GRID + columns)) / COVERAGE_GRID**2


def exclude_images(dataset_class, path):
    """Drop the images named in `path` from every split of `dataset_class`.

    The held-out split is still taken over all images first, so the kept test
    images are the ones an unfiltered run evaluates on.
    """
    names = set(Path(path).read_text().split())
    original_init = dataset_class.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        total = len(self.indices)
        self.indices = np.array(
            [index for index in self.indices if self.parser.image_names[index] not in names],
            dtype=int,
        )
        print(f"{self.split} split: training on {len(self.indices)} of {total} images, "
              f"{total - len(self.indices)} left out by {path}")

    dataset_class.__init__ = __init__
    print(f"Leaving out the {len(names)} images listed in {path}")


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="holds images/ and sparse/0/")
    parser.add_argument("--min-point-coverage", type=float, default=0.25)
    parser.add_argument("--translation-factor", type=float, default=0.002)
    parser.add_argument("--rotation-degrees", type=float, default=10.0)
    args = parser.parse_args(arguments)

    import pycolmap

    from mapping.depth.point_cloud import scene_scale

    reconstruction = pycolmap.Reconstruction(args.workspace / "sparse" / "0")
    images = sorted(
        (image for image in reconstruction.images.values() if image.has_pose),
        key=lambda image: image.name,
    )
    names = [image.name for image in images]
    excluded = set()

    if args.translation_factor > 0:
        centres = np.array([image.projection_center() for image in images])
        translation = args.translation_factor * scene_scale(centres)
        redundant = redundant_images(
            centres,
            np.array([image.viewing_direction() for image in images]),
            translation,
            args.rotation_degrees,
        )
        excluded.update(name for name, flag in zip(names, redundant) if flag)
        print(f"{redundant.sum()} of {len(names)} images repeat an earlier view "
              f"within {translation:.4g} and {args.rotation_degrees:g} degrees")

    if args.min_point_coverage > 0:
        cameras = reconstruction.cameras
        sparse_names = [
            image.name for image in images
            if point_coverage(
                [point.xy for point in image.get_observation_points2D()],
                cameras[image.camera_id].width, cameras[image.camera_id].height,
            ) < args.min_point_coverage
        ]
        excluded.update(sparse_names)
        print(f"{len(sparse_names)} of {len(names)} images have points over less than "
              f"{args.min_point_coverage:g} of their area")

    output = args.workspace / EXCLUDED_IMAGES_NAME
    output.write_text("".join(f"{name}\n" for name in sorted(excluded)))
    print(f"Leaving out {len(excluded)} of {len(names)} images; listed in {output}")


if __name__ == "__main__":
    main()
