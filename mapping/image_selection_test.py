"""Tests for redundant-view detection and leaving images out of the dataset."""

import numpy as np

from mapping.image_selection import exclude_images, point_coverage, redundant_images

FORWARD = [0.0, 0.0, 1.0]
LEFT = [-1.0, 0.0, 0.0]


def test_a_static_camera_keeps_its_first_view_only():
    centres = [[0, 0, 0], [0.001, 0, 0], [0, 0.001, 0], [1, 0, 0]]

    redundant = redundant_images(centres, [FORWARD] * 4, 0.01, 10)

    assert redundant.tolist() == [False, True, True, False]


def test_turning_in_place_keeps_each_new_direction():
    redundant = redundant_images([[0, 0, 0]] * 3, [FORWARD, LEFT, FORWARD], 0.01, 10)

    assert redundant.tolist() == [False, False, True]


def test_only_kept_views_make_later_ones_redundant():
    # Each step is within reach of the previous but not of the first kept view.
    centres = [[0, 0, 0], [0.008, 0, 0], [0.016, 0, 0]]

    redundant = redundant_images(centres, [FORWARD] * 3, 0.01, 10)

    assert redundant.tolist() == [False, True, False]


def test_excluded_images_leave_both_splits(tmp_path):
    path = tmp_path / "excluded_images.txt"
    path.write_text("up/000001.jpg\nfront/000002.jpg\n")

    class Parser:
        image_names = ["front/000000.jpg", "front/000001.jpg", "front/000002.jpg",
                       "up/000000.jpg", "up/000001.jpg"]

    class Dataset:
        def __init__(self, parser, split):
            self.parser = parser
            self.split = split
            indices = np.arange(len(parser.image_names))
            self.indices = indices[(indices % 2 == 0) == (split == "test")]

    exclude_images(Dataset, path)

    assert Dataset(Parser, "train").indices.tolist() == [1, 3]
    assert Dataset(Parser, "test").indices.tolist() == [0]


def test_point_coverage_counts_occupied_grid_cells():
    # Two points in the top-left cell, one in the bottom-right, one on the far edge.
    pixels = [[1, 1], [5, 5], [79, 79], [80, 0]]

    assert point_coverage(pixels, 80, 80) == 3 / 64


def test_point_coverage_of_no_points_is_zero():
    assert point_coverage([], 80, 80) == 0
