import numpy as np

from mapping.block import stitching

# Two blocks split at x = 10: block 0 owns x < 10, block 1 the rest. Each
# block's extent is 8.1, so at band_fraction 0.1 the band half-width is 0.81.
POINTS = np.array([[x, y, 0.0] for x in range(20) for y in range(10)], dtype=float)
OWNERS = (POINTS[:, 0] >= 10).astype(int)
ROUND = np.log([0.2, 0.2, 0.2])
FLAT = np.log([0.3, 0.3, 0.01])
IDENTITY = [1.0, 0.0, 0.0, 0.0]
# 90 degrees about y: the flat Gaussian's normal turns from z to x.
NORMAL_X = [np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0]


def splats(*gaussians):
    """Splats from (mean, log scales, quaternion, opacity) tuples."""
    means, scales, quats, opacities = zip(*gaussians)
    return {"means": np.array(means, float), "scales": np.array(scales, float),
            "quats": np.array(quats, float), "opacities": np.log(np.array(opacities) / (1 - np.array(opacities)))}


def keep(blocks, points=POINTS, owners=OWNERS):
    masks = stitching.OverlapStitching(band_fraction=0.1).keep_masks(blocks, points, owners)
    return [mask.tolist() for mask in masks]


def test_cores_stay_and_gaussians_deep_in_another_block_go():
    block_0 = splats(([5, 5, 0], ROUND, IDENTITY, 0.5), ([12, 5, 0], ROUND, IDENTITY, 0.9))
    block_1 = splats(([15, 5, 0], ROUND, IDENTITY, 0.5))
    assert keep([block_0, block_1]) == [[True, False], [True]]


def test_overlapping_band_gaussians_keep_the_higher_scored():
    block_0 = splats(([9.6, 5, 0], ROUND, IDENTITY, 0.5))
    block_1 = splats(([9.4, 5, 0], ROUND, IDENTITY, 0.9))
    assert keep([block_0, block_1]) == [[False], [True]]


def test_a_band_gaussian_without_a_competitor_fills_the_gap():
    block_0 = splats(([9.7, 5, 0], ROUND, IDENTITY, 0.5))
    block_1 = splats(([15, 5, 0], ROUND, IDENTITY, 0.5))
    assert keep([block_0, block_1]) == [[True], [True]]


def test_distinct_depth_layers_both_stay():
    block_0 = splats(([9.6, 5, 0.0], FLAT, IDENTITY, 0.5))
    block_1 = splats(([9.4, 5, 0.2], FLAT, IDENTITY, 0.9))
    assert keep([block_0, block_1]) == [[True], [True]]


def test_crossing_flat_gaussians_both_stay():
    block_0 = splats(([9.5, 5, 0], FLAT, IDENTITY, 0.5))
    block_1 = splats(([9.5, 5, 0], FLAT, NORMAL_X, 0.9))
    assert keep([block_0, block_1]) == [[True], [True]]


def test_three_blocks_at_a_corner_keep_one_gaussian():
    # Block 0 owns x < 10 and y < 5, block 1 x < 10 and y >= 5, block 2 x >= 10.
    owners = np.where(POINTS[:, 0] >= 10, 2, (POINTS[:, 1] >= 5).astype(int))
    blocks = [splats(([9.5, 4.5, 0], ROUND, IDENTITY, opacity)) for opacity in (0.5, 0.9, 0.7)]
    assert keep(blocks, owners=owners) == [[False], [True], [False]]


def test_greedy_selection_keeps_what_a_dropped_candidate_overlapped():
    # 0 overlaps 1 and 1 overlaps 2: dropping 1 frees 2.
    kept = stitching.greedy_selection(np.array([3.0, 2.0, 1.0]), np.array([0, 1]), np.array([1, 2]))
    assert kept.tolist() == [True, False, True]
