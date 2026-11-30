"""Overlap stitching of independently trained blocks (doc/block_training.md).

Gaussians are placed against the partition in the COLMAP frame's XY. A
Gaussian's margin in its block is half the gap between its distances to the
nearest SfM point of another block and of its own, a lower bound on its
distance to their boundary: positive inside its block, negative past it.

Gaussians at least `band_width` deep in their block are kept unchanged, and
those as deep in another block are dropped. The rest, from every block in a
band around each boundary, compete in one pool, so corners where several
blocks meet need no special case. In descending score order, a candidate is
kept unless it overlaps an already kept candidate of another block. Each
Gaussian is kept or dropped whole: nothing is averaged.
"""
import itertools
import logging

import numpy as np
from scipy import spatial, special
from scipy.spatial.transform import Rotation

# Band half-width, as a share of the median block extent.
BAND_FRACTION = 0.05
# Mahalanobis distance, under a pair's summed covariance, below which two Gaussians overlap.
OVERLAP_DISTANCE = 1.5
# A Gaussian is flat when its smallest scale is below this share of its middle one.
FLAT_RATIO = 0.25
# Two flat Gaussians overlap only when their normals are within 30 degrees.
NORMAL_COSINE = np.cos(np.radians(30))

# Pairs or queries handled at once, to bound memory.
CHUNK = 1_000_000

UNDECIDED, KEPT, DROPPED = 0, 1, 2


def extent(points, owners, block):
    """Longer side of the XY box around the middle 90% of the block's points."""
    low, high = np.percentile(points[owners == block, :2], [5, 95], axis=0)
    return np.max(high - low)


def shapes(log_scales, quats):
    """Covariances, the normals along the smallest axis, which Gaussians are flat, and their largest scales."""
    scales = np.exp(log_scales.astype(np.float64))
    # gsplat's quaternions are wxyz; scipy's are xyzw.
    rotation = Rotation.from_quat(quats[:, [1, 2, 3, 0]]).as_matrix()
    covariances = np.einsum("nij,nj,nkj->nik", rotation, scales**2, rotation).astype(np.float32)
    order = np.argsort(scales, axis=1)
    normals = np.take_along_axis(rotation, order[:, None, :1], axis=2)[..., 0].astype(np.float32)
    sorted_scales = np.take_along_axis(scales, order, axis=1)
    return covariances, normals, sorted_scales[:, 0] < FLAT_RATIO * sorted_scales[:, 1], sorted_scales[:, 2]


def overlapping(first, second, means, covariances, normals, flat):
    """Whether each pair overlaps: close under the summed covariance and, if both are flat, aligned.

    The summed covariance keeps distinct depth layers and thin structures apart;
    the normals keep crossing surfaces apart.
    """
    delta = (means[second] - means[first]).astype(np.float64)
    summed = covariances[first].astype(np.float64) + covariances[second]
    solved = np.linalg.solve(summed, delta[..., None])[..., 0]
    close = np.einsum("ni,ni->n", delta, solved) < OVERLAP_DISTANCE**2
    aligned = np.abs(np.einsum("ni,ni->n", normals[first], normals[second])) >= NORMAL_COSINE
    return close & (aligned | ~(flat[first] & flat[second]))


def overlapping_pairs(means, radii, blocks, covariances, normals, flat):
    """Overlapping index pairs from different blocks, each once.

    A pair is looked up from whichever Gaussian's radius reaches the other, in
    chunks so neither the neighbor lists nor the overlap test hold every pair.
    """
    first, second = [np.zeros(0, int)], [np.zeros(0, int)]
    for block in np.unique(blocks):
        members = np.flatnonzero(blocks == block)
        tree = spatial.cKDTree(means[members])
        others = np.flatnonzero(blocks != block)
        for start in range(0, len(others), CHUNK):
            queries = others[start:start + CHUNK]
            neighbors = tree.query_ball_point(means[queries], radii[queries], workers=-1)
            counts = np.fromiter(map(len, neighbors), int, len(neighbors))
            query = np.repeat(queries, counts)
            found = members[np.fromiter(itertools.chain.from_iterable(neighbors), int, counts.sum())]
            for pair_start in range(0, len(query), CHUNK):
                pair = slice(pair_start, pair_start + CHUNK)
                overlaps = overlapping(query[pair], found[pair], means, covariances, normals, flat)
                first.append(query[pair][overlaps])
                second.append(found[pair][overlaps])
    first, second = np.concatenate(first), np.concatenate(second)
    keys = np.unique(np.minimum(first, second) * len(means) + np.maximum(first, second))
    return keys // len(means), keys % len(means)


def greedy_selection(scores, first, second):
    """Kept mask: in descending score order, keep each candidate no kept candidate overlaps.

    `first` and `second` are the overlapping pairs. Resolved in rounds over the
    pairs, with the sequential greedy's result: a candidate is decided once
    every higher-scored candidate it overlaps is.
    """
    order = np.argsort(-scores, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    first_higher = rank[first] < rank[second]
    higher = np.where(first_higher, first, second)
    lower = np.where(first_higher, second, first)
    state = np.full(len(scores), UNDECIDED, dtype=np.int8)
    while (state == UNDECIDED).any():
        kept_above = np.bincount(lower, state[higher] == KEPT, len(scores)) > 0
        open_above = np.bincount(lower, state[higher] == UNDECIDED, len(scores)) > 0
        undecided = state == UNDECIDED
        state[undecided & kept_above] = DROPPED
        state[undecided & ~kept_above & ~open_above] = KEPT
        pending = state[lower] == UNDECIDED
        higher, lower = higher[pending], lower[pending]
    return state == KEPT


class OverlapStitching:
    """Merge selection: keep block cores, and resolve the Gaussians near the boundaries."""

    def __init__(self, band_fraction=BAND_FRACTION):
        self.band_fraction = band_fraction

    def keep_masks(self, blocks, points, owners):
        """Per block, the mask of its Gaussians the merge keeps.

        `blocks` holds each block's `means`, `scales`, `quats` and `opacities`
        as NumPy arrays in the COLMAP frame. `points` and `owners` are the
        partition's SfM points and their blocks.
        """
        if len(blocks) == 1:
            return [np.ones(len(blocks[0]["means"]), bool)]
        extents = [extent(points, owners, block) for block in range(len(blocks))]
        band_width = self.band_fraction * np.median(extents)

        masks, bands, margins = [], [], []
        for block, splats in enumerate(blocks):
            positions = splats["means"][:, :2]
            own, _ = spatial.cKDTree(points[owners == block, :2]).query(positions, workers=-1)
            other, _ = spatial.cKDTree(points[owners != block, :2]).query(positions, workers=-1)
            margin = (other - own) / 2
            masks.append(margin >= band_width)
            bands.append(np.flatnonzero(np.abs(margin) < band_width))
            margins.append(margin[bands[-1]])
            logging.info("block %d: %d core and %d band of %d Gaussians",
                         block, masks[-1].sum(), len(bands[-1]), len(margin))

        sizes = [len(band) for band in bands]
        if not sum(sizes):
            return masks

        def gathered(key):
            return np.concatenate([splats[key][band] for splats, band in zip(blocks, bands)]).astype(np.float32)

        means = gathered("means")
        covariances, normals, flat, size = shapes(gathered("scales"), gathered("quats"))
        # Opaque, small, and deep in its own block. A heuristic, not an accuracy measure.
        scores = (special.expit(gathered("opacities"))
                  * np.clip(0.5 + np.concatenate(margins) / (2 * band_width), 0, 1)
                  / (1 + size / np.median(size)))

        # Capped at the band width, so a Gaussian larger than the band is matched only near its center.
        radii = np.minimum(np.sqrt(2) * OVERLAP_DISTANCE * size, band_width)
        block_of = np.repeat(np.arange(len(blocks)), sizes)
        first, second = overlapping_pairs(means, radii, block_of, covariances, normals, flat)
        kept = greedy_selection(scores, first, second)

        for mask, band, band_kept in zip(masks, bands, np.split(kept, np.cumsum(sizes)[:-1])):
            mask[band[band_kept]] = True
        logging.info("stitching: kept %d of %d band Gaussians, %d overlapping pairs",
                     kept.sum(), len(kept), len(first))
        return masks
