"""Overlap stitching of independently trained blocks (doc/block_training.md); not implemented yet."""
import logging


class OverlapStitching:
    """Reconcile the blocks' Gaussians across their overlapping regions after the ownership crop."""

    def stitch(self, blocks, merged):
        """`merged`, the concatenated owned Gaussians, stitched across the block overlaps.

        `blocks` holds, per block, its full checkpoint `splats` in the shared
        normalized frame and the boolean mask of the Gaussians it owns.
        """
        logging.warning("Overlap stitching is not implemented yet; keeping the ownership crop as is")
        return merged
