"""The per-image depths the depth stage writes, and their filtering.

Each image's Depth message in the workspace's depth records
(mapping/image_records.py) holds the depth model's full output for the image at
its own resolution (416 x 416 for VGGT-Omega): `depth` as float16, already
scaled into the frame of the input model, `confidence` as a uint8 count of
CONFIDENCE_STEP, and the group's `scale` from model units to that frame. An
image without depth gets an empty message. The only filtering on write zeroes depth
discontinuities, the floaters a model predicts between a surface and what lies
behind it. Readers choose a DepthFilter, apply it with supervised_depth, and
take one point per kept map pixel, at its centre in the image as they load
it, with depth_rows.
"""

from typing import NamedTuple

import cv2
import numpy as np

from common.proto import record_pb2

# Stored confidence resolution; anything above 255 steps (12.75) saturates.
CONFIDENCE_STEP = 0.05
DEPTH_EDGE_THRESHOLD = 0.15


class DepthMap(NamedTuple):
    depth: np.ndarray  # (H, W) float32 in the input model's frame.
    confidence: np.ndarray  # (H, W) float32.
    scale: float  # From the depth model's units to the input model's frame.


class DepthFilter(NamedTuple):
    """Which pixels of a DepthMap to supervise on. The depth range is in the
    depth model's units, before scaling."""
    min_confidence: float = 0.5
    min_depth: float = 0.1
    max_depth: float = 5.0


def stored_precision(depth, confidence):
    """`depth` as float16 and `confidence` as uint8 counts of CONFIDENCE_STEP."""
    depth = np.asarray(depth)
    if not (np.abs(depth) <= np.finfo(np.float16).max).all():
        raise ValueError("depth beyond float16's range of 65504")
    confidence_steps = np.clip(np.rint(np.asarray(confidence) / CONFIDENCE_STEP), 0, 255)
    return depth.astype(np.float16), confidence_steps.astype(np.uint8)


def depth_message(depth_map):
    """A DepthMap as a record Depth message at stored_precision, or None as an empty one."""
    if depth_map is None:
        return record_pb2.Depth()
    depth, confidence = stored_precision(depth_map.depth, depth_map.confidence)
    height, width = depth.shape
    return record_pb2.Depth(
        width=width,
        height=height,
        depth=depth.astype("<f2").tobytes(),
        confidence=confidence.tobytes(),
        scale=depth_map.scale,
    )


def depth_map_from_message(message):
    """A Depth message as a DepthMap, or None for an image without depth."""
    if message.width * message.height == 0:
        return None
    shape = (message.height, message.width)
    return DepthMap(
        np.frombuffer(message.depth, dtype="<f2").reshape(shape).astype(np.float32),
        np.frombuffer(message.confidence, dtype=np.uint8).reshape(shape) * np.float32(CONFIDENCE_STEP),
        message.scale,
    )


def training_masks(segmentations):
    """A function from an image name to its training mask in the
    `segmentations` records (which may be None), True where training looks, or
    None when it has none."""
    from mapping.image_records import decode_mask

    def mask(image_name):
        if segmentations is None or image_name not in segmentations:
            return None
        return decode_mask(segmentations.read(image_name))

    return mask


def without_depth_discontinuities(depth):
    """`depth` with 0 wherever its log-depth gradient jumps past
    DEPTH_EDGE_THRESHOLD: pixels straddling a surface and its background, which
    a model fills with depths in between. Scale-free, so it can run on depth in
    any units. At the map's resolution one pixel already spans about 5 source
    pixels of a 1920 image, so the edges are not grown further."""
    depth = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    log_depth = np.zeros(depth.shape, dtype=np.float32)
    log_depth[valid] = np.log(depth[valid])
    gradient_x = cv2.Sobel(log_depth, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(log_depth, cv2.CV_32F, 0, 1, ksize=3)
    return np.where(valid & (np.hypot(gradient_x, gradient_y) <= DEPTH_EDGE_THRESHOLD), depth, 0)


def supervised_depth(depth_map, mask, depth_filter):
    """`depth_map`'s depth at its own resolution, 0 wherever `depth_filter` or
    the training `mask` (True to keep, at any size, or None) rejects it."""
    depth = depth_map.depth
    usable = (
        np.isfinite(depth)
        & (depth > 0)
        & (depth >= depth_filter.min_depth * depth_map.scale)
        & (depth <= depth_filter.max_depth * depth_map.scale)
        & (depth_map.confidence >= depth_filter.min_confidence)
    )
    if mask is not None:
        usable &= mask_at(mask, depth.shape)
    return np.where(usable, depth, 0).astype(np.float32)


def mask_at(mask, shape):
    """The boolean `mask`, at any size, resized by nearest neighbour to `shape` (height, width)."""
    return cv2.resize(mask.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST) > 0


def upsample(depth, width, height):
    """`depth` bilinearly interpolated to `height` x `width` for display, only between
    positive pixels: a pixel any 0 contributes to stays 0 rather than blending
    a surface into the background."""
    depth = np.asarray(depth, dtype=np.float32)
    if depth.shape == (height, width):
        return depth
    size = (width, height)
    valid = cv2.resize((depth > 0).astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    interpolated = cv2.resize(depth, size, interpolation=cv2.INTER_LINEAR)
    return np.where(valid > 1 - 1e-4, interpolated, 0).astype(np.float32)


def depth_rows(depth, width, height):
    """(N, 3) float32 (x, y, depth) rows, one per positive pixel of `depth`,
    placed at that pixel's centre in a `width` x `height` image of the same
    view. x and y are pixel coordinates over (size - 1), clipped to [0, 1].

    The map holds every pixel the model predicted; interpolating it to the
    image's resolution would only add points carrying no new information."""
    map_height, map_width = depth.shape
    lines, columns = np.nonzero(depth > 0)
    rows = np.empty((len(lines), 3), dtype=np.float32)
    rows[:, 0] = ((columns + 0.5) * (width / map_width) - 0.5) / (width - 1)
    rows[:, 1] = ((lines + 0.5) * (height / map_height) - 0.5) / (height - 1)
    np.clip(rows[:, :2], 0, 1, out=rows[:, :2])
    rows[:, 2] = depth[lines, columns]
    return rows
