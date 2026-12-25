"""SuperPoint, LightGlue, FlexGlue, SALAD, and DA3 clients, on Triton or in-process.

Thin adapters over the clients vendored in
`third_party/EasyTensorRT/triton_client`, which import each other by bare
module name, so that directory goes on `sys.path` instead of being imported as
a package. Given no Triton URL, the feature adapters run the same ONNX models
in-process (`onnx_models.py`). The adapters normalize away the batch axis and the fixed-size
keypoint blocks the exported graphs use, so callers only ever see the
detections an image actually has.
"""
from __future__ import annotations

import sys
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

_TRITON_CLIENT_DIR = (
    Path(__file__).resolve().parents[2] / "third_party" / "EasyTensorRT" / "triton_client"
)
if not (_TRITON_CLIENT_DIR / "superpoint.py").is_file():
    raise ImportError(
        f"Missing {_TRITON_CLIENT_DIR}; run: "
        "git submodule update --init third_party/EasyTensorRT"
    )
if str(_TRITON_CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(_TRITON_CLIENT_DIR))

from . import onnx_models  # noqa: E402

# LightGlue's exported graph takes a fixed-size keypoint block per image (see
# third_party/EasyTensorRT/model_repository*/lightglue_*/config.pbtxt). Nothing
# downstream can use a detection past that -- the mapper only ever sees
# keypoints the matcher matched -- so extraction caps at it rather than
# persisting keypoints no stage would read. Re-exporting the graph larger means
# re-extracting. FlexGlue takes any number, but shares these detections.
MATCHER_NUM_KEYPOINTS = 512

# Longest side SuperPoint detects on. A larger image is downscaled to it and
# its keypoints scaled back, so a cube face of any size still lands in
# full-resolution coordinates. It is the size the TensorRT plan is built
# around, and detecting on a 2000-pixel face instead costs several times the
# GPU memory for detections the 512-point matcher input cannot carry anyway.
DETECTOR_MAX_IMAGE_SIZE = 960

# Images whose 4 MB of FlexGlue features stay in memory: enough for the
# sequential pairs, which lie within a few dozen images of each other.
DENSE_FEATURE_CACHE_SIZE = 256

# FlexGlue requests on Triton at once. The server runs one matcher, so more only
# queue there; a desktop GPU twice dropped out under 8, and matched as fast with 2.
MAX_FLEXGLUE_REQUESTS = 2


@dataclass
class LocalFeatures:
    """One image's detections, strongest first."""

    keypoints: np.ndarray  # (N, 2) in image coordinates
    descriptors: np.ndarray  # (N, D) float32


@dataclass
class MatchImage:
    """One image of a pair to match."""

    name: str
    size: tuple[int, int]  # (width, height)
    features: LocalFeatures


def _without_batch_axis(array, ndim):
    array = np.asarray(array, dtype=np.float32)
    return array[0] if array.ndim > ndim else array


class LocalFeatureExtractor:
    """SuperPoint keypoints and descriptors, on Triton at `triton_url` or else ONNX Runtime."""

    def __init__(self, triton_url, keypoint_threshold=0.015, model_version="1"):
        if not triton_url:
            self._client = onnx_models.SuperPoint(DETECTOR_MAX_IMAGE_SIZE, keypoint_threshold)
            return
        from superpoint import SuperPoint

        self._client = SuperPoint(
            triton_url,
            model_version=model_version,
            max_image_shape=DETECTOR_MAX_IMAGE_SIZE,
            keypoint_thresh=keypoint_threshold,
        )

    def extract(self, image_bgr) -> LocalFeatures:
        keypoints, descriptors, scores = self._client.run(image_bgr)
        keypoints = _without_batch_axis(keypoints, 2)
        descriptors = _without_batch_axis(descriptors, 2)
        scores = _without_batch_axis(scores, 1)
        # The TensorRT plan returns a fixed-size block padded with zero-score
        # entries while the ONNX model returns only its detections; keeping the
        # positive scores covers both. A real detection always scores at least
        # the extractor's threshold.
        strongest = np.argsort(-scores)[:MATCHER_NUM_KEYPOINTS]
        strongest = strongest[scores[strongest] > 0.0]
        return LocalFeatures(keypoints[strongest], descriptors[strongest])


class GlobalFeatureExtractor:
    """One SALAD place-recognition descriptor per image, on Triton at
    `triton_url` or else ONNX Runtime."""

    def __init__(self, triton_url, model_version="1"):
        if not triton_url:
            self._client = onnx_models.Salad()
            return
        from salad import SaladClient

        self._client = SaladClient(triton_url=triton_url, model_version=model_version)

    def extract(self, image_bgr) -> np.ndarray:
        return np.asarray(self._client.run(image_bgr), dtype=np.float32).reshape(-1)


class LightGlueMatcher:
    """LightGlue matches between two images' local features, on Triton at
    `triton_url` or else ONNX Runtime."""

    def __init__(self, triton_url, match_threshold, model_version="1"):
        if not triton_url:
            self._client = onnx_models.LightGlue(match_threshold)
            return
        from lightglue import LightGlue

        self._client = LightGlue(
            triton_url, model_version=model_version, match_thresh=match_threshold
        )

    def match(self, image1: MatchImage, image2: MatchImage) -> np.ndarray:
        """Matches two images' features.

        Only each image's leading `MATCHER_NUM_KEYPOINTS` detections take part.
        `LocalFeatures` is ordered strongest first, so that prefix is the
        strongest subset and the indices need no remapping.

        Returns the (M, 2) uint32 index pairs into the two images' keypoints
        that COLMAP's `matches` table expects.
        """
        features1, features2 = image1.features, image2.features
        keypoints1, descriptors1, mask1 = _padded_block(features1)
        keypoints2, descriptors2, mask2 = _padded_block(features2)
        match_indices, _ = self._client.run(
            keypoints1,
            descriptors1,
            _image_shape(image1.size),
            keypoints2,
            descriptors2,
            _image_shape(image2.size),
            mask0=mask1,
            mask1=mask2,
        )
        num_keypoints1 = min(len(features1.keypoints), MATCHER_NUM_KEYPOINTS)
        num_keypoints2 = min(len(features2.keypoints), MATCHER_NUM_KEYPOINTS)
        # Padded rows match nothing, but bound the result anyway: an index past
        # either image's detections would corrupt the database.
        return _index_pairs(
            np.asarray(match_indices).reshape(-1)[:num_keypoints1], num_keypoints2
        )


class FlexGlueMatcher:
    """FlexGlue matches between two images' keypoints, on Triton at
    `triton_url` or else ONNX Runtime.

    It ignores the keypoints' own descriptors and matches through dense features
    of the images, which `read_image` returns as BGR by name.
    """

    def __init__(self, triton_url, read_image, match_threshold):
        if triton_url:
            from flexglue import FlexGlue

            client = FlexGlue(triton_url, filter_threshold=match_threshold)
            request_slot = threading.BoundedSemaphore(MAX_FLEXGLUE_REQUESTS)
        else:
            # Limits its own concurrent runs.
            client = onnx_models.FlexGlue(match_threshold)
            request_slot = nullcontext()
        self._client = client
        self._request_slot = request_slot

        # Over `client`, not `self`: a cycle would keep the features and the
        # model's GPU memory through global mapping.
        def describe(name):
            image = read_image(name)
            with request_slot:
                return client.describe(image)

        self._dense_features = lru_cache(DENSE_FEATURE_CACHE_SIZE)(describe)

    def match(self, image1: MatchImage, image2: MatchImage) -> np.ndarray:
        """The index pairs `LightGlueMatcher.match` returns."""
        keypoints1, keypoints2 = image1.features.keypoints, image2.features.keypoints
        if len(keypoints1) == 0 or len(keypoints2) == 0:
            return np.empty((0, 2), dtype=np.uint32)
        dense_features1 = self._dense_features(image1.name)
        dense_features2 = self._dense_features(image2.name)
        with self._request_slot:
            matched, _, _ = self._client.match(
                dense_features1,
                dense_features2,
                keypoints1,
                keypoints2,
                image1.size[::-1],
                image2.size[::-1],
            )
        return _index_pairs(matched, len(keypoints2))


class DepthEstimator:
    """Depth for a fixed-size group of views, via the Triton Depth Anything 3 model."""

    def __init__(self, triton_url, expected_num_images, model_version="1"):
        from depthanything3 import DepthAnything3

        self._client = DepthAnything3(
            triton_url=triton_url,
            model_version=model_version,
            expected_num_images=expected_num_images,
        )

    def run(self, images_bgr):
        """`depth_list` and `depth_conf_list`, one (H, W) array per input image,
        and DA3's (3, 4) `camera_from_world_list`, all in one arbitrary scale."""
        result = self._client.run(images_bgr)
        return {
            "depth_list": result["depth_list"],
            "depth_conf_list": result["depth_conf_list"],
            "camera_from_world_list": result["extrinsics_list"],
        }


def _index_pairs(matched, num_keypoints2):
    """The (index1, index2) rows of `matched`, each keypoint's match or -1."""
    indices1 = np.flatnonzero((matched >= 0) & (matched < num_keypoints2))
    return np.column_stack([indices1, matched[indices1]]).astype(np.uint32)


def _padded_block(features):
    """The (keypoints, descriptors, mask) triple LightGlue's fixed-size inputs
    expect, holding the strongest detections that fit, with the unfilled rows
    masked off."""
    strongest_keypoints = features.keypoints[:MATCHER_NUM_KEYPOINTS]
    strongest_descriptors = features.descriptors[:MATCHER_NUM_KEYPOINTS]
    count = len(strongest_keypoints)
    keypoints = np.zeros((1, MATCHER_NUM_KEYPOINTS, 2), dtype=np.float32)
    descriptors = np.zeros(
        (1, MATCHER_NUM_KEYPOINTS, features.descriptors.shape[1]), dtype=np.float32
    )
    mask = np.zeros((1, MATCHER_NUM_KEYPOINTS, 1), dtype=bool)
    keypoints[0, :count] = strongest_keypoints
    descriptors[0, :count] = strongest_descriptors
    mask[0, :count] = True
    return keypoints, descriptors, mask


def _image_shape(image_size):
    width, height = image_size
    return np.array([[height, width]], dtype=np.int32)
