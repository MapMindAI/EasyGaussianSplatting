"""SuperPoint, LightGlue, and SALAD run in-process with ONNX Runtime.

The same ONNX models EasyTensorRT's Triton server serves, read from its
`model_repository/`, behind the `run` of its Triton clients, so the adapters in
`clients.py` take either.
"""
from __future__ import annotations

import queue
import subprocess
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from pycolmap import logging

from mapping.onnx_session import IMAGENET_MEAN, IMAGENET_STD, onnx_session

MODEL_REPOSITORY_DIR = (
    Path(__file__).resolve().parents[2] / "third_party" / "EasyTensorRT" / "model_repository"
)


@cache
def _concurrent_gpu_runs():
    """Calls per model at once on CUDA: 4 on GPUs of 16 GiB or more, else 1."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout
        runs = 4 if min(int(line) for line in output.split()) >= 16 * 1024 else 1
    except (OSError, subprocess.CalledProcessError, ValueError):
        runs = 1
    logging.info(f"Running up to {runs} calls at once per ONNX model")
    return runs


class _Model:
    def __init__(self, name):
        model_directory = MODEL_REPOSITORY_DIR / f"{name}_onnx" / "1"
        model_paths = sorted(model_directory.glob("*.onnx"))
        if not model_paths:
            raise FileNotFoundError(
                f"No ONNX model in {model_directory}; run: "
                "git submodule update --init third_party/EasyTensorRT"
            )
        with open(model_paths[0], "rb") as model_file:
            if model_file.read(64).startswith(b"version https://git-lfs"):
                raise FileNotFoundError(
                    f"{model_paths[0]} is a Git LFS pointer; run in third_party/EasyTensorRT: "
                    "git lfs install && git lfs pull"
                )
        session = onnx_session(model_paths[0])
        self.input_shape = session.get_inputs()[0].shape
        # One session per concurrent call: concurrent runs of one CUDA session corrupt
        # its shared buffers (CUDA error 716). On the CPU each call already uses every core.
        on_gpu = session.get_providers()[0] == "CUDAExecutionProvider"
        self._sessions = queue.SimpleQueue()
        self._sessions.put(session)
        for _ in range(_concurrent_gpu_runs() - 1 if on_gpu else 0):
            self._sessions.put(onnx_session(model_paths[0]))

    def run(self, output_names, inputs):
        session = self._sessions.get()
        try:
            return session.run(output_names, inputs)
        finally:
            self._sessions.put(session)


class SuperPoint:
    def __init__(self, max_image_shape=960, keypoint_thresh=0.015):
        self._session = _Model("superpoint")
        self._max_image_shape = max_image_shape
        self._keypoint_threshold = np.array([[keypoint_thresh]], dtype=np.float32)

    def run(self, image_bgr):
        # Sized as triton_client/superpoint.py does, so both backends detect on the same pixels.
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
        height, width = gray.shape
        longest = self._max_image_shape
        resized_size = (width, height)
        if width >= height and width > longest:
            resized_size = (longest, int(longest * height / width))
        elif height > width and height > longest:
            resized_size = (int(longest * width / height), longest)
        if resized_size != (width, height):
            gray = cv2.resize(gray, resized_size)
        keypoints, scores, descriptors = self._session.run(
            ["kpts", "scores", "descps"],
            {"image": gray[None, None], "keypoint_threshold": self._keypoint_threshold},
        )
        keypoints = keypoints * np.array(
            [width / resized_size[0], height / resized_size[1]], dtype=np.float32
        )
        return keypoints, descriptors, scores


class LightGlue:
    def __init__(self, match_thresh=0.2):
        self._session = _Model("lightglue")
        self._match_threshold = np.array([[match_thresh]], dtype=np.float32)

    def run(self, kpts0, desc0, img_shape0, kpts1, desc1, img_shape1, mask0, mask1):
        match_indices, scores = self._session.run(
            ["match_indices", "score"],
            {
                "kpts0": kpts0, "kpts1": kpts1,
                "desc0": desc0, "desc1": desc1,
                "mask0": mask0, "mask1": mask1,
                "img_shape0": img_shape0, "img_shape1": img_shape1,
                "threshold": self._match_threshold,
            },
        )
        return match_indices[0], scores[0]


def salad_input(image_bgr, input_size):
    """The centre square, resized and ImageNet-normalized, as (1, 3, size, size)
    float16: triton_client/salad.py's preprocessing."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    crop = min(height, width)
    top, left = (height - crop) // 2, (width - crop) // 2
    rgb = cv2.resize(rgb[top:top + crop, left:left + crop], (input_size, input_size))
    normalized = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return normalized.transpose(2, 0, 1)[None].astype(np.float16)


class Salad:
    def __init__(self):
        self._session = _Model("salad")
        self._input_size = self._session.input_shape[-1]

    def run(self, image_bgr):
        return self._session.run(["descriptor"], {"input": salad_input(image_bgr, self._input_size)})[0]
