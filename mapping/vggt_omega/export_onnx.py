#!/usr/bin/env python3
"""Export a VGGT-Omega checkpoint to ONNX on the CPU, with decoded cameras,
and check it against PyTorch; see doc/tools.md.

    nice -n 19 python3 -m mapping.vggt_omega.export_onnx /path/to/vggt-omega
"""

import argparse
import gc
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

MODELS_DIRECTORY = Path(__file__).resolve().parents[2] / "models"
OUTPUT_NAMES = ["depth", "depth_conf", "pose_enc", "extrinsics", "intrinsics"]
OPSET = 18
SIZE = 416
# Checked at another frame count than traced, to show N stays dynamic.
TRACE_FRAMES = 3
CHECK_FRAMES = 4


def log(message, start=time.time()):
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def build_wrapper(source, checkpoint):
    import torch

    sys.path.insert(0, str(source))
    import vggt_omega.models.heads.utils as head_utils
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.rotation import quat_to_mat

    class TorchWithMatchedEinsum:
        """ONNX Einsum rejects the float x double einsum PyTorch promotes in the
        positional embedding, so cast both to the promoted type."""

        def __getattr__(self, name):
            return getattr(torch, name)

        @staticmethod
        def einsum(equation, first, second):
            dtype = torch.promote_types(first.dtype, second.dtype)
            return torch.einsum(equation, first.to(dtype), second.to(dtype))

    head_utils.torch = TorchWithMatchedEinsum()

    class CameraDepthModel(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, images):
            model = self.model
            tokens, patch_token_start = model.aggregator(images)
            pose_enc = model.camera_head(tokens, patch_token_start=patch_token_start)
            # Chunking loops over frames in Python, which would fix N at trace time.
            depth, depth_conf = model.dense_head(
                tokens, images=images, patch_token_start=patch_token_start, frames_chunk_size=None
            )
            extrinsics = torch.cat([quat_to_mat(pose_enc[..., 3:7]), pose_enc[..., :3, None]], dim=-1)
            # Upstream's encoding_to_camera fills a zeros tensor in place, which
            # traces poorly; stacking keeps N dynamic.
            height, width = images.shape[-2], images.shape[-1]
            fy = (height / 2) / torch.tan(pose_enc[..., 7] / 2)
            fx = (width / 2) / torch.tan(pose_enc[..., 8] / 2)
            zero = torch.zeros_like(fx)
            intrinsics = torch.stack((
                fx, zero, zero + width / 2,
                zero, fy, zero + height / 2,
                zero, zero, zero + 1,
            ), -1).reshape(*pose_enc.shape[:-1], 3, 3)
            return depth, depth_conf, pose_enc, extrinsics, intrinsics

    model = VGGTOmega(autocast=False).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True))
    return CameraDepthModel(model).eval()


def merge_weights(staged, output):
    """Gather the exporter's per-tensor weights files into one `.onnx.data`."""
    import onnx

    onnx.save_model(onnx.load(str(staged)), str(output), save_as_external_data=True,
                    location=output.name + ".data")
    onnx.checker.check_model(str(output))


def compare(output, images, expected, threads):
    """Each output's largest difference from PyTorch, relative to its largest value."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    session = onnxruntime.InferenceSession(str(output), options, providers=["CPUExecutionProvider"])
    actual = session.run(OUTPUT_NAMES, {"images": images})
    errors = {}
    for name, reference, value in zip(OUTPUT_NAMES, expected, actual):
        if reference.shape != value.shape:
            raise ValueError(f"{name}: ONNX shape {value.shape}, PyTorch {reference.shape}")
        errors[name] = float(np.abs(reference - value).max() / max(np.abs(reference).max(), 1e-12))
        log(f"{name} {value.shape} max relative error {errors[name]:.2e}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="checkout of the vggt-omega repository")
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIRECTORY / "vggt_omega_1b_416_reproduce.pt")
    parser.add_argument("--output", type=Path, default=MODELS_DIRECTORY / "vggt_omega_416_camera.onnx")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads, leaving the rest free")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    generator = torch.Generator().manual_seed(0)
    check_images = torch.rand(1, CHECK_FRAMES, 3, SIZE, SIZE, generator=generator)
    trace_images = torch.rand(1, TRACE_FRAMES, 3, SIZE, SIZE, generator=generator)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    wrapper = build_wrapper(args.source, args.checkpoint)
    log(f"loaded {args.checkpoint} with torch {torch.__version__} on {args.threads} threads")
    with torch.inference_mode():
        expected = [tensor.numpy() for tensor in wrapper(check_images)]
    log(f"PyTorch reference at N={CHECK_FRAMES}")

    with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
        staged = Path(staging) / "model.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                wrapper, (trace_images,), str(staged),
                input_names=["images"], output_names=OUTPUT_NAMES,
                dynamic_axes={name: {1: "N"} for name in ["images", *OUTPUT_NAMES]},
                opset_version=OPSET, dynamo=False,
            )
        log(f"traced at N={TRACE_FRAMES}")
        # The weights would otherwise be held twice while merging and checking.
        del wrapper
        gc.collect()
        merge_weights(staged, args.output)
    log(f"wrote {args.output} and its .data")

    errors = compare(args.output, check_images.numpy(), expected, args.threads)
    args.output.with_suffix(".json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint.resolve()),
        "torch": torch.__version__,
        "opset": OPSET,
        "size": SIZE,
        "outputs": {
            "depth": "[1,N,H,W,1]",
            "depth_conf": "[1,N,H,W]",
            "pose_enc": "[1,N,9] (tx,ty,tz,qx,qy,qz,qw,fov_h,fov_w)",
            "extrinsics": "[1,N,3,4] OpenCV camera-from-world",
            "intrinsics": "[1,N,3,3] pixels at H x W, principal point at the centre",
        },
        "notes": "Input images [1,N,3,H,W] RGB float32 in [0,1]; normalization is inside the graph. "
                 "Depth and translation share one arbitrary scale per call.",
        "max_relative_errors": errors,
    }, indent=2) + "\n")
    log("done")


if __name__ == "__main__":
    main()
