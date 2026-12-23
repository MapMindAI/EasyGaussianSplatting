#!/usr/bin/env python3
"""Export a VGGT-Omega checkpoint to ONNX on the CPU, and check it against PyTorch.

    nice -n 19 python3 -m mapping.vggt_omega.export_onnx /path/to/vggt-omega

The first argument is a checkout of github.com/facebookresearch/vggt-omega;
this needs torch>=2.6, onnx, and onnxruntime. The graph takes `images`
(1, N, 3, H, W), RGB float32 in [0, 1] with any N, and returns `depth`,
`depth_conf`, `pose_enc`, and that encoding decoded into `extrinsics`
(1, N, 3, 4) OpenCV camera-from-world and `intrinsics` (1, N, 3, 3). Weights go
into one `.onnx.data` beside the graph; a `.json` beside it records the export.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

MODELS_DIRECTORY = Path(__file__).resolve().parents[2] / "models"
OUTPUT_NAMES = ["depth", "depth_conf", "pose_enc", "extrinsics", "intrinsics"]
OPSET = 18


def log(message, start=time.time()):
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def build_wrapper(source, checkpoint):
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(source))
    import vggt_omega.models.heads.utils as head_utils
    from vggt_omega.models import VGGTOmega

    class TorchWithMatchedEinsum:
        """PyTorch promotes float x double in the positional embedding's einsum;
        ONNX Einsum needs one type, so cast the float side up explicitly."""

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
            height, width = images.shape[-2], images.shape[-1]
            x, y, z, w = F.normalize(pose_enc[..., 3:7], dim=-1).unbind(-1)
            rotation = torch.stack((
                1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
            ), -1).reshape(*pose_enc.shape[:-1], 3, 3)
            extrinsics = torch.cat([rotation, pose_enc[..., :3, None]], dim=-1)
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
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return CameraDepthModel(model).eval()


def export(wrapper, output, size, trace_frames, generator):
    """Trace at `trace_frames`, then gather the per-tensor weights files the
    exporter writes into one `.onnx.data`. Returns the node count."""
    import onnx
    import torch

    trace_images = torch.rand(1, trace_frames, 3, size, size, generator=generator)
    dynamic_axes = {name: {1: "N"} for name in ["images", *OUTPUT_NAMES]}
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / "model.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                wrapper, (trace_images,), str(staged),
                input_names=["images"], output_names=OUTPUT_NAMES, dynamic_axes=dynamic_axes,
                opset_version=OPSET, do_constant_folding=True, dynamo=False, external_data=True,
            )
        log("traced")
        graph = onnx.load(str(staged))
    onnx.save_model(
        graph, str(output), save_as_external_data=True, all_tensors_to_one_file=True,
        location=output.name + ".data", size_threshold=1024,
    )
    node_count = len(graph.graph.node)
    del graph
    onnx.checker.check_model(str(output))
    return node_count


def compare(wrapper, output, size, check_frames, threads, generator):
    """Each output's largest difference from PyTorch, relative to its largest value."""
    import onnxruntime
    import torch

    images = torch.rand(1, check_frames, 3, size, size, generator=generator)
    with torch.inference_mode():
        expected = [tensor.numpy() for tensor in wrapper(images)]
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(output), options, providers=["CPUExecutionProvider"])
    actual = session.run(OUTPUT_NAMES, {"images": images.numpy()})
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
    parser.add_argument("--size", type=int, default=416, help="the checkpoint's square input size")
    parser.add_argument("--trace-frames", type=int, default=3)
    parser.add_argument("--check-frames", type=int, default=4, help="N for the comparison; unlike the trace's")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads, leaving the rest free")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    generator = torch.Generator().manual_seed(0)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    wrapper = build_wrapper(args.source, args.checkpoint)
    log(f"loaded {args.checkpoint} with torch {torch.__version__} on {args.threads} threads")
    node_count = export(wrapper, args.output, args.size, args.trace_frames, generator)
    log(f"wrote {args.output} and its .data, {node_count} nodes")
    errors = compare(wrapper, args.output, args.size, args.check_frames, args.threads, generator)

    args.output.with_suffix(".json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint.resolve()),
        "torch": torch.__version__,
        "opset": OPSET,
        "dtype": "float32",
        "height": args.size,
        "width": args.size,
        "input": "images [1,N,3,H,W] RGB float32 in [0,1]; N dynamic",
        "outputs": {
            "depth": "[1,N,H,W,1]",
            "depth_conf": "[1,N,H,W]",
            "pose_enc": "[1,N,9] (tx,ty,tz,qx,qy,qz,qw,fov_h,fov_w)",
            "extrinsics": "[1,N,3,4] OpenCV camera-from-world",
            "intrinsics": "[1,N,3,3] pixels at H x W, principal point at the centre",
        },
        "notes": "Normalization is inside the graph. Depth and translation share one arbitrary scale per call.",
        "nodes": node_count,
        "trace_frames": args.trace_frames,
        "check_frames": args.check_frames,
        "max_relative_errors": errors,
    }, indent=2) + "\n")
    log("done")


if __name__ == "__main__":
    main()
