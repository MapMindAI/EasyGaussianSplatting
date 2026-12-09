"""Sequential reference-guided video restoration with Difix.

O_0 = Difix(I_0). Each later frame is restored with the last enhanced keyframe
as reference; the keyframe is replaced once optical flow between its original
and the current frame shows enough movement. See doc/video_refinement.md.
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import platform
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

# Full-size frames fragment the allocator; let PyTorch grow segments instead.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parent.parent
DIFIX_SOURCE = REPOSITORY_ROOT / "third_party" / "Difix3D" / "src"
DEFAULT_MODEL_DIRECTORY = pathlib.Path("/mnt/data/yeliu/Dev/data/models/difix")

# Settings of the Difix3D README and src/inference_difix.py.
PROMPT = "remove degradation"
TIMESTEP = 199
GUIDANCE_SCALE = 0.0
SEED = 42

REQUIRED_WEIGHTS = (
    "unet/diffusion_pytorch_model.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
    "text_encoder/model.safetensors",
)
X264 = ["-c:v", "libx264", "-preset", "slow", "-crf", "12", "-pix_fmt", "yuv420p"]
CONTACT_SHEET_FRAMES = 7
CONTACT_SHEET_TILE_WIDTH = 960
FLOW_WIDTH = 256
DEFAULT_KEYFRAME_MOTION_THRESHOLD = 0.05
MIN_KEYFRAME_STANDARD_DEVIATION = 5.0


def parse_processing_size(text: str) -> tuple[int, int] | None:
    if text.lower() in ("full", "input"):
        return None
    width, height = (int(value) for value in text.lower().split("x"))
    if width % 8 or height % 8:
        raise argparse.ArgumentTypeError(f"{text}: width and height must be multiples of 8")
    return width, height


def probe_video(path: pathlib.Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-show_streams", "-show_format", "-of", "json", str(path)],
        check=True, capture_output=True, text=True)
    return summarize_probe(json.loads(result.stdout), path)


def summarize_probe(probe: dict, path: pathlib.Path) -> dict:
    video = next(stream for stream in probe["streams"] if stream["codec_type"] == "video")
    audio = [stream for stream in probe["streams"] if stream["codec_type"] == "audio"]
    numerator, denominator = (int(value) for value in video["r_frame_rate"].split("/"))
    return {
        "path": str(path.resolve()),
        "width": int(video["width"]),
        "height": int(video["height"]),
        "frame_rate": video["r_frame_rate"],
        "frames_per_second": numerator / denominator,
        "frame_count": int(video["nb_read_packets"]),
        "duration_seconds": float(probe["format"]["duration"]),
        "video_codec": video["codec_name"],
        "pixel_format": video.get("pix_fmt"),
        "audio": [{
            "codec": stream["codec_name"],
            "sample_rate": stream.get("sample_rate"),
            "channels": stream.get("channels"),
        } for stream in audio],
    }


def read_frames(path: pathlib.Path, width: int, height: int):
    """Decoded RGB frames in presentation order, without re-timing or lossy re-encoding."""
    process = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vsync", "passthrough",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE)
    frame_bytes = width * height * 3
    try:
        while True:
            buffer = process.stdout.read(frame_bytes)
            if len(buffer) < frame_bytes:
                break
            yield Image.fromarray(np.frombuffer(buffer, np.uint8).reshape(height, width, 3))
    finally:
        process.stdout.close()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed decoding {path}")


def grayscale_for_flow(image: Image.Image, width: int = FLOW_WIDTH) -> np.ndarray:
    height = max(1, round(image.height * width / image.width))
    return np.asarray(image.convert("L").resize((width, height), Image.BILINEAR))


def optical_flow_motion(previous: Image.Image, current: Image.Image, width: int = FLOW_WIDTH) -> float:
    """Mean optical-flow magnitude from one frame to another, as a fraction of the frame width."""
    previous_gray = grayscale_for_flow(previous, width)
    current_gray = grayscale_for_flow(current, width)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(previous_gray, current_gray, None)
    return float(np.linalg.norm(flow, axis=2).mean()) / width


class KeyframeReference:
    """The enhanced keyframe Difix_ref is guided by, refreshed after enough movement."""

    def __init__(self, motion_threshold: float = DEFAULT_KEYFRAME_MOTION_THRESHOLD):
        self.motion_threshold = motion_threshold
        self.original = None
        self.enhanced = None
        self.previous = None
        self.count = 0

    def reference_for(self, original: Image.Image) -> tuple[Image.Image | None, bool]:
        """Reference for this frame, and whether this frame starts a new keyframe."""
        if self.enhanced is None:
            return None, True
        if self._moved_enough(original):
            return self.previous, True
        return self.enhanced, False

    def commit(self, original: Image.Image, enhanced: Image.Image, starts_keyframe: bool) -> None:
        self.previous = enhanced
        if starts_keyframe:
            self.original = original
            self.enhanced = enhanced
            self.count += 1

    def _moved_enough(self, original: Image.Image) -> bool:
        # Optical flow is undefined on a near-uniform keyframe, such as a fade-in.
        if grayscale_for_flow(self.original).std() < MIN_KEYFRAME_STANDARD_DEVIATION:
            return True
        return optical_flow_motion(self.original, original) >= self.motion_threshold


def representative_frame_indices(frame_count: int) -> list[int]:
    """First, middle and last frame plus evenly spaced ones between them."""
    return sorted(set(np.linspace(0, frame_count - 1, CONTACT_SHEET_FRAMES).round().astype(int).tolist()))


def check_model(path: pathlib.Path) -> None:
    missing = [name for name in REQUIRED_WEIGHTS if not (path / name).is_file()]
    if missing:
        raise SystemExit(f"{path} lacks {', '.join(missing)}; download it again (doc/video_refinement.md).")


def load_pipeline(path: pathlib.Path, device: str):
    if str(DIFIX_SOURCE) not in sys.path:
        sys.path.insert(0, str(DIFIX_SOURCE))
    from pipeline_difix import DifixPipeline

    pipeline = DifixPipeline.from_pretrained(str(path), trust_remote_code=True)
    pipeline.to(device)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def restore(pipeline, image: Image.Image, reference: Image.Image | None,
            processing_size: tuple[int, int], device: str) -> Image.Image:
    """One Difix call: resize to the processing size, run the pipeline, resize back (as Difix.sample)."""
    import torch

    # The VAE encoder samples its latent; reseeding each frame keeps that noise identical across frames.
    generator = torch.Generator(device).manual_seed(SEED)
    output = pipeline(
        PROMPT,
        image=image.resize(processing_size, Image.LANCZOS),
        ref_image=None if reference is None else reference.resize(processing_size, Image.LANCZOS),
        num_inference_steps=1,
        timesteps=[TIMESTEP],
        guidance_scale=GUIDANCE_SCALE,
        generator=generator,
    ).images[0]
    return output.resize(image.size, Image.LANCZOS)


def encode_videos(frames_directory: pathlib.Path, input_video: dict, output_directory: pathlib.Path) -> None:
    """The enhanced video, and original | enhanced side by side, from one read of the frames."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-framerate", input_video["frame_rate"], "-i", str(frames_directory / "%06d.png"),
         "-i", input_video["path"],
         "-filter_complex", "[0:v]split[enhanced][right];[1:v][right]hstack=inputs=2[side_by_side]",
         "-map", "[enhanced]", "-map", "1:a?", *X264, "-c:a", "copy",
         str(output_directory / "difix_sequential.mp4"),
         "-map", "[side_by_side]", "-map", "1:a?", *X264, "-c:a", "copy",
         str(output_directory / "side_by_side.mp4")],
        check=True)


def contact_sheet(pairs: list[tuple[int, Image.Image, Image.Image]], tile_width: int) -> Image.Image:
    """Rows of original | enhanced, each row labelled with its frame index."""
    label_height = 28
    width, height = pairs[0][1].size
    tile_height = round(height * tile_width / width)
    row_height = label_height + tile_height
    sheet = Image.new("RGB", (2 * tile_width, len(pairs) * row_height), "white")
    draw = ImageDraw.Draw(sheet)
    for row, (index, original, enhanced) in enumerate(pairs):
        top = row * row_height
        draw.text((8, top + 8), f"frame {index}: original", fill="black")
        draw.text((tile_width + 8, top + 8), f"frame {index}: enhanced", fill="black")
        sheet.paste(original.resize((tile_width, tile_height), Image.LANCZOS), (0, top + label_height))
        sheet.paste(enhanced.resize((tile_width, tile_height), Image.LANCZOS), (tile_width, top + label_height))
    return sheet


def gpu_information(device: str) -> dict:
    import torch

    properties = torch.cuda.get_device_properties(device)
    information = {
        "name": properties.name,
        "total_memory_gib": properties.total_memory / 2**30,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    try:
        information["driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],
            check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return information


def library_versions() -> dict:
    import diffusers
    import peft
    import transformers

    difix_commit = subprocess.run(
        ["git", "-c", f"safe.directory={DIFIX_SOURCE.parent}", "-C", str(DIFIX_SOURCE.parent), "rev-parse", "HEAD"],
        capture_output=True, text=True).stdout.strip()
    return {
        "python": platform.python_version(),
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "difix3d_commit": difix_commit or None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=pathlib.Path, required=True, help="Video to restore.")
    parser.add_argument("--output", type=pathlib.Path, required=True, help="Output directory.")
    parser.add_argument("--model-directory", type=pathlib.Path, default=DEFAULT_MODEL_DIRECTORY,
                        help="Folder holding the difix and difix_ref checkpoints.")
    parser.add_argument("--processing-size", type=parse_processing_size, default=None,
                        help="WIDTHxHEIGHT, or 'full' for the input size (default).")
    parser.add_argument("--keyframe-motion-threshold", type=float, default=DEFAULT_KEYFRAME_MOTION_THRESHOLD,
                        help="Replace the reference keyframe once mean optical flow from its original reaches "
                             "this fraction of the frame width (default 0.05).")
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()

    import torch

    single_model = arguments.model_directory / "difix"
    reference_model = arguments.model_directory / "difix_ref"
    check_model(single_model)
    check_model(reference_model)
    torch.backends.cudnn.deterministic = True

    input_video = probe_video(arguments.input)
    frames_directory = arguments.output / "frames"
    frames_directory.mkdir(parents=True, exist_ok=True)
    stale_frames = list(frames_directory.glob("*.png"))
    if stale_frames:
        raise SystemExit(f"{frames_directory} already holds {len(stale_frames)} frames; use an empty output.")

    width, height = input_video["width"], input_video["height"]
    processing_size = arguments.processing_size or (width - width % 8, height - height % 8)
    if processing_size[0] <= 0 or processing_size[1] <= 0:
        raise SystemExit(f"{width}x{height} is too small to process")
    print(f"{arguments.input}: {width}x{height} at {input_video['frame_rate']} fps, "
          f"{input_video['frame_count']} frames, {input_video['duration_seconds']:.3f} s; "
          f"Difix at {processing_size[0]}x{processing_size[1]}")
    sheet_indices = set(representative_frame_indices(input_video["frame_count"]))
    sheet_pairs = []
    frame_seconds = []
    writer = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_writes = []

    def restore_and_save(pipeline, index: int, image: Image.Image, reference: Image.Image | None) -> Image.Image:
        torch.cuda.synchronize(arguments.device)
        start = time.perf_counter()
        output = restore(pipeline, image, reference, processing_size, arguments.device)
        torch.cuda.synchronize(arguments.device)
        frame_seconds.append(time.perf_counter() - start)
        pending_writes.append(
            writer.submit(output.save, frames_directory / f"{index:06d}.png", compress_level=1))
        if index in sheet_indices:
            thumbnail_size = (CONTACT_SHEET_TILE_WIDTH, round(height * CONTACT_SHEET_TILE_WIDTH / width))
            sheet_pairs.append((index, image.resize(thumbnail_size, Image.LANCZOS),
                                output.resize(thumbnail_size, Image.LANCZOS)))
        return output

    frames = read_frames(arguments.input, width, height)
    # reset_peak_memory_stats needs an existing context: it does not initialize CUDA itself.
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(arguments.device)
    run_start = time.perf_counter()

    # Standard Difix's UNet must run before difix_ref is loaded: difix_ref's UNet module patches
    # diffusers' BasicTransformerBlock to attend across two views on import.
    keyframes = KeyframeReference(arguments.keyframe_motion_threshold)
    pipeline = load_pipeline(single_model, arguments.device)
    first = next(frames)
    keyframes.commit(first, restore_and_save(pipeline, 0, first, None), True)
    del pipeline
    torch.cuda.empty_cache()

    pipeline = load_pipeline(reference_model, arguments.device)
    for index, current in enumerate(frames, start=1):
        reference, starts_keyframe = keyframes.reference_for(current)
        enhanced = restore_and_save(pipeline, index, current, reference)
        keyframes.commit(current, enhanced, starts_keyframe)
        if index % 50 == 0:
            print(f"frame {index}: {np.mean(frame_seconds[-50:]):.3f} s/frame", flush=True)
    writer.shutdown(wait=True)
    for write in pending_writes:
        write.result()
    total_seconds = time.perf_counter() - run_start

    frame_count = len(frame_seconds)
    if frame_count != input_video["frame_count"]:
        print(f"warning: decoded {frame_count} frames, ffprobe counted {input_video['frame_count']}")
    encode_videos(frames_directory, input_video, arguments.output)
    contact_sheet(sheet_pairs, CONTACT_SHEET_TILE_WIDTH).save(arguments.output / "contact_sheet.png")

    inference_seconds = sum(frame_seconds)
    performance = {
        "inference_seconds": inference_seconds,
        "seconds_per_frame_mean": inference_seconds / frame_count,
        "seconds_per_frame_after_first_mean": float(np.mean(frame_seconds[1:])) if frame_count > 1 else None,
        "inference_frames_per_second": frame_count / inference_seconds,
        "wall_seconds_including_model_loading_and_io": total_seconds,
        "peak_memory_allocated_gib": torch.cuda.max_memory_allocated(arguments.device) / 2**30,
        "peak_memory_reserved_gib": torch.cuda.max_memory_reserved(arguments.device) / 2**30,
    }
    configuration = {
        "method": "O_0 = Difix(I_0); O_t = Difix_ref(I_t, K) with K the last enhanced keyframe",
        "models": {"first_frame": str(single_model.resolve()), "later_frames": str(reference_model.resolve())},
        "model_parameters": {
            "prompt": PROMPT,
            "num_inference_steps": 1,
            "timesteps": [TIMESTEP],
            "guidance_scale": GUIDANCE_SCALE,
            "dtype": "float32",
            "processing_size": list(processing_size),
            "resize_filter": "lanczos",
            "seed": SEED,
            "generator": "reseeded with the seed for every frame",
        },
        "reference_keyframes": {
            "strategy": "hold the last enhanced keyframe; replace it once mean optical flow from "
                        "the keyframe's original reaches the threshold",
            "motion_threshold_fraction_of_width": arguments.keyframe_motion_threshold,
            "optical_flow": "OpenCV DIS, medium preset, grayscale frames 256 px wide",
            "flow_width": FLOW_WIDTH,
            "minimum_keyframe_standard_deviation": MIN_KEYFRAME_STANDARD_DEVIATION,
            "count": keyframes.count,
        },
        "input_video": input_video,
        "output_encoding": X264,
        "gpu": gpu_information(arguments.device),
        "libraries": library_versions(),
        "performance": performance,
    }
    (arguments.output / "config.json").write_text(json.dumps(configuration, indent=2) + "\n")
    print(json.dumps(performance, indent=2))


if __name__ == "__main__":
    main()
