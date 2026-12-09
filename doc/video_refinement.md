# Video refinement

`video_refinement/difix_sequential.py` restores a rendered video with
[Difix](https://github.com/nv-tlabs/Difix3D) (submodule `third_party/Difix3D`),
frame by frame, each frame guided by the previous result:

```text
O_0 = Difix(I_0)                  # nvidia/difix
O_t = Difix_ref(I_t, O_{t-1})     # nvidia/difix_ref, t = 1 … N-1
```

`I_t` is always the original frame; the reference is always the previous
*enhanced* frame. No depth, poses, flow, blending or sharpening.

## Model settings

From the Difix3D README and `src/inference_difix.py`:

| Setting | Value |
| --- | --- |
| Loading | `DifixPipeline.from_pretrained(<folder>, trust_remote_code=True)` |
| Call | `pipe("remove degradation", image=I_t, ref_image=O_{t-1}, num_inference_steps=1, timesteps=[199], guidance_scale=0.0)` |
| Precision | float32 |
| Processing size | 1024×576 (`--processing-size`), Lanczos resize in and back out, as `Difix.sample` |
| Seed | 42; the generator is reseeded every frame, since the VAE samples its latent |
| Encoding | libx264 CRF 12, preset slow, yuv420p; audio copied |

The pipeline itself runs at whatever size it is given; Difix was trained and
is run by `inference_difix.py` at 1024×576. For a non-16:9 input pass a
size of the input's aspect ratio, e.g. `--processing-size 768x768`.

`difix_ref`'s UNet module rewrites diffusers' `BasicTransformerBlock` on
import to attend across image and reference, so the script runs the first
frame with `difix` before loading `difix_ref`.

## Environment

A CUDA GPU, Python 3.10+, FFmpeg on `PATH`, and a CUDA
build of PyTorch. Then:

```bash
git submodule update --init third_party/Difix3D
pip install -r video_refinement/requirements.txt
```

The checkpoints live in one folder with `difix/` and `difix_ref/`
subfolders (default `/mnt/data/yeliu/Dev/data/models/difix`). Each needs
`unet/`, `vae/` and `text_encoder/` weights; the script stops naming any that
are missing. To fetch one again:

```bash
huggingface-cli download nvidia/difix --local-dir <model folder>/difix
```

## Run

```bash
python video_refinement/difix_sequential.py \
    --input data/video_refinement/front_pinhole_90hfov_1920x1080_60hz.mp4 \
    --output output/difix_sequential
```

The output folder must not already hold frames. It receives:

| Path | Content |
| --- | --- |
| `difix_sequential.mp4` | Enhanced video: input frame count, order and rate; audio copied |
| `frames/%06d.png` | Every enhanced frame, lossless |
| `side_by_side.mp4` | Original left, enhanced right |
| `contact_sheet.png` | First, middle, last and evenly spaced frames, original \| enhanced |
| `config.json` | Models, settings, seed, input video, GPU, library versions, timing and peak memory |

For a short run first, use the 300-frame square video with
`--input data/video_refinement/front_pinhole_90fov_10hz_30s.mp4 --processing-size 768x768`.

## Test videos

Cut from the equirectangular render `data/video_refinement/raw_360.mp4`
(7680×3840, 60 fps):

```bash
ffmpeg -t 30 -i raw_360.mp4 -an -c:v libx264 -crf 14 -preset slow -pix_fmt yuv420p \
    -vf "fps=10,v360=input=equirect:output=flat:h_fov=90:v_fov=90:w=2048:h=2048:interp=lanczos" \
    front_pinhole_90fov_10hz_30s.mp4
ffmpeg -i raw_360.mp4 -an -c:v libx264 -crf 14 -preset slow -pix_fmt yuv420p \
    -vf "v360=input=equirect:output=flat:h_fov=90:v_fov=58.7155:w=1920:h=1080:interp=lanczos" \
    front_pinhole_90hfov_1920x1080_60hz.mp4
```

## Evaluation

Watch `side_by_side.mp4` at full size and step through frames, judging:

1. Rendering artifacts removed (floaters, blur, holes).
2. Texture and detail restored.
3. Objects and structure preserved, nothing hallucinated.
4. Temporal consistency between consecutive frames; flicker or swimming textures.
5. Whether wrong details accumulate: compare early and late rows of the contact sheet.

Timing and memory are in `config.json` under `performance`.
