#!/usr/bin/env bash
# Stitch an Insta360 capture into an equirectangular video with the AI-stitch
# settings we reconstruct from. Runs inside the container; scripts/insta360/insta360_run_stitch.sh,
# scripts/run_pipeline.sh, scripts/run_panorama_mapping.sh, and the pipeline
# server drive it.
set -euo pipefail

if [ $# -ne 3 ]; then
  echo "Usage: $0 <input.insv> <output.mp4> <output_size>" >&2
  exit 1
fi

INPUT_INSV="$1"
OUTPUT_VIDEO="$2"
OUTPUT_SIZE="$3"
# The only place the image's SDK path is spelled out; the host scripts forward
# the variable empty when the caller has not set one.
MODEL_ROOT_DIR="${MODEL_ROOT_DIR:-/EasyGaussianSplatting/data/sdk_dir}"

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/usr/local/lib"

# Exit 0 iff the video decodes a frame and matches the requested size. The
# decode check matters even for pre-existing files: insta360_media_stitcher can
# exit 0 while writing a corrupt file (e.g. encoder init failure mid-run).
check_video() {
  python3 - "$1" "$2" <<'PY'
import sys
import cv2

path, output_size = sys.argv[1], sys.argv[2]
width, height = (int(x) for x in output_size.split("x"))
cap = cv2.VideoCapture(path)
ok, _ = cap.read()
if not ok:
    sys.exit(f"could not decode any frame from {path}")
actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
if actual != (width, height):
    sys.exit(f"{path} is {actual[0]}x{actual[1]}, expected {output_size}")
print(f"{path}: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames, {actual[0]}x{actual[1]}")
PY
}

if [ -s "${OUTPUT_VIDEO}" ] && check_video "${OUTPUT_VIDEO}" "${OUTPUT_SIZE}" 2>/dev/null; then
  echo "${OUTPUT_VIDEO} already exists at ${OUTPUT_SIZE}, skipping stitching"
  exit 0
fi

# Bounded: the SDK has been observed to deadlock indefinitely on Vulkan device
# init failure when a GPU is passed to the container but has no usable ICD.
# That deadlock hangs before the first frame, so the bound only has to be
# longer than a real stitch -- which runs about ten times the capture's length,
# and longer again at larger output sizes.
STITCH_TIMEOUT_SECONDS="${STITCH_TIMEOUT_SECONDS:-14400}"

status=0
timeout "${STITCH_TIMEOUT_SECONDS}" insta360_media_stitcher \
  -inputs "${INPUT_INSV}" \
  -output "${OUTPUT_VIDEO}" \
  -model_root_dir "${MODEL_ROOT_DIR}" \
  -stitch_type aistitch -enable_stitchfusion \
  -output_size "${OUTPUT_SIZE}" -bitrate 150000000 \
  -enable_h265_encoder -enable_flowstate -enable_directionlock || status=$?

# A kill leaves the stitcher's own output silent and the half-written mp4
# without the moov atom that makes it decodable, so name what happened.
if [ "${status}" -eq 124 ]; then
  echo "Stitching timed out after ${STITCH_TIMEOUT_SECONDS}s; raise" \
       "STITCH_TIMEOUT_SECONDS to give it longer" >&2
  exit "${status}"
elif [ "${status}" -ne 0 ]; then
  echo "insta360_media_stitcher exited ${status}" >&2
  exit "${status}"
fi

check_video "${OUTPUT_VIDEO}" "${OUTPUT_SIZE}" || {
  echo "Stitching failed: ${OUTPUT_VIDEO} is not a usable ${OUTPUT_SIZE} video" >&2
  exit 1
}
