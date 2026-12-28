#!/usr/bin/env bash
# Container: stitch every Insta360 capture under a workspace, then reconstruct
# the workspace's MP4s as a cube-map rig and list the images training leaves
# out; see doc/panorama_mapping.md.
#
# Usage: scripts/run_panorama_mapping.sh <workspace> [output_size] [mapping_pipeline flags...]
#
# To match with FlexGlue instead of LightGlue, on a workspace not matched yet:
#   scripts/run_panorama_mapping.sh <workspace> --matcher flexglue --triton-url <host>:<port>
# `--matcher merged` runs FlexGlue only on the pairs LightGlue fails.
set -euo pipefail

WORKSPACE_PATH="$(cd "${1:?usage: $0 <workspace> [output_size] [mapping_pipeline flags...]}" && pwd)"
shift
OUTPUT_SIZE=8000x4000
if [[ "${1:-}" =~ ^[0-9]+x[0-9]+$ ]]; then
  OUTPUT_SIZE="$1"
  shift
fi

cd "$(dirname "$0")/.."
source scripts/gsplat_env.sh
export PYTHONPATH="$PWD"

mapfile -d '' input_videos < <(
  find "${WORKSPACE_PATH}" -type f -iname '*.insv' -print0 | sort -z
)
for input_video in "${input_videos[@]}"; do
  bash scripts/insta360/insta360_stitch_video.sh \
    "${input_video}" "${input_video%.*}.mp4" "${OUTPUT_SIZE}"
done

# Each stage in a fresh process. Global mapping is given no image directory, as
# the faces live in records, so COLMAP's per-image read warnings are dropped.
for stage in database extraction matching mapping; do
  python3 -m mapping.mapping_pipeline --workspace_path "${WORKSPACE_PATH}" --stage "${stage}" "$@" \
    2> >(grep -v --line-buffered "Could not read image" >&2)
done
python3 -m mapping.image_selection "${WORKSPACE_PATH}"
