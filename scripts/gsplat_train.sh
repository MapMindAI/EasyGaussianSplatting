#!/usr/bin/env bash
# Container: train a Gaussian Splat from a COLMAP workspace.
#
# Usage: scripts/gsplat_train.sh <workspace> [parameters.proto.txt] [result_dir] [field=value...] [trainer flags...]
#
# The workspace holds sparse/0/ and records/, or images/ (with any masks/ and
# depths/), which an older workspace without records/ has converted into
# records/ first (mapping/images_to_records.py). The parameters file is layered over
# config/gsplat_train_defaults.proto.txt, and each field=value
# argument (text-format value, e.g. iterations=7000 or strategy=STRATEGY_DEFAULT)
# replaces that field, wherever it appears in the arguments; mask_people and mask_sky
# generate masks before training, then run_depth generates VGGT-Omega depths for
# images without one and their merged point cloud. Results default to
# <workspace>/gsplat_output_<YYYYmmdd_HHMMSS>, with the resolved parameters in
# cfg.proto.txt; no trajectory video is rendered. Arguments from the first
# --flag on, field=value aside, go to train_gsplat_with_masks.py. A final PLY
# of 2 GiB or more, or over 15M Gaussians, is also bisected into ply/split/
# until every part is under both. With GSPLAT_LOCAL_DIR set, training reads a
# copy of the workspace's inputs there, not the workspace, which may sit on a
# slow network mount; results still go to result_dir.
set -euo pipefail

cd "$(dirname "$0")/.."
OVERRIDES=()
POSITIONALS=()
TRAINER_FLAGS=()
for argument in "$@"; do
  if [[ "${argument}" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; then
    OVERRIDES+=("${argument}")
  elif [[ ${#TRAINER_FLAGS[@]} -gt 0 || "${argument}" == --* ]]; then
    TRAINER_FLAGS+=("${argument}")
  else
    POSITIONALS+=("${argument}")
  fi
done
if [[ ${#POSITIONALS[@]} -gt 3 ]]; then
  echo "Unexpected argument: ${POSITIONALS[3]}" >&2
  exit 1
fi
set -- "${POSITIONALS[@]}"
WORKSPACE_PATH=${1:?usage: $0 <workspace> [parameters.proto.txt] [result_dir] [field=value...] [trainer flags...]}
PARAMETERS_PATH=${2:-config/gsplat_train_drone.proto.txt}
RESULT_DIR=${3:-${WORKSPACE_PATH}/gsplat_output_$(date +%Y%m%d_%H%M%S)}
echo "Training output: ${RESULT_DIR}"
echo "Parameters: ${PARAMETERS_PATH}"
for override in "${OVERRIDES[@]}"; do
  echo "Override: ${override}"
done
if [[ ${#TRAINER_FLAGS[@]} -gt 0 ]]; then
  echo "Trainer flags: ${TRAINER_FLAGS[*]}"
fi

source scripts/gsplat_env.sh
export PYTHONPATH="$PWD"
export PYTORCH_ALLOC_CONF=expandable_segments:True

mkdir -p "${RESULT_DIR}"
python3 -c 'import sys; from common.parameters import apply_overrides, load_parameters, parameters_to_complete_text
sys.stdout.write(parameters_to_complete_text(apply_overrides(load_parameters(sys.argv[1]), sys.argv[2:])))' \
  "${PARAMETERS_PATH}" "${OVERRIDES[@]}" > "${RESULT_DIR}/cfg.proto.txt"
# Every later stage reads the resolved parameters, overrides included.
PARAMETERS_PATH="${RESULT_DIR}/cfg.proto.txt"

if [[ -d "${WORKSPACE_PATH}/sparse" && -d "${WORKSPACE_PATH}/images" && ! -e "${WORKSPACE_PATH}/records" ]]; then
  echo "Converting ${WORKSPACE_PATH}/images, masks, and depths into records"
  python3 -m mapping.images_to_records --workspace_path "${WORKSPACE_PATH}"
fi
bash scripts/gsplat/gsplat_segment.sh "${WORKSPACE_PATH}" "${PARAMETERS_PATH}"
# A --ckpt evaluation reads neither the depth seed nor the depth files.
if [[ " ${TRAINER_FLAGS[*]} " != *" --ckpt "* ]]; then
  bash scripts/gsplat/gsplat_depth.sh "${WORKSPACE_PATH}" "${PARAMETERS_PATH}"
fi

DATA_PATH="${WORKSPACE_PATH}"
if [[ -n "${GSPLAT_LOCAL_DIR:-}" ]]; then
  DATA_PATH="${GSPLAT_LOCAL_DIR}/$(basename "$(realpath "${WORKSPACE_PATH}")")"
  INPUTS=()
  shopt -s nullglob
  for input in "${WORKSPACE_PATH}"/{images,records,sparse,depth_points.ply,excluded_images.txt} \
      "${WORKSPACE_PATH}"/images_[0-9]*; do
    if [[ -e "${input}" ]]; then INPUTS+=("${input}"); fi
  done
  shopt -u nullglob
  echo "Copying ${INPUTS[*]##*/} to ${DATA_PATH}"
  mkdir -p "${DATA_PATH}"
  # -u skips files an earlier run already copied; -L copies what a linked records/ holds.
  cp -a -u -L "${INPUTS[@]}" "${DATA_PATH}/"
fi

python3 mapping/train_gsplat_with_masks.py default \
  --job_parameters "${PARAMETERS_PATH}" \
  --data_dir "${DATA_PATH}" \
  --save_ply \
  --antialiased \
  --disable_viewer \
  --disable_video \
  --result_dir "${RESULT_DIR}" \
  "${TRAINER_FLAGS[@]}" \
  2>&1 | tee "${RESULT_DIR}.log"

sed -n '/^PSNR:/p' "${RESULT_DIR}.log" > "${RESULT_DIR}/evaluation.txt"
echo "Evaluation summary: ${RESULT_DIR}/evaluation.txt"

FINAL_PLY=$(ls -v "${RESULT_DIR}"/ply/point_cloud_*.ply 2>/dev/null | tail -n 1)
if [ -n "${FINAL_PLY}" ]; then
  python3 -m mapping.backend.split_ply "${FINAL_PLY}" "${RESULT_DIR}/ply/split"
fi
