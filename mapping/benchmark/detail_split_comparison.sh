#!/usr/bin/env bash
# Render, for each run and distance tercile of the held-out views, those the run
# improves most over the baseline, worsens most, and changes typically, from
# the baseline's and every run's checkpoint, and compose them side by side into
# <output_dir> (doc/detail_split_mcmc.md). Runs may come from any sweeps of one
# workspace: the terciles come from a detail_split_mcmc* sweep in it, and
# parameters this checkout does not know are dropped, as only training uses them.
# COUNT (default 1) sets the views per tercile, kind, and run. Runs where
# gsplat_train.sh does.
#
# Example, with W the workspace, comparing three experiments' best runs:
#   detail_split_comparison.sh $W/experiment_comparison $W/error_aware_mcmc_cap_max_10000000/E0_baseline \
#     $W/detail_split_mcmc_cap_max_10000000/S6_max_radius_8 \
#     $W/error_aware_mcmc_cap_max_10000000/E4_both_mix_0.5 \
#     $W/observation_scale_mcmc_cap_max_10000000/D6_strength_4.0_refresh
set -euo pipefail

USAGE="Usage: $0 <output_dir> <baseline_run_dir> <run_dir>..."
[[ $# -ge 3 ]] || { echo "${USAGE}" >&2; exit 1; }
mkdir -p "$1"
OUTPUT_DIR="$(cd "$1" && pwd)"
BASELINE="$(cd "$2" && pwd)"
shift 2
RUNS=()
for run in "$@"; do
  RUNS+=("$(cd "${run}" && pwd)")
done
WORKSPACE_PATH="$(dirname "$(dirname "${BASELINE}")")"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

cd "${REPO_ROOT}"
source scripts/gsplat_env.sh
source scripts/gsplat/gsplat_runs.sh
export PYTHONPATH="${REPO_ROOT}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

INDICES=$(python3 -m mapping.benchmark.detail_split_comparison select "${OUTPUT_DIR}" \
  --workspace "${WORKSPACE_PATH}" --baseline "${BASELINE}" --runs "${RUNS[@]}" --count "${COUNT:-1}")
echo "=== Views at validation indices ${INDICES}, listed in ${OUTPUT_DIR}/views.csv"

for run_dir in "${BASELINE}" "${RUNS[@]}"; do
  output_dir="${run_dir}/renders_comparison"
  missing=false
  for index in ${INDICES//,/ }; do
    compgen -G "${output_dir}/renders/val_step*_$(printf %04d "${index}").png" >/dev/null || missing=true
  done
  if ! "${missing}"; then
    echo "=== ${run_dir}: already rendered, skipping"
    continue
  fi
  echo "=== ${run_dir}"
  mkdir -p "${output_dir}"
  python3 -m mapping.benchmark.detail_split_comparison config "${run_dir}/cfg.proto.txt" "${output_dir}/cfg.proto.txt"
  # Evaluates every held-out view as training did, keeping only the selected images.
  python3 mapping/train_gsplat_with_masks.py default \
    --job_parameters "${output_dir}/cfg.proto.txt" \
    --data_dir "${WORKSPACE_PATH}" \
    --antialiased \
    --disable_viewer \
    --disable_video \
    --render_image_indices "${INDICES}" \
    --ckpt "$(latest_checkpoint "${run_dir}")" \
    --result_dir "${output_dir}" \
    2>&1 | tee "${output_dir}/render.log" \
    || echo "=== ${run_dir}: FAILED, see ${output_dir}/render.log"
done

python3 -m mapping.benchmark.detail_split_comparison compose "${OUTPUT_DIR}" --baseline "${BASELINE}" --runs "${RUNS[@]}"
