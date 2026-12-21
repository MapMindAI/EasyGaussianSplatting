#!/usr/bin/env bash
# Render, in each distance tercile of the held-out views, those a run improves
# most over the baseline, worsens most, and changes typically, from every seed-42
# run's checkpoint in a sweep, and compose them side by side into
# <sweep>/comparison/ (doc/detail_split_mcmc.md). Any sweep of the workspace
# works: the terciles come from a detail_split_mcmc* sweep beside it, and
# parameters this checkout does not know are dropped, as only training uses them.
# Runs where gsplat_train.sh does.
#
# Examples, with W the workspace:
#   detail_split_comparison.sh $W/detail_split_mcmc_cap_max_10000000
#   detail_split_comparison.sh $W/error_aware_mcmc_cap_max_10000000 E4_both_mix_0.5 E0_baseline
#   detail_split_comparison.sh $W/observation_scale_mcmc_cap_max_10000000 D4_strength_2.0 D0_baseline
set -euo pipefail

USAGE="Usage: $0 <sweep_dir> [run, default S6_max_radius_8] [baseline, default S0_baseline] [views per tercile and kind, default 3] [workspace]"
SWEEP_DIR="$(cd "${1:?${USAGE}}" && pwd)"
RUN=${2:-S6_max_radius_8}
BASELINE=${3:-S0_baseline}
COUNT=${4:-3}
WORKSPACE_PATH="$(cd "${5:-$(dirname "${SWEEP_DIR}")}" && pwd)"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

cd "${REPO_ROOT}"
source scripts/gsplat_env.sh
source scripts/gsplat/gsplat_runs.sh
export PYTHONPATH="${REPO_ROOT}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

INDICES=$(python3 -m mapping.benchmark.detail_split_comparison select "${SWEEP_DIR}" --run "${RUN}" --baseline "${BASELINE}" --count "${COUNT}")
echo "=== Views at validation indices ${INDICES}, listed in ${SWEEP_DIR}/comparison/views.csv"

RUNS=()
for run_dir in "${SWEEP_DIR}"/*/; do
  name="$(basename "${run_dir}")"
  checkpoint="$(latest_checkpoint "${run_dir}")"
  if [[ "${name}" =~ _seed[0-9]+$ || -z "${checkpoint}" ]]; then
    continue
  fi
  RUNS+=("${name}")
  output_dir="${run_dir}renders_comparison"
  missing=false
  for index in ${INDICES//,/ }; do
    compgen -G "${output_dir}/renders/val_step*_$(printf %04d "${index}").png" >/dev/null || missing=true
  done
  if ! "${missing}"; then
    echo "=== ${name}: already rendered, skipping"
    continue
  fi
  echo "=== ${name}"
  mkdir -p "${output_dir}"
  python3 -m mapping.benchmark.detail_split_comparison config "${run_dir}cfg.proto.txt" "${output_dir}/cfg.proto.txt"
  # Evaluates every held-out view as training did, keeping only the selected images.
  python3 mapping/train_gsplat_with_masks.py default \
    --job_parameters "${output_dir}/cfg.proto.txt" \
    --data_dir "${WORKSPACE_PATH}" \
    --antialiased \
    --disable_viewer \
    --disable_video \
    --render_image_indices "${INDICES}" \
    --ckpt "${checkpoint}" \
    --result_dir "${output_dir}" \
    2>&1 | tee "${output_dir}/render.log" \
    || echo "=== ${name}: FAILED, see ${output_dir}/render.log"
done

python3 -m mapping.benchmark.detail_split_comparison compose "${SWEEP_DIR}" --run "${RUN}" --baseline "${BASELINE}" --runs "${RUNS[@]}"
