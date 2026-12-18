#!/usr/bin/env bash
# Train the closest-observation-scale MCMC experiments (doc/observation_scale_mcmc.md)
# through scripts/gsplat_train.sh, evaluate every run at every 8th image with
# evaluate_sweep.sh, and write <sweep>/report.md. Runs where gsplat_train.sh does.
#
# Phases, run in this order:
#   metadata  the prior's diagnostics without training, into <workspace>/observation_scale_mcmc_metadata
#   smoke     D0 and D2 for 6000 iterations, into <workspace>/observation_scale_mcmc_smoke
#   seeds     D0 and D2 at random_seed 42, 43, and 44, into <workspace>/observation_scale_mcmc
#   matrix    D0-D3 below, beside the seed runs; D0 and D2 are already done
#   strong    D4, D5, and D6 (strength 2.0, 4.0, and 4.0 rescored every epoch) at seeds 42-44
#   renders   held-out renders with images of every run, for the report's close and far views
# The base is gsplat_train_large.proto.txt with the Wuxi grid sweep's best
# learning rates; field=value arguments replace any value, for every run, in a
# sweep directory named after them, and arguments from the first --flag on go to
# every run's trainer.
#
# Example: observation_scale_mcmc_sweep.sh /data/wuxi_chongansi_complete seeds --cache_images_gpu
set -euo pipefail

USAGE="Usage: $0 <workspace> <metadata|smoke|seeds|matrix|strong|renders> [parameters.proto.txt] [field=value...] [trainer flags...]"
WORKSPACE_ARGUMENT=${1:?${USAGE}}
PHASE=${2:?${USAGE}}
source "$(dirname "${BASH_SOURCE[0]}")/sweep_common.sh"
shift 2
PARAMETERS_ARGUMENT="${REPO_ROOT}/gsplat_server/config/gsplat_train_large.proto.txt"
if [ $# -gt 0 ] && [[ "$1" != *=* && "$1" != --* ]]; then
  PARAMETERS_ARGUMENT="$1"
  shift
fi
OVERRIDES=()
SWEEP_TRAINER_FLAGS=()
for argument in "$@"; do
  if [[ ${#SWEEP_TRAINER_FLAGS[@]} -eq 0 && "${argument}" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; then
    OVERRIDES+=("${argument}")
  else
    SWEEP_TRAINER_FLAGS+=("${argument}")
  fi
done

# Wiki: Benchmark - Wuxi Chongansi Complete Grid Sweep, best run (sh 0, 30M Gaussians).
BASE=(means_lr=0.0001 scales_lr=0.005 opacities_lr=0.002 mcmc_prune_every=0)
OFF="mcmc_observation_scale_enabled=false"
# Usage: on <strength>
on() {
  echo "mcmc_observation_scale_enabled=true mcmc_observation_scale_strength=$1"
}
# Wuxi's seven videos in name order, 2 fps panoramas per the wiki's table. Check
# the order against the capture before trusting the flight rows.
FLIGHTS=(--flight 0007=0-218 --flight 0008=219-516 --flight 0013=517-610 --flight 0016=611-724
         --flight 0017=725-908 --flight 0019=909-1099 --flight 0024=1100-1341)

# Each entry is "<run name>|<space-separated field=value...>".
SWEEP_NAME=observation_scale_mcmc
PHASE_OVERRIDES=()
case "${PHASE}" in
  metadata)
    SWEEP_NAME=observation_scale_mcmc_metadata
    ;;
  smoke)
    SWEEP_NAME=observation_scale_mcmc_smoke
    PHASE_OVERRIDES=(iterations=6000 refine_stop_iter=5000)
    RUNS=("D0_baseline|${OFF}" "D2_strength_0.5|$(on 0.5)")
    ;;
  matrix)
    RUNS=(
      "D0_baseline|${OFF}"
      "D1_strength_0.25|$(on 0.25)"
      "D2_strength_0.5|$(on 0.5)"
      "D3_strength_1.0|$(on 1.0)"
    )
    ;;
  seeds)
    RUNS=("D0_baseline|${OFF}" "D2_strength_0.5|$(on 0.5)")
    for seed in 43 44; do
      RUNS+=("D0_baseline_seed${seed}|${OFF} random_seed=${seed}"
             "D2_strength_0.5_seed${seed}|$(on 0.5) random_seed=${seed}")
    done
    ;;
  strong)
    RUNS=("D4_strength_2.0|$(on 2.0)" "D5_strength_4.0|$(on 4.0)"
          "D6_strength_4.0_refresh|$(on 4.0) mcmc_observation_scale_refresh=true")
    for seed in 43 44; do
      RUNS+=("D4_strength_2.0_seed${seed}|$(on 2.0) random_seed=${seed}"
             "D5_strength_4.0_seed${seed}|$(on 4.0) random_seed=${seed}"
             "D6_strength_4.0_refresh_seed${seed}|$(on 4.0) mcmc_observation_scale_refresh=true random_seed=${seed}")
    done
    ;;
  renders)
    RUNS=()
    ;;
  *)
    echo "${USAGE}" >&2
    exit 1
    ;;
esac

# Overrides change every run, so they get their own directory: cap_max=10000000
# trains into observation_scale_mcmc_cap_max_10000000.
for override in "${OVERRIDES[@]}"; do
  SWEEP_NAME+="_${override/=/_}"
done
start_sweep "${SWEEP_NAME}" "${WORKSPACE_ARGUMENT}" "${PARAMETERS_ARGUMENT}"
cd "${REPO_ROOT}"

if [ "${PHASE}" = metadata ]; then
  # Never evaluated, so train_sweep_run would retrain it every time.
  read -ra prior <<<"$(on 0.5)"
  bash scripts/gsplat_train.sh "${WORKSPACE_PATH}" "${PARAMETERS_FILE}" "${SWEEP_DIR}/prior" \
    "${BASE[@]}" "${prior[@]}" "${OVERRIDES[@]}" --observation_scale_only "${SWEEP_TRAINER_FLAGS[@]}"
  echo "Diagnostics written to ${SWEEP_DIR}/prior/observation_scale.json"
  exit
fi

if [ "${PHASE}" = renders ]; then
  source scripts/gsplat_env.sh
  source scripts/gsplat/gsplat_runs.sh
  export PYTHONPATH="${REPO_ROOT}"
  for run_dir in "${SWEEP_DIR}"/*/; do
    checkpoint="$(latest_checkpoint "${run_dir}")"
    output_dir="${run_dir}renders_held_out"
    if [ -z "${checkpoint}" ] || compgen -G "${output_dir}/renders/*.png" >/dev/null; then
      continue
    fi
    echo "=== $(basename "${run_dir}")"
    mkdir -p "${output_dir}"
    python3 mapping/train_gsplat_with_masks.py default \
      --job_parameters "${run_dir}cfg.proto.txt" --data_dir "${WORKSPACE_PATH}" \
      --antialiased --disable_viewer --disable_video \
      --ckpt "${checkpoint}" --result_dir "${output_dir}" \
      2>&1 | tee "${output_dir}/evaluate.log"
  done
else
  SWEEP_RUN_COUNT=${#RUNS[@]}
  for run in "${RUNS[@]}"; do
    read -ra experiment <<<"${run#*|}"
    train_sweep_run "${run%%|*}" "${BASE[@]}" "${PHASE_OVERRIDES[@]}" "${experiment[@]}" "${OVERRIDES[@]}"
  done
  bash mapping/benchmark/evaluate_sweep.sh "${SWEEP_DIR}" 8 "${WORKSPACE_PATH}"
fi

source scripts/gsplat_env.sh
VIEW_DEPTHS=()
METADATA_VIEWS="${WORKSPACE_PATH}/observation_scale_mcmc_metadata/prior/observation_scale_views.csv"
if [ -f "${METADATA_VIEWS}" ]; then
  VIEW_DEPTHS=(--view-depths "${METADATA_VIEWS}")
fi
PYTHONPATH="${REPO_ROOT}" python3 -m mapping.benchmark.summarize_observation_scale_mcmc \
  "${SWEEP_DIR}" "${VIEW_DEPTHS[@]}" "${FLIGHTS[@]}" --output "${SWEEP_DIR}/report.md"
