#!/usr/bin/env bash
# Train the error-aware MCMC experiments (doc/error_aware_mcmc.md) through
# scripts/gsplat_train.sh, evaluate every run at every 8th image with
# evaluate_sweep.sh, and write <sweep>/report.md. Runs where gsplat_train.sh does.
#
# Phases, run in this order:
#   smoke   E0, E4, and E6 (detail weight 0.5) for 6000 iterations, into
#           <workspace>/error_aware_mcmc_v2_smoke
#   seeds   E0 and E4 at random_seed 42 and 43, into <workspace>/error_aware_mcmc_v2
#   detail  E6 at detail weights 0.25, 0.5, and 1 and seeds 42 and 43, beside the seed runs
#   matrix  E0-E5 below, beside the seed runs; E0 and E4 are already done
# E0 is plain MCMC, so finished E0 runs of an earlier sweep can be linked in instead.
# The base is gsplat_train_large.proto.txt with the Wuxi grid sweep's best
# learning rates; field=value arguments replace any value, for every run, in a
# sweep directory named after them, and arguments from the first --flag on go to
# every run's trainer.
#
# Example: error_aware_mcmc_sweep.sh /data/wuxi_chongansi_complete seeds --cache_images_gpu
set -euo pipefail

USAGE="Usage: $0 <workspace> <smoke|seeds|detail|matrix> [parameters.proto.txt] [field=value...] [trainer flags...]"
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

# Wiki: Benchmark - Wuxi Chongansi Complete Grid Sweep, best run.
BASE=(means_lr=0.0001 opacities_lr=0.002 mcmc_prune_every=0)
OFF="mcmc_error_enabled=false"
# Usage: on <relocate> <add> <mix> [detail weight]
on() {
  echo "mcmc_error_enabled=true mcmc_error_relocate=$1 mcmc_error_add=$2 mcmc_error_mix=$3" \
       "mcmc_error_detail_weight=${4:-0}"
}
SEEDS=(43)

# Each entry is "<run name>|<space-separated field=value...>".
SWEEP_NAME=error_aware_mcmc_v2
PHASE_OVERRIDES=()
case "${PHASE}" in
  smoke)
    SWEEP_NAME=error_aware_mcmc_v2_smoke
    PHASE_OVERRIDES=(iterations=6000 refine_stop_iter=5000)
    RUNS=("E0_baseline|${OFF}" "E4_both_mix_0.5|$(on true true 0.5)"
          "E6_detail_0.5|$(on true true 0.5 0.5)")
    ;;
  matrix)
    RUNS=(
      "E0_baseline|${OFF}"
      "E1_relocate_mix_0.5|$(on true false 0.5)"
      "E2_add_mix_0.5|$(on false true 0.5)"
      "E3_both_mix_0.25|$(on true true 0.25)"
      "E4_both_mix_0.5|$(on true true 0.5)"
      "E5_both_mix_0.75|$(on true true 0.75)"
    )
    ;;
  seeds)
    RUNS=("E0_baseline|${OFF}" "E4_both_mix_0.5|$(on true true 0.5)")
    for seed in "${SEEDS[@]}"; do
      RUNS+=("E0_baseline_seed${seed}|${OFF} random_seed=${seed}"
             "E4_both_mix_0.5_seed${seed}|$(on true true 0.5) random_seed=${seed}")
    done
    ;;
  detail)
    RUNS=()
    for weight in 0.25 0.5 1; do
      RUNS+=("E6_detail_${weight}|$(on true true 0.5 "${weight}")")
      for seed in "${SEEDS[@]}"; do
        RUNS+=("E6_detail_${weight}_seed${seed}|$(on true true 0.5 "${weight}") random_seed=${seed}")
      done
    done
    ;;
  *)
    echo "${USAGE}" >&2
    exit 1
    ;;
esac

# Overrides change every run, so they get their own directory: cap_max=10000000
# trains into error_aware_mcmc_v2_cap_max_10000000.
for override in "${OVERRIDES[@]}"; do
  SWEEP_NAME+="_${override/=/_}"
done
start_sweep "${SWEEP_NAME}" "${WORKSPACE_ARGUMENT}" "${PARAMETERS_ARGUMENT}"
SWEEP_RUN_COUNT=${#RUNS[@]}
for run in "${RUNS[@]}"; do
  read -ra experiment <<<"${run#*|}"
  train_sweep_run "${run%%|*}" "${BASE[@]}" "${PHASE_OVERRIDES[@]}" "${experiment[@]}" "${OVERRIDES[@]}"
done

bash "${REPO_ROOT}/mapping/benchmark/evaluate_sweep.sh" "${SWEEP_DIR}" 8 "${WORKSPACE_PATH}"
cd "${REPO_ROOT}"
source scripts/gsplat_env.sh
PYTHONPATH="${REPO_ROOT}" python3 -m mapping.benchmark.summarize_error_aware_mcmc \
  "${SWEEP_DIR}" "${WORKSPACE_PATH}" >"${SWEEP_DIR}/report.md"
echo "Report written to ${SWEEP_DIR}/report.md"
