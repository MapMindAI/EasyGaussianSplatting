#!/usr/bin/env bash
# The closest-observation-scale MCMC experiment (doc/observation_scale_mcmc.md),
# one stage per call. Runs in the dev container, where gsplat_train.sh does.
#
# Usage: observation_scale_mcmc_benchmark.sh tests
#        observation_scale_mcmc_benchmark.sh metadata|smoke|full|renders|report <workspace>
#        observation_scale_mcmc_benchmark.sh seeds <workspace> <strength> <seed>[,<seed>...]
#
#   tests     CPU and GPU unit tests of the prior, then the whole suite.
#   metadata  Stage A: the prior's diagnostics without training, into metadata/.
#   smoke     Stage B: D0 and D2 for 6,000 iterations, into smoke/.
#   full      Stage C: D0-D3 for 80,000 iterations, then evaluate_sweep.sh 8, into full/.
#   seeds     D0 and the given strength again with each seed, into full/.
#   renders   Held-out renders (test_every 64, with images) of every full/ run.
#   report    full/report.md from summarize_observation_scale_mcmc.py.
#
# Every run starts from the large config with the Wuxi grid sweep's best learning
# rates; only the prior differs. Results go under <workspace>/observation_scale_mcmc/.
set -euo pipefail

USAGE="Usage: $0 tests | metadata|smoke|full|renders|report <workspace> | seeds <workspace> <strength> <seeds>"
STAGE=${1:?${USAGE}}
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

if [ "${STAGE}" = tests ]; then
  source scripts/gsplat_env.sh
  export PYTHONPATH="${REPO_ROOT}"
  export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
  python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest
  bash gsplat_server/proto/build.sh
  python3 -m pytest -q mapping/backend/observation_scale_mcmc_test.py \
    mapping/backend/observation_scale_mcmc_gpu_test.py \
    mapping/benchmark/summarize_observation_scale_mcmc_test.py gsplat_server/parameters_test.py
  python3 -m pytest -q
  exit
fi

WORKSPACE="$(cd "${2:?${USAGE}}" && pwd)"
OUTPUT="${WORKSPACE}/observation_scale_mcmc"
LARGE_CONFIG="${REPO_ROOT}/gsplat_server/config/gsplat_train_large.proto.txt"
# Best cell of the Wuxi Chongansi Complete Grid Sweep (wiki): sh 0, 30M Gaussians.
BEST=(means_lr=0.0001 scales_lr=0.005 opacities_lr=0.002 sh_degree=0 cap_max=30000000)
OFF=(mcmc_observation_scale_enabled=false)
ON=(mcmc_observation_scale_enabled=true mcmc_observation_scale_candidate_groups=8)
# Wuxi's seven videos in name order, 2 fps panoramas per the wiki's table. Check
# the order against the capture before trusting the flight rows.
FLIGHTS=(--flight 0007=0-218 --flight 0008=219-516 --flight 0013=517-610 --flight 0016=611-724
         --flight 0017=725-908 --flight 0019=909-1099 --flight 0024=1100-1341)

# Usage: start_runs <sweep_name>: SWEEP_DIR=<output>/<sweep_name>, training from the workspace.
start_runs() {
  mkdir -p "${OUTPUT}"
  source mapping/benchmark/sweep_common.sh
  start_sweep "$1" "${OUTPUT}" "${LARGE_CONFIG}"
  WORKSPACE_PATH="${WORKSPACE}"
  SWEEP_TRAINER_FLAGS=()
}

case "${STAGE}" in
  metadata)
    mkdir -p "${OUTPUT}"
    bash scripts/gsplat_train.sh "${WORKSPACE}" "${LARGE_CONFIG}" "${OUTPUT}/metadata" \
      "${BEST[@]}" "${ON[@]}" --observation_scale_only
    python3 -m json.tool "${OUTPUT}/metadata/observation_scale.json"
    ;;
  smoke|full)
    if [ "${STAGE}" = smoke ]; then
      LENGTH=(iterations=6000)
      RUNS=(D2:0.5)
    else
      LENGTH=()
      RUNS=(D1:0.25 D2:0.5 D3:1.0)
    fi
    start_runs "${STAGE}"
    SWEEP_RUN_COUNT=$((1 + ${#RUNS[@]}))
    train_sweep_run D0_baseline "${BEST[@]}" "${LENGTH[@]}" "${OFF[@]}"
    for run in "${RUNS[@]}"; do
      strength="${run#*:}"
      train_sweep_run "${run%%:*}_strength_${strength}" "${BEST[@]}" "${LENGTH[@]}" "${ON[@]}" \
        "mcmc_observation_scale_strength=${strength}"
    done
    if [ "${STAGE}" = full ]; then
      bash mapping/benchmark/evaluate_sweep.sh "${SWEEP_DIR}" 8 "${WORKSPACE_PATH}"
    fi
    ;;
  seeds)
    STRENGTH=${3:?${USAGE}}
    IFS=',' read -ra SEEDS <<<"${4:?${USAGE}}"
    start_runs full
    SWEEP_RUN_COUNT=$((2 * ${#SEEDS[@]}))
    BEST_NAME="$(cd "${SWEEP_DIR}" && compgen -G "D[1-3]_strength_${STRENGTH}" | head -n 1 || true)"
    if [ -z "${BEST_NAME}" ]; then
      echo "No full/D*_strength_${STRENGTH} run; run the full stage first" >&2
      exit 1
    fi
    for seed in "${SEEDS[@]}"; do
      SWEEP_TRAINER_FLAGS=(--seed "${seed}")
      train_sweep_run "D0_baseline__seed_${seed}" "${BEST[@]}" "${OFF[@]}"
      train_sweep_run "${BEST_NAME}__seed_${seed}" "${BEST[@]}" "${ON[@]}" \
        "mcmc_observation_scale_strength=${STRENGTH}"
    done
    bash mapping/benchmark/evaluate_sweep.sh "${SWEEP_DIR}" 8 "${WORKSPACE_PATH}"
    ;;
  renders)
    source scripts/gsplat_env.sh
    source scripts/gsplat/gsplat_runs.sh
    export PYTHONPATH="${REPO_ROOT}"
    for run_dir in "${OUTPUT}"/full/*/; do
      checkpoint="$(latest_checkpoint "${run_dir}")"
      if [ -z "${checkpoint}" ] || compgen -G "${run_dir}renders_held_out/renders/*.png" >/dev/null; then
        continue
      fi
      echo "=== $(basename "${run_dir}")"
      mkdir -p "${run_dir}renders_held_out"
      python3 mapping/train_gsplat_with_masks.py default \
        --job_parameters "${run_dir}cfg.proto.txt" --data_dir "${WORKSPACE}" \
        --antialiased --disable_viewer --disable_video \
        --ckpt "${checkpoint}" --result_dir "${run_dir}renders_held_out" \
        2>&1 | tee "${run_dir}renders_held_out/evaluate.log"
    done
    ;;
  report)
    source scripts/gsplat_env.sh
    export PYTHONPATH="${REPO_ROOT}"
    VIEW_DEPTHS=()
    if [ -f "${OUTPUT}/metadata/observation_scale_views.csv" ]; then
      VIEW_DEPTHS=(--view-depths "${OUTPUT}/metadata/observation_scale_views.csv")
    fi
    python3 mapping/benchmark/summarize_observation_scale_mcmc.py "${OUTPUT}/full" \
      "${VIEW_DEPTHS[@]}" "${FLIGHTS[@]}"
    ;;
  *)
    echo "${USAGE}" >&2
    exit 1
    ;;
esac
