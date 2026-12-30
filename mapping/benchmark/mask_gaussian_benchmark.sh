#!/usr/bin/env bash
# Container: run the MaskGaussian tests, then train STRATEGY_MCMC,
# STRATEGY_DEFAULT, STRATEGY_DEFAULT with mask_gaussians, and masked variants
# that grow more Gaussians through scripts/gsplat_train.sh, into
# <workspace>/mask_gaussian_benchmark/<name>/, and compare them in the HTML
# report. Needs the image built with our gsplat fork. A finished run is skipped,
# so running again resumes; a failed one doesn't stop the rest. The output is
# also logged to <workspace>/mask_gaussian_benchmark/benchmark.log.
#
# The STRATEGY_DEFAULT runs use config/gsplat_train_mask_gaussian.proto.txt and
# STRATEGY_MCMC uses config/gsplat_train_large.proto.txt; a parameters file
# replaces both. field=value and trainer flags go to every run. Nothing caps the
# Gaussian count of the STRATEGY_DEFAULT runs: watch GPU memory.
set -euo pipefail

USAGE="Usage: $0 <workspace> [parameters.proto.txt] [field=value...] [trainer flags...]"
WORKSPACE_PATH="$(realpath "${1:?${USAGE}}")"
shift
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PARAMETERS_FILE="${REPO_ROOT}/config/gsplat_train_mask_gaussian.proto.txt"
MCMC_PARAMETERS_FILE="${REPO_ROOT}/config/gsplat_train_large.proto.txt"
if [[ $# -gt 0 && "$1" != *=* && "$1" != --* ]]; then
  PARAMETERS_FILE="$(realpath "$1")"
  MCMC_PARAMETERS_FILE="${PARAMETERS_FILE}"
  shift
fi
OUTPUT_DIR="${WORKSPACE_PATH}/mask_gaussian_benchmark"

cd "${REPO_ROOT}"
source scripts/gsplat_env.sh
source scripts/gsplat/gsplat_runs.sh
export PYTHONPATH="${REPO_ROOT}"

mkdir -p "${OUTPUT_DIR}"
exec > >(tee -a "${OUTPUT_DIR}/benchmark.log") 2>&1

echo "=== Tests, $(date '+%Y-%m-%d %H:%M:%S'), base ${PARAMETERS_FILE}, MCMC ${MCMC_PARAMETERS_FILE}"
pip install --quiet pytest pytest-check  # The gsplat pytest config loads pytest-check.
bash common/proto/build.sh  # Generated against the protobuf in the image.
python3 -m pytest -q -p no:cacheprovider mapping/backend/mask_gaussian_test.py common/parameters_test.py
(cd /opt/gsplat && python3 -m pytest -q -p no:cacheprovider tests/test_masked_opacities.py)
# Not gating: the image lacks nerfacc and compiles only 3 and 4 colour
# channels, which some of these tests need; those fail the same way unmodified.
(cd /opt/gsplat && python3 -m pytest -q -p no:cacheprovider tests/test_basic.py \
  -k "rasterize_to_pixels or projection or isect or test_rasterization" | tail -n 30) || true

FINISHED_RUNS=()
# Usage: train_run <name> <field=value...>
train_run() {
  local name="$1" run_dir="${OUTPUT_DIR}/$1"
  shift
  echo "=== ${name}"
  if [ -n "$(latest_checkpoint "${run_dir}")" ]; then
    echo "${name}: already trained, skipping"
  elif ! bash scripts/gsplat_train.sh "${WORKSPACE_PATH}" "${PARAMETERS_FILE}" "${run_dir}" "$@"; then
    echo "${name}: FAILED, see ${run_dir}.log"
    return
  fi
  FINISHED_RUNS+=("${run_dir}")
}
PARAMETERS_FILE="${MCMC_PARAMETERS_FILE}" train_run mcmc "$@" strategy=STRATEGY_MCMC
# DEFAULT prunes the Gaussians these penalties fade, where MCMC relocates them.
DEFAULT_FIELDS=(strategy=STRATEGY_DEFAULT opacity_reg_weight=0 scale_reg_weight=0)
MASK_FIELDS=("${DEFAULT_FIELDS[@]}" mask_gaussians=true mask_lambda=0.0005)
train_run default_noreg "$@" "${DEFAULT_FIELDS[@]}" mask_gaussians=false
train_run default_noreg_mask_0.0005 "$@" "${MASK_FIELDS[@]}"
# More Gaussians: one change each, then all three.
train_run mask_opacity_lr "$@" "${MASK_FIELDS[@]}" opacities_lr=0.05
train_run mask_grow "$@" "${MASK_FIELDS[@]}" grow_grad2d=0.0003
train_run mask_lambda_low "$@" "${MASK_FIELDS[@]}" mask_lambda=0.0001
train_run mask_all "$@" "${MASK_FIELDS[@]}" opacities_lr=0.05 grow_grad2d=0.0003 mask_lambda=0.0001

echo "=== Report"
grep -Ho "Export keeps .* by their masks" "${FINISHED_RUNS[@]/%/.log}" || true
python3 -m mapping.benchmark.report.comparison_report "${FINISHED_RUNS[@]}"
