#!/usr/bin/env bash
# Container: write VGGT-Omega depths into the workspace's depth records, and
# their merged point cloud, in the active gsplat environment when the
# parameters set run_depth. Existing depths are kept and only missing images
# are predicted.
set -euo pipefail

cd "$(dirname "$0")/../.."
WORKSPACE_PATH=${1:?usage: $0 <workspace> <parameters.proto.txt> [generate_depth flags...]}
PARAMETERS_PATH=${2:?parameters file required}

if [ ! -f common/proto/gsplat_pb2.py ]; then
  bash common/proto/build.sh
fi

DEPTH_OPTIONS=$(python3 -c 'import sys; from common.parameters import load_parameters, masking_enabled
p = load_parameters(sys.argv[1])
print(f"{p.depth_voxel_factor:.7g} {p.depth_min_confidence:.7g} {int(masking_enabled(p))}" if p.run_depth else "")' "${PARAMETERS_PATH}")
if [ -n "${DEPTH_OPTIONS}" ]; then
  read -r VOXEL_FACTOR MIN_CONFIDENCE MASKED <<< "${DEPTH_OPTIONS}"
  MASK_ARGUMENTS=()
  if [ "${MASKED}" -eq 1 ]; then
    MASK_ARGUMENTS=(--masks)
  fi
  python3 -m mapping.vggt_omega.generate_depth \
    "${WORKSPACE_PATH}" \
    "${MASK_ARGUMENTS[@]}" \
    --voxel-factor "${VOXEL_FACTOR}" \
    --min-confidence "${MIN_CONFIDENCE}" \
    "${@:3}"
else
  echo "Depth disabled; skipping depth generation"
fi
