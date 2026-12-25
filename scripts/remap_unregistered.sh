#!/usr/bin/env bash
# Container: after run_panorama_mapping.sh, link the images its map left out to
# the map with FlexGlue, map again, and list the images training leaves out;
# see doc/panorama_mapping.md.
#
# Usage: scripts/remap_unregistered.sh <workspace> [remap_unregistered flags...]
#
# Pass the --frame-rate the mapping used, if it was not the default:
#   scripts/remap_unregistered.sh <workspace> --triton-url <host>:<port> --frame-rate 1
set -euo pipefail

WORKSPACE_PATH="$(cd "${1:?usage: $0 <workspace> [remap_unregistered flags...]}" && pwd)"
shift

cd "$(dirname "$0")/.."
source scripts/gsplat_env.sh
export PYTHONPATH="$PWD"

# Global mapping is given no image directory, as the faces live in records, so
# COLMAP's per-image read warnings are dropped.
python3 -m mapping.remap_unregistered --workspace_path "${WORKSPACE_PATH}" "$@" \
  2> >(grep -v --line-buffered "Could not read image" >&2)
python3 -m mapping.image_selection "${WORKSPACE_PATH}"
