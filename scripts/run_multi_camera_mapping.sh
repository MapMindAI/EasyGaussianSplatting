#!/usr/bin/env bash
# Container: map a capture of one to four rigidly mounted cameras from its image
# records into <capture>/colmap, and undistort them for training; see doc/multi_camera_mapping.md.
#
# Usage: scripts/run_multi_camera_mapping.sh <capture> [multi_camera_pipeline flags...]
set -euo pipefail

CAPTURE_PATH="$(cd "${1:?usage: $0 <capture> [multi_camera_pipeline flags...]}" && pwd)"
shift

cd "$(dirname "$0")/.."
source scripts/gsplat_env.sh
export PYTHONPATH="$PWD"

# Global mapping is given no image directory, as the images live in records, so
# COLMAP's per-image read warnings are dropped.
python3 -m mapping.multi_camera_pipeline --capture_path "${CAPTURE_PATH}" "$@" \
  2> >(grep -v --line-buffered "Could not read image" >&2)
