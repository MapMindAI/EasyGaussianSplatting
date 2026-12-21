#!/usr/bin/env bash
# Container: write training masks into the workspace's segmentation records
# in the active gsplat environment.
set -euo pipefail

cd "$(dirname "$0")/../.."

if [ ! -f common/proto/gsplat_pb2.py ]; then
  bash common/proto/build.sh
fi

python3 - "${1:?usage: $0 <workspace> <parameters.proto.txt>}" "${2:?parameters file required}" <<'PY'
import sys
from pathlib import Path

from common.parameters import load_parameters

directory = Path(sys.argv[1])
parameters = load_parameters(sys.argv[2])
if parameters.mask_people or parameters.mask_sky:
    from mapping.triton.segment_people import main

    main([
        str(directory / "records"),
        "--mask-people" if parameters.mask_people else "--no-mask-people",
        "--mask-sky" if parameters.mask_sky else "--no-mask-sky",
    ])
else:
    print("People and sky masking disabled; skipping segmentation")
PY
