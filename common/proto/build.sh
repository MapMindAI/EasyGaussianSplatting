#!/usr/bin/env bash
# Generate Python bindings from every proto here. Run from any directory.
set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPOSITORY_ROOT}"

# grpcio-tools' compiler matches the active Python environment's protobuf runtime.
# Compiling from the repository root makes the generated imports `common.proto.*`.
python3 -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. common/proto/*.proto
