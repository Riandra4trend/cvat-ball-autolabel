#!/bin/bash
# Deploy this function to the local Nuclio dashboard container ("nuclio").
# Runs nuctl inside that container, so it also works from Git Bash on Windows.
#
# usage: ./deploy.sh <path to nuctl-1.16.3-linux-amd64>
#   (https://github.com/nuclio/nuclio/releases/download/1.16.3/nuctl-1.16.3-linux-amd64)

set -euo pipefail
export MSYS_NO_PATHCONV=1

NUCTL=${1:?usage: deploy.sh <path to nuctl-1.16.3-linux-amd64>}
NUCTL=$(cygpath -m "$NUCTL" 2>/dev/null || echo "$NUCTL")
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && (pwd -W 2>/dev/null || pwd))"
STAGE=/tmp/yoloe-tennis-ball

docker cp "$NUCTL" nuclio:/tmp/nuctl
docker exec nuclio chmod +x /tmp/nuctl
docker exec nuclio rm -rf "$STAGE"
docker cp "$SCRIPT_DIR/nuclio" "nuclio:$STAGE"

docker exec nuclio /tmp/nuctl create project cvat --platform local 2>/dev/null || true
docker exec nuclio /tmp/nuctl deploy --project-name cvat --path "$STAGE" \
    --file "$STAGE/function-gpu.yaml" --platform local \
    --platform-config '{"attributes": {"network": "cvat_cvat"}}'

docker exec nuclio /tmp/nuctl get function --platform local
