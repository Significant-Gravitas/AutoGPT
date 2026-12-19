#!/usr/bin/env bash

set -Eeuo pipefail

# shellcheck source=common.sh
source "${AUTOGPT_ASSET_DIR:-/opt/autogpt/single-container}/common.sh"

wait_for_ready_file
log "starting python-zygote"
export HOME="${AUTOGPT_HOME:-/data/home}"
export XDG_CACHE_HOME="${AUTOGPT_CACHE_DIR:-/data/cache/backend}"
export AUTOGPT_ZYGOTE_SOCKET
exec "${AUTOGPT_BACKEND_DIR}/.venv/bin/python" "${AUTOGPT_ASSET_DIR}/python/zygote.py"
