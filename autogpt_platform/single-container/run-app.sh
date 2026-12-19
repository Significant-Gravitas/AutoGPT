#!/usr/bin/env bash

set -Eeuo pipefail

# shellcheck source=common.sh
source "${AUTOGPT_ASSET_DIR:-/opt/autogpt/single-container}/common.sh"

name="${1:-application}"
shift || true
(($# > 0)) || fatal "no command supplied for ${name}"

wait_for_ready_file
log "starting ${name}"
export HOME="${AUTOGPT_HOME:-/data/home}"
export XDG_CACHE_HOME="${AUTOGPT_CACHE_DIR:-/data/cache/backend}"

zygote_client="${AUTOGPT_ASSET_DIR}/autogpt-zygote-spawn"
if [[ "${AUTOGPT_DISABLE_ZYGOTE:-0}" != "1" \
  && "$(uname -s)" == "Linux" \
  && -x "${zygote_client}" \
  && "$1" != */* \
  && -f "${AUTOGPT_BACKEND_DIR}/.venv/bin/$1" ]]; then
  wait_ticks=$(( ${AUTOGPT_ZYGOTE_WAIT_SECS:-30} * 10 ))
  while ((wait_ticks > 0)) && [[ ! -S "${AUTOGPT_ZYGOTE_SOCKET}" ]]; do
    sleep 0.1
    ((wait_ticks -= 1))
  done
  if [[ -S "${AUTOGPT_ZYGOTE_SOCKET}" ]]; then
    exec "${zygote_client}" "${AUTOGPT_ZYGOTE_SOCKET}" "$@"
  fi
  log "WARNING: python-zygote socket unavailable (${AUTOGPT_ZYGOTE_SOCKET}); falling back to direct exec for ${name}"
fi

exec "$@"
