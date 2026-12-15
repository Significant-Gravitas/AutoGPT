#!/usr/bin/env bash
# state-file.sh — sourced by the orchestrate scripts that write the state file.
#
# Several of them run at once (run-loop.sh polls every 30s while the supervisor
# spawns or recycles agents), so each write is staged in a temp file of its own.

# write_state_file < NEW_JSON
# Replaces $STATE_FILE with stdin, atomically, only when stdin is valid JSON.
# Leaves the old state and no temp file behind on any failure, and returns 1.
write_state_file() {
  local tmp
  tmp=$(mktemp "${STATE_FILE}.XXXXXX") || return 1
  if cat > "$tmp" && jq -e . "$tmp" >/dev/null 2>&1 && mv "$tmp" "$STATE_FILE"; then
    return 0
  fi
  rm -f "$tmp"
  return 1
}
