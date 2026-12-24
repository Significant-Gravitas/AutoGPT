#!/usr/bin/env bash
# state-file.sh — sourced by the orchestrate scripts that write the state file.
#
# Several of them run at once (run-loop.sh polls every 30s while the supervisor
# spawns or recycles agents), so each write is staged in a temp file of its own.

# write_state_file [COMMAND [ARGS...]]
# Runs COMMAND (or reads stdin when no command is given), stages stdout in a
# unique temp file beside $STATE_FILE, and replaces $STATE_FILE atomically only
# when COMMAND succeeds and the staged output is a single JSON object.
# Leaves the old state and no temp file behind on any failure, and returns 1.
write_state_file() {
  local tmp
  tmp=$(mktemp "${STATE_FILE}.XXXXXX") || return 1
  if { if [ "$#" -gt 0 ]; then "$@" > "$tmp"; else cat > "$tmp"; fi; } \
     && jq -es 'length == 1 and (.[0] | type == "object")' "$tmp" >/dev/null 2>&1 \
     && mv "$tmp" "$STATE_FILE"; then
    return 0
  fi
  rm -f "$tmp"
  return 1
}
