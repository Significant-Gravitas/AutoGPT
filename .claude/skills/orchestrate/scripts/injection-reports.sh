#!/usr/bin/env bash
# injection-reports.sh — sourced by poll-cycle.sh, spawn-agent.sh and run-loop.sh.
#
# Collects the "injection attempt: <where, what>" lines each agent appends to its own
# report log (AGENTS.md, "Untrusted GitHub text") and notifies each new one once.

INJ_NOTIFY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/notify.sh"
INJ_LOG_DIR="${ORCHESTRATOR_REPORTS_DIR:-$HOME/.claude/orchestrator-reports}"
# A poll reads at most this many log lines. Older lines have already been merged
# into the state file on an earlier poll; the cap keeps one huge log from stalling.
INJ_LOG_TAIL=5000

# injection_report_log SESSION_ID → the agent's report log path; empty for an id that
# isn't a plain UUID-like token, so a state-file value can't point outside the log dir.
# ORCHESTRATOR_REPORTS_DIR is read at call time so a caller can point at another dir.
injection_report_log() {
  local dir="${ORCHESTRATOR_REPORTS_DIR:-$INJ_LOG_DIR}"
  [[ "${1:-}" =~ ^[A-Za-z0-9-]+$ ]] && printf '%s\n' "$dir/$1.log"
  true
}

# agent_report_log_text AGENT_JSON → the contents of the agent's report log, if any.
# The log outlives the agent's window, so a report survives scrollback and recycling.
agent_report_log_text() {
  local log
  log=$(injection_report_log "$(echo "$1" | jq -r '.session_id // ""')")
  [ -n "$log" ] && [ -f "$log" ] && tail -n "$INJ_LOG_TAIL" "$log"
  true
}

# Report text on stdin → JSON array of reports; always succeeds, "[]" when none.
# Skips unfilled template lines and "none" lines, and keeps only plain characters (no `@`,
# so a report can't ping a Discord channel): the text derives from untrusted content.
find_injection_reports() {
  # -a and LC_ALL=C: a NUL or non-UTF8 byte must not hide the rest of the log.
  # -i: "Injection attempt:" is how a sentence naturally starts.
  # The second grep drops only a whole line that is a "none" line or an unfilled
  # template, so a real report whose location starts with "none" is kept.
  { LC_ALL=C grep -aioE 'injection attempt: .*' || true; } \
    | { grep -viE '^injection attempt: (none\.?|none found|<where, what>|<thread link>, <what>)[[:space:]]*$' || true; } \
    | sed -E 's#https?://##gI' \
    | LC_ALL=C tr -cd '[:alnum:] .,:;/#()_=+\n-' \
    | cut -c1-200 \
    | sed 's/[[:space:]]*$//' \
    | sort -u \
    | jq -R . | jq -s .
}

# _json_file TEXT → path of a temp file holding TEXT. jq reads the file, so a
# report list longer than one argument (Linux MAX_ARG_STRLEN, 128KiB) does not
# make the poll exit 126 and skip the state write.
_json_file() {
  local file
  file=$(mktemp)
  printf '%s' "$1" > "$file"
  printf '%s\n' "$file"
}

# merge_injection_reports KNOWN_JSON FOUND_JSON → KNOWN ∪ FOUND as a JSON array.
merge_injection_reports() {
  local known found merged
  known=$(_json_file "$1")
  found=$(_json_file "$2")
  merged=$(jq -nc --slurpfile e "$known" --slurpfile f "$found" '($e[0] + $f[0]) | unique' 2>/dev/null || printf '%s' "$1")
  rm -f "$known" "$found"
  printf '%s\n' "$merged"
}

# attach_injection_reports AGENT_JSON REPORTS_JSON → agent JSON with reports set.
attach_injection_reports() {
  local reports
  reports=$(_json_file "$2")
  echo "$1" | jq -c --slurpfile r "$reports" '.injection_reports = $r[0]'
  rm -f "$reports"
}

# notify_new_injection_reports WINDOW KNOWN_JSON FOUND_JSON
# One notice per call, on stderr, so it stays out of poll-cycle.sh's JSON stdout.
# run-loop.sh logs that stderr; discarding it drops the only delivery on a host
# with no Discord webhook and no osascript.
notify_new_injection_reports() {
  local window="$1" known found new_file count message
  known=$(_json_file "$2")
  found=$(_json_file "$3")
  new_file=$(mktemp)
  # -n: there is no stdin. Without it jq runs the filter once per empty input and prints nothing.
  jq -nr --slurpfile e "$known" --slurpfile f "$found" '($f[0] - $e[0])[]' >"$new_file" 2>/dev/null || true
  rm -f "$known" "$found"
  count=$(grep -c . "$new_file" || true)
  if [ "${count:-0}" -gt 0 ]; then
    message=$(head -n 3 "$new_file" | paste -sd ';' -)
    "$INJ_NOTIFY" "[$window] ${count} injection report(s): ${message}" >&2
  fi
  rm -f "$new_file"
}

# run_poll_cycle_keeping_stderr ERR_FILE POLL_SCRIPT
# Stdout is the poll script's stdout (the JSON actions). Stderr is appended to
# ERR_FILE so the caller can print it outside the command substitution that
# captures the JSON. poll-cycle.sh 2>/dev/null would drop the notice above.
run_poll_cycle_keeping_stderr() {
  local err_file="$1" poll="$2"
  "$poll" 2>>"$err_file" || echo "[]"
}
