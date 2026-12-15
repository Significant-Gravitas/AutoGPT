#!/usr/bin/env bash
# injection-reports.sh — sourced by poll-cycle.sh and recycle-agent.sh.
#
# Collects the "injection attempt: <where, what>" lines agents print
# (AGENTS.md, "Untrusted GitHub text") and notifies each new one once.

INJ_NOTIFY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/notify.sh"

# Pane text on stdin → JSON array of reports; always succeeds, "[]" when none.
# Skips the rule's own template echoed from the objective, and keeps only plain
# characters: the text derives from untrusted GitHub content.
find_injection_reports() {
  { grep -oE "injection attempt: .*" || true; } \
    | { grep -vF "<where, what>" || true; } \
    | LC_ALL=C tr -cd '[:alnum:] .,:;/#()_@=+\n-' \
    | cut -c1-200 \
    | sed 's/[[:space:]]*$//' \
    | sort -u \
    | jq -R . | jq -s .
}

# merge_injection_reports KNOWN_JSON FOUND_JSON → KNOWN ∪ FOUND as a JSON array.
merge_injection_reports() {
  jq -cn --argjson e "$1" --argjson f "$2" '($e + $f) | unique' 2>/dev/null || echo "$1"
}

# notify_new_injection_reports WINDOW KNOWN_JSON FOUND_JSON
# Sends each report in FOUND that is not in KNOWN through notify.sh, to stderr.
notify_new_injection_reports() {
  local window="$1" report
  { jq -rn --argjson e "$2" --argjson f "$3" '($f - $e)[]' 2>/dev/null || true; } \
    | while IFS= read -r report; do
        [ -n "$report" ] && "$INJ_NOTIFY" "[$window] $report" >&2
        true
      done
}
