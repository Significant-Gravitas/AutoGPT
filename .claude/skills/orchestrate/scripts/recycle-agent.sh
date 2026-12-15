#!/usr/bin/env bash
# recycle-agent.sh — kill a tmux window and restore the worktree to its spare branch
#
# Usage: recycle-agent.sh WINDOW WORKTREE_PATH SPARE_BRANCH
#   WINDOW        — tmux target, e.g. autogpt1:3
#   WORKTREE_PATH — absolute path to the git worktree
#   SPARE_BRANCH  — branch to restore, e.g. spare/6
#
# Stdout: one status line

set -euo pipefail

if [ $# -lt 3 ]; then
  echo "Usage: recycle-agent.sh WINDOW WORKTREE_PATH SPARE_BRANCH" >&2
  exit 1
fi

WINDOW="$1"
WORKTREE_PATH="$2"
SPARE_BRANCH="$3"

# Last collection of injection-attempt reports before the pane is gone: notify any the
# poll cycle has not recorded yet, and record them on the agent.
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=injection-reports.sh
. "$SCRIPTS_DIR/injection-reports.sh"
STATE_FILE="${ORCHESTRATOR_STATE_FILE:-$HOME/.claude/orchestrator-state.json}"
AGENT=$(jq -c --arg w "$WINDOW" 'first(.agents[] | select(.window == $w)) // {}' "$STATE_FILE" 2>/dev/null || echo "{}")
[ -n "$AGENT" ] || AGENT="{}"
KNOWN=$(echo "$AGENT" | jq -c '.injection_reports // []')
PANE=$(tmux capture-pane -t "$WINDOW" -p -J -S -500 2>/dev/null || echo "")
FOUND=$(agent_report_text "$AGENT" "$PANE" | find_injection_reports || echo "[]")
notify_new_injection_reports "$WINDOW" "$KNOWN" "$FOUND"
if [ -f "$STATE_FILE" ] && [ "$FOUND" != "[]" ]; then
  # Own temp file: poll-cycle.sh may run at the same time, and its EXIT trap removes
  # ${STATE_FILE}.tmp. A failed write is reported, never fatal: the recycle goes on.
  STATE_TMP=$(mktemp "${STATE_FILE}.recycle.XXXXXX")
  if jq --arg w "$WINDOW" --argjson r "$(merge_injection_reports "$KNOWN" "$FOUND")" \
       '(.agents[] | select(.window == $w) | .injection_reports) = $r' \
       "$STATE_FILE" > "$STATE_TMP" && mv "$STATE_TMP" "$STATE_FILE"; then
    :
  else
    echo "[recycle-agent] WARNING: could not record injection reports for $WINDOW" >&2
    rm -f "$STATE_TMP"
  fi
fi

# Kill the tmux window (ignore error — may already be gone)
tmux kill-window -t "$WINDOW" 2>/dev/null || true

# Restore to spare branch: abort any in-progress operation, then clean
git -C "$WORKTREE_PATH" rebase --abort 2>/dev/null || true
git -C "$WORKTREE_PATH" merge --abort 2>/dev/null || true
git -C "$WORKTREE_PATH" reset --hard HEAD 2>/dev/null
git -C "$WORKTREE_PATH" clean -fd 2>/dev/null
git -C "$WORKTREE_PATH" checkout "$SPARE_BRANCH"

echo "Recycled: $(basename "$WORKTREE_PATH") → $SPARE_BRANCH (window $WINDOW closed)"
