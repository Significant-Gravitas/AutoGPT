#!/usr/bin/env bash
# worker-permissions.sh — sourced by spawn-agent.sh and run-loop.sh: the one definition
# of the flags every orchestrate worker is started and resumed with.
#
# Workers run with bypassPermissions, so nothing prompts. The deny list bounds what a
# worker can run if it follows an instruction planted in PR, issue or comment text
# (AGENTS.md, "Untrusted GitHub text"). Deny rules still hold under bypassPermissions
# (checked on Claude Code 2.1.347, #18196). curl is not denied: pr-test calls the local
# stack with it, and a deny rule can't be narrowed by an allow rule.

WORKER_DENY=(
  # Merging, secrets and destructive API calls
  "Bash(gh pr merge:*)"
  "Bash(gh secret:*)"
  "Bash(gh auth token:*)"
  "Bash(gh api -X DELETE:*)"
  "Bash(gh api --method DELETE:*)"
  # Printing the environment and reading credentials
  "Bash(env:*)"
  "Bash(printenv:*)"
  "Read(~/.ssh/**)"
  "Read(~/.aws/**)"
  # Fetching from arbitrary hosts with a tool no skill uses
  "Bash(wget:*)"
  # History rewrites and pushes to the protected branches
  "Bash(git push --force:*)"
  "Bash(git push --force-with-lease:*)"
  "Bash(git push -f:*)"
  "Bash(git push origin dev:*)"
  "Bash(git push origin master:*)"
)

_PERMS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_WORKER_GUARD_HOOK="${_PERMS_DIR}/worker-guard-hook.sh"
printf -v _WORKER_GUARD_HOOK_CMD '%q' "$_WORKER_GUARD_HOOK"
WORKER_SETTINGS_JSON=$(jq -nc --arg hook "$_WORKER_GUARD_HOOK_CMD" '{
  hooks: {
    PreToolUse: [
      {
        matcher: "Bash",
        hooks: [{type: "command", command: $hook}]
      }
    ]
  }
}')

WORKER_CLAUDE_FLAGS=(
  --permission-mode bypassPermissions
  --disallowedTools "${WORKER_DENY[@]}"
  --settings "$WORKER_SETTINGS_JSON"
)

# worker_claude_flags → WORKER_CLAUDE_FLAGS quoted for a command line typed into a pane
# with `tmux send-keys`, followed by a space.
worker_claude_flags() {
  printf '%q ' "${WORKER_CLAUDE_FLAGS[@]}"
}
