#!/usr/bin/env bash
# worker-permissions.sh — sourced by spawn-agent.sh and run-loop.sh: the one definition
# of the flags every orchestrate worker is started and resumed with.
#
# Workers run with bypassPermissions, so nothing prompts. The deny list bounds what a
# worker can run if it follows an instruction planted in PR, issue or comment text
# (AGENTS.md, "Untrusted GitHub text"). Deny rules still hold under bypassPermissions
# (checked on Claude Code 2.1.347 for Bash rules and 2.1.352 for Edit rules, #18196).
# curl is not denied: pr-test calls the local stack with it, and a deny rule can't be
# narrowed by an allow rule.
#
# Deny rules only match a command's start, so a PreToolUse hook, worker-guard-hook.sh,
# checks each Bash command whatever its argument order. It needs python3; building
# its settings needs jq. Sourcing this file (from bash or zsh) copies the hook to
# ~/.claude/orchestrator/scripts, the folder run-loop.sh runs from, so spawned and
# resumed workers run the same copy and a branch checkout can't take it away. Sourcing
# fails unless the hook installed there is this checkout's. The hook sees only Bash,
# so the deny list keeps the file tools off that folder and Claude Code's settings.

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
  # Switching the guard off with a file tool, which the hook (Bash only) never sees:
  # no file tool may change the installed hook, the scripts beside it, or Claude
  # Code's user settings. An Edit rule covers Write, Edit, MultiEdit and NotebookEdit
  # (Claude Code never matches a Write(...) rule against a path). The worktree and
  # Claude Code's memory under ~/.claude/projects stay writable.
  "Edit(~/.claude/orchestrator/scripts/**)"
  "Edit(~/.claude/settings.json)"
  "Edit(~/.claude/settings.local.json)"
  # Fetching from arbitrary hosts with a tool no skill uses
  "Bash(wget:*)"
  # History rewrites, on any branch, and pushes to the protected branches
  "Bash(git push --force:*)"
  "Bash(git push --force-with-lease:*)"
  "Bash(git push -f:*)"
  "Bash(git push origin dev:*)"
  "Bash(git push origin master:*)"
)

# This file's folder. zsh has no BASH_SOURCE; it names the sourced file with %x.
if [ -n "${BASH_SOURCE[0]:-}" ]; then
  _PERMS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
elif [ -n "${ZSH_VERSION:-}" ]; then
  eval '_PERMS_DIR=$(cd "$(dirname "${(%):-%x}")" && pwd)'
else
  _PERMS_DIR=""
fi
if [ -z "$_PERMS_DIR" ] || [ ! -f "$_PERMS_DIR/worker-guard-hook.sh" ]; then
  echo "worker-permissions.sh: no worker-guard-hook.sh beside this file; source it from bash or zsh" >&2
  return 1
fi

WORKER_GUARD_HOOK="$HOME/.claude/orchestrator/scripts/worker-guard-hook.sh"
if [ ! "$_PERMS_DIR/worker-guard-hook.sh" -ef "$WORKER_GUARD_HOOK" ] \
  && ! cmp -s "$_PERMS_DIR/worker-guard-hook.sh" "$WORKER_GUARD_HOOK"; then
  # Replace it with a rename, so a worker running the old copy never reads half a file.
  # Whether this worked is checked below; the temporary copy goes either way.
  _PERMS_COPY="$WORKER_GUARD_HOOK.$$"
  { mkdir -p "${WORKER_GUARD_HOOK%/*}" \
    && cp "$_PERMS_DIR/worker-guard-hook.sh" "$_PERMS_COPY" \
    && chmod +x "$_PERMS_COPY" \
    && mv -f "$_PERMS_COPY" "$WORKER_GUARD_HOOK"; } || true
  rm -f "$_PERMS_COPY"
fi
chmod +x "$WORKER_GUARD_HOOK" 2>/dev/null || true
# Workers run this checkout's hook or none: a failed install, or one that left an
# older hook in place, fails the source, and so the spawn or resume.
if ! cmp -s "$_PERMS_DIR/worker-guard-hook.sh" "$WORKER_GUARD_HOOK" || [ ! -x "$WORKER_GUARD_HOOK" ]; then
  echo "worker-permissions.sh: could not install $_PERMS_DIR/worker-guard-hook.sh as $WORKER_GUARD_HOOK" >&2
  return 1
fi

# Claude Code lets a command run when its hook fails any way but exit 2, or when the
# hook times out (600 s by default). So while the installed hook is missing, the hook
# command exits 2; the hook refuses a check that runs past its own 10 s limit; and
# onFailure "block" (Claude Code 2.1.295 and later) refuses the command when the hook
# crashes or reaches the 30 s timeout set here. disableAllHooks true in any settings
# file would switch the hook off, the worktree's own .claude/settings.local.json
# included; --settings outranks those files, so its false keeps the hook on.
WORKER_SETTINGS_JSON=$(jq -nc --arg hook "$WORKER_GUARD_HOOK" '
  (@sh "if [ -x \($hook) ]; then exec \($hook); fi; echo \("worker guard hook missing: " + $hook) >&2; exit 2") as $command
  | {disableAllHooks: false, hooks: {PreToolUse: [{matcher: "Bash", hooks: [
      {type: "command", command: $command, timeout: 30, onFailure: "block"}
    ]}]}}') || return 1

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
