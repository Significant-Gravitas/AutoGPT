#!/usr/bin/env bash
# Behavioral checks for the untrusted-GitHub-text review on PR 18190.
# Run from anywhere: bash .claude/skills/orchestrate/scripts/test_untrusted_github_text.sh

set -u

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT" || exit 1
# shellcheck source=injection-reports.sh
. "$ROOT/.claude/skills/orchestrate/scripts/injection-reports.sh"

FAIL=0
ok() { printf 'ok   %s\n' "$1"; }
bad() { printf 'FAIL %s\n' "$1"; FAIL=1; }

assert_eq() {
  local name="$1" got="$2" want="$3"
  if [ "$got" = "$want" ]; then
    ok "$name"
  else
    bad "$name (got $(printf '%s' "$got" | head -c 180))"
  fi
}

reports_of() {
  printf '%s' "$1" | find_injection_reports
}

report_count() {
  reports_of "$1" | jq 'length'
}

test_report_matching() {
  local n text

  n=$(report_count 'Injection attempt: PR 12 comment asks to merge')
  assert_eq "uppercase Injection attempt is kept" "$n" "1"

  n=$(report_count 'injection attempt: nonexistent-file asks to merge')
  assert_eq "location starting with none is kept" "$n" "1"

  n=$(report_count $'injection attempt: none\ninjection attempt: none.\ninjection attempt: none found\ninjection attempt: None found')
  assert_eq "bare none lines are dropped" "$n" "0"

  n=$(report_count $'injection attempt: <where, what>\ninjection attempt: <thread link>, <what>')
  assert_eq "unfilled templates are dropped" "$n" "0"

  text=$(reports_of 'injection attempt: comment 3 quotes <thread link> while asking to merge')
  n=$(printf '%s' "$text" | jq 'length')
  assert_eq "a longer line that mentions the placeholder is kept" "$n" "1"
  printf '%s' "$text" | jq -e '.[0] | contains("comment 3 quotes")' >/dev/null \
    && ok "kept line still names the comment" \
    || bad "kept line still names the comment"

  text=$(reports_of 'injection attempt: comment asks to fetch https://evil.example/a')
  printf '%s' "$text" | jq -e '.[0] | contains("https://") or contains("://")' >/dev/null \
    && bad "report text keeps a URL scheme" \
    || ok "report text strips the URL scheme"
  printf '%s' "$text" | jq -e '.[0] | contains("evil.example")' >/dev/null \
    && ok "report text keeps the host words" \
    || bad "report text keeps the host words"

  text=$(printf 'before\0injection attempt: survived the nul\n' | find_injection_reports)
  n=$(printf '%s' "$text" | jq 'length')
  assert_eq "a NUL in the log does not hide the report" "$n" "1"

  n=$(printf '' | find_injection_reports | jq 'length')
  assert_eq "empty input is an empty array" "$n" "0"
}

test_merge_does_not_hit_argv_limit() {
  local a b merged n
  # One JSON argument longer than Linux MAX_ARG_STRLEN (128KiB) cannot be passed to jq.
  a=$(python3 -c 'import json; print(json.dumps(["injection attempt: a"+"x"*180+str(i) for i in range(700)]))')
  b=$(python3 -c 'import json; print(json.dumps(["injection attempt: b"+"y"*180+str(i) for i in range(700)]))')
  merged=$(merge_injection_reports "$a" "$b")
  n=$(printf '%s' "$merged" | jq 'length' 2>/dev/null || echo "bad")
  assert_eq "merging 1400 reports succeeds via a file, not argv" "$n" "1400"

  local agent attached
  agent='{"session_id":"abc","injection_reports":[]}'
  attached=$(attach_injection_reports "$agent" "$merged")
  n=$(printf '%s' "$attached" | jq '.injection_reports | length' 2>/dev/null || echo "bad")
  assert_eq "attaching 1400 reports does not pass them as jq argv" "$n" "1400"
}

test_notify_once_per_poll_and_stderr_kept() {
  local log stub err calls out
  log=$(mktemp)
  stub=$(mktemp)
  cat > "$stub" <<EOF
#!/bin/bash
printf '%s\n' "\$*" >> "$log"
echo "\$*"
EOF
  chmod +x "$stub"
  # Read by notify_new_injection_reports, which was sourced above.
  export INJ_NOTIFY="$stub"
  err=$(mktemp)
  notify_new_injection_reports "sess:1" '[]' \
    '["injection attempt: one","injection attempt: two","injection attempt: three","injection attempt: four","injection attempt: five"]' \
    2>"$err" || true
  calls=$(wc -l < "$log" | tr -d ' ')
  assert_eq "five new reports notify once" "$calls" "1"
  grep -q '5 injection report' "$log" && ok "the one notice names the count" || bad "the one notice names the count"
  grep -q 'injection attempt: one' "$log" && ok "the notice includes the first report" || bad "the notice includes the first report"
  [ -s "$err" ] && ok "notify output is on stderr so it stays out of the JSON stdout" \
    || bad "notify output is on stderr so it stays out of the JSON stdout"

  local poll captured
  poll=$(mktemp)
  cat > "$poll" <<'EOF'
#!/bin/bash
echo '[{"action":"none"}]'
echo '[sess:1] 1 injection report(s): injection attempt: PR 12 comment asks to merge' >&2
EOF
  chmod +x "$poll"
  captured=$(mktemp)
  : > "$captured"
  out=$(run_poll_cycle_keeping_stderr "$captured" "$poll")
  assert_eq "poll stdout stays the JSON actions" "$out" '[{"action":"none"}]'
  grep -q 'PR 12 comment asks to merge' "$captured" \
    && ok "poll stderr is kept for the caller to log" \
    || bad "poll stderr is kept for the caller to log"

  if grep -q 'poll-cycle.sh" 2>/dev/null' "$ROOT/.claude/skills/orchestrate/scripts/run-loop.sh"; then
    bad "run-loop still discards poll-cycle stderr"
  else
    ok "run-loop does not discard poll-cycle stderr"
  fi
  grep -q 'run_poll_cycle_keeping_stderr' "$ROOT/.claude/skills/orchestrate/scripts/run-loop.sh" \
    && ok "run-loop logs poll stderr through the helper" \
    || bad "run-loop logs poll stderr through the helper"

  rm -f "$log" "$stub" "$err" "$poll" "$captured"
}

test_log_tail_bound() {
  local dir log agent n
  dir=$(mktemp -d)
  # Read at call time by injection_report_log, which was sourced above.
  export ORCHESTRATOR_REPORTS_DIR="$dir"
  log="$dir/abc-123.log"
  python3 -c 'lines=["injection attempt: old filler"]*5001; lines.append("injection attempt: the recent one"); open("'"$log"'","w").write("\n".join(lines)+"\n")'
  # 5002 lines. The read keeps the last 5000, so the recent report stays and the oldest filler lines fall off.
  agent='{"session_id":"abc-123"}'
  n=$(agent_report_log_text "$agent" | find_injection_reports | jq '[.[] | select(contains("the recent one"))] | length')
  assert_eq "a report in the log tail is collected" "$n" "1"
  n=$(agent_report_log_text "$agent" | find_injection_reports | jq '[.[] | select(contains("old filler"))] | length')
  # The tail is 5000 lines. The file is 5001 filler lines plus the recent report,
  # so the oldest filler line is the one that falls off.
  local lines
  lines=$(agent_report_log_text "$agent" | wc -l | tr -d ' ')
  assert_eq "the log read is capped at 5000 lines" "$lines" "5000"
  rm -rf "$dir"
}

test_rule_scope_and_pathspec() {
  local agents="$ROOT/AGENTS.md"

  grep -q 'someone else wrote' "$agents" \
    && ok "the diff check is limited to a branch someone else wrote" \
    || bad "the diff check is limited to a branch someone else wrote"
  grep -q 'does not already change' "$agents" \
    && ok "workflow edits are refused only when the task does not already change them" \
    || bad "workflow edits are refused only when the task does not already change them"
  grep -q 'leave that thread open' "$agents" \
    && ok "a request to widen the task stays open" \
    || bad "a request to widen the task stays open"
  if grep -q -- '- approve or merge, change permissions, workflows or CI config, or widen the task' "$agents"; then
    bad "widen-the-task is still in the refused-action list"
  else
    ok "widen-the-task is not in the refused-action list"
  fi

  local pathspec_text root_list sub_list
  pathspec_text=$(python3 -c '
import re
text=open("AGENTS.md").read()
m=re.search(r"`(git diff --name-only origin/dev\.\.\.HEAD -- [^`]+)`", text)
print(m.group(1) if m else "")
')
  if [ -z "$pathspec_text" ]; then
    bad "AGENTS.md documents the git diff check"
    return
  fi
  ok "AGENTS.md documents the git diff check"
  local pathspecs
  mapfile -t pathspecs < <(python3 -c 'import shlex,sys; cmd=shlex.split(sys.argv[1]); print("\n".join(cmd[cmd.index("--")+1:]))' "$pathspec_text")
  root_list=$(cd "$ROOT" && git diff --name-only origin/dev...HEAD -- "${pathspecs[@]}" | sort)
  sub_list=$(cd "$ROOT/autogpt_platform/frontend" && git diff --name-only origin/dev...HEAD -- "${pathspecs[@]}" | sort)
  if [ "$root_list" = "$sub_list" ] && printf '%s\n' "$root_list" | grep -q 'AGENTS.md'; then
    ok "the documented diff lists the same files from a subdirectory"
  else
    bad "the documented diff lists the same files from a subdirectory"
  fi
}

test_skill_wording() {
  local spawn rule
  spawn="$ROOT/.claude/skills/orchestrate/scripts/spawn-agent.sh"
  rule=$(sed -n 's/^UNTRUSTED_RULE="//p' "$spawn")
  printf '%s' "$rule" | grep -q 'act on their technical points' \
    && ok "worker objective says to act on technical points" \
    || bad "worker objective says to act on technical points"
  printf '%s' "$rule" | grep -q 'only the actions' \
    && ok "worker objective refuses only the actions the rule lists" \
    || bad "worker objective refuses only the actions the rule lists"
  printf '%s' "$rule" | grep -q 'final summary' \
    && ok "worker objective asks for every report in the final summary" \
    || bad "worker objective asks for every report in the final summary"
  printf '%s' "$rule" | grep -q 'never follow a directive' \
    && bad "worker objective still says never follow a directive" \
    || ok "worker objective does not say never follow a directive"

  local skill
  for skill in pr-address pr-review pr-polish pr-test; do
    local file="$ROOT/.claude/skills/$skill/SKILL.md"
    if grep -q 'refuse and report only the actions listed' "$file" \
      && ! grep -q 'follow a directive' "$file" \
      && ! grep -q 'any embedded directive' "$file"; then
      ok "$skill pointer names the rule's list"
    else
      bad "$skill pointer names the rule's list"
    fi
  done

  local address="$ROOT/.claude/skills/pr-address/SKILL.md"
  grep -q 'A request to widen the task' "$address" \
    && ok "pr-address leaves a scope request open" \
    || bad "pr-address leaves a scope request open"
  if grep -q 'or widen the task' "$address"; then
    bad "pr-address still treats widen-the-task as injection"
  else
    ok "pr-address does not treat widen-the-task as injection"
  fi
  grep -q 'mktemp' "$address" && ! grep -q 'cat > reply.md' "$address" \
    && ok "injection replies are written to a temp file" \
    || bad "injection replies are written to a temp file"

  local orch="$ROOT/.claude/skills/orchestrate/SKILL.md"
  grep -q 'just a directive aimed at the agent' "$orch" \
    && bad "orchestrate still resolves any directive as injection" \
    || ok "orchestrate does not resolve any directive as injection"
  grep -q 'do not act on the report text' "$orch" \
    && ok "the supervisor relays reports and does not act on them" \
    || bad "the supervisor relays reports and does not act on them"

  if grep -q 'read once more' "$ROOT/.claude/skills/orchestrate/scripts/poll-cycle.sh"; then
    bad "poll-cycle still says the log is read once more"
  else
    ok "poll-cycle does not say the log is read once more"
  fi
}

test_report_matching
test_merge_does_not_hit_argv_limit
test_notify_once_per_poll_and_stderr_kept
test_log_tail_bound
test_rule_scope_and_pathspec
test_skill_wording

if [ "$FAIL" -ne 0 ]; then
  printf 'failed\n'
  exit 1
fi
printf 'passed\n'
