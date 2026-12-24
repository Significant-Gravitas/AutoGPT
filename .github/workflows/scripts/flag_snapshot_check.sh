#!/usr/bin/env bash
# Checks this checkout's feature flags against the newest PostHog flag
# snapshot. When that snapshot lacks a flag the code declares, this asks the
# snapshot workflow for a fresh read, waits for that run and checks once more;
# only the second answer counts. With no usable snapshot the check warns and
# passes at once. However many checks fail, at most one fresh read is asked for
# every 10 minutes: a check that finds one asked for since then waits for it.
# The pull request check, the merge queue and pushes to dev and master run
# this. Runbook: docs/engineering/feature-flags.md, "Where it reads PostHog".
#
# Needs GH_TOKEN (actions: write to ask for a fresh read; with read only, the
# newest snapshot decides), GITHUB_REPOSITORY and RUNNER_TEMP. Run it from
# the root of the checkout. FLAG_REFRESH_WAIT caps the wait for a fresh read,
# in seconds; the default leaves room inside the job's 10-minute timeout for
# the lookups and the final check.
set -uo pipefail

readonly workflow="platform-feature-flags-snapshot.yml"
readonly checker=".github/workflows/scripts/feature_flag_check.py"
readonly snapshot_dir="$RUNNER_TEMP/flag-snapshot"
wait_seconds="${FLAG_REFRESH_WAIT:-420}"
if [[ ! "$wait_seconds" =~ ^[0-9]+$ ]]; then
  wait_seconds=420
fi
readonly wait_seconds
lookup=0
best_read=""

# The snapshot: of the five newest posthog-flag-keys uploads from runs of the
# snapshot workflow on dev or master, by a push, the schedule or a manual run,
# the one PostHog was read for last, by the read_at inside it. Every page of
# the artifact list is read, so uploads under that name from other runs can't
# push one out of sight; if the list can't be read, the five newest eligible
# runs are compared instead. Each download goes into a folder of its own,
# since gh never overwrites a file, and a read time that isn't a plain UTC
# timestamp is passed over.
download_newest() {
  local eligible listed candidates run_id attempt read_at best=""
  lookup=$((lookup + 1))
  best_read=""
  eligible=$(gh run list --repo "$GITHUB_REPOSITORY" \
    --workflow "$workflow" --status completed --limit 200 \
    --json databaseId,headBranch,event,startedAt \
    --jq '[.[] | select((.headBranch == "dev" or .headBranch == "master") and (.event == "push" or .event == "schedule" or .event == "workflow_dispatch")) | {key: (.databaseId | tostring), value: .startedAt}] | from_entries') \
    || eligible="{}"
  if listed=$(gh api --paginate "repos/$GITHUB_REPOSITORY/actions/artifacts?name=posthog-flag-keys&per_page=100" \
    --jq '.artifacts[] | select(.expired | not) | {run: .workflow_run.id, at: .created_at}'); then
    candidates=$(printf '%s\n' "$listed" \
      | jq -rn --argjson started "$eligible" '[inputs | select($started[.run | tostring])] | group_by(.run) | map(max_by(.at)) | sort_by(.at) | reverse | .[:5][] | .run') \
      || candidates=""
  else
    candidates=$(jq -rn --argjson started "$eligible" '$started | to_entries | sort_by(.value) | reverse | .[:5][] | .key') \
      || candidates=""
  fi
  for run_id in $candidates; do
    attempt="$RUNNER_TEMP/flag-snapshot-$lookup-from-$run_id"
    if gh run download "$run_id" --repo "$GITHUB_REPOSITORY" \
      --name posthog-flag-keys --dir "$attempt"; then
      read_at=$(jq -r '.read_at' "$attempt/posthog-flag-keys.json" 2>/dev/null) || read_at=""
      if [[ "$read_at" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$ ]] \
        && [[ "$read_at" > "$best_read" ]]; then
        best="$attempt"
        best_read="$read_at"
      fi
    fi
  done
  if [ -n "$best" ] && mkdir -p "$snapshot_dir" \
    && mv -f "$best/posthog-flag-keys.json" "$snapshot_dir/"; then
    echo "Using the snapshot PostHog was read for at $best_read."
  else
    best_read=""
    echo "No snapshot could be downloaded."
  fi
}

# The checker parses the checkout, so it runs without the GitHub tokens.
check_flags() {
  env -u GH_TOKEN -u GITHUB_TOKEN FLAG_CHECK_MODE=check \
    FLAG_SNAPSHOT_PATH="$snapshot_dir/posthog-flag-keys.json" python3 -I "$checker"
}

# The newest run of the snapshot workflow asked for by hand or by a check
# since $1 (seconds since 1970), as "<run id> <when it was asked for>", if
# there is one. Only runs on dev or master read PostHog; a manual run on any
# other branch reads nothing, so it doesn't count.
asked_since() {
  gh run list --repo "$GITHUB_REPOSITORY" --workflow "$workflow" \
    --event workflow_dispatch --limit 10 --json databaseId,createdAt,headBranch \
    --jq '[.[] | select((.headBranch == "dev" or .headBranch == "master") and (.createdAt | fromdateiso8601) >= '"$1"')] | (first // empty) | "\(.databaseId) \(.createdAt | fromdateiso8601)"'
}

# Sleeps $1 seconds, or until the deadline if that comes first.
pause() {
  local left=$((deadline - SECONDS))
  if [ "$left" -gt 0 ]; then
    sleep $(($1 < left ? $1 : left))
  fi
}

download_newest
first=0
check_flags || first=$?
# 3: the snapshot lacks a declared flag, so a fresh read might settle it.
# Anything else is the answer.
if [ "$first" -ne 3 ]; then
  exit "$first"
fi

# $since is when the read this check relies on was asked for: a read newer
# than that is the fresh one.
now=$(date -u +%s)
read -r refresh asked_at <<< "$(asked_since $((now - 600)))" || true
if [ -n "$refresh" ]; then
  since="$asked_at"
  echo "A fresh read was asked for in the last 10 minutes (run $refresh); using that one."
elif gh workflow run "$workflow" --repo "$GITHUB_REPOSITORY" --ref dev; then
  since=$((now - 30))
  echo "Asked the snapshot workflow for a fresh read."
else
  since=""
  echo "This run can't ask for a fresh read, so the newest snapshot decides."
fi

read_state="unavailable"
if [ -n "$since" ]; then
  # One deadline for the whole wait. A run still waiting to start can be
  # replaced by one asked for later, so a replaced run sends this on to its
  # replacement; one that ended without a replacement ends the wait.
  deadline=$((SECONDS + wait_seconds))
  watched=""
  while [ "$SECONDS" -lt "$deadline" ]; do
    read -r refresh _ <<< "$(asked_since "$since")" || true
    if [ -z "$refresh" ]; then
      pause 10
      continue
    fi
    if [ "$refresh" = "$watched" ]; then
      break
    fi
    echo "Waiting for run $refresh to read PostHog."
    state=""
    while [ "$SECONDS" -lt "$deadline" ]; do
      state=$(gh run view "$refresh" --repo "$GITHUB_REPOSITORY" \
        --json status,conclusion --jq '.status + " " + (.conclusion // "")') || state=""
      if [[ "$state" == completed* ]]; then
        break
      fi
      pause 15
    done
    watched="$refresh"
    if [ "$state" != "completed cancelled" ]; then
      break
    fi
  done
  download_newest
  if [ -n "$best_read" ] \
    && [ "$(jq -rn --arg at "$best_read" '$at | fromdateiso8601')" -ge "$since" ]; then
    read_state="fresh"
  else
    read_state="pending"
    echo "No read newer than the snapshot arrived in time; re-run this check in a few minutes."
  fi
fi
FLAG_CHECK_READ="$read_state" FLAG_CHECK_FINAL=1 check_flags
