import json
import os
import requests
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

CHECK_INTERVAL = 30
PASSING_CONCLUSIONS = {"success", "skipped", "neutral"}
# Check runs whose outcome says nothing about the code: they post review
# comments, and they conclude "failure" when the reviewer itself could not
# run. GitHub's Copilot code review did exactly that on 2026-09-26 (HTTP 402,
# "You have exceeded your monthly quota") and blocked every PR in the repo
# through this check. Other review bots report "neutral" in that case, which
# PASSING_CONCLUSIONS already accepts; this is the same treatment for one
# that does not.
ADVISORY_CHECK_RUNS = {
    "copilot-pull-request-reviewer",
    # platform-release-announce.yml's jobs report on a release's notes and its
    # Discord post, and run on the release's tagged commit or on master's
    # head. A failure there would otherwise hold any pull request opened from
    # that commit, such as a merge of master back into dev. Older tags' runs
    # keep the job names they were tagged with: if a job is renamed, keep its
    # old name here too.
    "Ask master to post",
    "Release notes have a Highlights section",
    "Post, edit or remove the release's message",
    "Ping the role when the team asks",
    # The rollout sheet and digest run on master's head on a schedule; a
    # failed post must not hold a pull request opened from that commit.
    "Collect the release range and the declared flags",
    "Build and send the rollout sheet or digest",
}
# The journeys e2e legs, one per Playwright shard ("end-to-end tests
# (journeys 1/2)"), are advisory while they bed in: their failures show on the
# PR but don't block merging. Matched by prefix, because a shard's name holds
# the shard count and adding a shard renames every leg. This check runs the
# base branch's copy, so a list of exact names would leave a renamed leg
# blocking until the rename reached the base. Drop this once they have proven
# stable.
ADVISORY_CHECK_RUN_PREFIXES = (
    "end-to-end tests (journeys",
    "journeys / end-to-end tests (journeys",
)


def is_advisory(check_run: Dict) -> bool:
    name = str(check_run.get("name"))
    return name in ADVISORY_CHECK_RUNS or name.startswith(ADVISORY_CHECK_RUN_PREFIXES)


# Codecov finishes its runs within seconds but now and then abandons one
# in_progress for good; one this old will never post a verdict.
ABANDONED_CODECOV_RUN_AFTER = timedelta(minutes=10)


def is_abandoned_codecov_run(check_run: Dict, now: datetime) -> bool:
    if check_run.get("status") == "completed":
        return False
    if (check_run.get("app") or {}).get("slug") != "codecov":
        return False
    started_at = check_run.get("started_at")
    if not started_at:
        return False
    started = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
    return now - started > ABANDONED_CODECOV_RUN_AFTER


def get_environment_variables() -> Tuple[str, str, str, str, str]:
    """Retrieve and return necessary environment variables."""
    try:
        with open(os.environ["GITHUB_EVENT_PATH"]) as f:
            event = json.load(f)

        # Handle both PR and merge group events
        if "pull_request" in event:
            sha = event["pull_request"]["head"]["sha"]
        else:
            sha = os.environ["GITHUB_SHA"]

        return (
            os.environ["GITHUB_API_URL"],
            os.environ["GITHUB_REPOSITORY"],
            sha,
            os.environ["GITHUB_TOKEN"],
            os.environ["GITHUB_RUN_ID"],
        )
    except KeyError as e:
        print(f"Error: Missing required environment variable or event data: {e}")
        sys.exit(1)


# A request that fails for a reason that passes on its own is tried again
# after each of these delays, in seconds: a 5xx, a 429, or a connection that
# fails, times out or drops while the answer is read. Any other 4xx means the
# request itself is wrong, so it fails at once. The check polls for as long as
# the slowest check runs, often over half an hour, so one such failure among
# its hundred or more requests would otherwise fail a merge group whose checks
# all passed, as a single 502 did on 2026-11-29.
RETRY_DELAYS = (5, 10, 20, 40)

TRANSIENT_ERRORS = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ContentDecodingError,
)


def is_transient(error: requests.RequestException) -> bool:
    if isinstance(error, TRANSIENT_ERRORS):
        return True
    response = error.response
    return response is not None and (
        response.status_code >= 500 or response.status_code == 429
    )


def make_api_request(url: str, headers: Dict[str, str]) -> Tuple[Dict, Optional[str]]:
    """Make an API request and return its JSON and next-page URL."""
    retries = iter(RETRY_DELAYS)
    while True:
        try:
            print("Making API request to:", url)
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            next_url = response.links.get("next", {}).get("url")
            return response.json(), next_url
        except requests.RequestException as e:
            delay = next(retries, None) if is_transient(e) else None
            if delay is None:
                print(f"Error: API request failed. {e}")
                sys.exit(1)
            print(f"API request failed ({e}). Trying again in {delay} seconds...")
            time.sleep(delay)


def get_paginated_items(url: str, headers: Dict[str, str], item_key: str) -> List[Dict]:
    """Retrieve all pages from a GitHub list endpoint."""
    items = []

    while url:
        data, url = make_api_request(url, headers)
        items.extend(data[item_key])

    return items


def get_action_run_id(check_run: Dict) -> Optional[int]:
    """Extract a GitHub Actions run ID from a check run details URL."""
    details_url = str(check_run.get("details_url", ""))
    marker = "/actions/runs/"
    if marker not in details_url:
        return None

    run_id = details_url.split(marker, 1)[1].split("/", 1)[0]
    try:
        return int(run_id)
    except ValueError:
        return None


def action_run_order(run: Dict) -> Tuple[int, int, int]:
    """Return an ordering key that also handles rerun attempts."""
    return (
        int(run.get("run_number", 0)),
        int(run.get("run_attempt", 0)),
        int(run.get("id", 0)),
    )


def is_superseded_cancellation(check_run: Dict, workflow_runs: List[Dict]) -> bool:
    """Return whether a canceled check belongs to a superseded workflow run."""
    action_run_id = get_action_run_id(check_run)
    if action_run_id is None:
        return False

    runs_by_id = {int(run["id"]): run for run in workflow_runs}
    source_run = runs_by_id.get(action_run_id)
    if source_run is None:
        return False

    for candidate in workflow_runs:
        if candidate.get("workflow_id") != source_run.get("workflow_id"):
            continue
        if candidate.get("head_sha") != source_run.get("head_sha"):
            continue
        if candidate.get("event") != source_run.get("event"):
            continue
        concurrent_run = bool(source_run.get("created_at")) and (
            candidate.get("created_at") == source_run["created_at"]
        )
        if (
            action_run_order(candidate) <= action_run_order(source_run)
            and not concurrent_run
        ):
            continue
        if (
            candidate.get("status") == "completed"
            and candidate.get("conclusion") in PASSING_CONCLUSIONS
        ):
            return True

    return False


def process_check_runs(
    check_runs: List[Dict],
    workflow_runs: Optional[List[Dict]] = None,
    now: Optional[datetime] = None,
) -> Tuple[bool, bool]:
    """Process check runs and return their status."""
    workflow_runs = workflow_runs or []
    now = now or datetime.now(timezone.utc)
    runs_in_progress = False
    all_others_passed = True

    for run in check_runs:
        if is_advisory(run):
            print(
                f"Ignoring advisory check run {run['name']} (ID: {run['id']}): "
                "its result never gates a merge."
            )
            continue
        if is_abandoned_codecov_run(run, now):
            print(
                f"Ignoring Codecov check run {run['name']} (ID: {run['id']}): "
                f"still {run['status']} since {run['started_at']}, so Codecov "
                "abandoned it."
            )
            continue
        if str(run["name"]) != "Check PR Status":
            status = run["status"]
            conclusion = run["conclusion"]

            if status == "completed":
                if conclusion not in PASSING_CONCLUSIONS:
                    if conclusion == "cancelled" and is_superseded_cancellation(
                        run, workflow_runs
                    ):
                        print(
                            f"Ignoring canceled check run {run['name']} "
                            f"(ID: {run['id']}) because an equivalent run of the "
                            "same workflow passed."
                        )
                        continue
                    all_others_passed = False
                    print(
                        f"Check run {run['name']} (ID: {run['id']}) has conclusion: {conclusion}"
                    )
            else:
                runs_in_progress = True
                print(f"Check run {run['name']} (ID: {run['id']}) is still {status}.")
                all_others_passed = False
        else:
            print(
                f"Skipping check run {run['name']} (ID: {run['id']}) as it is the current run."
            )

    return runs_in_progress, all_others_passed


def main():
    api_url, repo, sha, github_token, current_run_id = get_environment_variables()

    check_runs_endpoint = (
        f"{api_url}/repos/{repo}/commits/{sha}/check-runs?per_page=100"
    )
    workflow_runs_endpoint = (
        f"{api_url}/repos/{repo}/actions/runs?head_sha={sha}&per_page=100"
    )
    headers = {
        "Accept": "application/vnd.github.v3+json",
    }
    if github_token:
        headers["Authorization"] = f"token {github_token}"

    print(f"Current run ID: {current_run_id}")

    while True:
        check_runs = get_paginated_items(check_runs_endpoint, headers, "check_runs")
        print(f"Processing {len(check_runs)} check runs...")
        now = datetime.now(timezone.utc)

        runs_in_progress = any(
            str(run["name"]) != "Check PR Status"
            and not is_advisory(run)
            and not is_abandoned_codecov_run(run, now)
            and run["status"] != "completed"
            for run in check_runs
        )

        if not runs_in_progress:
            workflow_runs = get_paginated_items(
                workflow_runs_endpoint, headers, "workflow_runs"
            )
            _, all_others_passed = process_check_runs(check_runs, workflow_runs, now)
            break

        print(
            "Some check runs are still in progress. "
            f"Waiting {CHECK_INTERVAL} seconds before checking again..."
        )
        time.sleep(CHECK_INTERVAL)

    if all_others_passed:
        print("All other completed check runs have passed. This check passes.")
        sys.exit(0)
    else:
        print("Some check runs have failed or have not completed. This check fails.")
        sys.exit(1)


if __name__ == "__main__":
    main()
