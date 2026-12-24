from datetime import datetime, timedelta, timezone
import unittest
from unittest.mock import MagicMock, patch

import requests

from check_actions_status import get_paginated_items, process_check_runs


PASSING_RUN = {
    "id": 102,
    "workflow_id": 7,
    "head_sha": "abc123",
    "event": "pull_request",
    "run_number": 12,
    "run_attempt": 1,
    "status": "completed",
    "conclusion": "success",
}

CANCELED_RUN = {
    "id": 101,
    "workflow_id": 7,
    "head_sha": "abc123",
    "event": "pull_request",
    "run_number": 11,
    "run_attempt": 1,
    "status": "completed",
    "conclusion": "cancelled",
}

CANCELED_CHECK = {
    "id": 1001,
    "name": "Build",
    "status": "completed",
    "conclusion": "cancelled",
    "details_url": "https://github.com/example/repo/actions/runs/101/job/1001",
}


class ProcessCheckRunsTests(unittest.TestCase):
    def test_accepts_skipped_check(self):
        skipped_check = {
            **CANCELED_CHECK,
            "conclusion": "skipped",
        }

        self.assertEqual(process_check_runs([skipped_check]), (False, True))

    def test_accepts_cancellation_superseded_by_passing_workflow_run(self):
        result = process_check_runs([CANCELED_CHECK], [CANCELED_RUN, PASSING_RUN])

        self.assertEqual(result, (False, True))

    def test_accepts_passing_concurrent_run_despite_reversed_run_order(self):
        source = {**CANCELED_RUN, "created_at": "2026-09-09T08:51:20Z"}
        candidate = {
            **PASSING_RUN,
            "run_number": 10,
            "created_at": source["created_at"],
        }
        self.assertEqual(
            process_check_runs([CANCELED_CHECK], [source, candidate]), (False, True)
        )

    def test_rejects_older_or_unrelated_passing_run(self):
        source = {**CANCELED_RUN, "created_at": "2026-09-09T08:51:20Z"}
        candidate = {
            **PASSING_RUN,
            "run_number": 10,
            "created_at": source["created_at"],
        }
        for change in (
            {"created_at": "2026-09-09T08:51:19Z"},
            {"created_at": None},
            {"head_sha": "different"},
            {"event": "merge_group"},
            {"conclusion": "failure"},
        ):
            with self.subTest(change=change):
                self.assertEqual(
                    process_check_runs(
                        [CANCELED_CHECK], [source, {**candidate, **change}]
                    ),
                    (False, False),
                )

    def test_rejects_cancellation_without_replacement(self):
        result = process_check_runs([CANCELED_CHECK], [CANCELED_RUN])

        self.assertEqual(result, (False, False))

    def test_rejects_cancellation_replaced_by_failed_workflow_run(self):
        failed_run = {**PASSING_RUN, "conclusion": "failure"}

        result = process_check_runs([CANCELED_CHECK], [CANCELED_RUN, failed_run])

        self.assertEqual(result, (False, False))

    def test_rejects_cancellation_replaced_by_different_workflow(self):
        unrelated_run = {**PASSING_RUN, "workflow_id": 8}

        result = process_check_runs([CANCELED_CHECK], [CANCELED_RUN, unrelated_run])

        self.assertEqual(result, (False, False))

    def test_rejects_external_cancellation(self):
        external_check = {
            **CANCELED_CHECK,
            "details_url": "https://checks.example.com/result/1001",
        }

        result = process_check_runs([external_check], [CANCELED_RUN, PASSING_RUN])

        self.assertEqual(result, (False, False))

    def test_ignores_an_advisory_reviewer_that_could_not_run(self):
        """Copilot code review concludes "failure" when Copilot itself is out
        of quota (HTTP 402); that says nothing about the code and must not
        block the merge."""
        copilot = {
            "id": 7,
            "name": "copilot-pull-request-reviewer",
            "status": "completed",
            "conclusion": "failure",
        }
        self.assertEqual(process_check_runs([copilot]), (False, True))

    def test_an_advisory_reviewer_still_running_does_not_hold_the_check(self):
        copilot = {
            "id": 7,
            "name": "copilot-pull-request-reviewer",
            "status": "in_progress",
            "conclusion": None,
        }
        self.assertEqual(process_check_runs([copilot]), (False, True))

    def test_a_real_failure_beside_an_advisory_one_still_fails(self):
        copilot = {
            "id": 7,
            "name": "copilot-pull-request-reviewer",
            "status": "completed",
            "conclusion": "failure",
        }
        failed = {
            "id": 8,
            "name": "test",
            "status": "completed",
            "conclusion": "failure",
        }
        self.assertEqual(process_check_runs([copilot, failed]), (False, False))

    def test_reusable_journey_checks_keep_their_advisory_status(self):
        failed = {**CANCELED_CHECK, "conclusion": "failure"}
        for name, passes_gate in (
            ("journeys / end-to-end tests (journeys)", True),
            ("journeys / end-to-end tests (journeys 1/3)", True),
            ("fullstack / end-to-end tests (smoke 1/4)", False),
            ("journeys / check API types", False),
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    process_check_runs([{**failed, "name": name}]), (False, passes_gate)
                )

    def test_failing_journeys_shards_are_advisory_but_smoke_still_blocks(self):
        first = {
            "id": 9,
            "name": "end-to-end tests (journeys 1/2)",
            "status": "completed",
            "conclusion": "failure",
        }
        second = {**first, "id": 11, "name": "end-to-end tests (journeys 2/2)"}
        smoke = {**first, "id": 10, "name": "end-to-end tests (smoke)"}
        self.assertEqual(process_check_runs([first, second]), (False, True))
        self.assertEqual(process_check_runs([first, second, smoke]), (False, False))

    def test_rejects_real_failure(self):
        failed_check = {**CANCELED_CHECK, "conclusion": "failure"}

        self.assertEqual(process_check_runs([failed_check]), (False, False))


NOW = datetime(2026, 11, 14, 8, 0, tzinfo=timezone.utc)

# The two check runs Codecov left unfinished on #16679's head, as the API
# returned them.
ABANDONED_CODECOV_CHECKS = [
    {
        "id": 131368114474,
        "name": "codecov/project/Platform Frontend",
        "app": {"slug": "codecov"},
        "status": "in_progress",
        "conclusion": None,
        "started_at": "2026-11-12T17:36:41Z",
    },
    {
        "id": 131368077377,
        "name": "codecov/patch/classic",
        "app": {"slug": "codecov"},
        "status": "in_progress",
        "conclusion": None,
        "started_at": "2026-11-12T17:36:38Z",
    },
]

PASSING_CHECK = {
    "id": 1002,
    "name": "test (3.12, data)",
    "app": {"slug": "github-actions"},
    "status": "completed",
    "conclusion": "success",
    "started_at": "2026-11-12T17:00:00Z",
}


def started(minutes_ago: int) -> str:
    return (NOW - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


class CodecovCheckRunTests(unittest.TestCase):
    def test_ignores_codecov_runs_left_in_progress(self):
        self.assertEqual(
            process_check_runs([PASSING_CHECK, *ABANDONED_CODECOV_CHECKS], now=NOW),
            (False, True),
        )

    def test_still_waits_on_a_codecov_run_that_just_started(self):
        fresh = {**ABANDONED_CODECOV_CHECKS[0], "started_at": started(2)}

        self.assertEqual(
            process_check_runs([PASSING_CHECK, fresh], now=NOW), (True, False)
        )

    def test_a_finished_codecov_failure_still_fails(self):
        failed = {
            **ABANDONED_CODECOV_CHECKS[0],
            "status": "completed",
            "conclusion": "failure",
            "started_at": started(120),
        }

        self.assertEqual(
            process_check_runs([PASSING_CHECK, failed], now=NOW), (False, False)
        )

    def test_other_apps_runs_in_progress_still_hold_the_check(self):
        slow = {
            **PASSING_CHECK,
            "status": "in_progress",
            "conclusion": None,
            "started_at": started(120),
        }

        self.assertEqual(process_check_runs([slow], now=NOW), (True, False))

    @patch("check_actions_status.time.sleep")
    @patch("check_actions_status.get_paginated_items")
    @patch("check_actions_status.get_environment_variables")
    def test_main_does_not_wait_on_abandoned_codecov_runs(
        self, environment, get_items, sleep
    ):
        from check_actions_status import main

        environment.return_value = ("api", "repo", "sha", "", "1")
        get_items.side_effect = [[PASSING_CHECK, *ABANDONED_CODECOV_CHECKS], []]
        sleep.side_effect = AssertionError("waited on an abandoned Codecov run")

        with self.assertRaises(SystemExit) as raised:
            main()

        self.assertEqual(raised.exception.code, 0)
        sleep.assert_not_called()

    @patch("check_actions_status.time.sleep")
    @patch("check_actions_status.get_paginated_items")
    @patch("check_actions_status.get_environment_variables")
    def test_main_waits_for_a_fresh_codecov_run_and_judges_it(
        self, environment, get_items, sleep
    ):
        from check_actions_status import main

        now = datetime.now(timezone.utc)
        fresh = {
            **ABANDONED_CODECOV_CHECKS[0],
            "started_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        failed = {**fresh, "status": "completed", "conclusion": "failure"}
        environment.return_value = ("api", "repo", "sha", "", "1")
        get_items.side_effect = [[PASSING_CHECK, fresh], [PASSING_CHECK, failed], []]

        with self.assertRaises(SystemExit) as raised:
            main()

        self.assertEqual(raised.exception.code, 1)
        sleep.assert_called_once()


class PaginationTests(unittest.TestCase):
    @patch("check_actions_status.requests.get")
    def test_gets_every_page(self, get: MagicMock):
        first_response = MagicMock()
        first_response.json.return_value = {"check_runs": [{"id": 1}]}
        first_response.links = {"next": {"url": "page-2"}}
        second_response = MagicMock()
        second_response.json.return_value = {"check_runs": [{"id": 2}]}
        second_response.links = {}
        get.side_effect = [first_response, second_response]

        result = get_paginated_items("page-1", {}, "check_runs")

        self.assertEqual(result, [{"id": 1}, {"id": 2}])
        self.assertEqual(get.call_count, 2)


def answering(status: int) -> MagicMock:
    response = MagicMock(status_code=status)
    response.raise_for_status.side_effect = requests.HTTPError(
        f"{status} Error", response=response
    )
    return response


def page(items: list) -> MagicMock:
    response = MagicMock()
    response.json.return_value = {"check_runs": items}
    response.links = {}
    return response


@patch("check_actions_status.time.sleep")
@patch("check_actions_status.requests.get")
class TransientErrorTests(unittest.TestCase):
    def test_tries_a_server_error_again(self, get: MagicMock, sleep: MagicMock):
        get.side_effect = [answering(502), page([{"id": 1}])]

        self.assertEqual(get_paginated_items("url", {}, "check_runs"), [{"id": 1}])
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once_with(5)

    def test_tries_a_dropped_or_slow_request_again(
        self, get: MagicMock, sleep: MagicMock
    ):
        get.side_effect = [
            requests.ConnectionError("connection reset"),
            requests.Timeout("read timed out"),
            page([{"id": 1}]),
        ]

        self.assertEqual(get_paginated_items("url", {}, "check_runs"), [{"id": 1}])
        self.assertEqual([call.args for call in sleep.call_args_list], [(5,), (10,)])

    def test_tries_an_answer_cut_off_mid_body_again(
        self, get: MagicMock, sleep: MagicMock
    ):
        get.side_effect = [
            requests.exceptions.ChunkedEncodingError("connection broken"),
            requests.exceptions.ContentDecodingError("incomplete gzip"),
            page([{"id": 1}]),
        ]

        self.assertEqual(get_paginated_items("url", {}, "check_runs"), [{"id": 1}])
        self.assertEqual([call.args for call in sleep.call_args_list], [(5,), (10,)])

    def test_tries_a_rate_limited_request_again(self, get: MagicMock, sleep: MagicMock):
        get.side_effect = [answering(429), page([])]

        self.assertEqual(get_paginated_items("url", {}, "check_runs"), [])
        sleep.assert_called_once_with(5)

    def test_fails_at_once_on_a_client_error(self, get: MagicMock, sleep: MagicMock):
        get.side_effect = [answering(404)]

        with self.assertRaises(SystemExit) as raised:
            get_paginated_items("url", {}, "check_runs")

        self.assertEqual(raised.exception.code, 1)
        self.assertEqual(get.call_count, 1)
        sleep.assert_not_called()

    def test_fails_once_its_retries_run_out(self, get: MagicMock, sleep: MagicMock):
        get.side_effect = [answering(503) for _ in range(5)]

        with self.assertRaises(SystemExit) as raised:
            get_paginated_items("url", {}, "check_runs")

        self.assertEqual(raised.exception.code, 1)
        self.assertEqual(get.call_count, 5)
        self.assertEqual(
            [call.args for call in sleep.call_args_list], [(5,), (10,), (20,), (40,)]
        )

    def test_retries_start_afresh_for_each_request(
        self, get: MagicMock, sleep: MagicMock
    ):
        first = MagicMock()
        first.json.return_value = {"check_runs": [{"id": 1}]}
        first.links = {"next": {"url": "page-2"}}
        get.side_effect = [answering(502), first, answering(502), page([{"id": 2}])]

        result = get_paginated_items("page-1", {}, "check_runs")

        self.assertEqual(result, [{"id": 1}, {"id": 2}])
        self.assertEqual([call.args for call in sleep.call_args_list], [(5,), (5,)])


if __name__ == "__main__":
    unittest.main()
