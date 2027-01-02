"""Tests for release_rollout.py and platform-release-rollout.yml.

PostHog, GitHub and Discord are faked at the transport, and git runs against a
small repository made in a temporary directory, so nothing here touches the
network. Every name and email below is invented.
"""

import datetime
import importlib.util
import io
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
import urllib.parse
from unittest import mock

import yaml

import check_actions_status
import release_rollout as rr

SCRIPTS = pathlib.Path(__file__).resolve().parent
REPO = SCRIPTS.parents[2]
WORKFLOW = SCRIPTS.parent / "platform-release-rollout.yml"
NOW = datetime.datetime(2026, 12, 10, 10, 0, tzinfo=datetime.timezone.utc)
# What GitHub gives a job with id-token: write, to ask for its OIDC token.
OIDC_URL = (
    "https://pipelines.actions.githubusercontent.com/run1/idtoken/x?api-version=2.0"
)
OIDC_REQUEST_TOKEN = "r3qu3st" + "q" * 40
OIDC_ENV = {
    "ACTIONS_ID_TOKEN_REQUEST_URL": OIDC_URL,
    "ACTIONS_ID_TOKEN_REQUEST_TOKEN": OIDC_REQUEST_TOKEN,
}
POSTHOG_API = "https://eu.posthog.com/api/"
TOKEN = "W3bh00k" + "t" * 61
WEBHOOK = f"https://discord.com/api/webhooks/123456789012345678/{TOKEN}"
EMPLOYEES = 272761
PROD = frozenset({EMPLOYEES})
SECRET_VALUES = (
    "someone@example.com",
    "staff@example.com",
    "Some One",
    "price_SECRETVALUE",
    "beta-tester-list",
)


def at(text: str) -> datetime.datetime:
    return rr._parse_time(text)


# --- PostHog fixtures ---------------------------------------------------------------


def group(percent=100, *props):
    return {"properties": list(props), "rollout_percentage": percent}


def cohort(cohort_id):
    return {"key": "id", "type": "cohort", "value": cohort_id}


def person(key, value):
    return {"key": key, "type": "person", "operator": "exact", "value": value}


def flag(flag_id, key, *groups_, active=True, name="", **extra):
    """A flag as PostHog's list returns it, staff names and all."""
    filters = extra.pop("filters", None) or {"groups": list(groups_)}
    return {
        "id": flag_id,
        "key": key,
        "name": name,
        "active": active,
        "deleted": False,
        "archived": False,
        "filters": filters,
        "created_by": {
            "email": "someone@example.com",
            "first_name": "Some",
            "last_name": "One",
        },
        "last_modified_by": {"email": "staff@example.com"},
        "is_remote_configuration": False,
        "has_encrypted_payloads": False,
        "evaluation_runtime": "all",
        "experiment_set": [],
        "features": [],
        **extra,
    }


def entry(entry_id, flag_id, when, *changes, activity="updated", name=None):
    detail = {"changes": [{"field": f, "before": b, "after": a} for f, b, a in changes]}
    if name is not None:
        detail["name"] = name  # PostHog names an entry by the flag's key
    return {
        "id": entry_id,
        "item_id": str(flag_id),
        "activity": activity,
        "created_at": when,
        "user": {"email": "someone@example.com", "first_name": "Some"},
        "detail": detail,
    }


def definition(raw):
    return rr._flag_def(raw)


def audience(raw, config=(), cohorts=PROD):
    item = definition(raw)
    return rr.classify(item.key, item.state, set(config), cohorts)


class FakeServices:
    """PostHog, GitHub and Discord in one transport, recording each request.

    GitHub's OIDC issuer hands out a new token for each request, and PostHog's
    token exchange trades each for an access token. Only the newest access
    token works on PostHog's API, and with *expire_after* set it runs out
    after that many requests, as a real one does after minutes.
    """

    def __init__(
        self,
        flags=(),
        activity=(),
        releases=(),
        flag_status=200,
        activity_status=200,
        discord=(),
        exchange=(),
        expire_after=None,
        oidc=(),
    ):
        self.flags = list(flags)
        self.activity = list(activity)
        self.releases = list(releases)
        self.flag_status = flag_status
        self.activity_status = activity_status
        self.discord = list(discord)
        self.exchange = list(exchange)  # answers to give the exchange first
        self.oidc = list(oidc)  # answers GitHub's OIDC issuer gives first
        self.expire_after = expire_after
        self.requests: list[tuple[str, str, dict, bytes | None]] = []
        self.posts: list[dict] = []
        self.oidc_tokens: list[str] = []
        self.trades: list[dict] = []  # each exchange's form fields
        self.access_tokens: list[str] = []
        self.uses = 0  # API requests the newest access token has served

    def __call__(self, method, url, headers, body):
        self.requests.append((method, url, dict(headers), body))
        if url.startswith(OIDC_URL):
            assert method == "GET", method
            assert headers["Authorization"] == f"Bearer {OIDC_REQUEST_TOKEN}"
            if self.oidc:
                return self.oidc.pop(0)
            token = f"0idc{len(self.oidc_tokens) + 1}." + "j" * 40
            self.oidc_tokens.append(token)
            return rr.Response(200, json.dumps({"count": 1, "value": token}).encode())
        if url == "https://eu.posthog.com/oauth/token/":
            assert method == "POST", method
            self.trades.append(dict(urllib.parse.parse_qsl(body.decode())))
            # None in the list lets that trade go through.
            answer = self.exchange.pop(0) if self.exchange else None
            if answer is not None:
                return answer
            token = f"phA{len(self.access_tokens) + 1}_" + "a" * 40
            self.access_tokens.append(token)
            self.uses = 0
            return rr.Response(
                200,
                json.dumps(
                    {
                        "access_token": token,
                        "token_type": "Bearer",
                        "expires_in": 300,
                        "scope": "feature_flag:read activity_log:read",
                    }
                ).encode(),
            )
        if url.startswith(POSTHOG_API):
            newest = self.access_tokens[-1] if self.access_tokens else None
            self.uses += 1
            if headers.get("Authorization") != f"Bearer {newest}" or (
                self.expire_after is not None and self.uses > self.expire_after
            ):
                return rr.Response(401, b'{"detail": "someone@example.com"}')
        if url.startswith("https://discord.com/"):
            self.posts.append(json.loads(body))
            if self.discord:
                return self.discord.pop(0)
            return rr.Response(200, b'{"id": "1"}')
        if "/feature_flags/activity/" in url:
            if self.activity_status != 200:
                return rr.Response(
                    self.activity_status, b"secret detail someone@example.com"
                )
            page = int(re.search(r"page=(\d+)", url).group(1))
            chunk = self.activity[(page - 1) * 2 : page * 2]
            more = page * 2 < len(self.activity)
            return rr.Response(
                200,
                json.dumps(
                    {
                        "results": chunk,
                        "next": "https://elsewhere.example/x" if more else None,
                    }
                ).encode(),
            )
        if "/feature_flags/" in url:
            if self.flag_status != 200:
                return rr.Response(
                    self.flag_status, b"secret detail someone@example.com"
                )
            # Like PostHog: archived flags only when asked, and then only them.
            asked = re.search(r"archived=(true|false)", url)
            archived = asked is not None and asked.group(1) == "true"
            listed = [
                item for item in self.flags if bool(item.get("archived")) == archived
            ]
            offset = int(re.search(r"offset=(\d+)", url).group(1))
            chunk = listed[offset : offset + 3]
            more = offset + 3 < len(listed)
            return rr.Response(
                200,
                json.dumps(
                    {
                        "results": chunk,
                        "next": "https://elsewhere.example/steal" if more else None,
                    }
                ).encode(),
            )
        if url.startswith("https://api.github.com/"):
            # Newest first, paged as GitHub pages them.
            size = re.search(r"[?&]per_page=(\d+)", url)
            page = re.search(r"[?&]page=(\d+)", url)
            size = int(size.group(1)) if size else 30
            page = int(page.group(1)) if page else 1
            chunk = self.releases[(page - 1) * size : page * size]
            return rr.Response(200, json.dumps(chunk).encode())
        raise AssertionError(f"unexpected request to {url}")

    @property
    def texts(self) -> list[str]:
        return [post["content"] for post in self.posts]


def workload_token(services, project_id=117338, environment="release-rollout"):
    return rr.WorkloadToken(
        OIDC_ENV, project_id, environment, services, lambda _: None, lambda _: None
    )


def run(env, services, sleeps=None):
    lines: list[str] = []
    code = rr.run(
        env,
        transport=services,
        sleep=(sleeps.append if sleeps is not None else lambda _: None),
        now=NOW,
        out=lines.append,
    )
    return code, lines


# --- HTTP ---------------------------------------------------------------------------


class TestRetryAfter(unittest.TestCase):
    def test_retry_after_is_read_in_seconds_and_only_then(self):
        for headers, expected in (
            ({"Retry-After": "7"}, 7.0),
            ({"retry-after": "0.5"}, 0.5),
            ({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}, 2.0),
            ({"Retry-After": "-3"}, 2.0),
            ({"Retry-After": "nan"}, 2.0),
            ({}, 2.0),
        ):
            with self.subTest(headers=headers):
                self.assertEqual(
                    rr.Response(429, b"", headers).retry_after(2.0), expected
                )

    def test_the_transport_keeps_an_errors_headers(self):
        opener = mock.Mock()
        opener.open.side_effect = rr.urllib.error.HTTPError(
            "https://x", 429, "Too Many Requests", {"Retry-After": "3"}, None
        )
        with mock.patch.object(rr.urllib.request, "build_opener", return_value=opener):
            response = rr.urllib_transport("POST", rr.POSTHOG_TOKEN_URL, {}, b"x")

        self.assertEqual(response.status, 429)
        self.assertEqual(response.retry_after(2.0), 3.0)


# --- Class rules ------------------------------------------------------------------


class TestClassRules(unittest.TestCase):
    def test_each_audience(self):
        cases = {
            "everyone": (flag(1, "k", group(100)), "everyone", 0),
            "a gradual rollout": (flag(1, "k", group(20)), "percent", 20),
            "the widest of two rollouts": (
                flag(1, "k", group(10), group(30)),
                "percent",
                30,
            ),
            "a beta property": (
                flag(1, "k", group(100, person("email", ["beta-tester-list"]))),
                "beta",
                0,
            ),
            "employees": (flag(1, "k", group(100, cohort(EMPLOYEES))), "employees", 0),
            "employees and a beta cohort": (
                flag(1, "k", group(100, cohort(EMPLOYEES)), group(100, cohort(99))),
                "beta",
                0,
            ),
            "switched off at 100%": (flag(1, "k", group(100), active=False), "off", 0),
            "every condition at 0%": (
                flag(1, "k", group(0), group(0, cohort(EMPLOYEES))),
                "off",
                0,
            ),
            "archived": (flag(1, "k", group(100), archived=True), "off", 0),
            "no conditions": (flag(1, "k"), "off", 0),
            "a payload at 100%": (
                flag(
                    1,
                    "k",
                    filters={
                        "groups": [group(100)],
                        "payloads": {"true": '{"price": "price_SECRETVALUE"}'},
                    },
                ),
                "config",
                0,
            ),
            "variants": (
                flag(
                    1,
                    "k",
                    filters={
                        "groups": [group(100)],
                        "multivariate": {"variants": [{"key": "a"}]},
                    },
                ),
                "config",
                0,
            ),
            "no variants left": (
                flag(
                    1,
                    "k",
                    filters={
                        "groups": [group(100)],
                        "multivariate": {"variants": []},
                    },
                ),
                "everyone",
                0,
            ),
            "remote configuration": (
                flag(1, "k", group(100), is_remote_configuration=True),
                "config",
                0,
            ),
            "an encrypted payload": (
                flag(1, "k", group(100), has_encrypted_payloads=True),
                "config",
                0,
            ),
        }
        for name, (raw, kind, percent) in cases.items():
            with self.subTest(name):
                result = audience(raw)
                self.assertEqual((result.kind, result.percent), (kind, percent))

    def test_the_code_saying_value_beats_posthog(self):
        """A payload key defined off at 0% is still config, never "off"."""
        self.assertEqual(
            audience(
                flag(1, "step-order", group(0), active=False), config={"step-order"}
            ).kind,
            "config",
        )

    def test_employees_in_the_dev_project_read_as_beta(self):
        self.assertEqual(
            audience(
                flag(1, "k", group(100, cohort(EMPLOYEES))), cohorts=frozenset()
            ).kind,
            "beta",
        )

    def test_every_doubt_is_unknown(self):
        cases = {
            "the newer rules format": flag(
                1, "k", filters={"version": 2, "groups": [group(100)]}
            ),
            "client-only evaluation": flag(
                1, "k", group(100), evaluation_runtime="client"
            ),
            "an early-access feature": flag(1, "k", group(100), features=[{"id": 1}]),
            "an experiment": flag(1, "k", group(100), experiment_set=[3]),
            "a holdout": flag(
                1, "k", filters={"groups": [group(100)], "holdout_groups": [{"id": 1}]}
            ),
            "super groups": flag(
                1, "k", filters={"groups": [group(100)], "super_groups": [group(100)]}
            ),
            "group targeting": flag(
                1,
                "k",
                filters={"groups": [group(100)], "aggregation_group_type_index": 0},
            ),
            "a forced variant": flag(
                1, "k", {"properties": [], "rollout_percentage": 100, "variant": "b"}
            ),
            "a condition on another flag": flag(
                1, "k", group(100, {"key": "other", "type": "flag", "value": True})
            ),
            "a condition on an event": flag(
                1, "k", group(100, {"key": "x", "type": "event", "value": 1})
            ),
            "an excluded cohort": flag(
                1, "k", group(100, dict(cohort(99), operator="not_in"))
            ),
            "the environment at 100%": flag(
                1, "k", group(100, person("environment", ["prod"]))
            ),
            "signed-out visitors": flag(
                1, "k", group(100, person("is_anonymous", ["true"]))
            ),
            "a percentage over 100": flag(1, "k", group(150)),
            "a percentage as text": flag(1, "k", group("50")),
            "unreadable groups": flag(1, "k", filters={"groups": "all"}),
            "no filters": flag(1, "k", filters=None) | {"filters": None},
        }
        for name, raw in cases.items():
            with self.subTest(name):
                result = audience(raw)
                self.assertEqual(result.kind, "unknown")
                self.assertTrue(result.reason)


# --- Since when -------------------------------------------------------------------


class TestMoreDoubts(unittest.TestCase):
    def test_evaluation_contexts_and_early_exit_are_doubts(self):
        cases = {
            "evaluated in some contexts only": (
                flag(1, "k", group(100), evaluation_contexts=["admin"]),
                "unknown",
            ),
            "no evaluation context": (
                flag(1, "k", group(100), evaluation_contexts=[]),
                "everyone",
            ),
            "early exit before a 100% condition": (
                flag(
                    1,
                    "k",
                    filters={"groups": [group(10), group(100)], "early_exit": True},
                ),
                "unknown",
            ),
            "early exit with one condition": (
                flag(1, "k", filters={"groups": [group(100)], "early_exit": True}),
                "everyone",
            ),
        }
        for name, (raw, kind) in cases.items():
            with self.subTest(name):
                self.assertEqual(audience(raw).kind, kind)

    def test_a_switched_off_flag_is_off_whatever_its_targeting(self):
        doubtful = {"groups": [group(10), group(100)], "early_exit": True}
        cases = {
            "archived, with contexts": (
                flag(
                    1,
                    "k",
                    group(100),
                    active=False,
                    archived=True,
                    evaluation_contexts=["admin"],
                ),
                "off",
            ),
            "inactive, with early exit": (
                flag(1, "k", filters=doubtful, active=False),
                "off",
            ),
            "active, with early exit": (flag(1, "k", filters=doubtful), "unknown"),
            "inactive, with variants": (
                flag(
                    1,
                    "k",
                    active=False,
                    filters={
                        "groups": [group(100)],
                        "multivariate": {"variants": [{"key": "a"}]},
                    },
                ),
                "config",
            ),
        }
        for name, (raw, kind) in cases.items():
            with self.subTest(name):
                self.assertEqual(audience(raw).kind, kind)

    def test_a_fractional_rollout_never_reads_as_none_or_all(self):
        for percent, shown in (
            (0.5, "0.5%"),
            (0.04, "under 0.1%"),
            (99.95, "over 99.9%"),
            (25, "25%"),
        ):
            with self.subTest(percent=percent):
                self.assertEqual(
                    audience(flag(1, "k", group(percent))).who(), f"{shown} of users"
                )


class TestPostHogReads(unittest.TestCase):
    def test_archived_flags_are_read_too_and_are_off(self):
        services = FakeServices(
            flags=[
                flag(1, "live", group(100)),
                flag(2, "shelved", group(100), active=False, archived=True),
            ]
        )
        posthog = rr.PostHog(117338, workload_token(services), services, lambda _: None)

        flags = {item.key: item for item in posthog.flags()}

        self.assertEqual(sorted(flags), ["live", "shelved"])
        self.assertEqual(
            rr.classify("shelved", flags["shelved"].state, set(), PROD).kind, "off"
        )


def trail(*entries):
    return rr.Trail([rr._entry(item) for item in entries])


class TestSinceWhen(unittest.TestCase):
    def changed_at(self, raw, *entries):
        return rr.history(definition(raw), trail(*entries), set(), PROD, NOW).at

    def test_the_change_that_moved_it_dates_it(self):
        raw = flag(7, "k", group(100))
        staff = {"groups": [group(100, cohort(EMPLOYEES))]}

        self.assertEqual(
            self.changed_at(
                raw,
                entry(
                    "e1", 7, "2026-12-05T09:00:00Z", ("filters", staff, raw["filters"])
                ),
            ),
            at("2026-12-05T09:00:00Z"),
        )

    def test_a_flag_that_flipped_twice_is_dated_by_the_newest_change(self):
        self.assertEqual(
            self.changed_at(
                flag(7, "k", filters=BETA),
                entry("e2", 7, "2026-12-07T10:00:00Z", ("filters", EVERYONE, BETA)),
                entry("e1", 7, "2026-12-01T10:00:00Z", ("filters", BETA, EVERYONE)),
            ),
            at("2026-12-07T10:00:00Z"),
        )

    def test_creating_it_dates_it(self):
        self.assertEqual(
            self.changed_at(
                flag(7, "k", group(100)),
                entry("e1", 7, "2026-12-03T10:00:00Z", activity="created"),
            ),
            at("2026-12-03T10:00:00Z"),
        )

    def test_a_description_edit_is_not_a_change(self):
        self.assertIsNone(
            self.changed_at(
                flag(7, "k", group(100)),
                entry("e1", 7, "2026-12-08T10:00:00Z", ("name", "old", "new")),
            )
        )

    def test_an_entry_it_cannot_undo_dates_it(self):
        # Tied to an experiment, or with targeting nobody could read, it was
        # unknown until then. An older change doesn't date it.
        for change in (
            ("experiment_set", [3], []),
            ("filters", None, {"groups": [group(100)]}),
        ):
            with self.subTest(field=change[0]):
                self.assertEqual(
                    self.changed_at(
                        flag(7, "k", group(100)),
                        entry("e2", 7, "2026-12-05T09:00:00Z", change),
                        entry("e1", 7, "2026-12-01T09:00:00Z", ("active", False, True)),
                    ),
                    at("2026-12-05T09:00:00Z"),
                )

    def test_a_change_to_the_runtime_is_undone(self):
        self.assertEqual(
            self.changed_at(
                flag(7, "k", group(100)),
                entry(
                    "e1",
                    7,
                    "2026-12-05T09:00:00Z",
                    ("evaluation_runtime", "client", "all"),
                ),
            ),
            at("2026-12-05T09:00:00Z"),
        )

    def test_a_flag_changed_while_the_list_was_read_is_unknown(self):
        # The list may or may not hold the change, so replaying it could start
        # from the wrong state.
        raw = flag(7, "k", group(100))
        later = entry(
            "e1",
            7,
            "2026-12-10T10:00:05Z",
            ("filters", {"groups": [group(100, cohort(EMPLOYEES))]}, raw["filters"]),
        )
        renamed = entry("e2", 7, "2026-12-10T10:00:05Z", ("name", "old", "new"))
        gone = entry("e3", 7, "2026-12-10T10:00:05Z", ("deleted", False, True))

        for change in (later, gone):
            with self.subTest(change=change["id"]):
                found = rr.history(definition(raw), trail(change), set(), PROD, NOW)
                self.assertIs(found.now, rr.CHANGED_DURING_READ)
                self.assertIsNone(found.at)
        untouched = rr.history(definition(raw), trail(renamed), set(), PROD, NOW)
        self.assertEqual(untouched.now.kind, "everyone")


EVERYONE = {"groups": [group(100)]}
BETA = {"groups": [group(100, cohort(99))]}


class TestWeek(unittest.TestCase):
    START = at("2026-12-03T10:00:00Z")
    END = at("2026-12-10T10:00:00Z")

    def stops(self, raw, *entries, read_at=None):
        """Who had the flag through the week, oldest first, or None."""
        found = rr.week(
            definition(raw),
            trail(*entries),
            self.START,
            self.END,
            read_at or self.END,
            set(),
            PROD,
        )
        return None if found is None else [audience.who() for audience in found]

    def test_a_round_trip_keeps_each_change(self):
        self.assertEqual(
            self.stops(
                flag(7, "k", filters=BETA),
                entry("e2", 7, "2026-12-09T10:00:00Z", ("filters", EVERYONE, BETA)),
                entry("e1", 7, "2026-12-08T10:00:00Z", ("filters", BETA, EVERYONE)),
            ),
            ["beta", "everyone", "beta"],
        )

    def test_an_edit_that_moves_nobody_is_not_a_change(self):
        wider = {"groups": [group(100), group(50, person("plan", "pro"))]}

        self.assertEqual(
            self.stops(
                flag(7, "k", filters=wider),
                entry("e2", 7, "2026-12-08T10:00:00Z", ("filters", EVERYONE, wider)),
                entry("e1", 7, "2026-12-07T10:00:00Z", ("active", False, True)),
            ),
            ["off", "everyone"],
        )

    def test_a_change_after_the_window_is_undone_not_counted(self):
        self.assertEqual(
            self.stops(
                flag(7, "k", group(100)),
                entry("e1", 7, "2026-12-10T10:01:00Z", ("active", False, True)),
                read_at=at("2026-12-10T10:05:00Z"),
            ),
            ["off"],
        )

    def test_a_change_while_the_list_was_read_cannot_be_told(self):
        # Read off, then turned on before the trail was read: replaying the
        # entry against the older list would show no change at all.
        self.assertIsNone(
            self.stops(
                flag(7, "k", group(100), active=False),
                entry("e2", 7, "2026-12-10T10:01:00Z", ("active", False, True)),
                entry("e1", 7, "2026-12-08T10:00:00Z", ("filters", BETA, EVERYONE)),
            )
        )

    def test_an_entry_it_cannot_undo_in_the_week_makes_it_unreadable(self):
        linked = ("experiment_set", [], [3])
        for when, expected in (
            ("2026-12-06T10:00:00Z", None),
            # Before the week, so the week never gets to it.
            ("2026-12-01T10:00:00Z", ["everyone"]),
        ):
            with self.subTest(when=when):
                self.assertEqual(
                    self.stops(flag(7, "k", group(100)), entry("e1", 7, when, linked)),
                    expected,
                )

    def test_an_edit_to_a_flag_it_cannot_place_cannot_be_told(self):
        # Unknown before and after, though its rollout went from 20% to 50%.
        wider = ("filters", {"groups": [group(20)]}, {"groups": [group(50)]})
        for when, change, expected in (
            ("2026-12-06T10:00:00Z", wider, None),
            ("2026-12-06T10:00:00Z", ("name", "old", "new"), ["unknown"]),
            ("2026-12-01T10:00:00Z", wider, ["unknown"]),
            ("2026-12-10T10:01:00Z", wider, ["unknown"]),
        ):
            with self.subTest(when=when, field=change[0]):
                self.assertEqual(
                    self.stops(
                        flag(7, "k", group(50), evaluation_runtime="client"),
                        entry("e1", 7, when, change),
                        read_at=at("2026-12-10T10:05:00Z"),
                    ),
                    expected,
                )

    def test_the_week_holds_its_start_and_not_its_end(self):
        # A change at the very end belongs to next week, which starts there.
        self.assertEqual(
            self.stops(
                flag(7, "k", group(100)),
                entry("e2", 7, "2026-12-10T10:00:00Z", ("filters", BETA, EVERYONE)),
                entry("e1", 7, "2026-12-03T10:00:00Z", ("active", False, True)),
            ),
            ["off", "beta"],
        )

    def test_the_cutoff_is_the_schedules_last_thursday_0917(self):
        for now, cutoff in (
            ("2026-12-10T09:17:00Z", "2026-12-10T09:17:00Z"),
            ("2026-12-10T10:00:00Z", "2026-12-10T09:17:00Z"),
            ("2026-12-10T09:16:59Z", "2026-12-03T09:17:00Z"),
            ("2026-12-09T23:00:00Z", "2026-12-03T09:17:00Z"),
            ("2026-12-11T08:00:00Z", "2026-12-10T09:17:00Z"),
        ):
            with self.subTest(now=now):
                self.assertEqual(rr.digest_cutoff(at(now)), at(cutoff))

    def test_a_flag_created_after_the_window_waits_for_next_week(self):
        self.assertEqual(
            self.stops(
                flag(7, "k", group(100)),
                entry("e1", 7, "2026-12-10T10:01:00Z", activity="created"),
                read_at=at("2026-12-10T10:05:00Z"),
            ),
            ["not in PostHog"],
        )


# --- Git ------------------------------------------------------------------------


FLAG_FILE_V1 = """from enum import Enum


class Flag(str, Enum):
    ALPHA = "alpha-flag"
    PRICES = "price-map"


_NON_BOOLEAN_FLAG_VALUES = frozenset({Flag.PRICES.value})
"""
FRONTEND = """class FrontendFlag(str, Enum):
    ALPHA = Flag.ALPHA.value
    ORDER = "step-order"


PAYLOAD_FLAGS = frozenset({FrontendFlag.ORDER})
"""
EXPERIMENTS = 'class Experiment(str, Enum):\n    PRICING = "pricing-test"\n'


class GitRepo:
    """An empty repository to commit fixtures into."""

    def __init__(self, root: pathlib.Path):
        self.root = root
        root.mkdir(parents=True)
        self.git("init", "-q", "-b", "main")

    def git(self, *args, date=None):
        env = dict(os.environ)
        if date:
            env.update(GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "tag.gpgsign=false",
                *args,
            ],
            cwd=self.root,
            env=env,
            check=True,
            capture_output=True,
        )

    def commit(self, message, date, files):
        for path, text in files.items():
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8", newline="\n")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message, date=date)


class FixtureRepo(GitRepo):
    """A repository shaped like the platform's, with one tag and a few PRs."""

    def __init__(self, root: pathlib.Path):
        super().__init__(root)
        self.commit(
            "feat(platform): add the first flags (#100)",
            "2026-12-02T12:00:00+00:00",
            {
                rr.FLAG_FILE: FLAG_FILE_V1,
                rr.FRONTEND_FILE: FRONTEND,
                rr.EXPERIMENT_FILE: EXPERIMENTS,
                f"{rr.CATALOG_EXPERTS}/staff.yml": "name: Staff\naccess_flag: staff-expert\n",
            },
        )
        self.git("tag", "autogpt-platform-beta-v0.1.0")
        self.commit(
            "feat(backend): read the alpha flag (#101)",
            "2026-12-03T12:00:00+00:00",
            {
                f"{rr.BACKEND}/feature.py": "enabled = await is_feature_enabled(Flag.ALPHA, user_id)\n"
            },
        )
        self.commit(
            "feat(backend): add the beta flag (#102)",
            "2026-12-04T12:00:00+00:00",
            {
                rr.FLAG_FILE: FLAG_FILE_V1.replace(
                    '    PRICES = "price-map"\n',
                    '    PRICES = "price-map"\n    BETA = "beta-flag"\n',
                )
            },
        )
        self.commit(
            "fix(frontend): show the alpha card `::warning::` @everyone (#103)",
            "2026-12-05T12:00:00+00:00",
            {
                "autogpt_platform/frontend/src/page.ts": "const on = useGetFlag(Flag.ALPHA);\n"
            },
        )
        self.commit(
            "docs: mention alpha in passing (#104)",
            "2026-12-06T12:00:00+00:00",
            {"README.md": "alpha flag notes\n"},
        )
        self.commit(
            "chore: a direct commit",
            "2026-12-06T13:00:00+00:00",
            {"notes.py": 'X = "beta-flag"\n'},
        )
        self.git("update-ref", "refs/remotes/origin/dev", "HEAD")
        self.git("tag", "autogpt-platform-beta-v0.2.0")
        # Tagged at #102 but never published as a release.
        self.git("tag", "autogpt-platform-beta-v0.1.5", "HEAD~3")
        # Production still runs the first release.
        self.git(
            "update-ref", "refs/remotes/origin/master", "autogpt-platform-beta-v0.1.0"
        )


WITH_BETA = FLAG_FILE_V1.replace(
    '    PRICES = "price-map"\n', '    PRICES = "price-map"\n    BETA = "beta-flag"\n'
)
CHECKOUT_NOTE = '# The next checkout flag will be "new-checkout".\n'
CHECKOUT_FLAGS = (
    WITH_BETA.replace(
        '    BETA = "beta-flag"\n',
        '    BETA = "beta-flag"\n    CHECKOUT_V2 = "new-checkout-v2"\n',
    )
    + CHECKOUT_NOTE
)


class MatchingRepo(FixtureRepo):
    """The fixture, then a comment that quotes a key before it exists, the key
    added after a longer key that holds it, and a second expert whose
    access_flag value has no quotes."""

    def __init__(self, root: pathlib.Path):
        super().__init__(root)
        self.commit(
            "docs(backend): say which checkout flag comes next (#109)",
            "2026-12-07T09:00:00+00:00",
            {rr.FLAG_FILE: WITH_BETA + CHECKOUT_NOTE},
        )
        self.commit(
            "feat(backend): add the second checkout flag (#110)",
            "2026-12-07T12:00:00+00:00",
            {rr.FLAG_FILE: CHECKOUT_FLAGS},
        )
        # The comment gives way to the member: the number of quoted keys in
        # the file stays one, which a count-based history search can't see.
        self.commit(
            "feat(backend): add the checkout flag (#111)",
            "2026-12-08T12:00:00+00:00",
            {
                rr.FLAG_FILE: CHECKOUT_FLAGS.replace(CHECKOUT_NOTE, "").replace(
                    '    CHECKOUT_V2 = "new-checkout-v2"\n',
                    '    CHECKOUT_V2 = "new-checkout-v2"\n    CHECKOUT = "new-checkout"\n',
                )
            },
        )
        self.commit(
            "feat(platform): add a second staff expert (#112)",
            "2026-12-08T13:00:00+00:00",
            {
                f"{rr.CATALOG_EXPERTS}/staff2.yml": "name: Staff two\naccess_flag: staff-expert\n"
            },
        )
        self.git("update-ref", "refs/remotes/origin/dev", "HEAD")


class RepoCase(unittest.TestCase):
    repo_class = FixtureRepo

    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        cls.repo = cls.repo_class(pathlib.Path(cls._dir.name) / "repo")

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def setUp(self):
        self._out = tempfile.TemporaryDirectory()
        self.addCleanup(self._out.cleanup)
        self.facts_path = pathlib.Path(self._out.name) / "facts.json"

    def collect(self, **env):
        services = env.pop("services", None) or FakeServices()
        values = {
            "ROLLOUT_STEP": "collect",
            "ROLLOUT_MODE": "sheet",
            "ROLLOUT_FROM_TAG": "autogpt-platform-beta-v0.1.0",
            "ROLLOUT_TO": "dev",
            "ROLLOUT_FACTS_PATH": str(self.facts_path),
            "ROLLOUT_REPO": str(self.repo.root),
            **env,
        }
        code, lines = run(values, services)
        facts = (
            json.loads(self.facts_path.read_text(encoding="utf-8"))
            if self.facts_path.exists()
            else None
        )
        return code, lines, facts


class TestCollect(RepoCase):
    def test_pull_requests_are_matched_by_introduction_and_by_touch(self):
        code, lines, facts = self.collect()
        by_pr = {commit["pr"]: commit for commit in facts["commits"]}

        self.assertEqual(code, 0)
        self.assertEqual(sorted(by_pr), [101, 102, 103, 104])
        self.assertEqual(
            by_pr[101]["touched"], ["alpha-flag"]
        )  # the backend's enum name
        self.assertEqual(by_pr[103]["touched"], ["alpha-flag"])  # the frontend's name
        self.assertEqual(by_pr[102]["introduced"], ["beta-flag"])
        self.assertEqual(by_pr[104]["touched"], [])
        self.assertEqual(facts["introduced"]["beta-flag"], 102)
        self.assertEqual(facts["introduced"]["alpha-flag"], 100)
        self.assertEqual(facts["introduced"]["staff-expert"], 100)
        self.assertEqual(facts["from_date"], "2026-12-02T12:00:00Z")
        self.assertEqual(
            facts["declared"],
            [
                "alpha-flag",
                "beta-flag",
                "price-map",
                "pricing-test",
                "staff-expert",
                "step-order",
            ],
        )
        self.assertEqual(facts["config"], ["price-map", "pricing-test", "step-order"])
        self.assertEqual(
            lines,
            [
                "Collected 4 pull requests from autogpt-platform-beta-v0.1.0 to dev, and 6 declared flags."
            ],
        )

    def test_a_range_or_tag_it_does_not_know_is_refused(self):
        cases = {
            "a branch that isn't dev or master": {"ROLLOUT_TO": "main"},
            "a tag that isn't a platform tag": {"ROLLOUT_FROM_TAG": "v0.1.0"},
            "a platform tag that doesn't exist": {
                "ROLLOUT_TO": "autogpt-platform-beta-v9.9.9"
            },
            "an option smuggled in as a tag": {"ROLLOUT_FROM_TAG": "--output=x"},
            "a range that runs backwards": {
                "ROLLOUT_FROM_TAG": "autogpt-platform-beta-v0.2.0",
                "ROLLOUT_TO": "autogpt-platform-beta-v0.1.0",
            },
            "no from_tag": {"ROLLOUT_FROM_TAG": ""},
        }
        for name, env in cases.items():
            with self.subTest(name):
                self.facts_path.unlink(missing_ok=True)
                code, lines, facts = self.collect(**env)

                self.assertEqual(code, 1)
                self.assertIsNone(facts)
                self.assertTrue(lines[-1].startswith("::error::"))

    def test_the_digest_reads_the_weeks_releases(self):
        notes = (
            "## ✨ Highlights\r\n\r\n- **Faster.** Less waiting. (#101)\r\n- a plain line\r\n"
            "- **Ping @everyone `code`**: and more\r\nWork in progress:\r\n- **Later.** x\r\n"
            "\r\n---\r\n\r\n## 🧩 Also in this release\r\n- **A smaller thing.** x\r\n"
        )
        services = FakeServices(
            releases=[
                {
                    "tag_name": "autogpt-platform-beta-v0.2.0",
                    "draft": False,
                    "prerelease": False,
                    "published_at": "2026-12-09T15:00:00Z",
                    "body": notes,
                },
                {
                    "tag_name": "autogpt-platform-beta-v0.1.0",
                    "draft": False,
                    "prerelease": False,
                    "published_at": "2026-12-02T15:00:00Z",
                    "body": "",
                },
                {
                    "tag_name": "preview-seed-fixture",
                    "draft": False,
                    "prerelease": False,
                    "published_at": "2026-12-08T15:00:00Z",
                    "body": "",
                },
            ]
        )

        code, _, facts = self.collect(ROLLOUT_MODE="digest", services=services)

        self.assertEqual(code, 0)
        (release,) = facts["releases"]
        self.assertEqual(release["tag"], "autogpt-platform-beta-v0.2.0")
        # From the last published release, past the unpublished v0.1.5 tag.
        self.assertEqual([c["pr"] for c in release["commits"]], [104, 103, 102, 101])
        self.assertEqual(release["highlights"], ["Faster", "Ping @\u200beveryone code"])
        # The week ends at the schedule's 09:17, not when this run started.
        self.assertEqual(facts["window_start"], "2026-12-03T09:17:00Z")
        self.assertEqual(facts["window_end"], "2026-12-10T09:17:00Z")

    def test_a_sheet_without_from_tag_says_what_it_needs(self):
        code, lines, _ = self.collect(ROLLOUT_FROM_TAG="")

        self.assertEqual(code, 1)
        self.assertEqual(
            lines[-1],
            "::error::A sheet needs from_tag, the last release's tag, "
            "such as autogpt-platform-beta-v0.12.2.",
        )

    def test_a_range_from_a_tag_to_itself_is_empty_not_refused(self):
        code, _, facts = self.collect(
            ROLLOUT_FROM_TAG="autogpt-platform-beta-v0.2.0",
            ROLLOUT_TO="autogpt-platform-beta-v0.2.0",
        )

        self.assertEqual((code, facts["commits"]), (0, []))

    def test_the_digest_reads_every_page_of_releases_in_any_order(self):
        # GitHub doesn't promise an order: the week's release sits on page
        # two, behind an older one. The release before it, v0.1.0, starts its
        # range, not the unpublished v0.1.5 tag.
        def release(tag, published):
            return {
                "tag_name": tag,
                "draft": False,
                "prerelease": False,
                "published_at": published,
                "body": "",
            }

        services = FakeServices(
            releases=[
                release("autogpt-platform-beta-v0.1.0", "2026-12-02T15:00:00Z"),
                release("preview-seed-fixture", "2026-12-08T15:00:00Z"),
                release("autogpt-platform-beta-v0.2.0", "2026-12-09T15:00:00Z"),
                release("classic-v0.5.0", "2026-11-02T15:00:00Z"),
            ]
        )

        with mock.patch.object(rr, "RELEASE_PAGE_SIZE", 2):
            code, _, facts = self.collect(ROLLOUT_MODE="digest", services=services)
        pages = [
            url
            for _, url, _, _ in services.requests
            if url.startswith("https://api.github.com/")
        ]

        self.assertEqual(code, 0)
        (found,) = facts["releases"]
        self.assertEqual(found["tag"], "autogpt-platform-beta-v0.2.0")
        self.assertEqual([c["pr"] for c in found["commits"]], [104, 103, 102, 101])
        # It reads until a page comes back short.
        self.assertEqual(len(pages), 3)
        self.assertTrue(pages[2].endswith("?per_page=2&page=3"))

    def test_with_no_release_before_it_the_range_starts_at_the_last_tag(self):
        services = FakeServices(
            releases=[
                {
                    "tag_name": "autogpt-platform-beta-v0.2.0",
                    "draft": False,
                    "prerelease": False,
                    "published_at": "2026-12-09T15:00:00Z",
                    "body": "",
                }
            ]
        )

        code, _, facts = self.collect(ROLLOUT_MODE="digest", services=services)

        self.assertEqual(code, 0)
        (release,) = facts["releases"]
        # GitHub lists no earlier release, so the last tag, v0.1.5, starts it.
        self.assertEqual([c["pr"] for c in release["commits"]], [104, 103])

    def test_a_production_digest_reads_the_flags_on_master(self):
        # Master is still at v0.1.0, from before #102 added beta-flag.
        for environment, has_beta in (
            ("release-rollout", False),
            ("release-rollout-test", True),
        ):
            with self.subTest(environment):
                self.facts_path.unlink(missing_ok=True)

                code, _, facts = self.collect(
                    ROLLOUT_MODE="digest", ROLLOUT_ENVIRONMENT=environment
                )

                self.assertEqual(code, 0)
                self.assertEqual("beta-flag" in facts["declared"], has_beta)


class TestHighlights(unittest.TestCase):
    def test_without_highlights_it_reads_in_this_release(self):
        notes = (
            "## ⚠️ Breaking change\n- **Not this.** x\n"
            "{}## 🧩 Also in this release\n### Otto\n- **One.** x\n- plain\n### Admin\n- **Two**, x\n"
            "## 🛠️ For self-hosters and developers\n- **Nor this.** x\n"
        )

        self.assertEqual(rr.highlights(notes.format("")), ["One", "Two"])
        self.assertEqual(
            rr.highlights(notes.format("## ✨ Highlights\n- **Best.** x\n")), ["Best"]
        )
        # A section with nothing in bold is no use either.
        self.assertEqual(
            rr.highlights(notes.format("## ✨ Highlights\n- plain\n")), ["One", "Two"]
        )
        self.assertEqual(rr.highlights("## 🧩 In this release\n- **A.** x\n"), ["A"])
        self.assertEqual(rr.highlights("## 🔥 What's New?\n- **#1** - x\n"), [])

    def test_it_stops_at_work_in_progress_and_at_a_rule(self):
        for stop in (
            "Work in progress:",
            "🚧 Work in progress:",
            "### Work in progress",
            "**Work in progress**",
            "- **Work in progress:** x",
            "* **Work in progress** x",
            "---",
        ):
            with self.subTest(stop=stop):
                notes = f"## Highlights\n- **One.** x\n{stop}\n- **Two.** x\n"
                self.assertEqual(rr.highlights(notes), ["One"])

    def test_a_title_is_one_plain_line(self):
        for line, title in {
            "* **Ends with a colon:** x": "Ends with a colon",
            "  - **Nested, and `code`** x": "Nested, and code",
            "- **`GET /graphs/{graph_id}/runs/{run_id}` works.**": "GET /graphs/{graph_id}/runs/{run_id} works",
            "- **[API](https://x.example) for @you**": "[API](https://x.example) for @\u200byou",
            "- **A title that goes on and on, as few of them ever do, is cut at the end of a whole word**": "A title that goes on and on, as few of them ever do, is cut at the end of a …",
        }.items():
            with self.subTest(line=line):
                self.assertEqual(rr.highlights(f"## Highlights\n{line}\n"), [title])


class TestMatching(RepoCase):
    repo_class = MatchingRepo

    def sheet_facts(self):
        code, _, facts = self.collect(
            ROLLOUT_FROM_TAG="autogpt-platform-beta-v0.2.0", ROLLOUT_TO="dev"
        )
        self.assertEqual(code, 0)
        return facts, {commit["pr"]: commit for commit in facts["commits"]}

    def test_only_a_declaration_introduces_a_key(self):
        facts, by_pr = self.sheet_facts()

        # #109's comment quotes new-checkout, and #110's key holds it; #111
        # is the first to declare it.
        self.assertEqual(facts["introduced"]["new-checkout-v2"], 110)
        self.assertEqual(facts["introduced"]["new-checkout"], 111)
        self.assertEqual(by_pr[109]["touched"], ["new-checkout"])
        self.assertEqual(by_pr[109]["introduced"], [])
        self.assertEqual(by_pr[110]["introduced"], ["new-checkout-v2"])
        self.assertEqual(by_pr[110]["touched"], ["new-checkout-v2"])
        self.assertEqual(by_pr[111]["introduced"], ["new-checkout"])

    def test_an_unquoted_access_flag_touches_its_key(self):
        facts, by_pr = self.sheet_facts()

        self.assertEqual(by_pr[112]["touched"], ["staff-expert"])
        self.assertEqual(facts["introduced"]["staff-expert"], 100)

    def test_a_quoted_null_is_a_key_and_a_bare_null_gates_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = GitRepo(pathlib.Path(folder) / "repo")
            repo.commit(
                "experts",
                "2026-12-02T12:00:00+00:00",
                {
                    f"{rr.CATALOG_EXPERTS}/{name}.yml": f"name: {name}\naccess_flag: {value}\n"
                    for name, value in (
                        ("bare", "null"),
                        ("tilde", "~"),
                        ("quoted", '"null"'),
                        ("single", "'staff-expert'"),
                    )
                },
            )

            keys = rr._access_flags(rr.Git(repo.root), "HEAD")

        self.assertEqual(sorted(keys), ["null", "staff-expert"])

    def test_only_the_root_access_flag_gates_an_expert(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = GitRepo(pathlib.Path(folder) / "repo")
            repo.commit(
                "experts",
                "2026-12-02T12:00:00+00:00",
                {
                    f"{rr.CATALOG_EXPERTS}/nested.yml": (
                        "# An expert\nname: Nested\ntool:\n  access_flag: tool-flag\n"
                    ),
                    f"{rr.CATALOG_EXPERTS}/indented.yml": (
                        "  name: Indented\n  access_flag: indented-flag\n"
                    ),
                },
            )

            keys = rr._access_flags(rr.Git(repo.root), "HEAD")

        self.assertEqual(keys, ["indented-flag"])

    def test_a_quoted_access_flag_key_gates_and_introduces_its_flag(self):
        # YAML reads "access_flag" as the key itself, as the roster loader does.
        with tempfile.TemporaryDirectory() as folder:
            repo = GitRepo(pathlib.Path(folder) / "repo")
            repo.commit(
                "feat(platform): a gated expert (#301)",
                "2026-12-02T12:00:00+00:00",
                {
                    f"{rr.CATALOG_EXPERTS}/quoted.yml": 'name: Quoted\n"access_flag": quoted-key\n'
                },
            )
            git = rr.Git(repo.root)

            keys = rr._access_flags(git, "HEAD")
            found = rr.introduced_by(
                git, rr.Code(names={"quoted-key": []}, config=set()), "HEAD"
            )

        self.assertEqual(keys, ["quoted-key"])
        self.assertEqual(found["quoted-key"]["pr"], 301)

    def test_a_bare_null_neither_introduces_nor_touches_the_key_null(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = GitRepo(pathlib.Path(folder) / "repo")
            repo.commit(
                "feat(platform): an expert open to all (#201)",
                "2026-12-02T12:00:00+00:00",
                {f"{rr.CATALOG_EXPERTS}/open.yml": "name: Open\naccess_flag: null\n"},
            )
            repo.commit(
                "feat(platform): an expert behind a flag named null (#202)",
                "2026-12-03T12:00:00+00:00",
                {
                    f"{rr.CATALOG_EXPERTS}/quoted.yml": 'name: Quoted\naccess_flag: "null"\n'
                },
            )
            code = rr.Code(names={"null": []}, config=set())

            found = rr.introduced_by(rr.Git(repo.root), code, "HEAD")

        self.assertEqual(found["null"]["pr"], 202)
        touches = code.patterns()["null"]
        self.assertIsNone(touches.search("+access_flag: null"))
        self.assertIsNotNone(touches.search('+access_flag: "null"'))

    def sheet(self, services):
        self.sheet_facts()
        code, _ = run(
            {
                "ROLLOUT_STEP": "report",
                "ROLLOUT_ENVIRONMENT": "release-rollout",
                "ROLLOUT_FACTS_PATH": str(self.facts_path),
                **OIDC_ENV,
                "DISCORD_ROLLOUT_WEBHOOK_URL": WEBHOOK,
            },
            services,
        )
        self.assertEqual(code, 0)
        return "\n".join(services.texts)

    def test_the_sheet_names_the_prs_of_flags_it_cannot_place(self):
        text = self.sheet(
            FakeServices(
                flags=[
                    flag(
                        6,
                        "staff-expert",
                        group(100, cohort(EMPLOYEES)),
                        name="Staff experts",
                    ),
                    flag(11, "new-checkout-v2", group(100), name="Checkout v2"),
                ],
                activity=[entry("m1", 11, "2026-12-08T15:00:00Z", activity="created")],
            )
        )

        self.assertEqual(
            text.split("\n")[2:],
            [
                "**Now on for everyone:** `new-checkout-v2` (#110)",
                "**Check by hand:**",
                *(
                    f"- `{key}`: not in PostHog, so it runs on its code default{prs}"
                    for key, prs in (
                        ("alpha-flag", ""),
                        ("beta-flag", ""),
                        ("new-checkout", " (#109, #111)"),
                        ("price-map", ""),
                        ("pricing-test", ""),
                        ("step-order", ""),
                    )
                ),
                "**Internal:** `staff-expert` (#112)",
            ],
        )

    def test_a_flag_with_unreadable_targeting_keeps_its_prs(self):
        depends = {"key": "other-flag", "type": "flag", "value": True}
        text = self.sheet(
            FakeServices(
                flags=[
                    flag(6, "staff-expert", group(100, depends), name="Staff experts")
                ]
            )
        )

        self.assertIn("- `staff-expert`: it depends on another flag (#112)\n", text)

    def test_a_flag_with_variants_keeps_its_prs(self):
        variants = {"variants": [{"key": "shown"}, {"key": "hidden"}]}
        text = self.sheet(
            FakeServices(
                flags=[
                    flag(
                        6,
                        "staff-expert",
                        filters={"groups": [group(100)], "multivariate": variants},
                    )
                ]
            )
        )

        self.assertIn("- `staff-expert`: it has variants (#112)\n", text)


# --- The sheet ----------------------------------------------------------------------


def posthog_for_the_fixture():
    staff_now = flag(
        6, "staff-expert", group(100), name="Staff experts SECRT-1234: now for everyone"
    )
    return FakeServices(
        flags=[
            flag(
                1,
                "alpha-flag",
                group(100, cohort(99)),
                group(100, person("email", ["beta-tester-list"])),
                name="# Alpha cards `::warning::` @everyone, *see* #4567 [here](https://elsewhere.example/a_b)",
            ),
            flag(
                2, "beta-flag", group(100, cohort(EMPLOYEES)), name="Beta, staff only"
            ),
            flag(
                3,
                "price-map",
                filters={
                    "groups": [group(100)],
                    "payloads": {"true": '{"price": "price_SECRETVALUE"}'},
                },
            ),
            flag(4, "step-order", group(0), active=False),
            staff_now,
            flag(8, "legacy-flag", group(100), name="Retired"),
            flag(9, "gone", group(100)) | {"deleted": True},
        ],
        activity=[
            entry(
                "a1",
                6,
                "2026-12-05T09:00:00Z",
                (
                    "filters",
                    {"groups": [group(100, cohort(EMPLOYEES))]},
                    staff_now["filters"],
                ),
            ),
            entry(
                "a2",
                3,
                "2026-12-03T09:00:00Z",
                ("filters", {"groups": [group(100)]}, {"groups": [group(100)]}),
            ),
            entry("a3", 1, "2026-11-20T09:00:00Z", ("active", False, True)),
        ],
    )


HISTORY_MISSING = "**PostHog's history couldn't be read in full, so flags turned on since v0.1.0 may be missing.**"


class TestSheet(RepoCase):
    def report(self, services, **env):
        values = {
            "ROLLOUT_STEP": "report",
            "ROLLOUT_ENVIRONMENT": "release-rollout",
            "ROLLOUT_FACTS_PATH": str(self.facts_path),
            **OIDC_ENV,
            "DISCORD_ROLLOUT_WEBHOOK_URL": WEBHOOK,
            "GITHUB_REPOSITORY": "Significant-Gravitas/AutoGPT",
            "GITHUB_RUN_ID": "42",
            **env,
        }
        return run(values, services)

    def test_the_sheet_says_who_has_each_flag_and_which_prs_touch_it(self):
        _, _, facts = self.collect()
        services = posthog_for_the_fixture()
        tip = (
            rr.Git(self.repo.root)
            .run("rev-parse", "--short=10", "refs/remotes/origin/dev")
            .strip()
        )

        code, _ = self.report(services)

        self.assertEqual(code, 0)
        # The facts name the commit `to` pointed at, and the sheet shows it.
        self.assertEqual(facts["to_commit"], tip)
        self.assertEqual(
            services.texts,
            [
                f"## v0.1.0 to dev\n-# production, at {tip}\n"
                "**Now on for everyone:** `staff-expert` (#100)\n"
                "**Check by hand:**\n"
                "- `pricing-test`: not in PostHog, so it runs on its code default\n"
                "**Beta:** `alpha-flag` (#101, #103)\n"
                "**Internal:** `beta-flag` (#102)"
            ],
        )
        # Nobody is pinged or notified (flag 1 << 12), and no link brings a
        # preview (flag 1 << 2).
        self.assertEqual(services.posts[0]["username"], "Rollout sheet")
        self.assertEqual(services.posts[0]["allowed_mentions"], {"parse": []})
        self.assertEqual(services.posts[0]["flags"], 4 + 4096)

    def test_nothing_private_reaches_the_channel_or_the_log(self):
        self.collect()
        services = posthog_for_the_fixture()

        _, lines = self.report(services)
        log = "\n".join(lines)
        posted = "\n".join(services.texts)

        for value in SECRET_VALUES:
            self.assertNotIn(value, posted)
            self.assertNotIn(value, log)
        # A flag's description stays in PostHog.
        self.assertNotIn("Alpha cards", posted)
        for outside in (
            "alpha-flag",
            "Alpha cards",
            "::warning::",
            "show the alpha card",
            "@everyone",
            "`::",
        ):
            self.assertNotIn(outside, log)
        self.assertEqual(
            [line for line in lines if not line.startswith("::add-mask::")],
            ["Posted the sheet to release-rollout: 1 messages, 6 flags read."],
        )
        self.assertEqual(lines[0], f"::add-mask::{TOKEN}")

    def test_a_commit_that_isnt_one_stays_out_of_the_header(self):
        _, _, facts = self.collect()
        for value in ("dev`\n@everyone", "ABCDEF1234", None):
            with self.subTest(value=value):
                facts["to_commit"] = value
                self.facts_path.write_text(json.dumps(facts), encoding="utf-8")
                services = posthog_for_the_fixture()

                self.report(services)

                self.assertTrue(
                    services.texts[0].startswith("## v0.1.0 to dev\n-# production\n")
                )

    def test_paging_never_follows_posthogs_next_link(self):
        self.collect()
        services = posthog_for_the_fixture()

        self.report(services)
        urls = [
            url
            for _, url, _, _ in services.requests
            if not url.startswith(("https://discord.com/", OIDC_URL))
            and url != rr.POSTHOG_TOKEN_URL
        ]

        self.assertTrue(urls)
        self.assertTrue(
            all(
                url.startswith("https://eu.posthog.com/api/projects/117338/")
                for url in urls
            ),
            urls,
        )
        self.assertIn(
            "https://eu.posthog.com/api/projects/117338/feature_flags/?archived=false&limit=200&offset=3",
            urls,
        )
        self.assertIn(
            "https://eu.posthog.com/api/projects/117338/feature_flags/?archived=true&limit=200&offset=0",
            urls,
        )
        self.assertIn(
            "https://eu.posthog.com/api/projects/117338/feature_flags/activity/?limit=100&page=2",
            urls,
        )

    def test_posthog_is_read_with_a_token_traded_for_the_jobs_oidc_token(self):
        self.collect()
        services = posthog_for_the_fixture()

        code, lines = self.report(services)

        self.assertEqual(code, 0)
        # First GitHub's OIDC token, with PostHog as its audience...
        method, url, headers, _ = services.requests[0]
        self.assertEqual(method, "GET")
        self.assertEqual(url, OIDC_URL + "&audience=https%3A%2F%2Feu.posthog.com")
        self.assertEqual(headers["Authorization"], f"Bearer {OIDC_REQUEST_TOKEN}")
        # ...then one trade for a token that reads the production project.
        method, url, headers, _ = services.requests[1]
        self.assertEqual((method, url), ("POST", "https://eu.posthog.com/oauth/token/"))
        self.assertEqual(headers["Content-Type"], "application/x-www-form-urlencoded")
        self.assertEqual(
            services.trades,
            [
                {
                    "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
                    "subject_token_type": "urn:ietf:params:oauth:token-type:id_token",
                    "subject_token": services.oidc_tokens[0],
                    "resource": "https://eu.posthog.com/api/projects/117338",
                }
            ],
        )
        api = [
            headers["Authorization"]
            for _, url, headers, _ in services.requests
            if url.startswith(POSTHOG_API)
        ]
        self.assertTrue(api)
        self.assertEqual(set(api), {f"Bearer {services.access_tokens[0]}"})
        # Both tokens are masked before anything else is done with them.
        self.assertEqual(
            [line for line in lines if line.startswith("::add-mask::")],
            [
                f"::add-mask::{TOKEN}",
                f"::add-mask::{services.oidc_tokens[0]}",
                f"::add-mask::{services.access_tokens[0]}",
            ],
        )

    def test_a_token_that_runs_out_is_traded_for_a_new_one(self):
        self.collect()
        services = posthog_for_the_fixture()
        services.expire_after = 2

        code, _ = self.report(services)

        self.assertEqual(code, 0)
        self.assertIn("**Internal:** `beta-flag` (#102)", services.texts[0])
        # One trade at the start, then one for each 401 and no more: every
        # token served its two requests before the next was traded.
        api = [url for _, url, _, _ in services.requests if url.startswith(POSTHOG_API)]
        renewals = len(services.trades) - 1
        served = len(api) - renewals
        self.assertGreater(renewals, 0)
        self.assertEqual(len(services.trades), math.ceil(served / 2))
        # Each trade asked GitHub for a fresh OIDC token.
        self.assertEqual(
            [trade["subject_token"] for trade in services.trades],
            services.oidc_tokens,
        )
        self.assertEqual(len(set(services.oidc_tokens)), len(services.oidc_tokens))

    def test_a_401_for_a_fresh_token_fails_after_one_more_trade(self):
        self.collect()
        services = posthog_for_the_fixture()
        services.expire_after = 0

        code, _ = self.report(services)

        self.assertEqual(code, 1)
        self.assertEqual(len(services.trades), 2)
        self.assertEqual(
            services.texts,
            [
                "**The sheet could not be built.** PostHog's flag list: the answer "
                "was 401. Run: https://github.com/Significant-Gravitas/AutoGPT/actions/runs/42"
            ],
        )

    def test_github_is_asked_once_per_attempt_and_only_a_busy_answer_is_retried(self):
        self.collect()
        for oidc, code, sleeps, text in (
            # A server error, then a token: one wait, then on as usual.
            ([rr.Response(503, b"")], 0, [2.0], None),
            # A refusal is not worth asking again.
            (
                [rr.Response(403, b"")],
                1,
                [],
                "GitHub answered 403 to the OIDC token request.",
            ),
            # Busy three times: three requests in all, not three per attempt.
            (
                [rr.Response(503, b"")] * 3,
                1,
                [2.0, 2.0],
                "GitHub answered 503 to the OIDC token request.",
            ),
        ):
            with self.subTest(oidc=[answer.status for answer in oidc]):
                services = posthog_for_the_fixture()
                services.oidc = list(oidc)

                result, waited = self.report_with_sleeps(services)

                self.assertEqual(result, code)
                self.assertEqual(waited, sleeps)
                asked = [
                    u for _, u, _, _ in services.requests if u.startswith(OIDC_URL)
                ]
                self.assertEqual(len(asked), len(oidc) + (code == 0))
                if text:
                    self.assertIn(
                        f"could not be built.** {text} Run:", services.texts[0]
                    )

    def test_a_token_that_isnt_one_line_is_neither_masked_nor_used(self):
        self.collect()
        for where, answer, text in (
            (
                "oidc",
                {"value": "0idc." + "j" * 40 + "\nsecond line"},
                "GitHub's OIDC token answer held no usable token.",
            ),
            (
                "exchange",
                {"access_token": "phA_" + "a" * 40 + "\nsecond line"},
                "PostHog's token exchange answer held no usable token.",
            ),
        ):
            with self.subTest(where):
                services = posthog_for_the_fixture()
                setattr(
                    services, where, [rr.Response(200, json.dumps(answer).encode())]
                )

                code, lines = self.report(services)

                self.assertEqual(code, 1)
                self.assertIn(f"could not be built.** {text} Run:", services.texts[0])
                self.assertFalse(any("second line" in line for line in lines))
                self.assertEqual(
                    [
                        url
                        for _, url, _, _ in services.requests
                        if url.startswith(POSTHOG_API)
                    ],
                    [],
                )

    def test_tokens_that_keep_running_out_stop_the_read(self):
        self.collect()
        services = posthog_for_the_fixture()
        services.flags = [flag(n, f"flag-{n}", group(100)) for n in range(1, 20)]
        services.expire_after = 1

        code, _ = self.report(services)

        self.assertEqual(code, 1)
        self.assertEqual(len(services.trades), rr.MAX_TRADES)
        self.assertEqual(
            services.texts,
            [
                "**The sheet could not be built.** Stopped after trading for "
                f"{rr.MAX_TRADES} PostHog tokens in one run. "
                "Run: https://github.com/Significant-Gravitas/AutoGPT/actions/runs/42"
            ],
        )

    def test_without_the_id_token_permission_it_says_what_is_missing(self):
        self.collect()
        for missing in (
            {"ACTIONS_ID_TOKEN_REQUEST_URL": "", "ACTIONS_ID_TOKEN_REQUEST_TOKEN": ""},
            {"ACTIONS_ID_TOKEN_REQUEST_TOKEN": ""},
            # The request token is never sent over plain HTTP.
            {"ACTIONS_ID_TOKEN_REQUEST_URL": OIDC_URL.replace("https:", "http:")},
        ):
            with self.subTest(missing):
                services = posthog_for_the_fixture()

                code, _ = self.report(services, **missing)

                self.assertEqual(code, 1)
                # Only the failure's post went out: nothing to GitHub or PostHog.
                self.assertTrue(services.requests)
                self.assertTrue(
                    all(
                        url.startswith("https://discord.com/")
                        for _, url, _, _ in services.requests
                    )
                )
                self.assertEqual(
                    services.texts,
                    [
                        "**The sheet could not be built.** The job can't ask GitHub for an "
                        "OIDC token: it needs the id-token: write permission. "
                        "Run: https://github.com/Significant-Gravitas/AutoGPT/actions/runs/42"
                    ],
                )

    def test_a_job_posthog_does_not_trust_is_told_what_to_add(self):
        self.collect()
        services = posthog_for_the_fixture()
        services.exchange = [
            rr.Response(
                400,
                json.dumps(
                    {
                        "error": "invalid_grant",
                        "error_code": "workload_no_matching_policy",
                        "error_description": "No policy for claims of someone@example.com",
                    }
                ).encode(),
            )
        ]

        code, lines = self.report(services, ROLLOUT_ENVIRONMENT="release-rollout-test")

        self.assertEqual(code, 1)
        self.assertEqual(
            services.texts,
            [
                "**The sheet could not be built.** PostHog doesn't trust this job "
                "(workload_no_matching_policy): add a trusted workload to project "
                "281733 for Significant-Gravitas/AutoGPT in the release-rollout-test "
                "environment. Run: https://github.com/Significant-Gravitas/AutoGPT/actions/runs/42"
            ],
        )
        self.assertNotIn("someone@example.com", "\n".join(lines + services.texts))
        self.assertEqual(
            [url for _, url, _, _ in services.requests if url.startswith(POSTHOG_API)],
            [],
        )

    def test_a_refusal_keeps_only_a_code_of_the_expected_form(self):
        self.collect()
        for answer, expected in (
            (
                {
                    "error_code": "workload_audience_mismatch",
                    "expected": "x@example.com",
                },
                "PostHog refused the job's OIDC token (workload_audience_mismatch).",
            ),
            (
                {"error_code": "workload_<b>someone@example.com</b>"},
                "PostHog's token exchange: the answer was 400.",
            ),
            ("not even an object", "PostHog's token exchange: the answer was 400."),
        ):
            with self.subTest(expected=expected):
                services = posthog_for_the_fixture()
                services.exchange = [rr.Response(400, json.dumps(answer).encode())]

                code, lines = self.report(services)

                self.assertEqual(code, 1)
                self.assertIn(
                    f"could not be built.** {expected} Run:", services.texts[0]
                )
                self.assertNotIn("example.com", "\n".join(lines + services.texts))

    def test_a_busy_exchange_is_tried_again(self):
        self.collect()
        services = posthog_for_the_fixture()
        services.exchange = [rr.Response(503, b""), rr.Response(429, b"")]
        sleeps = []

        code, _ = run(
            {
                "ROLLOUT_STEP": "report",
                "ROLLOUT_ENVIRONMENT": "release-rollout",
                "ROLLOUT_FACTS_PATH": str(self.facts_path),
                **OIDC_ENV,
                "DISCORD_ROLLOUT_WEBHOOK_URL": WEBHOOK,
            },
            services,
            sleeps,
        )

        self.assertEqual(code, 0)
        # A 429 without Retry-After waits as long as a server error does.
        self.assertEqual(sleeps, [2.0, 2.0])
        # A fresh OIDC token for each offer, in case a refused one is spent.
        self.assertEqual(
            [trade["subject_token"] for trade in services.trades],
            services.oidc_tokens,
        )
        self.assertEqual(len(set(services.oidc_tokens)), 3)

    def report_with_sleeps(self, services):
        sleeps = []
        code, _ = run(
            {
                "ROLLOUT_STEP": "report",
                "ROLLOUT_ENVIRONMENT": "release-rollout",
                "ROLLOUT_FACTS_PATH": str(self.facts_path),
                **OIDC_ENV,
                "DISCORD_ROLLOUT_WEBHOOK_URL": WEBHOOK,
                "GITHUB_REPOSITORY": "Significant-Gravitas/AutoGPT",
                "GITHUB_RUN_ID": "42",
            },
            services,
            sleeps,
        )
        return code, sleeps

    def test_a_rate_limited_trade_waits_as_long_as_posthog_asks(self):
        self.collect()
        services = posthog_for_the_fixture()
        services.exchange = [rr.Response(429, b"", {"Retry-After": "7"})]

        code, sleeps = self.report_with_sleeps(services)

        self.assertEqual(code, 0)
        self.assertEqual(sleeps, [7.0])

    def test_rate_limits_past_a_minute_in_all_fail_instead_of_waiting(self):
        self.collect()
        for answers, waited in (
            # Longer than the whole budget: no point waiting at all.
            ([rr.Response(429, b"", {"retry-after": "120"})], []),
            # The second wait would pass the budget.
            ([rr.Response(429, b"", {"Retry-After": "40"})] * 2, [40.0]),
        ):
            with self.subTest(waited=waited):
                services = posthog_for_the_fixture()
                services.exchange = list(answers)

                code, sleeps = self.report_with_sleeps(services)

                self.assertEqual(code, 1)
                self.assertEqual(sleeps, waited)
                self.assertEqual(
                    services.texts,
                    [
                        "**The sheet could not be built.** PostHog's token exchange: "
                        "the answer was 429. "
                        "Run: https://github.com/Significant-Gravitas/AutoGPT/actions/runs/42"
                    ],
                )

    def test_the_wait_budget_is_one_for_the_run_not_one_per_token(self):
        self.collect()
        services = posthog_for_the_fixture()
        services.expire_after = 2
        busy = rr.Response(429, b"", {"Retry-After": "40"})
        # The first trade waits 40 s and goes through. Waiting 40 s more for
        # the second token would pass a minute in all, so that trade fails.
        services.exchange = [busy, None, busy]
        sleeps, lines = [], []

        rr.run(
            {
                "ROLLOUT_STEP": "report",
                "ROLLOUT_ENVIRONMENT": "release-rollout",
                "ROLLOUT_FACTS_PATH": str(self.facts_path),
                **OIDC_ENV,
                "DISCORD_ROLLOUT_WEBHOOK_URL": WEBHOOK,
            },
            transport=services,
            sleep=sleeps.append,
            now=NOW,
            out=lines.append,
        )

        self.assertEqual(sleeps, [40.0])
        self.assertEqual(len(services.trades), 3)
        # Whichever read met the 401, the refusal is what it reports.
        self.assertIn(
            "PostHog's token exchange: the answer was 429.",
            "\n".join(lines + services.texts),
        )

    def test_a_test_run_reads_the_dev_project_and_says_so(self):
        self.collect()
        services = posthog_for_the_fixture()

        self.report(services, ROLLOUT_ENVIRONMENT="release-rollout-test")

        self.assertRegex(services.texts[0], r"\n-# Dev project, at [0-9a-f]{10}\n")
        self.assertIn(
            "**Beta:** `alpha-flag` (#101, #103), `beta-flag` (#102)", services.texts[0]
        )
        self.assertEqual(
            [trade["resource"] for trade in services.trades],
            ["https://eu.posthog.com/api/projects/281733"],
        )
        self.assertTrue(
            all(
                "/projects/281733/" in url
                for _, url, _, _ in services.requests
                if url.startswith(POSTHOG_API)
            )
        )

    def test_without_the_webhook_nothing_is_read_or_posted(self):
        self.collect()
        services = posthog_for_the_fixture()

        code, lines = self.report(services, DISCORD_ROLLOUT_WEBHOOK_URL="")

        self.assertEqual(code, 0)
        # Not even GitHub is asked for an OIDC token.
        self.assertEqual(services.requests, [])
        self.assertEqual(
            lines,
            [
                "::notice::release-rollout has no DISCORD_ROLLOUT_WEBHOOK_URL secret, so nothing was read or posted."
            ],
        )

    def test_a_webhook_that_isnt_one_fails_before_any_read(self):
        self.collect()
        services = posthog_for_the_fixture()

        code, lines = self.report(
            services,
            DISCORD_ROLLOUT_WEBHOOK_URL="https://evil.example/api/webhooks/1/x",
        )

        self.assertEqual(code, 1)
        self.assertEqual(services.requests, [])
        self.assertEqual(
            lines,
            ["::error::DISCORD_ROLLOUT_WEBHOOK_URL is not a Discord webhook URL."],
        )

    def test_a_flag_list_failure_posts_one_line_and_fails(self):
        self.collect()
        services = posthog_for_the_fixture()
        # As when the trusted workload lacks the feature_flag:read scope.
        services.flag_status = 403

        code, lines = self.report(services)

        self.assertEqual(code, 1)
        self.assertEqual(
            services.texts,
            [
                "**The sheet could not be built.** PostHog's flag list: the answer was 403. "
                "Run: https://github.com/Significant-Gravitas/AutoGPT/actions/runs/42"
            ],
        )
        self.assertNotIn("secret detail", "\n".join(lines))
        # A refusal that isn't a 401 is no reason to trade again.
        self.assertEqual(len(services.trades), 1)

    def test_an_unreadable_trail_still_posts_and_says_so(self):
        self.collect()
        services = posthog_for_the_fixture()
        services.activity_status = 500
        sleeps = []

        code, lines = run(
            {
                "ROLLOUT_STEP": "report",
                "ROLLOUT_ENVIRONMENT": "release-rollout",
                "ROLLOUT_FACTS_PATH": str(self.facts_path),
                **OIDC_ENV,
                "DISCORD_ROLLOUT_WEBHOOK_URL": WEBHOOK,
            },
            services,
            sleeps,
        )

        self.assertEqual(code, 0)
        self.assertEqual(sleeps, [2.0, 2.0])
        self.assertIn(f"\n{HISTORY_MISSING}\n**Check by hand:**\n", services.texts[0])
        self.assertIn("**Internal:** `beta-flag` (#102)", services.texts[0])
        self.assertTrue(any(line.startswith("::warning::") for line in lines))

    def test_a_trail_cut_short_by_the_page_limit_says_so(self):
        self.collect()
        services = posthog_for_the_fixture()

        with mock.patch.object(rr, "MAX_ACTIVITY_PAGES", 1):
            code, _ = self.report(services)

        self.assertEqual(code, 0)
        # One page holds the two newest of three entries: enough for this flag.
        self.assertIn(
            f"\n{HISTORY_MISSING}\n**Now on for everyone:** `staff-expert` (#100)\n",
            services.texts[0],
        )

    def test_the_trail_reaches_back_to_the_range_start(self):
        # The change that turned staff-expert on sits past the first page.
        self.collect()
        services = posthog_for_the_fixture()
        services.activity = [
            entry("x1", 8, "2026-12-09T09:00:00Z", ("active", True, True)),
            entry("x2", 8, "2026-12-06T09:00:00Z", ("active", True, True)),
            *services.activity,
            entry("x3", 8, "2026-11-10T09:00:00Z", ("active", True, True)),
            entry("x4", 8, "2026-11-09T09:00:00Z", ("active", True, True)),
        ]

        code, _ = self.report(services)

        self.assertEqual(code, 0)
        self.assertIn(
            "\n**Now on for everyone:** `staff-expert` (#100)\n", services.texts[0]
        )
        # The third page goes back past the start of the range, so the fourth
        # is never asked for.
        pages = [
            url
            for _, url, _, _ in services.requests
            if "/feature_flags/activity/" in url
        ]
        self.assertEqual(len(pages), 3)

    def test_a_discord_refusal_stops_and_says_how_far_it_got(self):
        self.collect()
        services = posthog_for_the_fixture()
        services.discord = [rr.Response(403, b"no")]

        code, lines = self.report(services)

        self.assertEqual(code, 1)
        self.assertIn(
            "::error::Discord answered 403. The sheet may be partly posted: 0 of 1 messages went out.",
            lines,
        )

    def test_a_rate_limit_waits_then_posts(self):
        self.collect()
        services = posthog_for_the_fixture()
        services.discord = [rr.Response(429, b'{"retry_after": 1.5}')]
        sleeps = []

        code, _ = run(
            {
                "ROLLOUT_STEP": "report",
                "ROLLOUT_ENVIRONMENT": "release-rollout",
                "ROLLOUT_FACTS_PATH": str(self.facts_path),
                **OIDC_ENV,
                "DISCORD_ROLLOUT_WEBHOOK_URL": WEBHOOK,
            },
            services,
            sleeps,
        )

        self.assertEqual(code, 0)
        self.assertEqual(sleeps, [1.5])
        self.assertEqual(len(services.posts), 2)


class TestSheetLines(unittest.TestCase):
    def lines(self, *flags_, activity=(), **facts):
        declared = {item["key"]: definition(item) for item in flags_}
        facts = {
            "from_tag": "autogpt-platform-beta-v0.12.3",
            "from_date": "2026-12-02T12:00:00Z",
            "to": "autogpt-platform-beta-v0.12.4",
            "commits": [],
            "declared": sorted(declared),
            "config": [],
            "introduced": {},
            **facts,
        }
        return rr.sheet_lines(
            rr.Context(facts, declared, trail(*activity), "production", PROD, NOW)
        )

    def test_flags_are_grouped_by_who_has_them(self):
        self.assertEqual(
            self.lines(
                flag(1, "a-off", group(100), active=False),
                flag(2, "a-staff", group(100, cohort(EMPLOYEES))),
                flag(3, "a-beta", group(100, cohort(99))),
                flag(4, "z-beta", group(100, cohort(99))),
                flag(5, "a-few", group(5)),
                flag(6, "a-half", group(50)),
                flag(7, "b-half", group(50)),
                flag(8, "a-value", group(100), is_remote_configuration=True),
                flag(9, "a-live", group(100)),
                commits=[
                    {"pr": number, "touched": ["z-beta"], "introduced": []}
                    for number in range(120, 100, -1)
                ],
            ),
            [
                "## v0.12.3 to v0.12.4",
                "-# production",
                "**50% of users:** `a-half`, `b-half`",
                "**5% of users:** `a-few`",
                # A flag with pull requests in this release comes first.
                f"**Beta:** `z-beta` ({', '.join(f'#{n}' for n in range(101, 116))}, +5 more), `a-beta`",
                "**Internal:** `a-staff`",
                "**Off:** `a-off`",
            ],
        )

    def test_only_a_flag_turned_on_since_the_last_release_is_news(self):
        self.assertEqual(
            self.lines(
                flag(1, "just-before", group(100)),
                flag(2, "just-after", group(100)),
                flag(3, "out-of-its-experiment", group(100)),
                activity=[
                    entry("a3", 3, "2026-12-05T12:00:00Z", ("experiment_set", [3], [])),
                    entry("a2", 2, "2026-12-02T12:00:00Z", ("active", False, True)),
                    entry("a1", 1, "2026-12-02T11:59:59Z", ("active", False, True)),
                ],
            )[2],
            "**Now on for everyone:** `just-after`, `out-of-its-experiment`",
        )

    def test_a_flag_with_variants_is_listed_when_a_pull_request_touches_it(self):
        variants = {
            "groups": [group(100)],
            "multivariate": {"variants": [{"key": "shown"}, {"key": "hidden"}]},
        }
        payload = {
            "groups": [group(100)],
            "multivariate": None,
            "payloads": {"true": "1"},
        }
        settings = ["a-payload", "a-step-order", "an-unread-setting"]
        self.assertEqual(
            self.lines(
                flag(1, "a-judge", filters=variants),
                flag(2, "an-experiment", filters=variants, active=False),
                flag(3, "an-untouched-judge", filters=variants),
                # A setting isn't a feature that someone has or hasn't.
                flag(4, "a-payload", filters=payload),
                flag(5, "a-step-order", group(100)),
                flag(6, "an-unread-setting") | {"filters": None},
                config=["an-experiment", "a-step-order", "an-unread-setting"],
                commits=[
                    {"pr": 8, "touched": ["a-judge"], "introduced": ["an-experiment"]},
                    {"pr": 7, "touched": ["a-judge", *settings], "introduced": []},
                ],
            )[2:],
            [
                "**Check by hand:**",
                "- `a-judge`: it has variants (#7, #8)",
                "- `an-experiment`: it has variants (#8)",
            ],
        )

    def test_with_nothing_held_back_it_says_so(self):
        self.assertEqual(
            self.lines(flag(1, "a-live", group(100)))[2:],
            ["Every feature flag is on for everyone."],
        )


# --- The digest ---------------------------------------------------------------------


def digest_facts(releases):
    return {
        "version": 1,
        "mode": "digest",
        "window_start": "2026-12-03T10:00:00Z",
        "window_end": "2026-12-10T10:00:00Z",
        "releases": releases,
        "declared": [
            "alpha-flag",
            "beta-flag",
            "price-map",
            "staff-expert",
            "edit-flag",
            "renamed-flag",
            "missing-flag",
        ],
        "config": ["price-map"],
        "introduced": {"staff-expert": 100, "beta-flag": 102},
    }


class TestDigest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.facts_path = pathlib.Path(self._dir.name) / "facts.json"

    def report(self, facts, services):
        self.facts_path.write_text(json.dumps(facts), encoding="utf-8")
        return run(
            {
                "ROLLOUT_STEP": "report",
                "ROLLOUT_ENVIRONMENT": "release-rollout",
                "ROLLOUT_FACTS_PATH": str(self.facts_path),
                **OIDC_ENV,
                "DISCORD_ROLLOUT_WEBHOOK_URL": WEBHOOK,
            },
            services,
        )

    def test_a_week_with_a_release_and_three_changes(self):
        staff = flag(6, "staff-expert", group(100), name="Staff experts")
        beta = flag(2, "beta-flag", group(100, cohort(99)), name="Beta cards")
        alpha = flag(1, "alpha-flag", group(100), active=False, name="Alpha cards")
        edit = flag(
            5,
            "edit-flag",
            group(20, person("email", ["beta-tester-list"])),
            group(20),
            name="Edited",
        )
        services = FakeServices(
            flags=[
                staff,
                beta,
                alpha,
                edit,
                flag(
                    3,
                    "price-map",
                    filters={"groups": [group(100)], "payloads": {"true": "1"}},
                ),
                flag(10, "renamed-flag", group(100), name="Renamed"),
            ],
            activity=[
                entry(
                    "d6", 10, "2026-12-08T09:00:00Z", ("name", "Old name", "Renamed")
                ),
                entry(
                    "d1",
                    6,
                    "2026-12-05T09:00:00Z",
                    (
                        "filters",
                        {"groups": [group(100, cohort(EMPLOYEES))]},
                        staff["filters"],
                    ),
                ),
                entry(
                    "d2",
                    2,
                    "2026-12-07T09:00:00Z",
                    (
                        "filters",
                        {"groups": [group(100, cohort(EMPLOYEES))]},
                        beta["filters"],
                    ),
                ),
                entry("d3", 1, "2026-12-04T09:00:00Z", ("active", True, False)),
                entry(
                    "d4",
                    5,
                    "2026-12-06T09:00:00Z",
                    ("filters", {"groups": [group(20)]}, edit["filters"]),
                ),
                entry(
                    "d5",
                    3,
                    "2026-12-06T10:00:00Z",
                    ("filters", {"groups": [group(100)]}, {"groups": [group(100)]}),
                ),
                entry("d0", 2, "2026-11-01T09:00:00Z", ("active", False, True)),
            ],
        )
        release = {
            "tag": "autogpt-platform-beta-v0.12.3",
            "published_at": "2026-12-09T15:00:00Z",
            "highlights": ["Faster"],
            "commits": [
                {"pr": 101, "title": "x", "touched": ["beta-flag"], "introduced": []},
                {"pr": 102, "title": "y", "touched": [], "introduced": []},
            ],
        }

        code, _ = self.report(digest_facts([release]), services)
        text = "\n".join(services.texts)

        self.assertEqual(code, 0)
        self.assertEqual(
            text,
            "## Shipped 3 Dec to 10 Dec\n"
            "[v0.12.3](https://github.com/Significant-Gravitas/AutoGPT/releases/tag/autogpt-platform-beta-v0.12.3), 2 PRs\n"
            "- Faster\n"
            "**Flag changes:**\n"
            "- `alpha-flag`: everyone → **off**\n"
            "- `beta-flag`: internal → **beta**\n"
            "- `staff-expert`: internal → **everyone**\n"
            "**Not on for everyone yet:** `beta-flag` (beta)",
        )
        # As the sheet, but under a name of its own.
        self.assertEqual(services.posts[0]["username"], "Weekly digest")
        self.assertEqual(services.posts[0]["allowed_mentions"], {"parse": []})
        self.assertEqual(services.posts[0]["flags"], 4 + 4096)

    def test_a_busy_week_shows_each_releases_first_title_before_any_second(self):
        releases = [
            {
                "tag": f"autogpt-platform-beta-v0.12.{number}",
                "published_at": f"2026-12-0{number}T15:00:00Z",
                "highlights": titles,
                "commits": [
                    {"pr": pr, "touched": [], "introduced": []} for pr in (number, 100)
                ],
            }
            for number, titles in (
                (4, ["A1", "A2", "A3"]),
                (5, []),
                (6, ["[C_1](https://x)", "C2"]),
            )
        ]

        services = FakeServices()

        with mock.patch.object(rr, "MAX_TITLES", 4):
            code, _ = self.report(digest_facts(releases), services)

        self.assertEqual(code, 0)
        self.assertEqual(
            services.texts[0].split("\n")[:7],
            [
                "## Shipped 3 Dec to 10 Dec",
                # #100 is in all three and counts once.
                "[3 releases](https://github.com/Significant-Gravitas/AutoGPT/releases), 4 PRs",
                # Written outside, so it is made plain text where it is posted.
                "- \\[C\\_1\\](https:\u200b//x)",
                "- A1",
                "- C2",
                "- A2",
                "- and 1 more",
            ],
        )

    def test_round_trips_repeats_creations_and_changes_mid_read(self):
        wider = {"groups": [group(100), group(50, person("plan", "pro"))]}
        services = FakeServices(
            flags=[
                flag(1, "alpha-flag", filters=BETA, name="Alpha cards"),
                flag(2, "beta-flag", group(100), active=False, name="Beta cards"),
                flag(5, "edit-flag", filters=wider, name="Edited"),
                flag(6, "staff-expert", group(100), name="Staff experts"),
                flag(10, "renamed-flag", group(100), name="Renamed"),
                flag(11, "late-flag", group(100), name="Late"),
                flag(12, "quiet-flag", group(100), active=False, name="Quiet"),
                flag(13, "flip-flag", group(100), active=False, name="Flip"),
                flag(14, "value-flag", filters={**EVERYONE, "payloads": {"true": "1"}}),
                flag(15, "hidden-flag", filters=BETA, evaluation_runtime="client"),
            ],
            activity=[
                entry("r9", 10, "2026-12-10T10:00:30Z", ("active", False, True)),
                entry("r11", 12, "2026-12-08T11:00:00Z", activity="created"),
                entry("r12", 13, "2026-12-09T08:00:00Z", ("active", True, False)),
                entry("r13", 13, "2026-12-07T08:00:00Z", activity="created"),
                # After collect closed the window, before the report read.
                entry("r10", 11, "2026-12-10T09:59:30Z", activity="created"),
                entry("r1", 1, "2026-12-09T09:00:00Z", ("filters", EVERYONE, BETA)),
                entry("r2", 1, "2026-12-08T09:00:00Z", ("filters", BETA, EVERYONE)),
                entry("r3", 2, "2026-12-07T09:00:00Z", ("active", True, False)),
                entry("r4", 2, "2026-12-06T09:00:00Z", ("active", False, True)),
                entry("r6", 5, "2026-12-06T09:00:00Z", ("filters", EVERYONE, wider)),
                entry("r5", 2, "2026-12-05T09:00:00Z", ("active", True, False)),
                entry("r8", 6, "2026-12-05T09:00:00Z", activity="created"),
                entry("r7", 5, "2026-12-04T09:00:00Z", ("active", False, True)),
                # Given a value, it is config from then on: nobody gains or
                # loses a feature.
                entry("r14", 14, "2026-12-04T08:00:00Z", ("filters", EVERYONE, None)),
                entry(
                    "r15",
                    15,
                    "2026-12-04T07:00:00Z",
                    ("evaluation_runtime", "all", "client"),
                ),
            ],
        )

        facts = digest_facts([])
        facts["window_end"] = "2026-12-10T09:59:00Z"
        facts["declared"] += ["late-flag", "quiet-flag", "flip-flag"]
        facts["declared"] += ["value-flag", "hidden-flag"]

        code, _ = self.report(facts, services)
        text = "\n".join(services.texts)

        self.assertEqual(code, 0)
        self.assertEqual(
            text,
            "## Shipped 3 Dec to 10 Dec\n"
            "No releases.\n"
            "**Flag changes:**\n"
            "- `alpha-flag`: beta → everyone → **beta**\n"
            "- `beta-flag`: everyone → off → everyone → **off**\n"
            "- `staff-expert`: new → **everyone**\n"
            "- `edit-flag`: off → **everyone**\n"
            "- `quiet-flag`: new → **off**\n"
            "- `flip-flag`: new → everyone → **off**\n"
            "- `hidden-flag`: beta → **unknown**\n"
            "- can't tell: `renamed-flag`",
        )

    def test_deletions_and_changes_after_the_week_ended(self):
        services = FakeServices(
            flags=[
                flag(1, "alpha-flag", group(100), name="Alpha cards"),
                flag(2, "beta-flag", group(100), name="Beta cards"),
                flag(6, "staff-expert", group(100), name="Staff experts"),
            ],
            # Newest first, as PostHog lists them.
            activity=[
                # Edited while the report read PostHog: its week can't be told.
                entry("w6", 2, "2026-12-10T10:00:30Z", ("active", False, True)),
                # Created after the week ended: it ran on its code default then.
                entry("w7", 6, "2026-12-10T09:59:40Z", activity="created"),
                # Deleted after the week ended: it still existed at its end,
                # with an audience no entry holds.
                entry(
                    "w5",
                    43,
                    "2026-12-10T09:59:30Z",
                    activity="deleted",
                    name="renamed-flag",
                ),
                # Opened after collect closed the week, before the report read.
                entry("w1", 1, "2026-12-10T09:59:30Z", ("filters", BETA, EVERYONE)),
                # Two ways PostHog records a deletion; each names the key.
                entry(
                    "w2",
                    40,
                    "2026-12-08T09:00:00Z",
                    activity="deleted",
                    name="missing-flag",
                ),
                entry(
                    "w3",
                    41,
                    "2026-12-06T09:00:00Z",
                    ("deleted", False, True),
                    name="price-map",
                ),
                # Deleted before the week: not this week's news.
                entry(
                    "w4",
                    42,
                    "2026-11-20T09:00:00Z",
                    activity="deleted",
                    name="edit-flag",
                ),
            ],
        )
        release = {
            "tag": "autogpt-platform-beta-v0.12.3",
            "published_at": "2026-12-09T15:00:00Z",
            "highlights": [],
            "commits": [
                {"pr": 101, "title": "x", "touched": ["alpha-flag"], "introduced": []},
                {
                    "pr": 102,
                    "title": "y",
                    "touched": ["renamed-flag"],
                    "introduced": [],
                },
                {
                    "pr": 103,
                    "title": "z",
                    "touched": ["missing-flag"],
                    "introduced": [],
                },
                {"pr": 104, "title": "w", "touched": ["beta-flag"], "introduced": []},
                {
                    "pr": 105,
                    "title": "v",
                    "touched": ["staff-expert"],
                    "introduced": [],
                },
            ],
        }
        facts = digest_facts([release])
        facts["window_end"] = "2026-12-10T09:59:00Z"

        code, _ = self.report(facts, services)
        text = "\n".join(services.texts)

        self.assertEqual(code, 0)
        # Who has each flag is told as of now: alpha-flag and staff-expert are
        # on for everyone by the time this is read, and beta-flag may not be.
        self.assertEqual(
            text.split("\n")[2:],
            [
                "**Flag changes:**",
                "- `price-map`: deleted from PostHog",
                "- `missing-flag`: deleted from PostHog",
                "- can't tell: `beta-flag`, `renamed-flag`",
                "**Not on for everyone yet:** `beta-flag` (unknown), "
                "`renamed-flag` (not in PostHog), `missing-flag` (not in PostHog)",
            ],
        )

    def test_without_the_whole_trail_no_flag_change_is_shown(self):
        # Some of it could start the week from the wrong audience, and none of
        # it would make every week look quiet.
        release = {
            "tag": "autogpt-platform-beta-v0.12.3",
            "published_at": "2026-12-09T15:00:00Z",
            "highlights": [],
            "commits": [{"pr": 101, "touched": ["alpha-flag"], "introduced": []}],
        }
        for pages, status in ((1, 200), (40, 500)):
            with self.subTest(pages=pages, status=status):
                services = FakeServices(
                    flags=[flag(1, "alpha-flag", filters=BETA)],
                    activity=[
                        entry(
                            "p1", 1, "2026-12-09T09:00:00Z", ("filters", EVERYONE, BETA)
                        ),
                        entry(
                            "p2", 1, "2026-12-08T09:00:00Z", ("filters", BETA, EVERYONE)
                        ),
                        entry("p3", 1, "2026-12-05T09:00:00Z", ("active", False, True)),
                    ],
                    activity_status=status,
                )

                with mock.patch.object(rr, "MAX_ACTIVITY_PAGES", pages):
                    code, _ = self.report(digest_facts([release]), services)

                self.assertEqual(code, 0)
                self.assertEqual(
                    services.texts[0].split("\n")[1:],
                    [
                        "[v0.12.3](https://github.com/Significant-Gravitas/AutoGPT/releases/tag/autogpt-platform-beta-v0.12.3), 1 PR",
                        "**Flag changes:** couldn't be read",
                        "**Not on for everyone yet:** `alpha-flag` (beta)",
                    ],
                )

    def test_an_empty_week(self):
        services = FakeServices(flags=[flag(1, "alpha-flag", group(100))])

        code, _ = self.report(digest_facts([]), services)

        self.assertEqual(code, 0)
        self.assertEqual(
            services.texts,
            ["## Shipped 3 Dec to 10 Dec\nNo releases.\n**Flag changes:** none"],
        )


# --- Discord messages ---------------------------------------------------------------


class TestMessages(unittest.TestCase):
    def bodies(self, posts):
        """Each message without its number, which is checked here, as is the cap."""
        for number, post in enumerate(posts, 1):
            self.assertLessEqual(len(post.encode("utf-16-le")) // 2, 2000)
            self.assertTrue(post.endswith(f"\n-# {number} of {len(posts)}"))
        return [post.rsplit("\n", 1)[0] for post in posts]

    def test_a_text_that_fits_is_one_message(self):
        lines = ["a" * 1200, "b" * (rr.MESSAGE_BUDGET - 1201)]

        self.assertEqual(rr.messages(lines), ["\n".join(lines)])
        lines[1] += "b"
        self.assertEqual(self.bodies(rr.messages(lines)), lines)

    def test_a_longer_one_is_cut_at_line_ends(self):
        lines = [f"- flag-{n} {'é' * (n % 90)} 😀 {'x' * (n % 7)}" for n in range(200)]

        posts = rr.messages(lines)

        self.assertGreater(len(posts), 1)
        self.assertEqual("\n".join(self.bodies(posts)), "\n".join(lines))

    def test_a_list_over_the_cap_goes_on_under_its_label(self):
        keys = [f"`some-long-flag-name-{n}`" for n in range(150)]

        posts = rr.messages(["## v0.1.0 to dev", f"**Off:** {', '.join(keys)}"])
        title, *lists = "\n".join(self.bodies(posts)).split("\n")

        self.assertGreater(len(posts), 1)
        self.assertEqual(title, "## v0.1.0 to dev")
        for line in lists:
            self.assertTrue(line.startswith("**Off:** `"), line[:40])
        # No key is cut, and none is missing.
        self.assertEqual(re.findall(r"`[^`]+`", "\n".join(lists)), keys)
        # Every character may count as two.
        self.assertEqual(
            "".join(self.bodies(rr.messages(["😀" * 3000]))).replace("\n", ""),
            "😀" * 3000,
        )

    def test_outside_text_is_made_inert(self):
        self.assertEqual(
            rr.clean("a`b` @here <@&1> ‮x\u0007"), "ab @\u200bhere @\u200b&1 x"
        )
        for text, shown in {
            "**bold** _it_ ~~no~~ ||hidden||": "\\*\\*bold\\*\\* \\_it\\_ \\~\\~no\\~\\~ \\|\\|hidden\\|\\|",
            "[our site](https://x.example)": "\\[our site\\](https:\u200b//x.example)",
            "a\\[b](https://x.example)": "a\\\\\\[b\\](https:\u200b//x.example)",
            # Discord links a bare address as well, unless something parts it.
            "see http://x.example/a_b": "see http:\u200b//x.example/a\\_b",
            "# not a heading": "\\# not a heading",
            "1. not a list": "1\\. not a list",
            "2.5 times, 3. no": "2.5 times, 3. no",
            "- not a list": "\\- not a list",
            "-# not small print": "\\-# not small print",
            "a \\ b": "a \\\\ b",
            "plain, see #12 - fine": "plain, see #12 - fine",
        }.items():
            with self.subTest(text=text):
                self.assertEqual(rr.inert(text), shown)


# --- The workflow -------------------------------------------------------------------


def load_workflow() -> dict:
    document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    document["on"] = document.pop(True, document.get("on"))
    return document


ENVIRONMENT_EXPRESSION = "${{ (github.event_name == 'schedule' || inputs.target == 'production') && 'release-rollout' || 'release-rollout-test' }}"


def script_step(job: dict, step: str) -> dict:
    return next(
        each for each in job["steps"] if each.get("env", {}).get("ROLLOUT_STEP") == step
    )


class TestWorkflow(unittest.TestCase):
    def test_triggers_and_master_only(self):
        workflow = load_workflow()
        jobs = workflow["jobs"]

        self.assertEqual(set(workflow["on"]), {"schedule", "workflow_dispatch"})
        self.assertEqual(workflow["on"]["schedule"], [{"cron": "17 9 * * 4"}])
        self.assertEqual(workflow["permissions"], {})
        self.assertEqual(set(jobs), {"collect", "report"})
        self.assertEqual(jobs["report"]["needs"], "collect")
        for job in jobs.values():
            self.assertIn("github.ref == 'refs/heads/master'", job["if"])
            self.assertIn(
                "github.repository == 'Significant-Gravitas/AutoGPT'", job["if"]
            )
            # Both run on master's head; a failure must not hold a pull
            # request opened from that commit.
            self.assertTrue(check_actions_status.is_advisory({"name": job["name"]}))
        self.assertEqual(jobs["report"]["environment"], ENVIRONMENT_EXPRESSION)
        self.assertEqual(
            jobs["report"]["name"], "Build and send the rollout sheet or digest"
        )

    def test_only_the_report_job_can_get_a_posthog_token_or_the_webhook(self):
        jobs = load_workflow()["jobs"]
        collect, report = jobs["collect"], jobs["report"]

        # The job that reads git history holds a read-only GitHub token only:
        # no environment, no secret, and no OIDC token to trade.
        self.assertEqual(collect["permissions"], {"contents": "read"})
        self.assertNotIn("environment", collect)
        self.assertNotIn("secrets.", json.dumps(collect))
        # The report job is in the environment PostHog trusts, and keeps no
        # PostHog key: only the Discord webhook is a secret.
        self.assertEqual(
            report["permissions"], {"contents": "read", "id-token": "write"}
        )
        step = script_step(report, "report")
        self.assertEqual(
            {name: value for name, value in step["env"].items() if "secrets." in value},
            {
                "DISCORD_ROLLOUT_WEBHOOK_URL": "${{ secrets.DISCORD_ROLLOUT_WEBHOOK_URL }}"
            },
        )
        self.assertNotIn("POSTHOG", json.dumps(jobs))
        self.assertNotIn("GH_TOKEN", step["env"])
        # Each job reads the environment's name from its own env, set with the
        # very expression that picks the report job's environment.
        for job in (collect, report):
            self.assertEqual(
                job["env"], {"ROLLOUT_ENVIRONMENT": ENVIRONMENT_EXPRESSION}
            )
        for job, name in ((collect, "collect"), (report, "report")):
            step = script_step(job, name)
            self.assertNotIn("ROLLOUT_ENVIRONMENT", step["env"])
            self.assertEqual(
                step["run"], "python3 -I .github/workflows/scripts/release_rollout.py"
            )

    def test_the_facts_go_from_one_job_to_the_other_and_nowhere_else(self):
        jobs = load_workflow()["jobs"]
        collect, report = jobs["collect"]["steps"], jobs["report"]["steps"]

        checkout = collect[0]
        self.assertRegex(checkout["uses"], r"^actions/checkout@[0-9a-f]{40}$")
        self.assertIs(checkout["with"]["persist-credentials"], False)
        self.assertEqual(checkout["with"]["fetch-depth"], 0)
        # The report job checks out the script and nothing else: it runs no git.
        checkout = report[0]
        self.assertRegex(checkout["uses"], r"^actions/checkout@[0-9a-f]{40}$")
        self.assertIs(checkout["with"]["persist-credentials"], False)
        self.assertEqual(
            checkout["with"]["sparse-checkout"],
            ".github/workflows/scripts/release_rollout.py",
        )
        self.assertIs(checkout["with"]["sparse-checkout-cone-mode"], False)
        upload = next(s for s in collect if "upload-artifact@" in s.get("uses", ""))
        download = next(s for s in report if "download-artifact@" in s.get("uses", ""))
        self.assertRegex(upload["uses"], r"^actions/upload-artifact@[0-9a-f]{40}$")
        self.assertRegex(download["uses"], r"^actions/download-artifact@[0-9a-f]{40}$")
        self.assertEqual(upload["with"]["name"], download["with"]["name"])
        # A week: re-running only a failed report can still read them.
        self.assertEqual(upload["with"]["retention-days"], 7)
        # Re-running every job uploads them again into the same run, which
        # fails unless the new set replaces the old one.
        self.assertIs(upload["with"]["overwrite"], True)
        written = script_step(jobs["collect"], "collect")["env"]["ROLLOUT_FACTS_PATH"]
        read = script_step(jobs["report"], "report")["env"]["ROLLOUT_FACTS_PATH"]
        self.assertEqual(upload["with"]["path"], written)
        self.assertEqual(f"{download['with']['path']}/facts.json", read)
        self.assertEqual(written, read)

    def test_runs_that_post_to_one_channel_wait_in_one_queue(self):
        workflow = load_workflow()

        # A scheduled digest and a production sheet share #eng-general. The
        # whole run waits, so the facts are collected once its turn comes.
        self.assertEqual(
            workflow["concurrency"],
            {
                "group": "release-rollout-${{ (github.event_name == 'schedule' || inputs.target == 'production') && 'production' || 'test' }}",
                "cancel-in-progress": False,
                "queue": "max",
            },
        )
        # A job-level group of the same name would wait on its own run.
        for job in workflow["jobs"].values():
            self.assertNotIn("concurrency", job)

    def test_the_week_ends_at_the_schedules_own_time(self):
        minute, hour, _, _, weekday = load_workflow()["on"]["schedule"][0][
            "cron"
        ].split()

        # Cron counts Sunday as 0, Python counts Monday as 0.
        self.assertEqual(
            (int(weekday), int(hour), int(minute)),
            ((rr.DIGEST_CUTOFF[0] + 1) % 7, rr.DIGEST_CUTOFF[1], rr.DIGEST_CUTOFF[2]),
        )

    def test_the_schedule_builds_the_digest_and_a_dispatch_what_it_asks(self):
        # A schedule has no inputs, so a mode taken from them would build a
        # sheet with no range and fail every week.
        workflow = load_workflow()
        jobs = workflow["jobs"]
        collect = script_step(jobs["collect"], "collect")
        inputs = workflow["on"]["workflow_dispatch"]["inputs"]

        self.assertEqual(
            collect["env"]["ROLLOUT_MODE"],
            "${{ github.event_name == 'schedule' && 'digest' || inputs.mode }}",
        )
        # Collect picks the branch whose flags it reads by the same target.
        self.assertEqual(
            jobs["collect"]["env"]["ROLLOUT_ENVIRONMENT"],
            jobs["report"]["environment"],
        )
        self.assertEqual(inputs["mode"]["options"], ["sheet", "digest"])
        self.assertEqual(inputs["mode"]["default"], "sheet")
        self.assertEqual(inputs["target"]["default"], "test")


# --- The CI flag check (feature_flag_check.py) reads the same flags ---------------------


def load_the_check():
    spec = importlib.util.spec_from_file_location(
        "feature_flag_check", SCRIPTS / "feature_flag_check.py"
    )
    check = importlib.util.module_from_spec(spec)
    # Registered only while it loads: no module outlives the test.
    with mock.patch.dict(sys.modules, {spec.name: check}):
        spec.loader.exec_module(check)
    return check


class TestSameWorkloadIdentityAsTheCheck(unittest.TestCase):
    def test_both_scripts_trade_tokens_the_same_way(self):
        # Each script stands alone for its sparse checkout, so each keeps its
        # own copy; they must not drift apart.
        check = load_the_check()

        for name in (
            "POSTHOG_HOST",
            "POSTHOG_TOKEN_URL",
            "TOKEN_EXCHANGE",
            "ID_TOKEN",
            "NOT_TRUSTED",
        ):
            with self.subTest(name):
                self.assertEqual(getattr(rr, name), getattr(check, name))
        for name in ("WORKLOAD_ERROR_RE", "TOKEN_RE"):
            with self.subTest(name):
                self.assertEqual(
                    getattr(rr, name).pattern, getattr(check, name).pattern
                )


class TestSameFlagsAsTheCheck(unittest.TestCase):
    def test_both_readers_find_the_same_keys(self):
        check = load_the_check()

        # Both read one commit's files, so neither an edit not yet committed
        # nor a commit made meanwhile can set them apart: the rollout reader
        # reads git, the check reads a folder.
        commit = rr.Git(REPO).run("rev-parse", "--verify", "HEAD^{commit}").strip()
        archive = subprocess.run(
            [
                "git",
                "-C",
                str(REPO),
                "archive",
                "--format=tar",
                commit,
                "--",
                rr.FLAG_FILE,
                rr.FRONTEND_FILE,
                rr.EXPERIMENT_FILE,
                rr.CATALOG_EXPERTS,
            ],
            capture_output=True,
            check=True,
        ).stdout
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                for member in tar.getmembers():
                    if member.isfile():
                        target = root / member.name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(tar.extractfile(member).read())
            theirs = {declared.key for declared in check.declared_flags(root).flags}
        ours = set(rr.read_code(rr.Git(REPO), commit).names)

        self.assertTrue(ours)
        self.assertEqual(ours, theirs)


if __name__ == "__main__":
    unittest.main()
