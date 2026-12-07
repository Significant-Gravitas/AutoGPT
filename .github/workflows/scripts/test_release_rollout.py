"""Tests for release_rollout.py and platform-release-rollout.yml.

PostHog, GitHub and Discord are faked at the transport, and git runs against a
small repository made in a temporary directory, so nothing here touches the
network. Every name and email below is invented.
"""

import datetime
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

import yaml

import check_actions_status
import release_rollout as rr

SCRIPTS = pathlib.Path(__file__).resolve().parent
REPO = SCRIPTS.parents[2]
WORKFLOW = SCRIPTS.parent / "platform-release-rollout.yml"
NOW = datetime.datetime(2026, 12, 10, 10, 0, tzinfo=datetime.timezone.utc)
KEY = "phx_" + "r" * 40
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


def entry(entry_id, flag_id, when, *changes, activity="updated"):
    return {
        "id": entry_id,
        "item_id": str(flag_id),
        "activity": activity,
        "created_at": when,
        "user": {"email": "someone@example.com", "first_name": "Some"},
        "detail": {
            "changes": [{"field": f, "before": b, "after": a} for f, b, a in changes]
        },
    }


def definition(raw):
    return rr._flag_def(raw)


def audience(raw, config=(), cohorts=PROD):
    item = definition(raw)
    return rr.classify(item.key, item.state, set(config), cohorts)


class FakeServices:
    """PostHog, GitHub and Discord in one transport, recording each request."""

    def __init__(
        self,
        flags=(),
        activity=(),
        releases=(),
        flag_status=200,
        activity_status=200,
        discord=(),
    ):
        self.flags = list(flags)
        self.activity = list(activity)
        self.releases = list(releases)
        self.flag_status = flag_status
        self.activity_status = activity_status
        self.discord = list(discord)
        self.requests: list[tuple[str, str, dict, bytes | None]] = []
        self.posts: list[dict] = []

    def __call__(self, method, url, headers, body):
        self.requests.append((method, url, dict(headers), body))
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
            offset = int(re.search(r"offset=(\d+)", url).group(1))
            chunk = self.flags[offset : offset + 3]
            more = offset + 3 < len(self.flags)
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
            return rr.Response(200, json.dumps(self.releases).encode())
        raise AssertionError(f"unexpected request to {url}")

    @property
    def texts(self) -> list[str]:
        return [post["content"] for post in self.posts]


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


def trail(*entries, reaches=NOW - rr.SHEET_HORIZON, read=True):
    return rr.Trail([rr._entry(item) for item in entries], reaches, read=read)


class TestSinceWhen(unittest.TestCase):
    def test_the_change_that_moved_it_dates_it(self):
        raw = flag(7, "k", group(100))
        history = rr.history(
            definition(raw),
            trail(
                entry(
                    "e1",
                    7,
                    "2026-12-05T09:00:00Z",
                    (
                        "filters",
                        {"groups": [group(100, cohort(EMPLOYEES))]},
                        raw["filters"],
                    ),
                )
            ),
            set(),
            PROD,
        )

        self.assertEqual(history.since, "since 2026-12-05")
        self.assertEqual(history.before.kind, "employees")

    def test_a_trail_without_the_change_says_since_before(self):
        history = rr.history(definition(flag(7, "k", group(100))), trail(), set(), PROD)

        self.assertEqual(history.since, "since before 2026-08-12")

    def test_a_flag_that_flipped_twice_shows_the_newest_change(self):
        raw = flag(7, "k", group(100, cohort(99)))
        history = rr.history(
            definition(raw),
            trail(
                entry(
                    "e2",
                    7,
                    "2026-12-07T10:00:00Z",
                    ("filters", {"groups": [group(100)]}, raw["filters"]),
                ),
                entry(
                    "e1",
                    7,
                    "2026-12-01T10:00:00Z",
                    ("filters", raw["filters"], {"groups": [group(100)]}),
                ),
            ),
            set(),
            PROD,
        )

        self.assertEqual(history.since, "since 2026-12-07")
        self.assertEqual(history.before.kind, "everyone")

    def test_creation_is_never_the_day_it_went_live(self):
        history = rr.history(
            definition(flag(7, "k", group(100))),
            trail(entry("e1", 7, "2026-12-03T10:00:00Z", activity="created")),
            set(),
            PROD,
        )

        self.assertEqual(history.since, "since before 2026-12-03")

    def test_a_description_edit_is_not_a_change(self):
        history = rr.history(
            definition(flag(7, "k", group(100))),
            trail(entry("e1", 7, "2026-12-08T10:00:00Z", ("name", "old", "new"))),
            set(),
            PROD,
        )

        self.assertEqual(history.since, "since before 2026-08-12")

    def test_an_unread_trail_says_unknown(self):
        history = rr.history(
            definition(flag(7, "k", group(100))),
            rr.Trail([], None, read=False),
            set(),
            PROD,
        )

        self.assertEqual(history.since, "since unknown")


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


class FixtureRepo:
    """A repository shaped like the platform's, with one tag and a few PRs."""

    def __init__(self, root: pathlib.Path):
        self.root = root
        root.mkdir(parents=True)
        self.git("init", "-q", "-b", "main")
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


class RepoCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        cls.repo = FixtureRepo(pathlib.Path(cls._dir.name) / "repo")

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
        }
        for name, env in cases.items():
            with self.subTest(name):
                self.facts_path.unlink(missing_ok=True)
                code, lines, facts = self.collect(**env)

                self.assertEqual(code, 1)
                self.assertIsNone(facts)
                self.assertTrue(lines[-1].startswith("::error::"))

    def test_the_digest_reads_the_weeks_releases(self):
        notes = "## ✨ Highlights\n\n- **Faster.** Less waiting. (#101)\n- ping @everyone `code`\n\n---\n\n## Other\n- x\n"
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
        self.assertEqual([c["pr"] for c in release["commits"]], [104, 103, 102, 101])
        self.assertEqual(
            release["highlights"],
            ["- **Faster.** Less waiting. (#101)", "- ping (at)everyone code"],
        )
        self.assertEqual(facts["window_start"], "2026-12-03T10:00:00Z")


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
                name="Alpha cards `::warning::` @everyone, see #4567",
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


class TestSheet(RepoCase):
    def report(self, services, **env):
        values = {
            "ROLLOUT_STEP": "report",
            "ROLLOUT_ENVIRONMENT": "release-rollout",
            "ROLLOUT_FACTS_PATH": str(self.facts_path),
            "POSTHOG_FLAGS_READ_KEY": KEY,
            "DISCORD_ROLLOUT_WEBHOOK_URL": WEBHOOK,
            "GITHUB_REPOSITORY": "Significant-Gravitas/AutoGPT",
            "GITHUB_RUN_ID": "42",
            **env,
        }
        return run(values, services)

    def test_the_sheet_says_who_has_each_flag_and_which_prs_touch_it(self):
        self.collect()
        services = posthog_for_the_fixture()

        code, lines = self.report(services)
        text = "\n".join(services.texts)

        self.assertEqual(code, 0)
        self.assertEqual(len(services.texts), 1)
        self.assertTrue(
            text.startswith(
                "```\n[sheet 1/1]\nRollout sheet: autogpt-platform-beta-v0.1.0 .. dev, production, read 2026-12-10 10:00 UTC\n"
            )
        )
        self.assertIn(
            "- alpha-flag | beta: selected users only | since 2026-11-20 | Alpha cards ::warning:: (at)everyone, see #4567 | "
            "PRs in this release whose code mentions it: #101 (touched), #103 (touched) | introduced by #100 | cited: #4567",
            text,
        )
        self.assertIn(
            "- beta-flag | internal: employees only | since before 2026-11-20 | Beta, staff only | "
            "PRs in this release whose code mentions it: #102 (introduced) | introduced by #102",
            text,
        )
        self.assertIn(
            "Turned on for everyone since autogpt-platform-beta-v0.1.0 (2026-12-02):\n"
            "- staff-expert | everyone since 2026-12-05, was internal: employees only | Staff experts : now for everyone | shipped in #100",
            text,
        )
        self.assertIn(
            "Unknown, check by hand:\n- pricing-test | (no description) | "
            + rr.UNDEFINED.reason,
            text,
        )
        self.assertIn("Defined in PostHog, no code reads it: legacy-flag", text)
        self.assertIn(
            "Config flags: 2 (not listed). Config changes since autogpt-platform-beta-v0.1.0: 1.",
            text,
        )
        self.assertEqual(services.posts[0]["allowed_mentions"], {"parse": []})

    def test_nothing_private_reaches_the_channel_or_the_log(self):
        self.collect()
        services = posthog_for_the_fixture()

        _, lines = self.report(services)
        log = "\n".join(lines)
        posted = "\n".join(services.texts)

        for value in SECRET_VALUES:
            self.assertNotIn(value, posted)
            self.assertNotIn(value, log)
        self.assertNotIn("SECRT-1234", posted)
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

    def test_paging_never_follows_posthogs_next_link(self):
        self.collect()
        services = posthog_for_the_fixture()

        self.report(services)
        urls = [
            url
            for _, url, _, _ in services.requests
            if not url.startswith("https://discord.com/")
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
            "https://eu.posthog.com/api/projects/117338/feature_flags/?limit=200&offset=3",
            urls,
        )
        self.assertIn(
            "https://eu.posthog.com/api/projects/117338/feature_flags/activity/?limit=100&page=2",
            urls,
        )
        self.assertTrue(
            all(
                headers["Authorization"] == f"Bearer {KEY}"
                for _, url, headers, _ in services.requests
                if "posthog" in url
            )
        )

    def test_a_test_run_reads_the_dev_project_and_says_so(self):
        self.collect()
        services = posthog_for_the_fixture()

        self.report(services, ROLLOUT_ENVIRONMENT="release-rollout-test")

        self.assertIn("dev, Dev project, read", services.texts[0])
        self.assertIn("- beta-flag | beta: selected users only", services.texts[0])
        self.assertTrue(
            all(
                "/projects/281733/" in url
                for _, url, _, _ in services.requests
                if "posthog" in url
            )
        )

    def test_without_a_secret_nothing_is_read_or_posted(self):
        self.collect()
        for missing in ("POSTHOG_FLAGS_READ_KEY", "DISCORD_ROLLOUT_WEBHOOK_URL"):
            with self.subTest(missing):
                services = posthog_for_the_fixture()

                code, lines = self.report(services, **{missing: ""})

                self.assertEqual(code, 0)
                self.assertEqual(services.requests, [])
                self.assertEqual(
                    lines,
                    [
                        f"::notice::release-rollout has no {missing} secret, so nothing was read or posted."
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
        services.flag_status = 401

        code, lines = self.report(services)

        self.assertEqual(code, 1)
        self.assertEqual(
            services.texts,
            [
                "```\nThe sheet could not be built: PostHog's flag list: the answer was 401. "
                "Run: https://github.com/Significant-Gravitas/AutoGPT/actions/runs/42\n```"
            ],
        )
        self.assertNotIn("secret detail", "\n".join(lines))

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
                "POSTHOG_FLAGS_READ_KEY": KEY,
                "DISCORD_ROLLOUT_WEBHOOK_URL": WEBHOOK,
            },
            services,
            sleeps,
        )

        self.assertEqual(code, 0)
        self.assertEqual(sleeps, [2.0, 2.0])
        self.assertTrue(
            services.texts[0].startswith(f"```\n[sheet 1/1]\n{rr.TRAIL_UNREAD}\n")
        )
        self.assertIn(
            "- beta-flag | internal: employees only | since unknown |",
            services.texts[0],
        )
        self.assertTrue(any(line.startswith("::warning::") for line in lines))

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
                "POSTHOG_FLAGS_READ_KEY": KEY,
                "DISCORD_ROLLOUT_WEBHOOK_URL": WEBHOOK,
            },
            services,
            sleeps,
        )

        self.assertEqual(code, 0)
        self.assertEqual(sleeps, [1.5])
        self.assertEqual(len(services.posts), 2)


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
                "POSTHOG_FLAGS_READ_KEY": KEY,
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
            "highlights": ["- **Faster.** Less waiting. (#101)"],
            "commits": [
                {"pr": 101, "title": "x", "touched": ["beta-flag"], "introduced": []},
                {"pr": 102, "title": "y", "touched": [], "introduced": []},
            ],
        }

        code, _ = self.report(digest_facts([release]), services)
        text = "\n".join(services.texts)

        self.assertEqual(code, 0)
        self.assertIn("Shipped, 3 Dec to 10 Dec\n", text)
        self.assertIn(
            "Released: AutoGPT Platform v0.12.3 on Wed 9 Dec, 2 PRs. "
            "Notes: https://github.com/Significant-Gravitas/AutoGPT/releases/tag/autogpt-platform-beta-v0.12.3\n"
            "  Its Highlights, as published:\n  - **Faster.** Less waiting. (#101)",
            text,
        )
        self.assertIn(
            "Turned on for everyone, with no release:\n"
            "- staff-expert on Sat 5 Dec (was internal: employees only). Staff experts Shipped in #100.",
            text,
        )
        self.assertIn(
            "Opened to more people:\n- beta-flag: internal: employees only to beta: selected users only on Mon 7 Dec. Beta cards",
            text,
        )
        self.assertIn(
            "Turned off or narrowed:\n- alpha-flag: everyone to off on Fri 4 Dec. Alpha cards",
            text,
        )
        self.assertIn(
            "In this release but not on for everyone: 1 flags, 1 PRs\n- beta-flag | beta: selected users only | #101",
            text,
        )
        self.assertIn("Targeting edited without a class change: 1 (edit-flag)", text)
        self.assertIn("Config changes: 1. Unknown: 1 (missing-flag).", text)
        self.assertIn("Defined in PostHog, no code reads it: 0", text)

    def test_an_empty_week(self):
        services = FakeServices(flags=[flag(1, "alpha-flag", group(100))])

        code, _ = self.report(digest_facts([]), services)
        text = services.texts[0]

        self.assertEqual(code, 0)
        self.assertIn("Released: nothing this week.", text)
        self.assertIn(
            "Turned on for everyone, with no release:\n- none\nOpened to more people:\n- none\nTurned off or narrowed:\n- none",
            text,
        )
        self.assertIn("In these releases but not on for everyone: 0 flags, 0 PRs", text)


# --- Discord messages ---------------------------------------------------------------


class TestMessages(unittest.TestCase):
    def test_messages_stay_under_the_cap_and_lines_stay_whole(self):
        lines = [
            f"- flag-{n} | {'é' * (n % 90)} | 😀 since 2026-12-0{n % 9}"
            for n in range(400)
        ]

        posts = rr.messages("\n".join(lines), "sheet")
        inner = [
            post.split("\n", 2)[2].rsplit("\n```", 1)[0].split("\n") for post in posts
        ]

        self.assertEqual(len(posts), 12)
        for number, post in enumerate(posts, 1):
            self.assertLessEqual(rr.utf16_len(post), rr.MESSAGE_BUDGET)
            self.assertTrue(post.startswith(f"```\n[sheet {number}/12]\n"))
            self.assertTrue(post.endswith("\n```"))
            self.assertEqual(post.count("```"), 2)
        kept = [line for group in inner for line in group]
        self.assertTrue(kept[-1].startswith("Cut: "))
        self.assertEqual(kept[:-1], lines[: len(kept) - 1])
        self.assertEqual(int(kept[-1].split()[1]), len(lines) - (len(kept) - 1))

    def test_a_short_text_is_one_message(self):
        self.assertEqual(
            rr.messages("a\nb", "digest"), ["```\n[digest 1/1]\na\nb\n```"]
        )

    def test_outside_text_is_made_inert(self):
        self.assertEqual(rr.clean("a`b` @here <@&1> ‮x\u0007"), "ab (at)here (at)&1 x")


# --- The workflow -------------------------------------------------------------------


def load_workflow() -> dict:
    document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    document["on"] = document.pop(True, document.get("on"))
    return document


class TestWorkflow(unittest.TestCase):
    def test_triggers_and_master_only(self):
        workflow = load_workflow()
        job = workflow["jobs"]["rollout"]

        self.assertEqual(set(workflow["on"]), {"schedule", "workflow_dispatch"})
        self.assertEqual(workflow["on"]["schedule"], [{"cron": "17 9 * * 4"}])
        self.assertEqual(workflow["permissions"], {})
        self.assertEqual(job["permissions"], {"contents": "read"})
        self.assertIn("github.ref == 'refs/heads/master'", job["if"])
        self.assertIn("github.repository == 'Significant-Gravitas/AutoGPT'", job["if"])
        self.assertEqual(
            job["environment"],
            "${{ (github.event_name == 'schedule' || inputs.target == 'production') && 'release-rollout' || 'release-rollout-test' }}",
        )
        self.assertEqual(job["name"], "Build and send the rollout sheet or digest")
        self.assertTrue(check_actions_status.is_advisory({"name": job["name"]}))

    def test_only_the_report_step_holds_secrets(self):
        steps = load_workflow()["jobs"]["rollout"]["steps"]
        collect = next(
            step
            for step in steps
            if step.get("env", {}).get("ROLLOUT_STEP") == "collect"
        )
        report = next(
            step
            for step in steps
            if step.get("env", {}).get("ROLLOUT_STEP") == "report"
        )

        self.assertNotIn("secrets.", json.dumps(collect))
        self.assertEqual(
            report["env"]["POSTHOG_FLAGS_READ_KEY"],
            "${{ secrets.POSTHOG_FLAGS_READ_KEY }}",
        )
        self.assertEqual(
            report["env"]["DISCORD_ROLLOUT_WEBHOOK_URL"],
            "${{ secrets.DISCORD_ROLLOUT_WEBHOOK_URL }}",
        )
        self.assertNotIn("GH_TOKEN", report["env"])
        self.assertEqual(
            report["env"]["ROLLOUT_ENVIRONMENT"],
            load_workflow()["jobs"]["rollout"]["environment"],
        )
        for step in (collect, report):
            self.assertEqual(
                step["run"], "python3 -I .github/workflows/scripts/release_rollout.py"
            )
        checkout = steps[0]
        self.assertRegex(checkout["uses"], r"^actions/checkout@[0-9a-f]{40}$")
        self.assertIs(checkout["with"]["persist-credentials"], False)
        self.assertEqual(checkout["with"]["fetch-depth"], 0)


# --- Part one's check reads the same flags ---------------------------------------------


@unittest.skipUnless(
    (SCRIPTS / "feature_flag_check.py").exists(),
    "the CI flag check isn't on this branch",
)
class TestSameFlagsAsTheCheck(unittest.TestCase):
    def test_both_readers_find_the_same_keys(self):
        spec = importlib.util.spec_from_file_location(
            "feature_flag_check", SCRIPTS / "feature_flag_check.py"
        )
        check = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = check
        spec.loader.exec_module(check)

        ours = set(rr.read_code(rr.Git(REPO), "HEAD").names)
        theirs = {declared.key for declared in check.declared_flags(REPO).flags}

        self.assertEqual(ours, theirs)


if __name__ == "__main__":
    unittest.main()
