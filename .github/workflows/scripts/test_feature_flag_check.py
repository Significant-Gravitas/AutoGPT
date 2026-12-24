"""Tests for feature_flag_check.py and the two feature-flag workflows.

PostHog is faked at the transport, so nothing here touches the network.
"""

import datetime
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
import urllib.error
import urllib.parse
from unittest import mock

import yaml

import feature_flag_check as ffc

SCRIPTS = pathlib.Path(__file__).resolve().parent
REPO = SCRIPTS.parents[2]
CI_WORKFLOW = SCRIPTS.parent / "platform-feature-flags-ci.yml"
SNAPSHOT_WORKFLOW = SCRIPTS.parent / "platform-feature-flags-snapshot.yml"
NOW = datetime.datetime(2026, 12, 7, 12, 0, tzinfo=datetime.timezone.utc)
# What GitHub gives a job with id-token: write, to ask for its OIDC token.
OIDC_URL = (
    "https://pipelines.actions.githubusercontent.com/run1/idtoken/x?api-version=2.0"
)
OIDC_REQUEST_TOKEN = "r3qu3st" + "q" * 40
OIDC_ENV = {
    "ACTIONS_ID_TOKEN_REQUEST_URL": OIDC_URL,
    "ACTIONS_ID_TOKEN_REQUEST_TOKEN": OIDC_REQUEST_TOKEN,
}
TOKEN_URL = "https://eu.posthog.com/oauth/token/"

FLAG_FILE = "autogpt_platform/backend/backend/util/feature_flag/__init__.py"
FRONTEND_FILE = "autogpt_platform/backend/backend/util/feature_flag/frontend.py"
EXPERIMENT_FILE = "autogpt_platform/backend/backend/data/experiments.py"


def write(root: pathlib.Path, path: str, text: str) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def small_tree(
    root: pathlib.Path, flag_body: str = 'A = "a-flag"\n    B = "b-flag"\n'
) -> None:
    write(
        root,
        FLAG_FILE,
        f"from enum import Enum\n\nclass Flag(str, Enum):\n    {flag_body}",
    )
    write(
        root,
        FRONTEND_FILE,
        "class FrontendFlag(str, Enum):\n"
        '    """Docstring."""\n\n'
        "    A = Flag.A.value\n"
        '    C = "c-flag"\n\n'
        "    @classmethod\n"
        "    def helper(cls):\n"
        "        return 1\n",
    )
    write(
        root, EXPERIMENT_FILE, 'class Experiment(str, Enum):\n    E = "e-experiment"\n'
    )


def snapshot_doc(
    prod: set[str],
    dev: set[str],
    read_at: datetime.datetime = NOW,
    not_local: dict | None = None,
) -> dict:
    not_local = not_local or {}
    return {
        "version": 1,
        "read_at": read_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "projects": {
            "prod": {
                "defined": sorted(ffc.digest(k) for k in prod),
                "not_local": sorted(ffc.digest(k) for k in not_local.get("prod", ())),
            },
            "dev": {
                "defined": sorted(ffc.digest(k) for k in dev),
                "not_local": sorted(ffc.digest(k) for k in not_local.get("dev", ())),
            },
        },
    }


class Run:
    """One run of the script, collecting what it prints."""

    def __init__(self, env: dict, **kwargs):
        self.lines: list[str] = []
        self.code = ffc.run(env, now=NOW, out=self.lines.append, **kwargs)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


class TempTree(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.root = pathlib.Path(self._dir.name)

    def check(self, snapshot: dict | None) -> Run:
        path = self.root / "snapshot.json"
        if snapshot is not None:
            path.write_text(json.dumps(snapshot), encoding="utf-8")
        return Run(
            {
                "FLAG_CHECK_MODE": "check",
                "FLAG_CHECK_ROOT": str(self.root),
                "FLAG_SNAPSHOT_PATH": str(path),
            }
        )


class TestTheRealRepository(unittest.TestCase):
    def test_every_source_is_read_without_errors(self):
        code = ffc.declared_flags(REPO)
        keys = {flag.key for flag in code.flags}

        self.assertEqual(code.errors, [])
        # One key from each source: Flag, FrontendFlag's own, and Experiment.
        self.assertIn("copilot-auto-mode", keys)
        self.assertIn("marketplace-search-terms", keys)
        self.assertIn("trial-checkout-no-charge-copy", keys)
        # FrontendFlag's `Flag.X.value` members resolve to the backend's key, once.
        self.assertIn("chat-mode-option", keys)
        self.assertEqual(len(keys), len(code.flags))

    def test_a_reused_key_points_at_the_backend_enum(self):
        code = ffc.declared_flags(REPO)
        flag = next(f for f in code.flags if f.key == "local-pc-executor")

        self.assertEqual(flag.path, FLAG_FILE)
        self.assertEqual(flag.name, "Flag.LOCAL_PC_EXECUTOR")


class TestWhatTheCodeDeclares(TempTree):
    def test_the_three_enums_and_catalog_access_flags(self):
        small_tree(self.root)
        write(
            self.root,
            "autogpt_platform/catalog/experts/x.yml",
            "name: X\naccess_flag: x-access  # staff\n",
        )
        write(
            self.root,
            "autogpt_platform/catalog/experts/y.yml",
            "name: Y\naccess_flag: null\n",
        )
        write(
            self.root,
            "autogpt_platform/catalog/experts/z.yml",
            'name: Z\naccess_flag: "z-access"\n',
        )

        code = ffc.declared_flags(self.root)

        self.assertEqual(code.errors, [])
        self.assertEqual(
            [(f.key, f.name) for f in code.flags],
            [
                ("a-flag", "Flag.A"),
                ("b-flag", "Flag.B"),
                ("c-flag", "FrontendFlag.C"),
                ("e-experiment", "Experiment.E"),
                ("x-access", "a roster access_flag"),
                ("z-access", "a roster access_flag"),
            ],
        )
        self.assertEqual(code.flags[4].path, "autogpt_platform/catalog/experts/x.yml")
        self.assertEqual(code.flags[4].line, 2)

    def test_a_member_it_cannot_read_is_an_error_not_a_skip(self):
        small_tree(self.root, flag_body='A = "a-flag"\n    B = make_key()\n')

        code = ffc.declared_flags(self.root)

        self.assertIn(
            (FLAG_FILE, 5, "Can't read the key of Flag.B; write it as a string."),
            code.errors,
        )

    def test_a_chained_assignment_is_an_error_not_a_skip(self):
        small_tree(self.root, flag_body='A = "a-flag"\n    B = B_ALIAS = "b-flag"\n')

        code = ffc.declared_flags(self.root)

        self.assertIn(
            (
                FLAG_FILE,
                5,
                "Can't read an assignment in Flag; declare one member per line.",
            ),
            code.errors,
        )

    def test_a_reused_member_the_backend_lacks_is_an_error(self):
        small_tree(self.root)
        write(
            self.root,
            FRONTEND_FILE,
            "class FrontendFlag(str, Enum):\n    A = Flag.GONE.value\n",
        )

        code = ffc.declared_flags(self.root)

        self.assertIn(
            (
                FRONTEND_FILE,
                2,
                "Can't read the key of FrontendFlag.A; write it as a string.",
            ),
            code.errors,
        )

    def test_an_invalid_key_is_an_error_and_is_not_echoed(self):
        small_tree(self.root, flag_body='A = "a-flag"\n    B = "b flag::warning::x"\n')

        code = ffc.declared_flags(self.root)

        self.assertIn(
            (FLAG_FILE, 5, "Flag.B is not a valid PostHog flag key."), code.errors
        )
        self.assertNotIn("b flag", json.dumps(code.errors))

    def test_a_missing_enum_is_an_error(self):
        small_tree(self.root)
        write(self.root, EXPERIMENT_FILE, "EXPERIMENTS = []\n")

        code = ffc.declared_flags(self.root)

        self.assertIn(
            (
                EXPERIMENT_FILE,
                1,
                f"Experiment is no longer defined in {EXPERIMENT_FILE}.",
            ),
            code.errors,
        )

    def test_an_invalid_access_flag_is_an_error(self):
        small_tree(self.root)
        write(
            self.root,
            "autogpt_platform/catalog/experts/x.yml",
            "access_flag: not a key\n",
        )

        code = ffc.declared_flags(self.root)

        self.assertIn(
            (
                "autogpt_platform/catalog/experts/x.yml",
                1,
                "access_flag is not a valid PostHog flag key.",
            ),
            code.errors,
        )

    def test_only_a_bare_null_access_flag_gates_nothing(self):
        small_tree(self.root)
        experts = "autogpt_platform/catalog/experts"
        write(self.root, f"{experts}/a.yml", 'access_flag: "null"\n')
        write(self.root, f"{experts}/b.yml", "access_flag: ~\n")
        write(self.root, f"{experts}/c.yml", "access_flag:   # none yet\n")

        code = ffc.declared_flags(self.root)

        self.assertEqual(code.errors, [])
        self.assertEqual(
            [(f.key, f.path) for f in code.flags if f.name == "a roster access_flag"],
            [("null", f"{experts}/a.yml")],
        )

    def test_an_access_flag_value_on_another_line_is_an_error(self):
        small_tree(self.root)
        experts = "autogpt_platform/catalog/experts"
        write(self.root, f"{experts}/a.yml", "access_flag:\n  staff-expert\n")
        write(self.root, f"{experts}/b.yml", "access_flag: >-\n  staff-expert\n")
        write(self.root, f"{experts}/c.yml", "access_flag:\nname: C\n")

        code = ffc.declared_flags(self.root)

        message = "Write access_flag's value on the same line."
        self.assertEqual(
            code.errors,
            [(f"{experts}/a.yml", 1, message), (f"{experts}/b.yml", 1, message)],
        )

    def test_only_a_top_level_access_flag_key_is_read(self):
        small_tree(self.root)
        experts = "autogpt_platform/catalog/experts"
        write(
            self.root,
            f"{experts}/a.yml",
            '"access_flag": quoted-key\nidentity: |-\n  access_flag: prose\n',
        )
        write(self.root, f"{experts}/b.yml", "preload:\n  access_flag: nested\n")
        # A root mapping indented as a whole is still the root.
        write(
            self.root,
            f"{experts}/c.yml",
            "---\n  name: C\n  access_flag: indented-root\n"
            "  identity: |-\n    access_flag: prose\n",
        )

        code = ffc.declared_flags(self.root)

        self.assertEqual(code.errors, [])
        self.assertEqual(
            [(f.key, f.line) for f in code.flags if f.name == "a roster access_flag"],
            [("quoted-key", 1), ("indented-root", 3)],
        )

    def test_a_literal_key_read_outside_tests_is_an_error(self):
        small_tree(self.root)
        backend = "autogpt_platform/backend/backend"
        write(
            self.root,
            f"{backend}/api/route.py",
            'async def f(u):\n    return await is_flag_key_enabled("raw-key", u)\n',
        )
        write(
            self.root,
            f"{backend}/api/gate.py",
            '@feature_flag(flag_key="raw-gate")\nasync def g(user_id): ...\n',
        )
        write(
            self.root,
            f"{backend}/data/arm.py",
            'async def h(u):\n    return await evaluate_experiment_variant("raw-arm", u)\n',
        )
        write(
            self.root,
            f"{backend}/api/spaced.py",
            'async def f(u):\n    return await is_flag_key_enabled ("spaced", u)\n',
        )
        write(
            self.root,
            f"{backend}/api/route_test.py",
            'is_flag_key_enabled("in-a-test", "u")\n',
        )
        write(
            self.root,
            f"{backend}/test/fixture.py",
            'is_flag_key_enabled("in-a-fixture", "u")\n',
        )
        write(
            self.root,
            f"{backend}/api/ok.py",
            "async def f(u):\n    return await is_feature_enabled(Flag.A, u)\n",
        )

        code = ffc.declared_flags(self.root)
        where = {(path, line) for path, line, _ in code.errors}
        messages = " ".join(message for _, _, message in code.errors)

        self.assertEqual(
            where,
            {
                (f"{backend}/api/route.py", 2),
                (f"{backend}/api/gate.py", 1),
                (f"{backend}/data/arm.py", 2),
                (f"{backend}/api/spaced.py", 2),
            },
        )
        self.assertIn("Declare the key in Flag", messages)
        self.assertIn("Declare the key in Experiment", messages)
        self.assertNotIn("raw-key", messages)


class TestCheck(TempTree):
    def setUp(self):
        super().setUp()
        small_tree(self.root)
        self.all_keys = {"a-flag", "b-flag", "c-flag", "e-experiment"}

    def test_every_flag_defined_passes(self):
        run = self.check(snapshot_doc(self.all_keys | {"retired"}, self.all_keys))

        self.assertEqual(run.code, 0)
        self.assertIn(
            "PostHog defines all 4 flags the code declares, in Prod and Dev.", run.lines
        )
        self.assertIn(
            "PostHog flags the code doesn't declare: Prod 1, Dev 0. Not a failure; the flag audit decides what to retire.",
            run.lines,
        )

    def test_a_flag_missing_from_both_projects_fails_with_the_steps(self):
        run = self.check(
            snapshot_doc(self.all_keys - {"b-flag"}, self.all_keys - {"b-flag"})
        )

        self.assertEqual(run.code, 1)
        self.assertIn(
            f"::error file={FLAG_FILE},line=5::PostHog does not define b-flag (Flag.B) in Prod (117338) and Dev (281733).",
            run.lines,
        )
        block = run.lines[
            run.lines.index(
                "Feature flags the code declares but PostHog does not define:"
            ) :
        ]
        self.assertEqual(
            block,
            [
                "Feature flags the code declares but PostHog does not define:",
                f"  b-flag  missing in: Prod (117338), Dev (281733)  [{FLAG_FILE}:5 Flag.B]",
                "Until it exists the code runs on its call-site default and nobody can change it.",
                "Create it with exactly this key in each project listed:",
                "  https://eu.posthog.com/project/117338/feature_flags",
                "  https://eu.posthog.com/project/281733/feature_flags",
                "State: default off or a payload flag -> disabled, 0% rollout, no payload. "
                "Default on -> enabled, 100%, saved in one step.",
                "No PostHog access? Ask a maintainer on the PR. Not your flag? It was removed from PostHog; tell the team.",
                "The snapshot refreshes every 30 minutes; a maintainer can run "
                '"AutoGPT Platform - PostHog Flag Snapshot" to refresh it now. Then re-run this check.',
                "See docs/engineering/feature-flags.md#adding-a-flag",
                "PostHog flags the code doesn't declare: Prod 0, Dev 0. Not a failure; the flag audit decides what to retire.",
            ],
        )

    def test_missing_from_one_project_names_only_that_project(self):
        prod_only = self.check(snapshot_doc(self.all_keys - {"c-flag"}, self.all_keys))
        dev_only = self.check(
            snapshot_doc(self.all_keys, self.all_keys - {"e-experiment"})
        )

        self.assertEqual(prod_only.code, 1)
        self.assertIn(
            f"  c-flag  missing in: Prod (117338)  [{FRONTEND_FILE}:5 FrontendFlag.C]",
            prod_only.lines,
        )
        self.assertNotIn(
            "  https://eu.posthog.com/project/281733/feature_flags", prod_only.lines
        )
        self.assertEqual(dev_only.code, 1)
        self.assertIn(
            f"  e-experiment  missing in: Dev (281733)  [{EXPERIMENT_FILE}:2 Experiment.E]",
            dev_only.lines,
        )
        self.assertNotIn(
            "  https://eu.posthog.com/project/117338/feature_flags", dev_only.lines
        )

    def test_a_flag_local_evaluation_cannot_see_fails(self):
        run = self.check(
            snapshot_doc(self.all_keys, self.all_keys, not_local={"prod": {"a-flag"}})
        )

        self.assertEqual(run.code, 1)
        self.assertIn(
            f"::error file={FLAG_FILE},line=4::a-flag exists in Prod (117338) as an encrypted-payload, "
            "newer-format or client-only flag; recreate it as a standard flag the server can evaluate.",
            run.lines,
        )

    def test_an_unusable_snapshot_warns_and_passes(self):
        stale = snapshot_doc(set(), set(), read_at=NOW - datetime.timedelta(hours=25))
        wrong_version = dict(snapshot_doc(set(), set()), version=2)
        not_digests = snapshot_doc(set(), set())
        not_digests["projects"]["prod"]["defined"] = ["a-flag"]
        cases = {
            "missing": (None, "No PostHog flag snapshot was found"),
            "stale": (stale, "more than 24 hours old"),
            "wrong version": (wrong_version, "unreadable"),
            "keys, not digests": (not_digests, "unreadable"),
            "no dev project": (
                {
                    "version": 1,
                    "read_at": "2026-12-07T11:00:00Z",
                    "projects": {"prod": {}},
                },
                "unreadable",
            ),
        }
        for name, (document, why) in cases.items():
            with self.subTest(name):
                (self.root / "snapshot.json").unlink(missing_ok=True)
                run = self.check(document)

                self.assertEqual(run.code, 0)
                self.assertTrue(run.lines[-1].startswith("::warning::"), run.lines)
                self.assertIn(why, run.lines[-1])

    def test_a_snapshot_that_is_not_json_warns_and_passes(self):
        (self.root / "snapshot.json").write_text("{not json", encoding="utf-8")

        run = Run(
            {
                "FLAG_CHECK_MODE": "check",
                "FLAG_CHECK_ROOT": str(self.root),
                "FLAG_SNAPSHOT_PATH": str(self.root / "snapshot.json"),
            }
        )

        self.assertEqual(run.code, 0)
        self.assertIn("unreadable", run.text)

    def test_code_errors_fail_even_without_a_snapshot(self):
        small_tree(self.root, flag_body='A = "a-flag"\n    B = make_key()\n')

        run = self.check(None)

        self.assertEqual(run.code, 1)
        self.assertIn(
            f"::error file={FLAG_FILE},line=5::Can't read the key of Flag.B; write it as a string.",
            run.lines,
        )

    def test_an_unknown_mode_fails(self):
        self.assertEqual(Run({"FLAG_CHECK_MODE": "nope"}).code, 2)


class FakePostHog:
    """Answers the flag list from pages per project, recording each request.

    It also plays GitHub's OIDC issuer, which hands out a new token per
    request, and PostHog's token exchange, which trades each for a token
    that reads only the project it was traded for. *api* answers the flag
    list instead of the pages.
    """

    def __init__(
        self,
        pages: dict[int, list[dict]],
        status: int = 200,
        exchange: list | None = None,
        api=None,
    ):
        self.pages = pages
        self.status = status
        # Answers to give the exchange first; None lets that trade go through.
        self.exchange = list(exchange or [])
        self.api = api
        self.requests: list[tuple[str, dict]] = []
        self.oidc_tokens: list[str] = []
        self.trades: list[dict] = []
        self.tokens: dict[str, int] = {}  # access token -> its project

    def __call__(self, url, headers, body=None):
        if url.startswith(OIDC_URL):
            assert body is None
            assert headers["Authorization"] == f"Bearer {OIDC_REQUEST_TOKEN}"
            token = f"0idc{len(self.oidc_tokens) + 1}." + "j" * 40
            self.oidc_tokens.append(token)
            return ffc.Response(200, json.dumps({"value": token}).encode())
        if url == TOKEN_URL:
            form = dict(urllib.parse.parse_qsl(body.decode()))
            self.trades.append(form)
            answer = self.exchange.pop(0) if self.exchange else None
            if answer is not None:
                return answer
            token = f"phA{len(self.tokens) + 1}_" + "a" * 40
            self.tokens[token] = int(form["resource"].rsplit("/", 1)[1])
            return ffc.Response(200, json.dumps({"access_token": token}).encode())
        assert body is None
        self.requests.append((url, dict(headers)))
        project = int(re.search(r"/api/projects/(\d+)/", url).group(1))
        given = headers.get("Authorization", "").removeprefix("Bearer ")
        if self.tokens.get(given) != project:
            return ffc.Response(401, b"")
        if self.api is not None:
            return self.api(url, headers)
        if self.status != 200:
            return ffc.Response(
                self.status, b'{"detail": "secret detail from posthog"}'
            )
        project = int(re.search(r"/api/projects/(\d+)/", url).group(1))
        offset = int(re.search(r"offset=(\d+)", url).group(1))
        pages = self.pages[project]
        index = 0
        seen = 0
        while index < len(pages) and seen < offset:
            seen += len(pages[index]["results"])
            index += 1
        page = pages[index] if index < len(pages) else {"results": [], "next": None}
        return ffc.Response(200, json.dumps(page).encode())


def untrusted(code: str) -> "ffc.Response":
    """PostHog's refusal when no trusted workload matches the job."""
    return ffc.Response(
        400,
        json.dumps(
            {
                "error": "invalid_grant",
                "error_code": code,
                "error_description": "claims of someone@example.com",
            }
        ).encode(),
    )


def flag(key: str, **extra) -> dict:
    return {
        "key": key,
        "deleted": False,
        "active": True,
        "name": f"{key} rollout (owner someone@example.com)",
        "created_by": {
            "email": "someone@example.com",
            "first_name": "Some",
            "last_name": "One",
        },
        "last_modified_by": {"email": "another@example.com"},
        "filters": {
            "groups": [
                {
                    "properties": [{"key": "email", "value": ["staff@example.com"]}],
                    "rollout_percentage": 100,
                }
            ],
            "payloads": {"true": '{"price": "price_SECRETVALUE"}'},
        },
        **extra,
    }


class TestSnapshot(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.dir = pathlib.Path(self._dir.name)
        self.path = self.dir / "out" / "posthog-flag-keys.json"
        self.output = self.dir / "github_output"
        self.env = {
            "FLAG_CHECK_MODE": "snapshot",
            "FLAG_SNAPSHOT_PATH": str(self.path),
            **OIDC_ENV,
            "GITHUB_OUTPUT": str(self.output),
        }
        self.posthog = FakePostHog(
            {
                117338: [
                    {
                        "results": [flag("a-flag"), flag("gone", deleted=True)],
                        "next": "https://elsewhere.example/steal?offset=2",
                    },
                    {
                        "results": [
                            flag("b-flag", has_encrypted_payloads=True),
                            flag("c-flag", filters={"version": 2, "groups": []}),
                            flag("d-flag", evaluation_runtime="client"),
                        ],
                        "next": None,
                    },
                ],
                281733: [{"results": [flag("a-flag")], "next": None}],
            }
        )

    def test_it_writes_digests_of_live_keys_only(self):
        run = Run(self.env, transport=self.posthog)
        document = json.loads(self.path.read_text(encoding="utf-8"))

        self.assertEqual(run.code, 0)
        self.assertEqual(document["version"], 1)
        self.assertEqual(document["read_at"], "2026-12-07T12:00:00Z")
        self.assertEqual(
            set(document["projects"]["prod"]["defined"]),
            {ffc.digest(k) for k in ("a-flag", "b-flag", "c-flag", "d-flag")},
        )
        self.assertEqual(
            set(document["projects"]["prod"]["not_local"]),
            {ffc.digest(k) for k in ("b-flag", "c-flag", "d-flag")},
        )
        self.assertEqual(
            document["projects"]["dev"],
            {"defined": [ffc.digest("a-flag")], "not_local": []},
        )
        # A fresh read goes out under the name the pull request check takes.
        self.assertEqual(
            self.output.read_text(encoding="utf-8"),
            "written=true\nartifact=posthog-flag-keys\n",
        )

    def test_each_project_is_read_by_offset_with_a_token_traded_for_it(self):
        Run(self.env, transport=self.posthog)

        self.assertEqual(
            [url for url, _ in self.posthog.requests],
            [
                "https://eu.posthog.com/api/projects/117338/feature_flags/?limit=200&offset=0",
                "https://eu.posthog.com/api/projects/117338/feature_flags/?limit=200&offset=2",
                "https://eu.posthog.com/api/projects/281733/feature_flags/?limit=200&offset=0",
            ],
        )
        # One trade per project, each with a fresh OIDC token whose audience
        # is PostHog; FakePostHog refuses a token on the other project.
        self.assertEqual(
            self.posthog.trades,
            [
                {
                    "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
                    "subject_token_type": "urn:ietf:params:oauth:token-type:id_token",
                    "subject_token": self.posthog.oidc_tokens[0],
                    "resource": "https://eu.posthog.com/api/projects/117338",
                },
                {
                    "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
                    "subject_token_type": "urn:ietf:params:oauth:token-type:id_token",
                    "subject_token": self.posthog.oidc_tokens[1],
                    "resource": "https://eu.posthog.com/api/projects/281733",
                },
            ],
        )

    def test_the_oidc_token_is_asked_for_with_posthog_as_its_audience(self):
        asked = []

        def transport(url, headers, body=None):
            if url.startswith(OIDC_URL):
                asked.append(url)
            return self.posthog(url, headers, body)

        Run(self.env, transport=transport)

        self.assertEqual(
            asked, [OIDC_URL + "&audience=https%3A%2F%2Feu.posthog.com"] * 2
        )

    def test_nothing_posthog_returns_reaches_the_file_or_the_log(self):
        run = Run(self.env, transport=self.posthog)
        written = self.path.read_text(encoding="utf-8")
        log = "\n".join(
            line for line in run.lines if not line.startswith("::add-mask::")
        )

        for text in (written, log):
            self.assertNotIn("@", text)
            self.assertNotIn("SECRETVALUE", text)
            self.assertNotIn("Some", text)
            for token in [*self.posthog.oidc_tokens, *self.posthog.tokens]:
                self.assertNotIn(token, text)
            for key in ("a-flag", "b-flag", "c-flag", "d-flag"):
                self.assertNotIn(key, text)
        self.assertEqual(
            log.splitlines(),
            [
                "Prod: 4 flags defined, 3 outside local evaluation.",
                "Dev: 1 flags defined, 0 outside local evaluation.",
                "Snapshot written.",
            ],
        )
        # Each token is masked as it arrives, before it is used.
        prod, dev = list(self.posthog.tokens)
        self.assertEqual(
            [line for line in run.lines if line.startswith("::")],
            [
                f"::add-mask::{self.posthog.oidc_tokens[0]}",
                f"::add-mask::{prod}",
                f"::add-mask::{self.posthog.oidc_tokens[1]}",
                f"::add-mask::{dev}",
            ],
        )

    def test_a_refusal_logs_only_its_status(self):
        run = Run(self.env, transport=FakePostHog({}, status=403))

        self.assertEqual(run.code, 1)
        self.assertEqual(
            [line for line in run.lines if not line.startswith("::add-mask::")],
            ["::error::PostHog answered 403 for the Prod flag list."],
        )
        self.assertFalse(self.path.exists())
        self.assertFalse(self.output.exists())

    def test_an_unexpected_body_fails_without_details(self):
        def api(url, headers):
            return ffc.Response(200, b'{"results": [{"name": "someone@example.com"}]}')

        run = Run(self.env, transport=FakePostHog({}, api=api))

        self.assertEqual(run.code, 1)
        self.assertEqual(
            [line for line in run.lines if not line.startswith("::add-mask::")],
            ["::error::PostHog's Prod flag list held an entry without a key."],
        )

    def test_a_list_that_never_ends_stops(self):
        def api(url, headers):
            return ffc.Response(
                200, json.dumps({"results": [flag("x")], "next": "more"}).encode()
            )

        run = Run(self.env, transport=FakePostHog({}, api=api))

        self.assertEqual(run.code, 1)
        self.assertEqual(
            [line for line in run.lines if not line.startswith("::add-mask::")],
            ["::error::PostHog's Prod flag list had more than 50 pages."],
        )

    def test_until_posthog_trusts_the_job_it_writes_nothing_and_passes(self):
        for code in ("workload_no_matching_policy", "workload_policy_request_pending"):
            with self.subTest(code):
                posthog = FakePostHog({}, exchange=[untrusted(code), untrusted(code)])

                run = Run(self.env, transport=posthog)

                self.assertEqual(run.code, 0)
                self.assertEqual(posthog.requests, [])
                self.assertFalse(self.path.exists())
                self.assertFalse(self.output.exists())
                self.assertEqual(
                    [line for line in run.lines if not line.startswith("::add-mask::")],
                    [
                        f"::warning::PostHog doesn't trust this job for the Prod project ({code}): "
                        "add a trusted workload to project 117338 for "
                        "Significant-Gravitas/AutoGPT in the feature-flag-check environment.",
                        f"::warning::PostHog doesn't trust this job for the Dev project ({code}): "
                        "add a trusted workload to project 281733 for "
                        "Significant-Gravitas/AutoGPT in the feature-flag-check environment.",
                        "No snapshot was written.",
                    ],
                )
                self.assertNotIn("someone@example.com", run.text)

    def test_trust_in_one_project_only_fails_before_reading_either(self):
        for refused, trusted in (("Prod", "Dev (281733)"), ("Dev", "Prod (117338)")):
            with self.subTest(refused=refused):
                answers = [untrusted("workload_no_matching_policy")]
                if refused == "Dev":
                    answers.insert(0, None)  # Prod's trade goes through
                posthog = FakePostHog({}, exchange=answers)

                run = Run(self.env, transport=posthog)

                self.assertEqual(run.code, 1)
                # Neither project is read: a snapshot of one would pass for both.
                self.assertEqual(posthog.requests, [])
                self.assertFalse(self.path.exists())
                errors = [line for line in run.lines if line.startswith("::error::")]
                self.assertEqual(len(errors), 2)
                self.assertIn(f"for the {refused} project", errors[0])
                self.assertEqual(
                    errors[1],
                    f"::error::PostHog trusts this job for {trusted} only, so no "
                    "snapshot was written: trust it in both projects, or in neither.",
                )

    def test_a_refusal_of_the_trade_keeps_only_a_code_of_the_expected_form(self):
        for answer, expected in (
            (
                {
                    "error_code": "workload_audience_mismatch",
                    "expected": "x@example.com",
                },
                "::error::PostHog refused the job's OIDC token for the Prod project "
                "(workload_audience_mismatch).",
            ),
            (
                {"error_code": "workload_<b>someone@example.com</b>"},
                "::error::PostHog answered 400 to the Prod token exchange.",
            ),
            ([1, 2], "::error::PostHog answered 400 to the Prod token exchange."),
        ):
            with self.subTest(expected=expected):
                posthog = FakePostHog(
                    {}, exchange=[ffc.Response(400, json.dumps(answer).encode())]
                )

                run = Run(self.env, transport=posthog)

                self.assertEqual(run.code, 1)
                self.assertEqual(run.lines[1:], [expected])
                self.assertNotIn("example.com", run.text)

    def test_without_the_id_token_permission_it_fails_and_says_why(self):
        without = {
            name: value for name, value in self.env.items() if name not in OIDC_ENV
        }
        for env in (
            without,
            dict(without, ACTIONS_ID_TOKEN_REQUEST_URL=OIDC_URL),
            # The request token is never sent over plain HTTP.
            dict(
                self.env,
                ACTIONS_ID_TOKEN_REQUEST_URL=OIDC_URL.replace("https:", "http:"),
            ),
        ):
            with self.subTest(sorted(env)):
                posthog = FakePostHog({})

                run = Run(env, transport=posthog)

                self.assertEqual(run.code, 1)
                self.assertEqual(posthog.oidc_tokens, [])
                self.assertEqual(
                    run.lines,
                    [
                        "::error::The job can't ask GitHub for an OIDC token: it needs the "
                        "id-token: write permission."
                    ],
                )

    def test_a_github_refusal_names_only_its_status(self):
        def transport(url, headers, body=None):
            if url.startswith(OIDC_URL):
                return ffc.Response(500, b"")
            return self.posthog(url, headers, body)

        run = Run(self.env, transport=transport)

        self.assertEqual(run.code, 1)
        self.assertEqual(
            run.lines, ["::error::GitHub answered 500 to the OIDC token request."]
        )

    def test_a_token_that_isnt_one_line_is_neither_masked_nor_used(self):
        oidc = "0idc." + "j" * 40 + "\nsecond line"
        access = "phA_" + "a" * 40 + "\nsecond line"
        for where, expected in (
            ("oidc", "::error::GitHub's OIDC token answer held no usable token."),
            (
                "exchange",
                "::error::PostHog's token exchange for the Prod project held no "
                "usable token.",
            ),
        ):
            with self.subTest(where):
                posthog = FakePostHog(
                    {},
                    exchange=[
                        ffc.Response(200, json.dumps({"access_token": access}).encode())
                    ],
                )

                def transport(url, headers, body=None):
                    if where == "oidc" and url.startswith(OIDC_URL):
                        return ffc.Response(200, json.dumps({"value": oidc}).encode())
                    return posthog(url, headers, body)

                run = Run(self.env, transport=transport)

                self.assertEqual(run.code, 1)
                self.assertEqual(run.lines[-1], expected)
                self.assertNotIn("second line", run.text)
                self.assertEqual(posthog.requests, [])

    def test_a_snapshot_it_writes_is_one_check_reads(self):
        Run(self.env, transport=self.posthog)
        projects, why = ffc.load_snapshot(str(self.path), NOW)

        self.assertEqual(why, "")
        self.assertIn(ffc.digest("a-flag"), projects["dev"]["defined"])

    def previous(self, document) -> None:
        """An earlier run's snapshot, where a push's download step puts it."""
        path = self.dir / "previous" / "posthog-flag-keys.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        text = document if isinstance(document, str) else json.dumps(document)
        path.write_text(text, encoding="utf-8")
        self.env["FLAG_SNAPSHOT_PREVIOUS_PATH"] = str(path)

    def test_a_snapshot_read_in_the_last_30_minutes_is_reused(self):
        earlier = snapshot_doc(
            {"a-flag", "b-flag"},
            {"a-flag"},
            read_at=NOW - datetime.timedelta(minutes=30),
            not_local={"prod": {"b-flag"}},
        )
        self.previous(earlier)

        run = Run(self.env, transport=self.posthog)

        self.assertEqual(run.code, 0)
        # Neither GitHub nor PostHog was asked for anything.
        self.assertEqual(self.posthog.oidc_tokens, [])
        self.assertEqual(self.posthog.trades, [])
        self.assertEqual(self.posthog.requests, [])
        # Written as it was, read time included, and published under a name of
        # its own, so it never outranks a newer read for the pull request check.
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), earlier)
        self.assertEqual(
            self.output.read_text(encoding="utf-8"),
            "written=true\nartifact=posthog-flag-keys-reused\n",
        )
        self.assertEqual(
            run.lines,
            [
                "Reusing the snapshot read at 2026-12-07T11:30:00Z, 30 minutes ago, "
                "so PostHog was not asked.",
                "Nor was it asked whether it still trusts this job in both projects; "
                "every run that reads PostHog checks that, the schedule included.",
                "Prod: 2 flags defined, 1 outside local evaluation.",
                "Dev: 1 flags defined, 0 outside local evaluation.",
                "Snapshot written.",
            ],
        )

    def test_an_older_snapshot_is_read_again(self):
        self.previous(
            snapshot_doc(
                {"a-flag"},
                {"a-flag"},
                read_at=NOW - datetime.timedelta(minutes=30, seconds=1),
            )
        )

        run = Run(self.env, transport=self.posthog)
        document = json.loads(self.path.read_text(encoding="utf-8"))

        self.assertEqual(run.code, 0)
        self.assertEqual(len(self.posthog.trades), 2)
        self.assertEqual(document["read_at"], "2026-12-07T12:00:00Z")
        self.assertEqual(
            run.lines[0],
            (
                "The newest earlier snapshot was read at 2026-12-07T11:29:59Z, not in "
                "the last 30 minutes, so PostHog is read again."
            ),
        )

    def test_a_chain_of_pushes_still_reads_posthog_every_30_minutes(self):
        # Push one reuses a snapshot read 20 minutes earlier. Push two comes 15
        # minutes later and finds push one's copy: 35 minutes since PostHog
        # was read, however recently it was published.
        self.previous(
            snapshot_doc(
                {"a-flag"}, {"a-flag"}, read_at=NOW - datetime.timedelta(minutes=20)
            )
        )
        Run(self.env, transport=self.posthog)
        self.assertEqual(self.posthog.trades, [])
        self.previous(self.path.read_text(encoding="utf-8"))

        later = NOW + datetime.timedelta(minutes=15)
        code = ffc.run(
            self.env, now=later, out=lambda line: None, transport=self.posthog
        )

        self.assertEqual(code, 0)
        self.assertEqual(len(self.posthog.trades), 2)
        self.assertEqual(
            json.loads(self.path.read_text(encoding="utf-8"))["read_at"],
            "2026-12-07T12:15:00Z",
        )

    def test_a_snapshot_it_cannot_use_is_read_again(self):
        good = snapshot_doc(
            {"a-flag"}, {"a-flag"}, read_at=NOW - datetime.timedelta(minutes=5)
        )
        unreadable = (
            "The newest earlier snapshot is unreadable, so PostHog is read again."
        )
        cases = {
            "not JSON": ("{", unreadable),
            "another version": ({**good, "version": 2}, unreadable),
            "a key where a digest goes": (
                {
                    **good,
                    "projects": {
                        **good["projects"],
                        "dev": {"defined": ["a-flag"], "not_local": []},
                    },
                },
                unreadable,
            ),
            "a project missing": (
                {**good, "projects": {"prod": good["projects"]["prod"]}},
                unreadable,
            ),
            "dated after now": (
                snapshot_doc(
                    {"a-flag"}, {"a-flag"}, read_at=NOW + datetime.timedelta(minutes=1)
                ),
                "The newest earlier snapshot was read at 2026-12-07T12:01:00Z, not in "
                "the last 30 minutes, so PostHog is read again.",
            ),
        }
        for name, (document, why) in cases.items():
            with self.subTest(name):
                self.previous(document)
                posthog = FakePostHog(self.posthog.pages)

                run = Run(self.env, transport=posthog)
                written = json.loads(self.path.read_text(encoding="utf-8"))

                self.assertEqual(run.code, 0)
                self.assertEqual(run.lines[0], why)
                self.assertEqual(len(posthog.trades), 2)
                self.assertEqual(written["read_at"], "2026-12-07T12:00:00Z")

    def test_with_no_earlier_snapshot_it_reads_posthog_and_says_nothing_of_one(self):
        # A push whose download step found nothing, and every scheduled run.
        self.env["FLAG_SNAPSHOT_PREVIOUS_PATH"] = str(
            self.dir / "previous" / "posthog-flag-keys.json"
        )

        run = Run(self.env, transport=self.posthog)

        self.assertEqual(run.code, 0)
        self.assertEqual(len(self.posthog.trades), 2)
        self.assertEqual(
            [line for line in run.lines if not line.startswith("::add-mask::")],
            [
                "Prod: 4 flags defined, 3 outside local evaluation.",
                "Dev: 1 flags defined, 0 outside local evaluation.",
                "Snapshot written.",
            ],
        )

    def test_a_reused_snapshot_carries_only_what_the_check_reads(self):
        earlier = snapshot_doc(
            {"a-flag"}, {"a-flag"}, read_at=NOW - datetime.timedelta(minutes=1)
        )
        self.previous(
            {
                **earlier,
                "note": "someone@example.com",
                "projects": {
                    **earlier["projects"],
                    "staging": {"defined": [], "not_local": []},
                },
            }
        )

        Run(self.env, transport=self.posthog)

        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), earlier)


class TestTransport(unittest.TestCase):
    def test_a_failed_request_names_nothing(self):
        secret = "phA_" + "s" * 40
        url = f"https://eu.posthog.com/api/projects/1/feature_flags/?token={secret}"
        opener = mock.Mock()
        opener.open.side_effect = urllib.error.URLError(f"failed to reach {url}")
        with mock.patch.object(ffc.urllib.request, "build_opener", return_value=opener):
            with self.assertRaises(ffc.SnapshotError) as raised:
                ffc.urllib_transport(url, {"Authorization": f"Bearer {secret}"})

        self.assertEqual(str(raised.exception), "Could not reach PostHog.")

    def test_a_flag_list_error_keeps_only_its_status(self):
        opener = mock.Mock()
        opener.open.side_effect = urllib.error.HTTPError(
            "https://x", 403, "Forbidden", {}, io.BytesIO(b'{"detail": "x"}')
        )
        with mock.patch.object(ffc.urllib.request, "build_opener", return_value=opener):
            response = ffc.urllib_transport("https://eu.posthog.com/x", {})

        self.assertEqual((response.status, response.body), (403, b""))
        self.assertEqual(opener.open.call_args.args[0].get_method(), "GET")

    def test_a_token_exchange_error_keeps_its_body_for_the_error_code(self):
        refusal = b'{"error_code": "workload_no_matching_policy"}'
        opener = mock.Mock()
        opener.open.side_effect = urllib.error.HTTPError(
            "https://x", 400, "Bad Request", {}, io.BytesIO(refusal)
        )
        with mock.patch.object(ffc.urllib.request, "build_opener", return_value=opener):
            response = ffc.urllib_transport(TOKEN_URL, {}, b"grant_type=x")

        self.assertEqual((response.status, response.body), (400, refusal))
        request = opener.open.call_args.args[0]
        self.assertEqual(
            (request.get_method(), request.data), ("POST", b"grant_type=x")
        )

    def test_a_redirect_is_refused(self):
        handler = ffc._NoRedirects()

        with self.assertRaises(ffc.SnapshotError):
            handler.redirect_request(
                None, None, 302, "Found", {}, "https://elsewhere.example/"
            )

    def test_the_opener_has_no_proxy_and_no_redirects(self):
        proxy_env = {
            "https_proxy": "http://proxy.invalid:3128",
            "HTTPS_PROXY": "http://proxy.invalid:3128",
        }
        with mock.patch.dict(ffc.os.environ, proxy_env), mock.patch.object(
            ffc.urllib.request, "build_opener"
        ) as build:
            build.return_value.open.side_effect = urllib.error.HTTPError(
                "https://x", 500, "x", {}, None
            )
            ffc.urllib_transport("https://eu.posthog.com/x", {})

        handlers = build.call_args.args
        proxy = next(
            h for h in handlers if isinstance(h, ffc.urllib.request.ProxyHandler)
        )
        self.assertEqual(proxy.proxies, {})
        self.assertTrue(any(isinstance(h, ffc._NoRedirects) for h in handlers))


class TestAnnotations(unittest.TestCase):
    def test_a_message_cannot_start_another_command(self):
        line = ffc._annotation("error", "a b,c:d.py", 3, "50%\n::add-mask::x\r")

        self.assertEqual(
            line, "::error file=a_b_c_d.py,line=3::50%25%0A::add-mask::x%0D"
        )


def load(path: pathlib.Path) -> dict:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    # YAML 1.1 reads the `on:` key as True.
    document["on"] = document.pop(True, document.get("on"))
    return document


PINNED = re.compile(r"^[\w.-]+/[\w.-]+(/[\w./-]+)?@[0-9a-f]{40}$")


def pr_check_download() -> dict:
    """The pull request check's step that finds and downloads the snapshot."""
    (job,) = load(CI_WORKFLOW)["jobs"].values()
    return next(
        step for step in job["steps"] if "gh run download" in step.get("run", "")
    )


class TestWorkflows(unittest.TestCase):
    def test_the_pull_request_check_holds_no_secret(self):
        text = CI_WORKFLOW.read_text(encoding="utf-8")
        workflow = load(CI_WORKFLOW)
        (job,) = workflow["jobs"].values()

        self.assertNotIn("secrets.", text)
        self.assertEqual(set(workflow["on"]), {"pull_request", "merge_group"})
        self.assertEqual(workflow["permissions"], {})
        self.assertEqual(job["permissions"], {"contents": "read", "actions": "read"})
        self.assertNotIn("environment", job)
        check = next(
            step
            for step in job["steps"]
            if step.get("env", {}).get("FLAG_CHECK_MODE") == "check"
        )
        self.assertEqual(
            check["run"], "python3 -I .github/workflows/scripts/feature_flag_check.py"
        )

    def test_it_only_trusts_snapshots_from_dev_or_master(self):
        text = CI_WORKFLOW.read_text(encoding="utf-8")

        self.assertIn('.headBranch == "dev" or .headBranch == "master"', text)
        self.assertIn(
            '.event == "push" or .event == "schedule" or .event == "workflow_dispatch"',
            text,
        )
        self.assertIn("--workflow platform-feature-flags-snapshot.yml", text)
        self.assertIn("--name posthog-flag-keys", text)

    def test_the_snapshot_runs_only_on_trusted_events(self):
        workflow = load(SNAPSHOT_WORKFLOW)

        self.assertEqual(workflow["name"], ffc.SNAPSHOT_WORKFLOW)
        self.assertEqual(set(workflow["on"]), {"push", "schedule", "workflow_dispatch"})
        self.assertEqual(workflow["on"]["push"]["branches"], ["master", "dev"])
        self.assertEqual(workflow["on"]["schedule"], [{"cron": "*/30 * * * *"}])
        self.assertEqual(workflow["permissions"], {})

    def test_a_push_never_cancels_a_scheduled_or_manual_read(self):
        concurrency = load(SNAPSHOT_WORKFLOW)["concurrency"]

        # One group per event as well as per branch, so a push only replaces
        # an older push: it might reuse a snapshot rather than read PostHog.
        self.assertEqual(
            concurrency["group"],
            "${{ github.workflow }}-${{ github.ref }}-${{ github.event_name }}",
        )
        self.assertIs(concurrency["cancel-in-progress"], True)

    def test_only_the_snapshot_job_can_get_a_posthog_token(self):
        text = SNAPSHOT_WORKFLOW.read_text(encoding="utf-8")
        workflow = load(SNAPSHOT_WORKFLOW)
        snapshot, drift = workflow["jobs"]["snapshot"], workflow["jobs"]["drift"]

        # No key anywhere: PostHog trusts the job in its environment instead.
        self.assertNotIn("secrets.", text)
        self.assertEqual(snapshot["environment"], ffc.SNAPSHOT_ENVIRONMENT)
        self.assertIn(
            "github.repository == 'Significant-Gravitas/AutoGPT'", snapshot["if"]
        )
        self.assertIn("refs/heads/dev", snapshot["if"])
        self.assertIn("refs/heads/master", snapshot["if"])
        self.assertEqual(
            snapshot["permissions"],
            {"contents": "read", "actions": "read", "id-token": "write"},
        )
        self.assertEqual(drift["permissions"], {"contents": "read"})
        self.assertNotIn("environment", drift)

    def test_only_a_push_looks_for_a_snapshot_to_reuse(self):
        steps = load(SNAPSHOT_WORKFLOW)["jobs"]["snapshot"]["steps"]
        (checkout, download, reader, publish) = steps

        self.assertTrue(checkout["uses"].startswith("actions/checkout@"))
        self.assertIn("gh run download", download["run"])
        self.assertEqual(download["if"], "github.event_name == 'push'")
        self.assertEqual(reader["env"]["FLAG_CHECK_MODE"], "snapshot")
        self.assertEqual(
            reader["env"]["FLAG_SNAPSHOT_PREVIOUS_PATH"],
            download["env"]["SNAPSHOT_DIR"] + "/posthog-flag-keys.json",
        )
        self.assertTrue(publish["uses"].startswith("actions/upload-artifact@"))
        # The pull request check's own script, so the same snapshot counts.
        self.assertEqual(download["run"], pr_check_download()["run"])

    def test_only_a_fresh_read_is_published_under_the_name_others_take(self):
        workflow = load(SNAPSHOT_WORKFLOW)
        snapshot, drift = workflow["jobs"]["snapshot"], workflow["jobs"]["drift"]
        download, publish = snapshot["steps"][1], snapshot["steps"][3]
        pr_download = pr_check_download()
        (drift_download,) = [
            step
            for step in drift["steps"]
            if step.get("uses", "").startswith("actions/download-artifact@")
        ]

        # The script names the artifact: SNAPSHOT_ARTIFACT for a fresh read,
        # REUSED_ARTIFACT for a reused copy, which only its own drift job takes.
        self.assertEqual(publish["with"]["name"], "${{ steps.read.outputs.artifact }}")
        self.assertIs(publish["with"]["overwrite"], True)
        self.assertEqual(
            snapshot["outputs"]["artifact"], "${{ steps.read.outputs.artifact }}"
        )
        self.assertEqual(
            drift_download["with"]["name"], "${{ needs.snapshot.outputs.artifact }}"
        )
        for step in (download, pr_download):
            self.assertIn(f"artifacts?name={ffc.SNAPSHOT_ARTIFACT}&", step["run"])
            self.assertRegex(step["run"], rf"--name {ffc.SNAPSHOT_ARTIFACT} ")
            self.assertNotIn(ffc.REUSED_ARTIFACT, step["run"])
        self.assertNotEqual(ffc.REUSED_ARTIFACT, ffc.SNAPSHOT_ARTIFACT)

    def test_each_try_downloads_into_a_folder_of_its_own(self):
        # gh never overwrites a file, so half a download from one try would
        # make the next fail; only the snapshot chosen is moved into place.
        script = pr_check_download()["run"]

        self.assertIn('attempt="$RUNNER_TEMP/flag-snapshot-from-$run_id"', script)
        self.assertIn('--name posthog-flag-keys --dir "$attempt"', script)
        self.assertIn('mv "$best/posthog-flag-keys.json" "$SNAPSHOT_DIR/"', script)

    def test_every_page_of_the_artifact_list_is_read(self):
        # Same-name uploads from runs that don't count can't fill the first
        # page and push an eligible snapshot out of sight.
        self.assertIn(
            'gh api --paginate "repos/$GITHUB_REPOSITORY/actions/artifacts'
            '?name=posthog-flag-keys&per_page=100"',
            pr_check_download()["run"],
        )

    def test_the_run_list_reaches_past_any_burst_of_pushes(self):
        # The run that published the newest read must still be in the list.
        # A read happens at least every 30 minutes, so 100 runs is plenty.
        limits = re.findall(r"--limit (\d+)", pr_check_download()["run"])

        self.assertEqual(len(limits), 1)
        self.assertGreaterEqual(int(limits[0]), 100)

    def test_every_action_is_pinned_and_checkout_keeps_no_token(self):
        for path in (CI_WORKFLOW, SNAPSHOT_WORKFLOW):
            for job in load(path)["jobs"].values():
                for step in job["steps"]:
                    if "uses" not in step:
                        continue
                    with self.subTest(path=path.name, step=step["uses"]):
                        self.assertRegex(step["uses"], PINNED)
                        if step["uses"].startswith("actions/checkout@"):
                            self.assertIs(step["with"]["persist-credentials"], False)


def at(minute: int) -> str:
    return f"2026-12-24T12:{minute:02d}:00Z"


def snapshot_run(run_id: int, branch: str, event: str, started: str) -> dict:
    """A run as `gh run list --json databaseId,headBranch,event,startedAt`
    gives it. GitHub moves startedAt to the start of a re-run."""
    return {
        "databaseId": run_id,
        "headBranch": branch,
        "event": event,
        "startedAt": started,
    }


def snapshot_artifact(run_id: int, created: str = at(0), expired: bool = False) -> dict:
    """A posthog-flag-keys artifact as GitHub's artifact list gives it."""
    return {
        "name": "posthog-flag-keys",
        "created_at": created,
        "expired": expired,
        "workflow_run": {"id": run_id, "head_branch": "dev"},
    }


@unittest.skipUnless(shutil.which("jq"), "needs jq, which GitHub's runners have")
class TestSnapshotDiscovery(unittest.TestCase):
    """The download step's own jq programs, run on made-up GitHub answers.
    gh's --jq is gojq; the programs use only what both implement."""

    def setUp(self):
        script = pr_check_download()["run"]
        self.runs_filter, self.artifacts_filter = re.findall(r"--jq '([^']*)'", script)
        self.pick, self.fallback = re.findall(
            r"""jq -rn --argjson started "\$eligible" '([^']*)'""", script
        )

    def jq(self, program: str, data: str, *options: str) -> str:
        return subprocess.run(
            ["jq", *options, program],
            input=data,
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    def started(self, runs: list) -> str:
        return self.jq(self.runs_filter, json.dumps(runs), "-c").strip()

    def candidates(self, runs: list, artifacts: list) -> list[int]:
        """The runs whose snapshots the step downloads to compare, in order."""
        listed = self.jq(
            self.artifacts_filter, json.dumps({"artifacts": artifacts}), "-c"
        )
        picked = self.jq(
            self.pick, listed, "-rn", "--argjson", "started", self.started(runs)
        )
        return [int(line) for line in picked.split()]

    def test_only_runs_on_dev_or_master_by_a_push_the_schedule_or_by_hand_count(self):
        runs = [
            snapshot_run(1, "dev", "push", at(1)),
            snapshot_run(2, "dev", "pull_request", at(2)),  # a fork's dev
            snapshot_run(3, "master", "schedule", at(3)),
            snapshot_run(4, "feature", "push", at(4)),
            snapshot_run(5, "master", "workflow_dispatch", at(5)),
        ]

        self.assertEqual(
            json.loads(self.started(runs)), {"1": at(1), "3": at(3), "5": at(5)}
        )

    def test_unexpired_uploads_of_eligible_runs_newest_first(self):
        runs = [snapshot_run(n, "dev", "push", at(n)) for n in (1, 3, 5)]
        runs.append(snapshot_run(2, "dev", "pull_request", at(2)))
        artifacts = [
            snapshot_artifact(1, at(10)),
            snapshot_artifact(2, at(40)),  # a pull request's own upload
            snapshot_artifact(3, at(30), expired=True),
            snapshot_artifact(5, at(20)),
        ]

        self.assertEqual(self.candidates(runs, artifacts), [5, 1])

    def test_five_runs_are_compared_and_a_run_that_uploaded_twice_once(self):
        runs = [snapshot_run(n, "master", "schedule", at(n)) for n in range(1, 9)]
        artifacts = [snapshot_artifact(n, at(n)) for n in range(1, 9)]
        artifacts.append(snapshot_artifact(8, at(30)))  # run 8, published again

        self.assertEqual(self.candidates(runs, artifacts), [8, 7, 6, 5, 4])

    def test_pushes_that_reused_a_snapshot_do_not_hide_it(self):
        # Thirty newer pushes that published only the reused name have no
        # posthog-flag-keys artifact, so they never crowd the read out.
        runs = [snapshot_run(100 + n, "dev", "push", at(30 + n)) for n in range(30)]
        runs.append(snapshot_run(1, "master", "schedule", at(0)))

        tried = self.candidates(runs, [snapshot_artifact(1)])

        self.assertEqual(tried, [1])

    def test_without_the_artifact_list_the_newest_eligible_runs_are_tried(self):
        runs = [snapshot_run(n, "master", "schedule", at(n)) for n in range(1, 8)]
        runs.append(snapshot_run(9, "dev", "pull_request", at(9)))
        runs.append(snapshot_run(3, "master", "schedule", at(50)))  # re-run last

        picked = self.jq(
            self.fallback, "", "-rn", "--argjson", "started", self.started(runs)
        )

        self.assertEqual([int(n) for n in picked.split()], [3, 7, 6, 5, 4])

    def test_without_an_eligible_artifact_nothing_is_tried(self):
        pull_request_only = [snapshot_artifact(2)]

        self.assertEqual(
            self.candidates([snapshot_run(1, "dev", "push", at(1))], pull_request_only),
            [],
        )
        self.assertEqual(self.candidates([], []), [])


def find_bash() -> str | None:
    """Git's bash on Windows, never the WSL launcher; bash elsewhere."""
    if os.name == "nt":
        root = pathlib.Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        git_bash = root / "Git" / "bin" / "bash.exe"
        return str(git_bash) if git_bash.is_file() else None
    return shutil.which("bash")


# Serves made-up GitHub answers from $FAKE and records every download. A run
# with a `broken-<id>` file writes half a snapshot, then fails. Like gh, a
# download never overwrites a file that is already there.
FAKE_GH = r"""#!/usr/bin/env bash
set -euo pipefail
args=("$@")
filter=""
dir=""
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in
    --jq) filter="${args[i + 1]}" ;;
    --dir) dir="${args[i + 1]}" ;;
  esac
done
case "$1 $2" in
  "run list") jq -c "$filter" "$FAKE/runs.json" ;;
  "api --paginate")
    if [ -f "$FAKE/artifact-list-down" ]; then
      echo "HTTP 502: Bad Gateway" >&2
      exit 1
    fi
    jq -c "$filter" "$FAKE/artifacts.json"
    ;;
  "run download")
    echo "$3" >> "$FAKE/tried"
    mkdir -p "$dir"
    if [ -e "$dir/posthog-flag-keys.json" ]; then
      echo "error extracting zip: posthog-flag-keys.json: file exists" >&2
      exit 1
    fi
    if [ -f "$FAKE/broken-$3" ]; then
      echo '{"version": 1, "read_' > "$dir/posthog-flag-keys.json"
      exit 1
    fi
    if [ ! -f "$FAKE/snapshot-$3.json" ]; then
      echo "no artifact matches any of the names or patterns provided" >&2
      exit 1
    fi
    cp "$FAKE/snapshot-$3.json" "$dir/posthog-flag-keys.json"
    ;;
  *) echo "unexpected gh call: $*" >&2; exit 2 ;;
esac
"""

# Windows jq ends its lines with \r\n; GitHub's runners don't.
JQ_SHIM = r"""#!/usr/bin/env bash
set -o pipefail
"$REAL_JQ" "$@" | tr -d '\r'
"""


@unittest.skipUnless(
    shutil.which("jq") and find_bash(), "needs bash and jq, which GitHub's runners have"
)
class TestSnapshotDownloadScript(unittest.TestCase):
    """The download step's whole script, run by bash against a fake gh."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        root = pathlib.Path(self._dir.name)
        self.fake = root / "fake"
        self.fake.mkdir()
        self.temp = root / "runner-temp"
        self.temp.mkdir()
        self.bin = root / "bin"
        self.bin.mkdir()
        for name, text in (("gh", FAKE_GH), ("jq", JQ_SHIM)):
            (self.bin / name).write_text(text, encoding="utf-8", newline="\n")
            (self.bin / name).chmod(0o755)
        self.script = root / "download.sh"
        self.script.write_text(
            pr_check_download()["run"], encoding="utf-8", newline="\n"
        )

    def github(
        self, runs: list, artifacts: list, reads: dict, broken=(), list_down=False
    ) -> None:
        """Runs, the artifact list, and for each run in *reads* a snapshot
        PostHog was read for at that time."""
        (self.fake / "runs.json").write_text(json.dumps(runs), encoding="utf-8")
        (self.fake / "artifacts.json").write_text(
            json.dumps({"artifacts": artifacts}), encoding="utf-8"
        )
        for run_id, read_at in reads.items():
            document = snapshot_doc({f"flag-{run_id}"}, {f"flag-{run_id}"})
            document["read_at"] = read_at
            (self.fake / f"snapshot-{run_id}.json").write_text(
                json.dumps(document), encoding="utf-8"
            )
        for run_id in broken:
            (self.fake / f"broken-{run_id}").write_text("", encoding="utf-8")
        if list_down:
            (self.fake / "artifact-list-down").write_text("", encoding="utf-8")

    def run_script(self) -> subprocess.CompletedProcess:
        def posix(path) -> str:
            return pathlib.Path(path).as_posix()

        env = {
            **os.environ,
            "FAKE_BIN": posix(self.bin),
            "FAKE": posix(self.fake),
            "REAL_JQ": posix(shutil.which("jq")),
            "GITHUB_REPOSITORY": "Significant-Gravitas/AutoGPT",
            "RUNNER_TEMP": posix(self.temp),
            "SNAPSHOT_DIR": posix(self.temp / "flag-snapshot"),
        }
        # The fakes go first on PATH from inside bash: Git's bash puts its
        # own folders ahead of whatever PATH it was started with.
        return subprocess.run(
            [
                find_bash(),
                "-ec",
                'PATH="$(cd "$FAKE_BIN" && pwd):$PATH"; . "$1"',
                "bash",
                posix(self.script),
            ],
            env=env,
            capture_output=True,
            text=True,
        )

    def tried(self) -> list[str]:
        path = self.fake / "tried"
        return path.read_text(encoding="utf-8").split() if path.exists() else []

    def used(self) -> str | None:
        """The read time of the snapshot the step left for the check."""
        path = self.temp / "flag-snapshot" / "posthog-flag-keys.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))["read_at"]

    def test_the_snapshot_read_last_wins_and_a_broken_download_is_passed_over(self):
        runs = [snapshot_run(n, "master", "schedule", at(n)) for n in (1, 2, 3)]
        artifacts = [snapshot_artifact(n, at(n)) for n in (1, 2, 3)]
        self.github(runs, artifacts, {1: at(1), 2: at(2), 3: at(3)}, broken=[3])

        result = self.run_script()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.tried(), ["3", "2", "1"])
        self.assertEqual(self.used(), at(2))
        self.assertEqual(
            result.stdout.splitlines()[-1],
            f"Using the snapshot PostHog was read for at {at(2)}.",
        )

    def test_a_re_run_of_only_the_drift_job_does_not_win_with_its_old_read(self):
        # Run 5's drift job was re-run at 12:40, which moved its start, but its
        # snapshot job and upload are from 12:05. Run 6 read PostHog at 12:06.
        runs = [
            snapshot_run(5, "master", "schedule", at(40)),
            snapshot_run(6, "master", "schedule", at(6)),
        ]
        artifacts = [snapshot_artifact(5, at(5)), snapshot_artifact(6, at(6))]
        self.github(runs, artifacts, {5: at(5), 6: at(6)})

        result = self.run_script()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.used(), at(6))

    def test_a_slow_upload_of_an_older_read_does_not_win(self):
        # Push 10 read PostHog at 12:00 but uploaded at 12:05; manual run 11,
        # started after a flag was created, read at 12:01 and uploaded at 12:02.
        runs = [
            snapshot_run(10, "dev", "push", at(0)),
            snapshot_run(11, "dev", "workflow_dispatch", at(1)),
        ]
        artifacts = [snapshot_artifact(10, at(5)), snapshot_artifact(11, at(2))]
        self.github(runs, artifacts, {10: at(0), 11: at(1)})

        result = self.run_script()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.used(), at(1))

    def test_a_snapshot_without_a_proper_read_time_is_passed_over(self):
        runs = [snapshot_run(n, "master", "schedule", at(n)) for n in (1, 2)]
        artifacts = [snapshot_artifact(n, at(n)) for n in (1, 2)]
        self.github(runs, artifacts, {1: at(1), 2: "9999-12-24 12:02::add-mask::x"})

        result = self.run_script()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.used(), at(1))
        self.assertNotIn("add-mask", result.stdout)

    def test_at_most_five_runs_are_tried_and_then_it_says_so(self):
        runs = [snapshot_run(n, "master", "schedule", at(n)) for n in range(1, 8)]
        artifacts = [snapshot_artifact(n, at(n)) for n in range(1, 8)]
        self.github(runs, artifacts, {}, broken=range(1, 8))

        result = self.run_script()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.tried(), ["7", "6", "5", "4", "3"])
        self.assertIsNone(self.used())
        self.assertEqual(
            result.stdout.splitlines()[-1], "No snapshot could be downloaded."
        )

    def test_when_the_artifact_list_fails_the_newest_runs_are_tried(self):
        runs = [snapshot_run(n, "master", "schedule", at(n)) for n in (1, 2, 3)]
        # Run 3 reused a snapshot, so it has no posthog-flag-keys to download.
        self.github(runs, [], {1: at(1), 2: at(2)}, list_down=True)

        result = self.run_script()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.tried(), ["3", "2", "1"])
        self.assertEqual(self.used(), at(2))

    def test_with_no_snapshot_published_nothing_is_downloaded(self):
        self.github([snapshot_run(1, "dev", "push", at(1))], [], {})

        result = self.run_script()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.tried(), [])
        self.assertEqual(
            result.stdout.splitlines(), ["No snapshot could be downloaded."]
        )


if __name__ == "__main__":
    unittest.main()
