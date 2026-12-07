"""Tests for release_discord_post.py and platform-release-announce.yml.

GitHub and Discord are faked at the HTTP layer, so nothing here touches the
network.
"""

import datetime
import io
import json
import pathlib
import re
import tempfile
import unittest
import urllib.parse
from unittest import mock

import yaml

import release_discord_post as rdp

SCRIPTS = pathlib.Path(__file__).resolve().parent
FIXTURES = SCRIPTS / "fixtures" / "release_notes"
WORKFLOW = SCRIPTS.parent / "platform-release-announce.yml"

TAG = "autogpt-platform-beta-v0.12.1"
TOKEN = "T0k3n" + "x" * 63
WEBHOOK = f"https://discord.com/api/webhooks/123456789012345678/{TOKEN}"
ALERT_ROLE = "1143463625097494538"
NOW = datetime.datetime(2026, 12, 6, 12, 0, tzinfo=datetime.timezone.utc)
HIGHLIGHTS_BODY = (
    "## ✨ Highlights\n\n"
    "- **Faster sign-up.** Fewer steps. (#1)\n"
    "- **More tools.** Otto connects to more services. (#2)\n\n"
    "---\n\n"
    "## 🔥 What's New?\n\n"
    "### Bug Fixes\n"
    "- **#3** - Fix a typo (by @contributor)\n"
)


def fixture(version: str) -> str:
    return (FIXTURES / f"{version}.md").read_text(encoding="utf-8")


def body_with_highlights(*bullets: str) -> str:
    return "## ✨ Highlights\n\n" + "\n".join(f"- {b}" for b in bullets) + "\n\n---\n"


def description(rendered: rdp.Rendered) -> str:
    return (rendered.embed or {}).get("description", "")


class FakeWorld:
    """GitHub's REST API and a Discord channel webhook, in memory."""

    def __init__(self) -> None:
        self.releases: dict[str, dict] = {}
        self.deployments: list[dict] = []
        self.statuses: dict[int, list[dict]] = {}
        self.messages: dict[str, dict] = {}
        self.calls: list[tuple[str, str]] = []
        self.next_id = 1
        self.next_message = 900000000000000001
        # Failure injection.
        self.create_mode = "ok"  # ok, refuse, timeout, 500, 429
        self.rate_limits = 0  # how many 429s before an answer
        self.retry_after = 0.5
        self.status_write_failures = 0
        self.force_mentions: dict | None = None

    # -- setup helpers --

    def add_release(self, tag: str = TAG, body: str = HIGHLIGHTS_BODY, **extra) -> dict:
        release = {
            "id": self.next_id,
            "tag_name": tag,
            "body": body,
            "draft": False,
            "prerelease": False,
            "published_at": "2026-12-06T11:00:00Z",
        }
        release.update(extra)
        self.next_id += 1
        self.releases[tag] = release
        return release

    def add_record(self, tag: str, release_id: int, *descriptions: str, creator: str = rdp.BOT_LOGIN,
                   environment: str = "discord-announcements-test-record", created_at: str = "2026-12-06T11:00:01Z") -> int:
        deployment_id = self.next_id
        self.next_id += 1
        self.deployments.append({
            "id": deployment_id, "ref": tag, "task": rdp.TASK, "environment": environment,
            "payload": {"release_id": release_id}, "creator": {"login": creator}, "created_at": created_at,
        })
        # Newest first, as GitHub returns them.
        self.statuses[deployment_id] = [
            {"description": d, "state": "success", "creator": {"login": creator}} for d in reversed(descriptions)
        ]
        return deployment_id

    def add_message(self, content: str = "old", embeds=None) -> str:
        message_id = str(self.next_message)
        self.next_message += 1
        self.messages[message_id] = {"content": content, "embeds": embeds or []}
        return message_id

    def newest_state(self, deployment_id: int) -> str:
        return self.statuses[deployment_id][0]["description"] if self.statuses[deployment_id] else ""

    # -- transport --

    def transport(self, method, url, headers, body):
        payload = json.loads(body) if body else None
        if url.startswith(rdp.GITHUB_API):
            return self._github(method, url[len(rdp.GITHUB_API):], payload, headers)
        if url.startswith(rdp.DISCORD_API):
            return self._discord(method, url[len(rdp.DISCORD_API):], payload)
        raise AssertionError(f"unexpected URL {url}")

    def _json(self, status, data):
        return rdp.Response(status, json.dumps(data).encode())

    def _github(self, method, path, payload, headers):
        assert headers["Authorization"] == "Bearer ghs_test"
        prefix = f"/repos/{rdp.REPOSITORY}/"
        assert path.startswith(prefix), path
        path = path[len(prefix):]
        parsed = urllib.parse.urlsplit(path)
        query = dict(urllib.parse.parse_qsl(parsed.query))
        self.calls.append((method, "github:" + parsed.path))
        if method == "GET" and parsed.path.startswith("releases/tags/"):
            release = self.releases.get(urllib.parse.unquote(parsed.path[len("releases/tags/"):]))
            if release is None or release["draft"]:
                return self._json(404, {"message": "Not Found"})
            return self._json(200, release)
        if method == "GET" and parsed.path == "deployments":
            found = [d for d in self.deployments
                     if d["ref"] == query["ref"] and d["task"] == query["task"] and d["environment"] == query["environment"]]
            return self._json(200, list(reversed(found)))
        match = re.fullmatch(r"deployments/([0-9]+)/statuses", parsed.path)
        if method == "GET" and match:
            return self._json(200, self.statuses.get(int(match[1]), []))
        if method == "POST" and parsed.path == "deployments":
            assert payload["auto_merge"] is False and payload["required_contexts"] == []
            deployment_id = self.next_id
            self.next_id += 1
            self.deployments.append({
                "id": deployment_id, "ref": payload["ref"], "task": payload["task"],
                "environment": payload["environment"], "payload": payload["payload"],
                "creator": {"login": rdp.BOT_LOGIN}, "created_at": "2026-12-06T12:00:00Z",
            })
            self.statuses[deployment_id] = []
            return self._json(201, {"id": deployment_id})
        if method == "POST" and match:
            assert payload["auto_inactive"] is False, "every status must send auto_inactive: false"
            if self.status_write_failures and payload["description"].startswith("v1 posted"):
                self.status_write_failures -= 1
                return self._json(502, {"message": "Bad Gateway"})
            self.statuses[int(match[1])].insert(0, {
                "description": payload["description"], "state": payload["state"],
                "environment_url": payload.get("environment_url"), "creator": {"login": rdp.BOT_LOGIN},
            })
            return self._json(201, {})
        raise AssertionError(f"unexpected GitHub call {method} {path}")

    def _discord(self, method, path, payload):
        base = f"/webhooks/123456789012345678/{TOKEN}"
        assert path.startswith(base), "the script must build Discord URLs from the webhook"
        rest = path[len(base):]
        self.calls.append((method, "discord:" + re.sub(r"[0-9]{17,20}", "<id>", rest)))
        if self.rate_limits:
            self.rate_limits -= 1
            return self._json(429, {"retry_after": self.retry_after, "global": False})
        if method == "GET" and rest == "":
            return self._json(200, {"guild_id": "223456789012345678", "channel_id": "323456789012345678"})
        if method == "POST" and rest == "?wait=true":
            if self.create_mode == "refuse":
                return self._json(400, {"message": "Invalid Form Body"})
            if self.create_mode == "timeout":
                raise rdp.TransportError()
            if self.create_mode == "500":
                return self._json(500, {"message": "oops"})
            message_id = self.add_message(payload["content"], payload["embeds"])
            return self._json(200, self._message(message_id, payload))
        match = re.fullmatch(r"/messages/([0-9]+)", rest)
        if match and match[1] not in self.messages:
            return self._json(404, {"message": "Unknown Message"})
        if method == "PATCH" and match:
            assert "content" not in payload, "edits must never send content"
            self.messages[match[1]]["embeds"] = payload["embeds"]
            return self._json(200, self._message(match[1], payload))
        if method == "DELETE" and match:
            del self.messages[match[1]]
            return rdp.Response(204, b"")
        raise AssertionError(f"unexpected Discord call {method} {rest}")

    def _message(self, message_id, payload):
        allowed = payload.get("allowed_mentions", {})
        content = self.messages[message_id]["content"]
        roles = [r for r in re.findall(r"<@&([0-9]+)>", content) if r in allowed.get("roles", [])]
        message = {"id": message_id, "mention_everyone": False, "mentions": [], "mention_roles": roles}
        if self.force_mentions:
            message.update(self.force_mentions)
        return message


def env(**overrides) -> dict:
    base = {
        "ANNOUNCE_TAG": TAG,
        "ANNOUNCE_ACTION": "sync",
        "ANNOUNCE_EVENT": "published",
        "ANNOUNCE_ENVIRONMENT": "discord-announcements-test",
        "GITHUB_REPOSITORY": rdp.REPOSITORY,
        "GITHUB_REF": "refs/heads/master",
        "GH_TOKEN": "ghs_test",
        "DISCORD_WEBHOOK_URL": WEBHOOK,
        "GITHUB_RUN_ID": "42",
    }
    base.update(overrides)
    return base


class Runner:
    def __init__(self, world: FakeWorld) -> None:
        self.world = world
        self.out = io.StringIO()
        self.slept: list[float] = []

    def run(self, **overrides) -> int:
        self.out = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            summary = pathlib.Path(directory) / "summary.md"
            code = rdp.run(
                env(GITHUB_STEP_SUMMARY=str(summary), **overrides),
                transport=self.world.transport,
                out=self.out,
                sleep=self.slept.append,
                now=NOW,
            )
            self.summary = summary.read_text(encoding="utf-8") if summary.exists() else ""
        return code


# --- Rendering ---------------------------------------------------------------


class RenderFixtures(unittest.TestCase):
    VERSIONS = ("v0.8.3", "v0.9.0", "v0.10.0", "v0.11.1", "v0.11.3", "v0.12.0", "v0.12.1", "v0.12.2")

    def test_every_fixture_fits_discord(self):
        for version in self.VERSIONS:
            rendered = rdp.render(f"autogpt-platform-beta-{version}", fixture(version))
            self.assertIsNotNone(rendered.embed, version)
            self.assertTrue(rdp.embed_fits(rendered.embed), version)
            self.assertLessEqual(rdp.utf16_len(description(rendered)), rdp.DESCRIPTION_BUDGET, version)
            self.assertLess(rdp.utf16_len(rendered.content), 200, version)

    def test_which_section_is_used(self):
        for version, source in (
            ("v0.12.0", "highlights"), ("v0.12.1", "highlights"),
            ("v0.12.2", "features"), ("v0.11.3", "features"),
        ):
            rendered = rdp.render(f"autogpt-platform-beta-{version}", fixture(version))
            self.assertEqual(rendered.source, source, version)
        self.assertIsNone(rdp.render(TAG, "## Notes\n\nJust text.\n").embed)
        with mock.patch.object(rdp, "USE_PR_TITLE_FALLBACK", False):
            self.assertIsNone(rdp.render("autogpt-platform-beta-v0.12.2", fixture("v0.12.2")).embed)

    def test_highlights_stop_at_the_rule_and_keep_work_in_progress(self):
        text = description(rdp.render("autogpt-platform-beta-v0.12.0", fixture("v0.12.0")))
        self.assertIn("Work in progress:", text)
        self.assertNotIn("Security", text)
        self.assertNotIn("TRUST_X_FORWARDED_FOR", text)  # the breaking change stays in the notes

    def test_breaking_change_footer(self):
        for version, expected in (
            ("v0.12.0", True), ("v0.11.1", True), ("v0.10.0", True), ("v0.12.1", False), ("v0.12.2", False),
        ):
            embed = rdp.render(f"autogpt-platform-beta-{version}", fixture(version)).embed
            self.assertEqual("footer" in embed, expected, version)

    def test_fallback_items_are_plain_titles_with_their_pr(self):
        text = description(rdp.render("autogpt-platform-beta-v0.12.2", fixture("v0.12.2")))
        first = text.split("\n")[0]
        self.assertEqual(
            first,
            "- Otto drives the desktop browser through a fixed action set "
            "([#16861](https://github.com/Significant-Gravitas/AutoGPT/pull/16861))",
        )
        self.assertNotIn("@", text)
        self.assertNotIn("**", text)

    def test_long_highlights_are_cut_at_a_bullet(self):
        bullets = [f"**Item {i}.** " + "word " * 40 for i in range(60)]
        text = description(rdp.render(TAG, body_with_highlights(*bullets)))
        self.assertLessEqual(rdp.utf16_len(text), rdp.DESCRIPTION_BUDGET)
        self.assertTrue(text.endswith(rdp.MORE_LINE))
        for line in text.split("\n"):
            if line.startswith("- "):
                self.assertTrue(line.rstrip().endswith("word"), line[-30:])

    def test_fallback_is_capped_at_twelve(self):
        items = "\n".join(f"- **#{n}** - Feature {n} (by @contributor)" for n in range(1, 30))
        body = f"## 🔥 What's New?\n\n### New Features\n{items}\n"
        text = description(rdp.render(TAG, body))
        self.assertEqual(text.count("\n- ") + 1, 12)
        self.assertTrue(text.endswith(rdp.MORE_LINE))

    def test_digest_follows_only_the_post(self):
        base = rdp.render(TAG, HIGHLIGHTS_BODY).digest
        self.assertEqual(rdp.render(TAG, HIGHLIGHTS_BODY).digest, base)
        self.assertEqual(rdp.render(TAG, HIGHLIGHTS_BODY.replace("Fix a typo", "Fix two typos")).digest, base)
        self.assertNotEqual(rdp.render(TAG, HIGHLIGHTS_BODY.replace("Fewer steps", "Far fewer steps")).digest, base)
        self.assertRegex(base, r"^[0-9a-f]{64}$")


class ContentRule(unittest.TestCase):
    def test_content_comes_from_the_tag_alone(self):
        expected = (
            "**AutoGPT Platform v0.12.1 is out.** Full release notes: "
            "<https://github.com/Significant-Gravitas/AutoGPT/releases/tag/autogpt-platform-beta-v0.12.1>"
        )
        for body in (HIGHLIGHTS_BODY, fixture("v0.12.2"), "@everyone <@&1> **x**", None):
            self.assertEqual(rdp.render(TAG, body).content, expected)

    def test_edit_payload_has_no_content(self):
        rendered = rdp.render(TAG, HIGHLIGHTS_BODY)
        self.assertNotIn("content", rdp.payload_for_edit(rendered))
        self.assertEqual(rdp.payload_for_edit(rendered)["allowed_mentions"], {"parse": []})


class Mentions(unittest.TestCase):
    def test_mention_syntax_is_broken(self):
        text = description(rdp.render(TAG, body_with_highlights(
            "Hi @everyone and @here", "user <@123456789012345678>", "role <@&123456789012345678>",
            "channel <#123456789012345678> at <t:0> and <https://x.example>",
        )))
        self.assertNotIn("@everyone", text)
        self.assertNotIn("@here", text)
        self.assertNotRegex(text, r"<[@#t]")
        self.assertNotIn("x.example", text)

    def test_allowed_mentions_on_every_call(self):
        rendered = rdp.render(TAG, HIGHLIGHTS_BODY)
        self.assertEqual(rdp.payload_for_create(rendered, None)["allowed_mentions"], {"parse": []})
        with_ping = rdp.payload_for_create(rendered, ALERT_ROLE)
        self.assertEqual(with_ping["allowed_mentions"], {"parse": [], "roles": [ALERT_ROLE]})
        self.assertTrue(with_ping["content"].endswith(f"<@&{ALERT_ROLE}>"))
        self.assertEqual(rdp.payload_for_edit(rendered)["allowed_mentions"], {"parse": []})

    def test_post_check(self):
        clean = {"mention_everyone": False, "mentions": [], "mention_roles": []}
        self.assertTrue(rdp.check_mentions(clean, None, first_post=True))
        self.assertFalse(rdp.check_mentions({**clean, "mention_everyone": True}, None, first_post=True))
        self.assertFalse(rdp.check_mentions({**clean, "mentions": [{"id": "1"}]}, None, first_post=False))
        self.assertTrue(rdp.check_mentions({**clean, "mention_roles": [ALERT_ROLE]}, ALERT_ROLE, first_post=True))
        self.assertFalse(rdp.check_mentions({**clean, "mention_roles": ["1"]}, None, first_post=True))
        # An edit leaves the first post's role mention in content: not a failure.
        self.assertTrue(rdp.check_mentions({**clean, "mention_roles": [ALERT_ROLE]}, None, first_post=False))


class Links(unittest.TestCase):
    ALLOWED = (
        "https://github.com/Significant-Gravitas/AutoGPT/pull/16861",
        "https://github.com/Significant-Gravitas/AutoGPT/issues/12",
        "https://github.com/Significant-Gravitas/AutoGPT/releases/tag/autogpt-platform-beta-v0.12.1",
        "https://github.com/Significant-Gravitas/AutoGPT/compare/autogpt-platform-beta-v0.12.0...autogpt-platform-beta-v0.12.1",
        "https://github.com/Significant-Gravitas/AutoGPT/blob/master/docs/platform/client-ip.md",
        "https://github.com/Significant-Gravitas/AutoGPT/tree/dev/autogpt_platform",
        "https://github.com/Significant-Gravitas/AutoGPT/blob/master/docs/platform/getting-started.md#upgrading",
        "https://agpt.co", "https://agpt.co/", "https://docs.agpt.co/platform/x", "https://platform.agpt.co/library",
        "https://discord.gg/autogpt",
    )
    REFUSED = (
        "https://discord.gg/autogptfake",
        "https://github.com/Significant-Gravitas/AutoGPT/blob/0123456789abcdef0123456789abcdef01234567/x.md",
        "https://github.com/Significant-Gravitas/AutoGPT/archive/refs/heads/master.zip",
        "https://github.com/Significant-Gravitas/AutoGPT/releases/download/autogpt-platform-beta-v0.12.1/x.exe",
        "https://github.com/Significant-Gravitas/AutoGPT/wiki/Page",
        "https://github.com/Significant-Gravitas/AutoGPT/blob/master/../../other/repo",
        "https://github.com/Significant-Gravitas/AutoGPT/blob/master/%2e%2e/x",
        "https://agpt.co:8443/x", "https://agpt.co@evil.example/", "https://agpt.co\\evil",
        "https://agpt.co/redirect?to=https://evil.example", "https://аgpt.co/", "https://evil.agpt.co/",
        "http://agpt.co/", "https://github.com/Significant-Gravitas/AutoGPT-fork/pull/1",
        "https://github.com/someone/AutoGPT/pull/1",
    )

    def test_allowed_shapes(self):
        for url in self.ALLOWED:
            self.assertTrue(rdp.link_allowed(url), url)
            text = description(rdp.render(TAG, body_with_highlights(f"See [the page]({url}) now.")))
            self.assertIn(f"[the page]({url})", text, url)

    def test_refused_shapes(self):
        for url in self.REFUSED:
            self.assertFalse(rdp.link_allowed(url), url)
            rendered = rdp.render(TAG, body_with_highlights(f"See [the page]({url}) now.", f"Bare {url} too."))
            text = description(rendered)
            self.assertNotIn("](http", text.replace("](https://github.com/Significant-Gravitas/AutoGPT/pull/", ""), url)
            self.assertIn("See the page now.", text, url)

    def test_output_is_checked_not_the_input(self):
        for bullet in (
            "[https://evil.example](https://evil.example)",
            "go to https://ev<!-- -->il.example now",
            "[[nested](https://evil.example)](https://agpt.co)",
            r"\[x\](https://evil.example)",
            "[agpt.co](https://evil.example)",
        ):
            text = description(rdp.render(TAG, body_with_highlights(bullet, "**Kept.** Text.")))
            self.assertNotIn("evil", text, bullet)
            for target in re.findall(r"\]\(([^)]*)\)", text):
                self.assertTrue(rdp.link_allowed(target), (bullet, target))

    def test_link_text_naming_another_domain_is_not_a_link(self):
        text = description(rdp.render(TAG, body_with_highlights("[docs.agpt.co/fake](https://agpt.co/real)")))
        self.assertNotIn("](https://agpt.co/real)", text)


class FallbackTitles(unittest.TestCase):
    def render_title(self, title: str) -> str:
        body = f"## 🔥 What's New?\n\n### New Features\n- **#7** - {title} (by @contributor)\n"
        return description(rdp.render(TAG, body))

    def test_titles_are_inert(self):
        self.assertIn(r"\*\*bold\*\*", self.render_title("**bold** move"))
        self.assertIn(r"\`curl x \| sh\`", self.render_title("run `curl x | sh` to upgrade"))
        self.assertNotIn("```", self.render_title("```fence``` here"))
        self.assertNotIn("evil", self.render_title("see [this](https://evil.example)"))
        self.assertNotIn("://", self.render_title("bare https://evil.example url").replace(rdp.PULL_URL, ""))
        self.assertNotIn("‮", self.render_title("rtl ‮override"))

    def test_titles_are_capped(self):
        line = self.render_title("word " * 60)
        title = line.split(" ([#7]")[0][2:]
        self.assertLessEqual(len(title), rdp.FALLBACK_TITLE_CHARS)
        self.assertTrue(title.endswith("…"))


class Validation(unittest.TestCase):
    def test_tags(self):
        for tag in ("autogpt-platform-beta-v0.12.1", "autogpt-platform-beta-v0.12.2", "autogpt-platform-v1.0.0"):
            rdp.parse_tag(tag)
        for tag in (
            "preview-seed-fixture", "local-executor-v1.0.0", "v0.6.44", "autogpt-platform-beta-v1.2",
            "xautogpt-platform-beta-v1.2.3", "autogpt-platform-beta-v0.12.1\n", "autogpt-platform-beta-v0.١٢.1",
        ):
            with self.assertRaises(rdp.AnnounceError, msg=repr(tag)):
                rdp.parse_tag(tag)

    def test_minimum_version(self):
        world = FakeWorld()
        runner = Runner(world)
        self.assertEqual(runner.run(ANNOUNCE_TAG="autogpt-platform-beta-v0.12.0"), 1)
        self.assertEqual(world.calls, [])

    def test_inputs(self):
        world = FakeWorld()
        world.add_release()
        runner = Runner(world)
        for overrides in (
            {"ANNOUNCE_ACTION": "post"}, {"ANNOUNCE_EVENT": "created"}, {"ANNOUNCE_ENVIRONMENT": "production"},
            {"GITHUB_REF": "refs/heads/Master"}, {"GITHUB_REF": "refs/tags/master"},
            {"GITHUB_REPOSITORY": "someone/AutoGPT"}, {"DISCORD_WEBHOOK_URL": "https://evil.example/api/webhooks/1/x"},
        ):
            self.assertEqual(runner.run(**overrides), 1, overrides)
        self.assertEqual(world.calls, [])

    def test_a_newline_after_the_webhook_secret_is_ignored(self):
        world = FakeWorld()
        world.add_release()
        self.assertEqual(Runner(world).run(DISCORD_WEBHOOK_URL=WEBHOOK + "\r\n"), 0)
        self.assertEqual(len(world.messages), 1)

    def test_ids(self):
        self.assertIsNone(rdp.ID_RE.fullmatch("12345678901234567¹"))
        self.assertIsNotNone(rdp.ID_RE.fullmatch("123456789012345678"))

    def test_ping_role_must_be_allowed(self):
        self.assertEqual(rdp.ping_role_for({"DISCORD_PING_ROLE_ID": ALERT_ROLE}, "discord-announcements"), (ALERT_ROLE, False))
        self.assertEqual(rdp.ping_role_for({"DISCORD_PING_ROLE_ID": "123456789012345678"}, "discord-announcements"), (None, True))
        self.assertEqual(rdp.ping_role_for({"DISCORD_PING_ROLE_ID": ALERT_ROLE}, "discord-announcements-test"), (None, True))
        self.assertEqual(rdp.ping_role_for({}, "discord-announcements"), (None, False))


# --- The decision table ------------------------------------------------------


class Sync(unittest.TestCase):
    def setUp(self):
        self.world = FakeWorld()
        self.runner = Runner(self.world)

    def records(self):
        return [d for d in self.world.deployments if d["environment"] == "discord-announcements-test-record"]

    def test_not_configured_posts_nothing(self):
        self.world.add_release()
        self.assertEqual(self.runner.run(DISCORD_WEBHOOK_URL=""), 0)
        self.assertEqual(self.world.calls, [])
        self.assertIn("Not configured", self.runner.summary)

    def test_first_post_writes_the_record_first(self):
        self.world.add_release()
        self.assertEqual(self.runner.run(), 0)
        self.assertEqual(len(self.world.messages), 1)
        [record] = self.records()
        self.assertEqual(record["ref"], TAG)
        newest = self.world.newest_state(record["id"])
        self.assertRegex(newest, r"^v1 posted [0-9]{17,20} sha256:[0-9a-f]{64}$")
        order = [c for c in self.world.calls if c[0] == "POST"]
        self.assertEqual(order[0], ("POST", "github:deployments"))
        self.assertEqual(order[1][1], f"github:deployments/{record['id']}/statuses")  # pending
        self.assertEqual(order[2], ("POST", "discord:?wait=true"))
        [message] = self.world.messages.values()
        self.assertTrue(message["content"].startswith("**AutoGPT Platform v0.12.1 is out.**"))

    def test_a_second_event_for_the_same_post_does_nothing(self):
        self.world.add_release()
        self.runner.run(ANNOUNCE_EVENT="published")
        calls = len(self.world.calls)
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="released"), 0)
        self.assertEqual(len(self.world.messages), 1)
        self.assertNotIn(("PATCH", "discord:/messages/<id>"), self.world.calls[calls:])
        self.assertIn("Unchanged", self.runner.out.getvalue())

    def test_an_edit_to_the_highlights_edits_the_same_message(self):
        release = self.world.add_release()
        self.runner.run()
        [message_id] = self.world.messages
        release["body"] = HIGHLIGHTS_BODY.replace("Fewer steps", "Far fewer steps")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(list(self.world.messages), [message_id])
        self.assertIn("Far fewer steps", self.world.messages[message_id]["embeds"][0]["description"])
        self.assertTrue(self.world.messages[message_id]["content"].startswith("**AutoGPT Platform"))

    def test_an_edit_elsewhere_changes_nothing(self):
        release = self.world.add_release()
        self.runner.run()
        release["body"] = HIGHLIGHTS_BODY.replace("Fix a typo", "Fix two typos")
        calls = len(self.world.calls)
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        self.assertFalse([c for c in self.world.calls[calls:] if c[1].startswith("discord:")])

    def test_two_releases_keep_their_own_records(self):
        a = self.world.add_release("autogpt-platform-beta-v0.12.1")
        b = self.world.add_release("autogpt-platform-beta-v0.12.2", body=fixture("v0.12.2"))
        self.runner.run(ANNOUNCE_TAG=a["tag_name"])
        self.runner.run(ANNOUNCE_TAG=b["tag_name"])
        a["body"] = HIGHLIGHTS_BODY.replace("Fewer steps", "Far fewer steps")
        self.assertEqual(self.runner.run(ANNOUNCE_TAG=a["tag_name"], ANNOUNCE_EVENT="edited"), 0)
        b["body"] = fixture("v0.12.2").replace("Otto drives", "Otto now drives")
        self.assertEqual(self.runner.run(ANNOUNCE_TAG=b["tag_name"], ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(len(self.world.messages), 2)
        descriptions = [m["embeds"][0]["description"] for m in self.world.messages.values()]
        self.assertTrue(any("Far fewer steps" in d for d in descriptions))
        self.assertTrue(any("Otto now drives" in d for d in descriptions))

    def test_no_record_and_an_old_edit_does_nothing(self):
        self.world.add_release(published_at="2026-12-01T00:00:00Z")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(self.world.messages, {})

    def test_no_record_and_a_recent_edit_heals(self):
        self.world.add_release(published_at="2026-12-06T10:00:00Z")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(len(self.world.messages), 1)

    def test_deleted_in_discord_stays_deleted_until_a_sync(self):
        release = self.world.add_release()
        self.runner.run()
        self.world.messages.clear()
        release["body"] = HIGHLIGHTS_BODY.replace("Fewer steps", "Far fewer steps")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(self.world.messages, {})
        [record] = self.records()
        self.assertEqual(self.world.newest_state(record["id"]), "v1 removed")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(self.world.messages, {})
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="manual"), 0)
        self.assertEqual(len(self.world.messages), 1)
        self.assertEqual(len(self.records()), 1)

    def test_draft_then_published_again(self):
        release = self.world.add_release()
        self.runner.run()
        release["draft"] = True
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="unpublished"), 0)
        self.assertEqual(self.world.messages, {})
        release["draft"] = False
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="published"), 0)
        self.assertEqual(len(self.world.messages), 1)

    def test_deleted_release_removes_its_post(self):
        self.world.add_release()
        self.runner.run()
        del self.world.releases[TAG]
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="deleted"), 0)
        self.assertEqual(self.world.messages, {})

    def test_prerelease_is_not_posted_until_released(self):
        release = self.world.add_release(prerelease=True)
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="published"), 0)
        self.assertEqual(self.world.messages, {})
        release["prerelease"] = False
        release["published_at"] = "2026-11-01T00:00:00Z"
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="released"), 0)
        self.assertEqual(len(self.world.messages), 1)

    def test_manual_remove_works_when_the_release_is_gone(self):
        self.world.add_release()
        self.runner.run()
        del self.world.releases[TAG]
        self.assertEqual(self.runner.run(ANNOUNCE_ACTION="remove", ANNOUNCE_EVENT="manual"), 0)
        self.assertEqual(self.world.messages, {})
        [record] = self.records()
        self.assertEqual(self.world.newest_state(record["id"]), "v1 removed")

    def test_manual_remove_of_a_half_written_record(self):
        release = self.world.add_release()
        deployment = self.world.add_record(TAG, release["id"])
        self.assertEqual(self.runner.run(ANNOUNCE_ACTION="remove", ANNOUNCE_EVENT="manual"), 0)
        self.assertEqual(self.world.newest_state(deployment), "v1 removed")
        self.assertFalse([c for c in self.world.calls if c[1].startswith("discord:/messages")])

    def test_half_written_stops_automatic_runs(self):
        release = self.world.add_release()
        self.world.add_record(TAG, release["id"], "v1 pending")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 1)
        self.assertIn("Post state unknown", self.runner.out.getvalue())
        self.assertEqual(self.world.messages, {})
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="manual"), 0)
        self.assertEqual(len(self.world.messages), 1)

    def test_half_written_stops_removal_too(self):
        release = self.world.add_release()
        self.world.add_record(TAG, release["id"])
        release["draft"] = True
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="unpublished"), 1)

    def test_a_timeout_on_the_post_leaves_it_half_written(self):
        self.world.add_release()
        self.world.create_mode = "timeout"
        self.assertEqual(self.runner.run(), 1)
        self.world.create_mode = "ok"
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 1)
        self.assertEqual(self.world.messages, {})
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="manual"), 0)
        self.assertEqual(len(self.world.messages), 1)

    def test_a_server_error_on_the_post_is_unclear_too(self):
        self.world.add_release()
        self.world.create_mode = "500"
        self.assertEqual(self.runner.run(), 1)
        [record] = self.records()
        self.assertEqual(self.world.newest_state(record["id"]), "v1 pending")

    def test_a_clear_refusal_records_unposted_and_heals(self):
        self.world.add_release()
        self.world.create_mode = "refuse"
        self.assertEqual(self.runner.run(), 1)
        [record] = self.records()
        self.assertEqual(self.world.newest_state(record["id"]), "v1 unposted")
        self.world.create_mode = "ok"
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(len(self.world.messages), 1)
        self.assertEqual(len(self.records()), 1)

    def test_rate_limits_are_waited_out_within_the_cap(self):
        self.world.add_release()
        self.world.rate_limits = 2
        self.assertEqual(self.runner.run(), 0)
        self.assertEqual(self.runner.slept, [0.5, 0.5])
        self.assertEqual(len(self.world.messages), 1)

    def test_rate_limits_beyond_the_cap_are_a_refusal(self):
        self.world.add_release()
        self.world.rate_limits = 5
        self.world.retry_after = 45
        self.assertEqual(self.runner.run(), 1)
        self.assertLessEqual(sum(self.runner.slept), rdp.RATE_LIMIT_BUDGET)
        [record] = self.records()
        self.assertEqual(self.world.newest_state(record["id"]), "v1 unposted")

    def test_a_failed_record_write_deletes_the_post(self):
        self.world.add_release()
        self.world.status_write_failures = 3
        self.assertEqual(self.runner.run(), 1)
        self.assertEqual(self.world.messages, {})
        [record] = self.records()
        self.assertEqual(self.world.newest_state(record["id"]), "v1 pending")

    def test_a_record_write_that_landed_late_is_kept(self):
        self.world.add_release()
        self.world.status_write_failures = 2  # the third try lands
        self.assertEqual(self.runner.run(), 0)
        self.assertEqual(len(self.world.messages), 1)

    def test_an_unexpected_mention_deletes_the_post(self):
        self.world.add_release()
        self.world.force_mentions = {"mention_everyone": True, "mentions": [{"id": "1", "username": "member"}]}
        self.assertEqual(self.runner.run(), 1)
        self.assertEqual(self.world.messages, {})
        output = self.runner.out.getvalue()
        self.assertIn("everyone=True, users=1", output)
        self.assertNotIn("member", output.replace("mentioned someone", ""))

    def test_the_ping_goes_only_on_the_first_post(self):
        release = self.world.add_release()
        overrides = {"ANNOUNCE_ENVIRONMENT": "discord-announcements", "DISCORD_PING_ROLE_ID": ALERT_ROLE}
        self.assertEqual(self.runner.run(**overrides), 0)
        [message] = self.world.messages.values()
        self.assertTrue(message["content"].endswith(f"<@&{ALERT_ROLE}>"))
        # A moderator deletes the post; the next edit finds it gone and
        # records it removed; publishing again posts it once more.
        self.world.messages.clear()
        release["body"] = HIGHLIGHTS_BODY.replace("Fewer steps", "Far fewer steps")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited", **overrides), 0)
        self.assertEqual(self.world.messages, {})
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="published", **overrides), 0)
        [message] = self.world.messages.values()
        self.assertNotIn("<@&", message["content"])

    def test_a_manual_post_never_pings(self):
        self.world.add_release()
        self.runner.run(ANNOUNCE_EVENT="manual", ANNOUNCE_ENVIRONMENT="discord-announcements", DISCORD_PING_ROLE_ID=ALERT_ROLE)
        [message] = self.world.messages.values()
        self.assertNotIn("<@&", message["content"])

    def test_a_role_that_is_not_allowed_is_ignored(self):
        self.world.add_release()
        self.assertEqual(self.runner.run(DISCORD_PING_ROLE_ID="123456789012345678"), 0)
        [message] = self.world.messages.values()
        self.assertNotIn("<@&", message["content"])
        self.assertIn("not one of the allowed roles", self.runner.summary)


class Records(unittest.TestCase):
    def setUp(self):
        self.world = FakeWorld()
        self.github = rdp.GitHub("ghs_test", self.world.transport, lambda _: None)
        self.release = self.world.add_release()

    def read(self, release_id=None):
        return rdp.read_records(self.github, TAG, "discord-announcements-test-record", release_id)

    def test_state_comes_from_the_description_not_githubs_state(self):
        deployment = self.world.add_record(TAG, self.release["id"], f"v1 posted 123456789012345678 sha256:{'a' * 64}")
        self.world.statuses[deployment][0]["state"] = "inactive"
        [record] = self.read(self.release["id"])
        self.assertEqual((record.state, record.message_id), ("posted", "123456789012345678"))

    def test_unknown_descriptions_are_skipped(self):
        self.world.add_record(TAG, self.release["id"], "v1 removed", "Deployed by hand", "v1 posted 1 sha256:x")
        [record] = self.read(self.release["id"])
        self.assertEqual(record.state, "removed")

    def test_only_records_the_workflow_wrote_count(self):
        self.world.add_record(TAG, self.release["id"], "v1 removed", creator="someone")
        self.world.add_record(TAG, self.release["id"] + 100, "v1 removed")
        self.assertEqual(self.read(self.release["id"]), [])
        self.assertEqual(len(self.read(None)), 1)

    def test_statuses_by_others_are_ignored(self):
        deployment = self.world.add_record(TAG, self.release["id"], "v1 removed")
        self.world.statuses[deployment].insert(0, {"description": f"v1 posted 123456789012345678 sha256:{'b' * 64}", "creator": {"login": "someone"}})
        [record] = self.read(self.release["id"])
        self.assertEqual(record.state, "removed")

    def test_the_oldest_record_wins(self):
        older = self.world.add_record(TAG, self.release["id"], "v1 removed", created_at="2026-12-06T10:00:00Z")
        self.world.add_record(TAG, self.release["id"], f"v1 posted 123456789012345678 sha256:{'c' * 64}", created_at="2026-12-06T11:00:00Z")
        records = self.read(self.release["id"])
        self.assertEqual(records[0].deployment_id, older)


class LogHygiene(unittest.TestCase):
    def test_no_notes_text_in_stdout_and_a_defanged_summary(self):
        world = FakeWorld()
        world.add_release(body=body_with_highlights(
            "::warning::forged UNIQUE-NOTES-MARKER", "`ticks` and [x](https://evil.example/path)", "bare https://evil2.example",
        ))
        runner = Runner(world)
        self.assertEqual(runner.run(), 0)
        stdout = runner.out.getvalue()
        self.assertNotIn("UNIQUE-NOTES-MARKER", stdout)
        self.assertNotIn("evil", stdout)
        for line in stdout.splitlines():
            if TOKEN in line:
                self.assertTrue(line.startswith("::add-mask::"), "the token appears only in its mask command")
        block = runner.summary.split("```")[1]
        self.assertNotIn("`", block)
        self.assertNotIn("https://", block)
        self.assertIn("hxxps://evil.example/path", block)

    def test_errors_print_no_url(self):
        world = FakeWorld()
        world.add_release()

        def broken(method, url, headers, body):
            if url.startswith(rdp.DISCORD_API):
                raise rdp.TransportError()
            return world.transport(method, url, headers, body)

        out = io.StringIO()
        rdp.run(env(), transport=broken, out=out, sleep=lambda _: None, now=NOW)
        text = out.getvalue()
        self.assertNotIn("discord.com", text)
        self.assertEqual([line for line in text.splitlines() if TOKEN in line and not line.startswith("::add-mask::")], [])

    def test_unexpected_errors_log_only_their_type(self):
        world = FakeWorld()
        world.add_release()
        out = io.StringIO()
        with mock.patch.object(rdp, "render", side_effect=ValueError("secret notes text")):
            self.assertEqual(rdp.run(env(), transport=world.transport, out=out, sleep=lambda _: None, now=NOW), 1)
        self.assertNotIn("secret notes text", out.getvalue())
        self.assertIn("ValueError", out.getvalue())


class Transport(unittest.TestCase):
    def test_redirects_are_refused(self):
        with self.assertRaises(rdp.TransportError):
            rdp._NoRedirects().redirect_request(None, None, 302, "Found", {}, "https://evil.example/")

    def test_webhook_url_must_be_discords(self):
        for url in (
            WEBHOOK, f"https://discord.com/api/v10/webhooks/123456789012345678/{TOKEN}",
        ):
            rdp.Discord(url, lambda *a: None, lambda _: None)
        for url in (
            f"https://discordapp.com/api/webhooks/123456789012345678/{TOKEN}",
            f"https://discord.com/api/webhooks/123456789012345678/{TOKEN}?wait=true",
            f"https://discord.com.evil.example/api/webhooks/123456789012345678/{TOKEN}",
            "https://discord.com/api/webhooks/12/x",
        ):
            with self.assertRaises(rdp.AnnounceError, msg=url):
                rdp.Discord(url, lambda *a: None, lambda _: None)


# --- The workflow ------------------------------------------------------------


class Workflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = WORKFLOW.read_text(encoding="utf-8")
        cls.workflow = yaml.safe_load(cls.text)
        cls.jobs = cls.workflow["jobs"]

    def test_triggers_and_top_level_permissions(self):
        on = self.workflow.get("on", self.workflow.get(True))
        self.assertEqual(set(on), {"release", "workflow_dispatch"})
        self.assertEqual(on["release"]["types"], ["published", "released", "edited", "deleted", "unpublished"])
        self.assertEqual(self.workflow["permissions"], {})

    def test_inputs_are_fixed_choices(self):
        inputs = self.workflow.get("on", self.workflow.get(True))["workflow_dispatch"]["inputs"]
        self.assertEqual(set(inputs), {"tag", "target", "action", "event"})
        self.assertEqual(inputs["target"]["options"], ["test", "production"])
        self.assertEqual(inputs["target"]["default"], "test")
        self.assertEqual(inputs["action"]["options"], list(rdp.ACTIONS))
        self.assertEqual(inputs["event"]["options"], list(rdp.EVENTS))
        for name in ("target", "action", "event"):
            self.assertEqual(inputs[name]["type"], "choice", name)

    def test_relay_holds_nothing(self):
        relay = self.jobs["relay"]
        self.assertIn("github.event_name == 'release'", relay["if"])
        self.assertIn("github.repository == 'Significant-Gravitas/AutoGPT'", relay["if"])
        self.assertIn("startsWith(github.event.release.tag_name, 'autogpt-platform-')", relay["if"])
        self.assertNotIn("environment", relay)
        self.assertEqual(relay["permissions"], {"actions": "write"})
        self.assertNotIn("secrets.", yaml.safe_dump(relay))
        [step] = relay["steps"]
        self.assertNotIn("uses", step)
        self.assertIn("--ref refs/heads/master", step["run"])
        self.assertNotRegex(step["run"], r"(^|\s)-F\s")

    def test_post_runs_on_master_only(self):
        post = self.jobs["post"]
        self.assertEqual(
            post["if"],
            "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/master' "
            "&& github.repository == 'Significant-Gravitas/AutoGPT'",
        )
        self.assertEqual(post["permissions"], {"contents": "read", "deployments": "write"})
        expression = "${{ inputs.target == 'production' && 'discord-announcements' || 'discord-announcements-test' }}"
        self.assertEqual(post["environment"], expression)
        checkout, script = post["steps"]
        self.assertEqual(checkout["with"]["persist-credentials"], False)
        self.assertEqual(checkout["with"]["ref"], "${{ github.sha }}")
        self.assertNotIn("env", checkout)
        self.assertEqual(script["env"]["ANNOUNCE_ENVIRONMENT"], expression)
        self.assertEqual(script["env"]["DISCORD_WEBHOOK_URL"], "${{ secrets.DISCORD_WEBHOOK_URL }}")
        self.assertTrue(script["run"].startswith("python3 -I "))
        self.assertNotIn("env", post)

    def test_no_expressions_inside_run(self):
        for job in self.jobs.values():
            for step in job["steps"]:
                self.assertNotIn("${{", step.get("run", ""))

    def test_actions_are_pinned(self):
        for job in self.jobs.values():
            for step in job["steps"]:
                if "uses" in step:
                    self.assertRegex(step["uses"], r"@[0-9a-f]{40}$")


if __name__ == "__main__":
    unittest.main()
