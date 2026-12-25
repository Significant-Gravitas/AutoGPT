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
import time
import unittest
import urllib.parse
from unittest import mock

import yaml

import check_actions_status
import release_discord_post as rdp

SCRIPTS = pathlib.Path(__file__).resolve().parent
FIXTURES = SCRIPTS / "fixtures" / "release_notes"
WORKFLOW = SCRIPTS.parent / "platform-release-announce.yml"
RUNBOOK = SCRIPTS.parents[2] / "docs" / "engineering" / "release-announcements.md"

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


MESSAGE = "123456789012345678"
PING = {"ANNOUNCE_ENVIRONMENT": "discord-announcements", "DISCORD_PING_ROLE_ID": ALERT_ROLE}
PRODUCTION_RECORDS = "discord-announcements-record"
NOTICE_ID = "923456789012345678"
NOTICE_TOKEN = "N0t1c3" + "y" * 62
NOTICE_WEBHOOK = f"https://discord.com/api/webhooks/{NOTICE_ID}/{NOTICE_TOKEN}"
NOTIFY = {"DISCORD_NOTICE_WEBHOOK_URL": NOTICE_WEBHOOK}
RUN_LINK = "<https://github.com/Significant-Gravitas/AutoGPT/actions/runs/42>"
NOTES_LINK = "Notes: <https://github.com/Significant-Gravitas/AutoGPT/releases/tag/autogpt-platform-beta-v0.12.1>"


def fixture(version: str) -> str:
    return (FIXTURES / f"{version}.md").read_text(encoding="utf-8")


def hours_ago(hours: float) -> str:
    return (NOW - datetime.timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def posted(digest: str = "a" * 64) -> str:
    return f"v1 posted {MESSAGE} sha256:{digest}"


def body_with_highlights(*bullets: str) -> str:
    return "## ✨ Highlights\n\n" + "\n".join(f"- {b}" for b in bullets) + "\n\n---\n"


def description(rendered: rdp.Rendered) -> str:
    return rendered.highlights


utf16 = rdp.utf16_len
RELEASE_LINK = f"https://github.com/Significant-Gravitas/AutoGPT/releases/tag/{TAG}"
HEADING = "## AutoGPT Platform v0.12.1 is out"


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
        self.status_write_failure_re = re.compile(r"v1 posted ")  # which status writes fail
        self.status_write_lost = 0  # writes that land, but whose answer is lost
        self.force_mentions: dict | None = None
        self.read_mode = "ok"  # ok, 500, 403, unknown_webhook: answers to reading a post
        # What Discord answered to each post and edit, oldest first.
        self.replies: list[dict] = []
        # The team notice webhook.
        self.notices: list[dict] = []
        self.notice_mode = "ok"  # ok, refuse, timeout, 500
        self.post_channel = "323456789012345678"
        self.notice_channel = "423456789012345678"
        self.unreadable_webhooks: set[str] = set()  # "post", "notice"
        self.ledger_write_failures = 0
        self.ledger_unreadable = False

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
                   environment: str = "discord-announcements-test-record", created_at: str = "2026-12-06T11:00:01Z",
                   task: str = rdp.TASK) -> int:
        deployment_id = self.next_id
        self.next_id += 1
        self.deployments.append({
            "id": deployment_id, "ref": tag, "task": task, "environment": environment,
            "payload": {"release_id": release_id}, "creator": {"login": creator}, "created_at": created_at,
        })
        # Newest first, as GitHub returns them.
        self.statuses[deployment_id] = [
            {"description": d, "state": "success", "creator": {"login": creator}} for d in reversed(descriptions)
        ]
        return deployment_id

    def add_message(self, content: str = "old", embeds=None, flags: int = 0) -> str:
        message_id = str(self.next_message)
        self.next_message += 1
        self.messages[message_id] = {"content": content, "embeds": embeds or [], "flags": flags}
        return message_id

    def newest_state(self, deployment_id: int) -> str:
        return self.statuses[deployment_id][0]["description"] if self.statuses[deployment_id] else ""

    def writes(self) -> list[tuple[str, str]]:
        """Every call that could change something: GitHub writes and any
        Discord call."""
        return [call for call in self.calls if call[0] != "GET" or call[1].startswith("discord:")]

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
            if self.ledger_unreadable and query["task"] == rdp.NOTICE_TASK:
                return self._json(500, {"message": "Server Error"})
            found = [d for d in self.deployments
                     if d["ref"] == query["ref"] and d["task"] == query["task"] and d["environment"] == query["environment"]]
            return self._json(200, list(reversed(found)))
        match = re.fullmatch(r"deployments/([0-9]+)/statuses", parsed.path)
        if method == "GET" and match:
            per_page, page = int(query.get("per_page", 30)), int(query.get("page", 1))
            return self._json(200, self.statuses.get(int(match[1]), [])[(page - 1) * per_page : page * per_page])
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
            if self.status_write_failures and self.status_write_failure_re.match(payload["description"]):
                self.status_write_failures -= 1
                return self._json(502, {"message": "Bad Gateway"})
            if self.ledger_write_failures and payload["description"].startswith("v1 noticed"):
                self.ledger_write_failures -= 1
                return self._json(502, {"message": "Bad Gateway"})
            self.statuses[int(match[1])].insert(0, {
                "description": payload["description"], "state": payload["state"],
                "environment_url": payload.get("environment_url"), "creator": {"login": rdp.BOT_LOGIN},
            })
            if self.status_write_lost and payload["description"].startswith("v1 posted"):
                self.status_write_lost -= 1
                return self._json(502, {"message": "Bad Gateway"})  # stored, but the answer is lost
            return self._json(201, {})
        raise AssertionError(f"unexpected GitHub call {method} {path}")

    def _discord(self, method, path, payload):
        notice_base = f"/webhooks/{NOTICE_ID}/{NOTICE_TOKEN}"
        if path.startswith(notice_base):
            return self._notice(method, path[len(notice_base):], payload)
        base = f"/webhooks/123456789012345678/{TOKEN}"
        assert path.startswith(base), "the script must build Discord URLs from the webhook"
        rest = path[len(base):]
        self.calls.append((method, "discord:" + re.sub(r"[0-9]{17,20}", "<id>", rest)))
        if self.rate_limits:
            self.rate_limits -= 1
            return self._json(429, {"retry_after": self.retry_after, "global": False})
        if method == "GET" and rest == "":
            if "post" in self.unreadable_webhooks:
                return self._json(404, {"message": "Unknown Webhook"})
            return self._json(200, {"guild_id": "223456789012345678", "channel_id": self.post_channel})
        if method == "POST" and rest == "?wait=true":
            if self.create_mode == "refuse":
                return self._json(400, {"message": "Invalid Form Body"})
            if self.create_mode == "timeout":
                raise rdp.TransportError()
            if self.create_mode == "500":
                return self._json(500, {"message": "oops"})
            assert utf16(payload["content"]) <= rdp.CONTENT_LIMIT, "Discord refuses longer text"
            message_id = self.add_message(payload["content"], payload.get("embeds"), payload.get("flags", 0))
            return self._json(200, self._message(message_id, payload))
        match = re.fullmatch(r"/messages/([0-9]+)", rest)
        if method == "GET" and match and self.read_mode != "ok":
            return {
                "500": self._json(500, {"message": "oops"}),
                "403": self._json(403, {"message": "Missing Access", "code": 50001}),
                "unknown_webhook": self._json(404, {"message": "Unknown Webhook", "code": 10015}),
            }[self.read_mode]
        if match and match[1] not in self.messages:
            return self._json(404, {"message": "Unknown Message", "code": 10008})
        if method == "GET" and match:
            message = self.messages[match[1]]
            return self._json(200, {"id": match[1], "content": message["content"], "flags": message["flags"]})
        if method == "PATCH" and match:
            assert not re.search(r"<@&[0-9]+>", payload["content"]), "edits never carry the ping"
            assert utf16(payload["content"]) <= rdp.CONTENT_LIMIT, "Discord refuses longer text"
            message = self.messages[match[1]]
            message["content"] = payload["content"]
            if "embeds" in payload:
                message["embeds"] = payload["embeds"]
            if "flags" in payload:
                message["flags"] = payload["flags"]
            return self._json(200, self._message(match[1], payload))
        if method == "DELETE" and match:
            del self.messages[match[1]]
            return rdp.Response(204, b"")
        raise AssertionError(f"unexpected Discord call {method} {rest}")

    def _notice(self, method, rest, payload):
        self.calls.append((method, "notice:" + rest))
        if method == "GET" and rest == "":
            if "notice" in self.unreadable_webhooks:
                return self._json(404, {"message": "Unknown Webhook"})
            return self._json(200, {"guild_id": "523456789012345678", "channel_id": self.notice_channel})
        if method == "POST" and rest == "?wait=true":
            if self.notice_mode == "refuse":
                return self._json(400, {"message": "Invalid Form Body"})
            if self.notice_mode == "timeout":
                raise rdp.TransportError()
            if self.notice_mode == "500":
                return self._json(500, {"message": "oops"})
            self.notices.append(payload)
            return self._json(200, {"id": "999999999999999999", "content": payload["content"]})
        raise AssertionError(f"unexpected team notice call {method} {rest}")

    def ledger(self) -> list[str]:
        """The ledger's statuses, oldest first, for every ledger deployment."""
        return [
            status["description"]
            for deployment in self.deployments if deployment["task"] == rdp.NOTICE_TASK
            for status in reversed(self.statuses[deployment["id"]])
        ]

    def _message(self, message_id, payload):
        """Discord's answer, with the mentions it would parse from the text:
        only what allowed_mentions lets through, or everything without it."""
        allowed = payload.get("allowed_mentions")
        parse = set(allowed.get("parse", [])) if allowed is not None else {"users", "roles", "everyone"}
        content = self.messages[message_id]["content"]
        users = [u for u in re.findall(r"<@!?([0-9]+)>", content)
                 if "users" in parse or u in (allowed or {}).get("users", [])]
        roles = [r for r in re.findall(r"<@&([0-9]+)>", content)
                 if "roles" in parse or r in (allowed or {}).get("roles", [])]
        everyone = "everyone" in parse and bool(re.search(r"@(everyone|here)", content))
        message = {
            "id": message_id, "mention_everyone": everyone, "mentions": [{"id": u} for u in users],
            "mention_roles": roles, "flags": self.messages[message_id]["flags"],
        }
        if self.force_mentions:
            message.update(self.force_mentions)
        self.replies.append(message)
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

    def check(self, **overrides) -> int:
        """Check mode, as the release's own run starts it: on the tag, with
        no action and no webhook."""
        base = {
            "ANNOUNCE_MODE": "check", "ANNOUNCE_EVENT": "released", "ANNOUNCE_ENVIRONMENT": "discord-announcements",
            "ANNOUNCE_ACTION": "", "GITHUB_REF": f"refs/tags/{TAG}", "DISCORD_WEBHOOK_URL": "",
        }
        base.update(overrides)
        return self.run(**base)


# --- Rendering ---------------------------------------------------------------


class RenderFixtures(unittest.TestCase):
    VERSIONS = ("v0.8.3", "v0.9.0", "v0.10.0", "v0.11.1", "v0.11.3", "v0.12.0", "v0.12.1", "v0.12.2")
    WITH_HIGHLIGHTS = ("v0.12.0", "v0.12.1")

    def test_every_fixture_fits_discord(self):
        for version in self.VERSIONS:
            rendered = rdp.render(f"autogpt-platform-beta-{version}", fixture(version))
            self.assertTrue(rdp.content_fits(rendered.content), version)
            pinged = rdp.payload_for_create(rendered, ALERT_ROLE)["content"]
            self.assertLessEqual(utf16(pinged), rdp.CONTENT_LIMIT, version)
            if version not in self.WITH_HIGHLIGHTS:
                self.assertLess(utf16(rendered.content), 200, version)

    def test_only_the_highlights_section_is_used(self):
        for version in self.VERSIONS:
            rendered = rdp.render(f"autogpt-platform-beta-{version}", fixture(version))
            has = version in self.WITH_HIGHLIGHTS
            self.assertEqual(rendered.has_highlights, has, version)
            self.assertEqual(rendered.source, "highlights" if has else "none", version)
            self.assertEqual(rendered.found, has, version)
        self.assertFalse(rdp.render(TAG, "## Notes\n\nJust text.\n").has_highlights)

    def test_heading_forms(self):
        for heading in ("## Highlights", "## ✨ Highlights", "## highlights", "##  ✨ Highlights ##"):
            rendered = rdp.render(TAG, f"{heading}\n\n- **Kept.** Text.\n")
            self.assertIn("Kept.", description(rendered), heading)
        for body in (
            "### Highlights\n\n- **Kept.** Text.\n",
            "```\n## Highlights\n\n- **Kept.** Text.\n```\n",
            "<!--\n## Highlights\n\n- **Kept.** Text.\n-->\n",
            "Intro <!-- a note\n## Highlights\n- **Kept.** Text.\n-->\n",
        ):
            rendered = rdp.render(TAG, body)
            self.assertFalse(rendered.has_highlights, body)
            self.assertFalse(rendered.found, body)
        for body in ("## Highlights\n\n## Next\n\nText.\n", body_with_highlights("odd ](x) text")):
            rendered = rdp.render(TAG, body)
            self.assertFalse(rendered.has_highlights, body)
            self.assertTrue(rendered.found, body)

    def test_a_code_block_closes_only_on_its_own_fence(self):
        for body in (
            "~~~\n```\n## Highlights\n- **Sample.** Text.\n~~~\n",
            "````\n```\n## Highlights\n- **Sample.** Text.\n````\n",
            "```\n```js\n## Highlights\n- **Sample.** Text.\n```\n",
        ):
            rendered = rdp.render(TAG, body)
            self.assertFalse(rendered.found, body)
        rendered = rdp.render(TAG, "~~~\n```\n~~~\n## Highlights\n- **Real.** Text.\n")
        self.assertIn("Real.", rendered.highlights)

    def test_a_comment_opened_on_the_heading_line_hides_its_lines(self):
        body = "## Highlights <!-- draft\n- not ready to announce\n-->\n- **Real.** Highlight.\n"
        text = description(rdp.render(TAG, body))
        self.assertIn("Real.", text)
        self.assertNotIn("not ready", text)
        self.assertNotIn("-->", text)

    def test_a_first_item_too_long_for_discord_is_not_posted(self):
        for size in (1900, 5000):
            rendered = rdp.render(TAG, body_with_highlights("x" * size))
            self.assertFalse(rendered.has_highlights, size)
            self.assertTrue(rendered.found, size)
            self.assertTrue(any("too long" in item for item in rendered.removed), size)
            self.assertEqual(rendered.content, f"{HEADING}\n[{rdp.FULL_NOTES}]({RELEASE_LINK})", size)

    def test_the_section_cut_never_splits_a_link(self):
        head = "- **Kept.** Text.\n"
        image = "![i](https://agpt.co/i.png)\n"
        link = "- See [the docs](https://docs.agpt.co/platform/getting-started) now."
        images = (rdp.SECTION_CHARS - 200) // len(image)
        # A plain line pads the text so the cut falls ten characters into the link's URL.
        pad = rdp.SECTION_CHARS - 10 - link.index("](") - 1 - len(head) - images * len(image)
        section = head + image * images + "p" * pad + "\n" + link + "\n"
        self.assertTrue(len(section) - len(link) - 1 < rdp.SECTION_CHARS < len(section))
        text = description(rdp.render(TAG, "## Highlights\n" + section))
        self.assertIn("Kept.", text)
        self.assertNotIn("the docs", text)

    def test_a_comment_inside_the_section_does_not_end_it(self):
        body = "## Highlights\n\n- **One.** Text.\n<!--\n## Hidden\n---\n-->\n- **Two.** Text.\n\n## Next\n"
        text = description(rdp.render(TAG, body))
        self.assertIn("One.", text)
        self.assertIn("Two.", text)
        self.assertNotIn("Hidden", text)

    def test_highlights_stop_at_the_rule_and_keep_work_in_progress(self):
        lines = fixture("v0.12.0").split("\n")
        [start] = [index for index, level, text in rdp.headings(lines) if level == 2 and "highlights" in text.lower()]
        section, _ = rdp.convert_section(rdp.section_after(lines, start, 2))
        self.assertIn("Work in progress:", section)
        self.assertNotIn("Security", section)
        self.assertNotIn("TRUST_X_FORWARDED_FOR", section)  # the breaking change stays in the notes
        # v0.12.0's section is longer than a message holds: the post keeps whole bullets from the top.
        rendered = rdp.render("autogpt-platform-beta-v0.12.0", fixture("v0.12.0"))
        self.assertTrue(section.startswith(rendered.highlights))
        self.assertLess(utf16(rendered.highlights), utf16(section))
        self.assertIn(f"\n[{rdp.MORE_NOTES}](", rendered.content)

    def test_breaking_change_line(self):
        for body, expected in (
            (fixture("v0.12.0"), True), (fixture("v0.12.1"), False),
            (HIGHLIGHTS_BODY + "\n### ⚠️ Breaking Changes\n- Set a new variable.\n", True),
        ):
            content = rdp.render(TAG, body).content
            self.assertEqual(f"\n\n{rdp.BREAKING_LINE}\n[" in content, expected)
        # A post cut to its headline drops the line with the highlights.
        self.assertNotIn(rdp.BREAKING_LINE, rdp.render(TAG, "## ⚠️ Breaking Changes\n- Set it.\n").content)

    def test_long_highlights_are_cut_at_a_bullet(self):
        bullets = [f"**Item {i}.** " + "word " * 40 for i in range(60)]
        for body in (body_with_highlights(*bullets), body_with_highlights(*bullets) + "## Breaking changes\n"):
            rendered = rdp.render(TAG, body)
            self.assertTrue(rdp.content_fits(rendered.content))
            self.assertLessEqual(utf16(rdp.payload_for_create(rendered, ALERT_ROLE)["content"]), rdp.CONTENT_LIMIT)
            self.assertTrue(rendered.content.endswith(f"\n[{rdp.MORE_NOTES}]({RELEASE_LINK})"))
            self.assertIn("Item 0.", rendered.highlights)
            self.assertNotIn("Item 59.", rendered.highlights)
            for line in rendered.highlights.split("\n"):
                self.assertTrue(line.startswith("- ") and line.rstrip().endswith("word"), line[-30:])
        # Room for one more bullet is used: the cut leaves less than a bullet free.
        rendered = rdp.render(TAG, body_with_highlights(*bullets))
        bullet = utf16("\n- " + bullets[0])
        self.assertGreater(utf16(rendered.content) + rdp.PING_RESERVE + bullet, rdp.CONTENT_LIMIT)

    def test_highlights_that_fit_are_kept_whole(self):
        bullets = [f"**Item {i}.** " + "word " * 40 for i in range(6)]
        rendered = rdp.render(TAG, body_with_highlights(*bullets))
        self.assertIn("Item 5.", rendered.highlights)
        self.assertTrue(rendered.content.endswith(f"\n[{rdp.FULL_NOTES}]({RELEASE_LINK})"))

    def test_digest_follows_only_the_post(self):
        base = rdp.render(TAG, HIGHLIGHTS_BODY).digest
        self.assertEqual(rdp.render(TAG, HIGHLIGHTS_BODY).digest, base)
        self.assertEqual(rdp.render(TAG, HIGHLIGHTS_BODY.replace("Fix a typo", "Fix two typos")).digest, base)
        self.assertNotEqual(rdp.render(TAG, HIGHLIGHTS_BODY.replace("Fewer steps", "Far fewer steps")).digest, base)
        self.assertRegex(base, r"^[0-9a-f]{64}$")


class MessageText(unittest.TestCase):
    def test_heading_then_highlights_then_the_link(self):
        self.assertEqual(
            rdp.render(TAG, HIGHLIGHTS_BODY).content,
            f"{HEADING}\n"
            "- **Faster sign-up.** Fewer steps. (#1)\n"
            "- **More tools.** Otto connects to more services. (#2)\n\n"
            f"[{rdp.FULL_NOTES}]({RELEASE_LINK})",
        )

    def test_without_highlights_it_is_the_heading_and_link_from_the_tag(self):
        for body in (fixture("v0.12.2"), "@everyone <@&1> **x**", None, "## Highlights\n\n## Next\n"):
            self.assertEqual(rdp.render(TAG, body).content, f"{HEADING}\n[{rdp.FULL_NOTES}]({RELEASE_LINK})", body)

    def test_only_the_highlights_come_from_the_notes(self):
        for version in ("v0.12.0", "v0.12.1"):
            tag = f"autogpt-platform-beta-{version}"
            rendered = rdp.render(tag, fixture(version))
            head, _, tail = rendered.content.partition(rendered.highlights)
            self.assertEqual(head, f"## AutoGPT Platform {version} is out\n", version)
            self.assertRegex(
                tail,
                rf"^\n\n(?:{re.escape(rdp.BREAKING_LINE)}\n)?\[(?:{rdp.FULL_NOTES}|{rdp.MORE_NOTES})\]"
                rf"\({re.escape(rdp.RELEASE_URL + tag)}\)$",
                version,
            )

    def test_payloads(self):
        rendered = rdp.render(TAG, HIGHLIGHTS_BODY)
        self.assertEqual(
            rdp.payload_for_create(rendered, None),
            {"content": rendered.content, "allowed_mentions": {"parse": []}, "flags": rdp.SUPPRESS_EMBEDS},
        )
        self.assertEqual(
            rdp.payload_for_create(rendered, ALERT_ROLE),
            {
                "content": f"{rendered.content}\n<@&{ALERT_ROLE}>",
                "allowed_mentions": {"parse": [], "roles": [ALERT_ROLE]},
                "flags": rdp.SUPPRESS_EMBEDS,
            },
        )
        # An edit sends the whole message again: no ping, no card, no previews.
        self.assertEqual(
            rdp.payload_for_edit(rendered),
            {"content": rendered.content, "embeds": [], "allowed_mentions": {"parse": []}, "flags": rdp.SUPPRESS_EMBEDS},
        )
        self.assertEqual(rdp.SUPPRESS_EMBEDS, 4)


class Mentions(unittest.TestCase):
    MENTIONS = (
        "Hi @everyone and @here and @Everyone",
        "user <@123456789012345678> and <@!123456789012345678>",
        f"role <@&123456789012345678> and <@&{ALERT_ROLE}>",
        "channel <#123456789012345678> at <t:0> and <https://x.example> and </cmd:1> and <:e:1>",
        "[<@&123456789012345678> @everyone](https://agpt.co/x)",
    )

    def test_mention_syntax_is_broken(self):
        rendered = rdp.render(TAG, body_with_highlights(*self.MENTIONS))
        self.assertTrue(rendered.has_highlights)
        for text in (rendered.highlights, rendered.content):
            self.assertNotRegex(text, r"(?i)@(everyone|here)")
            self.assertNotRegex(text, r"<[@#t/:a]")
            self.assertNotIn("x.example", text)
        zwsp = rdp.ZWSP
        self.assertIn(f"[<{zwsp}@&123456789012345678> @{zwsp}everyone](https://agpt.co/x)", rendered.highlights)

    def test_allowed_mentions_on_every_call(self):
        rendered = rdp.render(TAG, HIGHLIGHTS_BODY)
        self.assertEqual(rdp.payload_for_create(rendered, None)["allowed_mentions"], {"parse": []})
        with_ping = rdp.payload_for_create(rendered, ALERT_ROLE)
        self.assertEqual(with_ping["allowed_mentions"], {"parse": [], "roles": [ALERT_ROLE]})
        self.assertTrue(with_ping["content"].endswith(f"\n<@&{ALERT_ROLE}>"))
        self.assertEqual(rdp.payload_for_edit(rendered)["allowed_mentions"], {"parse": []})

    def test_notes_with_mention_text_ping_nobody_on_a_post_or_an_edit(self):
        world = FakeWorld()
        release = world.add_release(body=body_with_highlights(*self.MENTIONS))
        runner = Runner(world)
        self.assertEqual(runner.run(**PING), 0)
        [message] = world.messages.values()
        # The only live mention in the text is the ping, and it is the only one Discord parsed.
        self.assertEqual(re.findall(r"<@[&!]?[0-9]+>", message["content"]), [f"<@&{ALERT_ROLE}>"])
        self.assertEqual(
            world.replies[-1],
            {**world.replies[-1], "mention_everyone": False, "mentions": [], "mention_roles": [ALERT_ROLE]},
        )
        release["body"] = body_with_highlights(*self.MENTIONS, "**One more.** Item.")
        self.assertEqual(runner.run(ANNOUNCE_EVENT="edited", **PING), 0)
        [message] = world.messages.values()
        self.assertIn("One more.", message["content"])
        self.assertEqual(re.findall(r"<@[&!]?[0-9]+>", message["content"]), [])
        self.assertEqual(
            world.replies[-1],
            {**world.replies[-1], "mention_everyone": False, "mentions": [], "mention_roles": []},
        )

    def test_post_check(self):
        clean = {"mention_everyone": False, "mentions": [], "mention_roles": []}
        self.assertTrue(rdp.check_mentions(clean, None))
        self.assertFalse(rdp.check_mentions({**clean, "mention_everyone": True}, None))
        self.assertFalse(rdp.check_mentions({**clean, "mentions": [{"id": "1"}]}, None))
        self.assertTrue(rdp.check_mentions({**clean, "mention_roles": [ALERT_ROLE]}, ALERT_ROLE))
        self.assertFalse(rdp.check_mentions({**clean, "mention_roles": ["1"]}, None))
        self.assertFalse(rdp.check_mentions({**clean, "mention_roles": [ALERT_ROLE, "1"]}, ALERT_ROLE))
        self.assertFalse(rdp.check_mentions({**clean, "mention_everyone": True}, ALERT_ROLE))
        # Edits send the text without the ping, so an edit mentions no role at all.
        self.assertFalse(rdp.check_mentions({**clean, "mention_roles": [ALERT_ROLE]}, None))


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


class NoFallback(unittest.TestCase):
    def test_nothing_of_the_feature_list_fallback_is_left(self):
        script = (SCRIPTS / "release_discord_post.py").read_text(encoding="utf-8")
        for name in ("USE_PR_TITLE_FALLBACK", "fallback_list", "plain_title", "FALLBACK_", "PR_ITEM_RE"):
            self.assertNotIn(name, script)
        runbook = RUNBOOK.read_text(encoding="utf-8")
        for name in ("USE_PR_TITLE_FALLBACK", "New Features"):
            self.assertNotIn(name, runbook)


class LargeNotes(unittest.TestCase):
    def test_the_largest_notes_render_quickly(self):
        hl = "## ✨ Highlights\n\n"
        for body in (
            (hl + ("- **Item.** " + "word " * 20 + "\n") * 1200)[:125000],
            hl + ("- " + "😀" * 60 + "\n") * 2050,  # four bytes each
            "# " + "#" * 124997 + "x",
            hl + "- " + "a." * 62500,
            hl + "- [a](" + " " * 125000,
            hl + "- " + "<a" * 62500,
        ):
            start = time.monotonic()
            rdp.render(TAG, body)
            self.assertLess(time.monotonic() - start, 10, body[:40])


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
            {"ANNOUNCE_RELEASE_ID": "abc"}, {"ANNOUNCE_RELEASE_ID": " 12"}, {"ANNOUNCE_RELEASE_ID": "-12"},
            {"ANNOUNCE_RELEASE_ID": "1.5"}, {"ANNOUNCE_RELEASE_ID": "١٢"}, {"ANNOUNCE_RELEASE_ID": "1" * 21},
        ):
            self.assertEqual(runner.run(**overrides), 1, overrides)
        self.assertEqual(world.calls, [])
        self.assertEqual(rdp.release_id_input({"ANNOUNCE_RELEASE_ID": "475247378"}), 475247378)
        self.assertIsNone(rdp.release_id_input({"ANNOUNCE_RELEASE_ID": ""}))
        self.assertIsNone(rdp.release_id_input({}))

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
        self.assertTrue(message["content"].startswith(HEADING + "\n- **Faster sign-up.**"))
        self.assertEqual(message["flags"], rdp.SUPPRESS_EMBEDS)
        self.assertEqual(message["embeds"], [])

    def test_a_second_event_for_the_same_post_does_nothing(self):
        self.world.add_release()
        self.runner.run(ANNOUNCE_EVENT="published")
        calls = len(self.world.calls)
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="released"), 0)
        self.assertEqual(len(self.world.messages), 1)
        # An automatic run with nothing to change makes no Discord call, not even a read.
        self.assertFalse([c for c in self.world.calls[calls:] if c[1].startswith("discord:/messages")])
        self.assertIn("Unchanged", self.runner.out.getvalue())

    def test_a_manual_sync_brings_back_a_post_deleted_with_the_notes_unchanged(self):
        self.world.add_release()
        self.assertEqual(self.runner.run(**PING), 0)
        [old] = self.world.messages
        self.world.messages.clear()  # a moderator deletes the post; the notes stay as they are
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="manual", **PING), 0)
        [new] = self.world.messages
        self.assertNotEqual(new, old)
        self.assertEqual(self.world.messages[new]["content"], rdp.render(TAG, HIGHLIGHTS_BODY).content)  # no ping
        [record] = [d for d in self.world.deployments if d["environment"] == PRODUCTION_RECORDS]
        self.assertTrue(self.world.newest_state(record["id"]).startswith(f"v1 posted {new} sha256:"))
        self.assertNotIn(("PATCH", "discord:/messages/<id>"), self.world.calls)
        self.assertIn("posting it again", self.runner.summary)

    def test_a_manual_sync_reads_the_post_and_leaves_it_unedited(self):
        self.world.add_release()
        self.runner.run()
        calls = len(self.world.calls)
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="manual"), 0)
        self.assertIn("Unchanged", self.runner.out.getvalue())
        discord = [c for c in self.world.calls[calls:] if c[1].startswith("discord:")]
        self.assertEqual(discord, [("GET", "discord:/messages/<id>")])

    def test_a_read_that_fails_fails_the_run_and_changes_nothing(self):
        for mode in ("500", "403", "unknown_webhook"):
            world = FakeWorld()
            world.add_release()
            runner = Runner(world)
            runner.run()
            [record] = [d for d in world.deployments if d["task"] == rdp.TASK]
            before, calls = world.newest_state(record["id"]), len(world.calls)
            world.read_mode = mode
            self.assertEqual(runner.run(ANNOUNCE_EVENT="manual"), 1, mode)
            self.assertEqual(world.newest_state(record["id"]), before, mode)
            self.assertEqual(len(world.messages), 1, mode)
            self.assertEqual([c for c in world.calls[calls:] if c[0] != "GET"], [], mode)  # it only read

    def test_an_edit_to_the_highlights_edits_the_same_message(self):
        release = self.world.add_release()
        self.runner.run()
        [message_id] = self.world.messages
        release["body"] = HIGHLIGHTS_BODY.replace("Fewer steps", "Far fewer steps")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(list(self.world.messages), [message_id])
        self.assertIn("Far fewer steps", self.world.messages[message_id]["content"])
        self.assertTrue(self.world.messages[message_id]["content"].startswith(HEADING + "\n"))

    def test_a_post_made_as_a_card_becomes_text_on_its_next_edit(self):
        release = self.world.add_release()
        message_id = self.world.add_message("**AutoGPT Platform v0.12.1 is out.**", embeds=[{"description": "old"}])
        self.world.add_record(TAG, release["id"], "v1 pending", f"v1 posted {message_id} sha256:{'a' * 64}")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        message = self.world.messages[message_id]
        self.assertEqual(message["content"], rdp.render(TAG, HIGHLIGHTS_BODY).content)
        self.assertEqual((message["embeds"], message["flags"]), ([], rdp.SUPPRESS_EMBEDS))

    def test_an_edit_elsewhere_changes_nothing(self):
        release = self.world.add_release()
        self.runner.run()
        release["body"] = HIGHLIGHTS_BODY.replace("Fix a typo", "Fix two typos")
        calls = len(self.world.calls)
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        self.assertFalse([c for c in self.world.calls[calls:] if c[1].startswith("discord:")])

    def test_two_releases_keep_their_own_records(self):
        a = self.world.add_release("autogpt-platform-beta-v0.12.1")
        b = self.world.add_release("autogpt-platform-beta-v0.12.2", body=body_with_highlights("**Otto drives.** It does."))
        self.runner.run(ANNOUNCE_TAG=a["tag_name"])
        self.runner.run(ANNOUNCE_TAG=b["tag_name"])
        a["body"] = HIGHLIGHTS_BODY.replace("Fewer steps", "Far fewer steps")
        self.assertEqual(self.runner.run(ANNOUNCE_TAG=a["tag_name"], ANNOUNCE_EVENT="edited"), 0)
        b["body"] = body_with_highlights("**Otto now drives.** It does.")
        self.assertEqual(self.runner.run(ANNOUNCE_TAG=b["tag_name"], ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(len(self.world.messages), 2)
        descriptions = [m["content"] for m in self.world.messages.values()]
        self.assertTrue(any("Far fewer steps" in d for d in descriptions))
        self.assertTrue(any("Otto now drives" in d for d in descriptions))

    def test_no_record_and_an_old_edit_does_nothing(self):
        self.world.add_release(published_at="2026-12-01T00:00:00Z")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(self.world.messages, {})
        self.assertIn("takes a manual sync", self.runner.summary)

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

    def production_records(self):
        return [d for d in self.world.deployments if d["environment"] == PRODUCTION_RECORDS and d["task"] == rdp.TASK]

    def test_a_release_deleted_and_published_again_on_its_tag_loses_only_its_own_post(self):
        old = self.world.add_release()
        self.assertEqual(self.runner.run(ANNOUNCE_RELEASE_ID=str(old["id"]), **PING), 0)
        [old_message] = self.world.messages
        new = self.world.add_release()  # the old release is deleted, and a new one takes its tag
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="deleted", ANNOUNCE_RELEASE_ID=str(old["id"]), **PING), 0)
        # The old post is gone, and this run leaves the new release to its own events.
        self.assertEqual(self.world.messages, {})
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="published", ANNOUNCE_RELEASE_ID=str(new["id"]), **PING), 0)
        [new_message] = self.world.messages
        self.assertNotEqual(new_message, old_message)
        self.assertTrue(self.world.messages[new_message]["content"].endswith(f"\n<@&{ALERT_ROLE}>"))
        old_record, new_record = self.production_records()
        self.assertEqual(self.world.newest_state(old_record["id"]), "v1 removed")
        self.assertTrue(self.world.newest_state(new_record["id"]).startswith(f"v1 posted {new_message} "))

    def test_the_new_releases_run_may_come_before_the_deleted_ones(self):
        old = self.world.add_release()
        self.runner.run(ANNOUNCE_RELEASE_ID=str(old["id"]), **PING)
        [old_message] = self.world.messages
        new = self.world.add_release()
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="published", ANNOUNCE_RELEASE_ID=str(new["id"]), **PING), 0)
        self.assertEqual(len(self.world.messages), 2)
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="deleted", ANNOUNCE_RELEASE_ID=str(old["id"]), **PING), 0)
        [kept] = self.world.messages
        self.assertNotEqual(kept, old_message)
        old_record, new_record = self.production_records()
        self.assertEqual(self.world.newest_state(old_record["id"]), "v1 removed")
        self.assertTrue(self.world.newest_state(new_record["id"]).startswith(f"v1 posted {kept} "))

    def test_an_unpublished_release_loses_its_post_even_while_github_still_lists_it(self):
        release = self.world.add_release()
        self.runner.run()
        calls = len(self.world.calls)
        # The event says the release went back to draft; GitHub's read still shows it published.
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="unpublished", ANNOUNCE_RELEASE_ID=str(release["id"])), 0)
        self.assertEqual(self.world.messages, {})
        # The run went by the event's id, without reading the release.
        self.assertFalse([c for c in self.world.calls[calls:] if c[1].startswith("github:releases/")])
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="published", ANNOUNCE_RELEASE_ID=str(release["id"])), 0)
        self.assertEqual(len(self.world.messages), 1)

    def test_a_half_written_record_for_the_gone_release_needs_a_person(self):
        old = self.world.add_release()
        deployment = self.world.add_record(TAG, old["id"], "v1 pending")
        self.world.add_release()
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="deleted", ANNOUNCE_RELEASE_ID=str(old["id"])), 1)
        self.assertIn("Post state unknown", self.runner.out.getvalue())
        self.assertEqual(self.world.messages, {})
        self.assertEqual(self.world.newest_state(deployment), "v1 pending")

    def test_only_a_gone_release_is_taken_down_by_its_id(self):
        release = self.world.add_release()
        self.runner.run(ANNOUNCE_RELEASE_ID=str(release["id"]))
        release["body"] = HIGHLIGHTS_BODY.replace("Fewer steps", "Far fewer steps")
        for event in ("edited", "released", "manual"):
            self.assertEqual(self.runner.run(ANNOUNCE_EVENT=event, ANNOUNCE_RELEASE_ID=str(release["id"])), 0, event)
            self.assertEqual(len(self.world.messages), 1, event)
        [message] = self.world.messages.values()
        self.assertIn("Far fewer steps", message["content"])

    def test_prerelease_is_not_posted_until_released(self):
        release = self.world.add_release(prerelease=True)
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="published"), 0)
        self.assertEqual(self.world.messages, {})
        release["prerelease"] = False
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="released"), 0)
        self.assertEqual(len(self.world.messages), 1)

    def test_a_prerelease_promoted_after_a_day_takes_a_manual_sync(self):
        self.world.add_release(published_at=hours_ago(30))
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="released"), 0)
        self.assertEqual(self.world.messages, {})
        self.assertIn("takes a manual sync", self.runner.summary)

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

    def test_a_record_write_whose_answer_is_lost_is_read_back_and_the_post_kept(self):
        self.world.add_release()
        self.world.status_write_lost = rdp.GITHUB_TRIES  # every try lands, and every answer is lost
        self.assertEqual(self.runner.run(), 0)
        [message_id] = self.world.messages
        [record] = self.records()
        self.assertTrue(self.world.newest_state(record["id"]).startswith(f"v1 posted {message_id} sha256:"))
        self.assertIn(f"Posted message {message_id}.", self.runner.out.getvalue())
        self.assertNotIn(("DELETE", "discord:/messages/<id>"), self.world.calls)

    def test_an_edit_whose_record_write_fails_is_edited_again_when_the_notes_go_back(self):
        release = self.world.add_release()
        self.runner.run()
        [message_id] = self.world.messages
        original = self.world.messages[message_id]["content"]
        release["body"] = HIGHLIGHTS_BODY.replace("Fewer steps", "Far fewer steps")
        # Discord takes the edit, but writing the edit's record fails on every try.
        self.world.status_write_failure_re = re.compile(r"v1 posted [0-9]+ sha256:(?!0{64})")
        self.world.status_write_failures = rdp.GITHUB_TRIES
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 1)
        self.assertIn("Far fewer steps", self.world.messages[message_id]["content"])
        release["body"] = HIGHLIGHTS_BODY  # the notes go back to what the record last held
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(self.world.messages[message_id]["content"], original)
        [record] = self.records()
        digest = rdp.render(TAG, HIGHLIGHTS_BODY).digest
        self.assertEqual(self.world.newest_state(record["id"]), f"v1 posted {message_id} sha256:{digest}")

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

    def test_an_edit_drops_the_ping_line(self):
        release = self.world.add_release()
        self.assertEqual(self.runner.run(**PING), 0)
        [message_id] = self.world.messages
        pinged = self.world.messages[message_id]["content"]
        self.assertEqual(pinged, rdp.render(TAG, HIGHLIGHTS_BODY).content + f"\n<@&{ALERT_ROLE}>")
        release["body"] = HIGHLIGHTS_BODY.replace("Fewer steps", "Far fewer steps")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited", **PING), 0)
        edited = self.world.messages[message_id]["content"]
        self.assertEqual(edited, rdp.render(TAG, release["body"]).content)
        self.assertEqual(self.world.replies[-1]["mention_roles"], [])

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


class Waiting(unittest.TestCase):
    """A live release with no highlights is never posted."""

    def setUp(self):
        self.world = FakeWorld()
        self.runner = Runner(self.world)
        self.release = self.world.add_release(body=fixture("v0.12.2"))

    def test_automatic_runs_wait_and_write_nothing(self):
        for event in ("published", "released", "edited"):
            self.assertEqual(self.runner.run(ANNOUNCE_EVENT=event), 0, event)
            self.assertIn("Waiting for a Highlights section", self.runner.summary, event)
        self.assertEqual(self.world.writes(), [])
        self.assertEqual(self.world.deployments, [])

    def test_a_manual_sync_fails_with_the_message(self):
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="manual"), 1)
        output = self.runner.out.getvalue()
        self.assertIn(rdp.NO_HIGHLIGHTS, output)
        self.assertIn("within 24 hours of publishing", output)
        self.assertEqual(self.world.writes(), [])

    def test_unposted_and_removed_records_wait_too(self):
        for state in ("v1 unposted", "v1 removed"):
            world = FakeWorld()
            runner = Runner(world)
            release = world.add_release(body=fixture("v0.12.2"))
            world.add_record(TAG, release["id"], "v1 pending", state)
            for event in ("published", "released", "edited"):
                self.assertEqual(runner.run(ANNOUNCE_EVENT=event), 0, (state, event))
            self.assertEqual(runner.run(ANNOUNCE_EVENT="manual"), 1, state)
            self.assertIn(rdp.NO_HIGHLIGHTS, runner.out.getvalue(), state)
            self.assertEqual(world.writes(), [], state)

    def test_a_half_written_record_still_needs_a_person(self):
        deployment = self.world.add_record(TAG, self.release["id"], "v1 pending")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 1)
        self.assertIn("Post state unknown", self.runner.out.getvalue())
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="manual"), 1)
        self.assertIn(rdp.NO_HIGHLIGHTS, self.runner.out.getvalue())
        self.assertEqual(self.world.newest_state(deployment), "v1 pending")
        self.assertEqual(self.world.writes(), [])

    def test_an_unusable_section_says_so(self):
        self.release["body"] = body_with_highlights("odd ](x) text")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="manual"), 1)
        self.assertIn(rdp.UNUSABLE_HIGHLIGHTS, self.runner.out.getvalue())
        self.assertIn("a link could not be checked", self.runner.summary)

    def test_an_old_release_without_highlights_says_to_sync_by_hand(self):
        self.release["published_at"] = hours_ago(25)
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="manual"), 1)
        self.assertIn("run this workflow by hand with action sync", self.runner.out.getvalue())


class Fresh(unittest.TestCase):
    """Automatic runs post only a release published under 24 hours ago."""

    def setUp(self):
        self.world = FakeWorld()
        self.runner = Runner(self.world)

    def pinged(self) -> bool:
        [message] = self.world.messages.values()
        return message["content"].endswith(f"<@&{ALERT_ROLE}>")

    def test_highlights_added_within_a_day_post_with_the_ping(self):
        self.world.add_release(published_at=hours_ago(23))
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited", **PING), 0)
        self.assertTrue(self.pinged())

    def test_highlights_added_after_a_day_wait_for_a_manual_sync(self):
        self.world.add_release(published_at=hours_ago(25))
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited", **PING), 0)
        self.assertEqual(self.world.writes(), [])
        self.assertIn("takes a manual sync", self.runner.summary)
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="manual", **PING), 0)
        self.assertFalse(self.pinged())

    def test_publish_events_post_only_a_fresh_release(self):
        for event in ("published", "released"):
            world = FakeWorld()
            world.add_release(published_at=hours_ago(25))
            self.assertEqual(Runner(world).run(ANNOUNCE_EVENT=event, **PING), 0, event)
            self.assertEqual(world.writes(), [], event)

    def test_a_removed_post_comes_back_only_while_fresh(self):
        release = self.world.add_release(published_at=hours_ago(25))
        self.world.add_record(TAG, release["id"], "v1 pending", posted(), "v1 removed", environment=PRODUCTION_RECORDS)
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="published", **PING), 0)
        self.assertEqual(self.world.writes(), [])
        release["published_at"] = hours_ago(23)
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="published", **PING), 0)
        self.assertFalse(self.pinged())


class PingRule(unittest.TestCase):
    """At most one ping per release."""

    CASES = (
        # event, hours since publishing, record history oldest first, ping
        ("published", 1, None, True),
        ("released", 1, None, True),
        ("edited", 1, None, True),
        ("edited", 23, ("v1 pending", "v1 unposted"), True),
        ("released", 1, ("v1 pending", "v1 unposted", "v1 pending", "v1 unposted"), True),
        ("edited", 1, ("v1 pending", "v1 pending", "v1 unposted"), False),  # a lost answer
        ("published", 1, ("v1 pending", posted(), "v1 pending", "v1 unposted"), False),
        ("published", 1, ("v1 pending", posted(), "v1 removed"), False),
        ("edited", 1, ("v1 removed", "v1 pending", "v1 unposted"), False),
        ("manual", 1, None, False),
        ("manual", 1, ("v1 pending", "v1 unposted"), False),
    )

    def test_the_rule(self):
        for event, hours, history, ping in self.CASES:
            world = FakeWorld()
            release = world.add_release(published_at=hours_ago(hours))
            if history:
                world.add_record(TAG, release["id"], *history, environment=PRODUCTION_RECORDS)
            code = Runner(world).run(ANNOUNCE_EVENT=event, **PING)
            case = (event, hours, history)
            self.assertEqual(code, 0, case)
            [message] = world.messages.values()
            self.assertEqual(message["content"].endswith(f"<@&{ALERT_ROLE}>"), ping, case)

    def test_a_half_written_record_never_reaches_the_ping(self):
        world = FakeWorld()
        release = world.add_release()
        world.add_record(TAG, release["id"], "v1 unposted", "v1 pending", environment=PRODUCTION_RECORDS)
        self.assertEqual(Runner(world).run(ANNOUNCE_EVENT="edited", **PING), 1)
        self.assertEqual(world.messages, {})


class LosingTheSection(unittest.TestCase):
    def setUp(self):
        self.world = FakeWorld()
        self.runner = Runner(self.world)
        self.release = self.world.add_release()
        self.runner.run()
        [self.message_id] = self.world.messages
        [self.record] = self.world.deployments

    def test_the_post_drops_to_its_headline_and_comes_back(self):
        before = self.world.newest_state(self.record["id"])
        content = self.world.messages[self.message_id]["content"]
        self.release["body"] = fixture("v0.12.2")
        calls = len(self.world.calls)
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual([c for c in self.world.calls[calls:] if c[0] == "PATCH"], [("PATCH", "discord:/messages/<id>")])
        self.assertEqual(
            self.world.messages[self.message_id]["content"], f"{HEADING}\n[{rdp.FULL_NOTES}]({RELEASE_LINK})"
        )
        self.assertNotEqual(self.world.newest_state(self.record["id"]), before)
        self.release["body"] = HIGHLIGHTS_BODY
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(list(self.world.messages), [self.message_id])
        self.assertEqual(self.world.newest_state(self.record["id"]), before)
        self.assertEqual(self.world.messages[self.message_id]["content"], content)

    def test_a_post_cut_to_its_headline_then_deleted_is_recorded_removed_by_a_manual_sync(self):
        self.release["body"] = fixture("v0.12.2")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited"), 0)  # cut to its headline
        self.world.messages.clear()  # then deleted in Discord
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="manual"), 1)
        self.assertIn(rdp.NO_HIGHLIGHTS, self.runner.out.getvalue())
        self.assertEqual(self.world.newest_state(self.record["id"]), "v1 removed")
        self.assertEqual(self.world.messages, {})

    def test_a_manual_sync_of_a_deleted_post_without_highlights_fails(self):
        self.world.messages.clear()
        self.release["body"] = fixture("v0.12.2")
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="manual"), 1)
        self.assertIn(rdp.NO_HIGHLIGHTS, self.runner.out.getvalue())
        self.assertEqual(self.world.messages, {})
        self.assertEqual(self.world.newest_state(self.record["id"]), "v1 removed")


class CheckMode(unittest.TestCase):
    """The release's own run: read-only, fails when a person is needed."""

    def setUp(self):
        self.world = FakeWorld()
        self.runner = Runner(self.world)

    def outcome(self) -> str:
        return self.runner.out.getvalue()

    def test_a_release_that_is_not_live_passes(self):
        self.assertEqual(self.runner.check(), 0)  # gone
        release = self.world.add_release(body=fixture("v0.12.2"), draft=True)
        self.assertEqual(self.runner.check(), 0)
        release.update(draft=False, prerelease=True)
        self.assertEqual(self.runner.check(), 0)

    def test_no_highlights_fails_with_what_to_do(self):
        release = self.world.add_release(body=fixture("v0.12.2"), published_at=hours_ago(23))
        self.assertEqual(self.runner.check(), 1)
        self.assertIn(f"{rdp.NO_HIGHLIGHTS} If this one has changes worth announcing, add a `## Highlights` "
                      "section within 24 hours", self.outcome())
        release["published_at"] = hours_ago(25)
        self.assertEqual(self.runner.check(), 1)
        self.assertIn(f"{rdp.NO_HIGHLIGHTS} If this one has changes worth announcing, add one, then run this "
                      "workflow by hand with action sync.", self.outcome())

    def test_an_unusable_section_fails_and_lists_what_was_left_out(self):
        self.world.add_release(body=body_with_highlights("odd ](x) text"))
        self.assertEqual(self.runner.check(), 1)
        self.assertIn(rdp.UNUSABLE_HIGHLIGHTS, self.outcome())
        self.assertIn("a link could not be checked", self.runner.summary)

    def test_a_posted_release_that_lost_its_section_says_so(self):
        release = self.world.add_release(body=fixture("v0.12.2"))
        self.world.add_record(TAG, release["id"], posted(), environment=PRODUCTION_RECORDS)
        self.assertEqual(self.runner.check(ANNOUNCE_EVENT="edited"), 1)
        self.assertIn(rdp.LOST_HIGHLIGHTS, self.outcome())

    def test_highlights_on_a_fresh_release_pass(self):
        self.world.add_release(published_at=hours_ago(23))
        self.assertEqual(self.runner.check(), 0)
        self.assertEqual(self.world.calls, [("GET", f"github:releases/tags/{TAG}")])

    def test_an_old_release_with_highlights_depends_on_its_record(self):
        for history, code, text in (
            (None, 1, rdp.LATE),
            (("v1 pending", "v1 unposted"), 1, rdp.LATE),
            (("v1 pending", posted()), 0, "was announced"),
            (("v1 pending", posted(), "v1 removed"), 0, "was announced"),
            (("v1 pending",), 1, rdp.UNKNOWN_STATE),
        ):
            world = FakeWorld()
            runner = Runner(world)
            release = world.add_release(published_at=hours_ago(25))
            if history:
                world.add_record(TAG, release["id"], *history, environment=PRODUCTION_RECORDS)
            self.assertEqual(runner.check(ANNOUNCE_EVENT="edited"), code, history)
            self.assertIn(text, runner.out.getvalue(), history)

    def test_it_only_reads_github(self):
        requests = []

        def recording(method, url, headers, body):
            requests.append((method, url))
            return self.world.transport(method, url, headers, body)

        release = self.world.add_release(body=fixture("v0.12.2"), published_at=hours_ago(25))
        self.world.add_record(TAG, release["id"], "v1 pending", "v1 unposted", environment=PRODUCTION_RECORDS)
        for webhook in (WEBHOOK, ""):
            out = io.StringIO()
            check_env = env(
                ANNOUNCE_MODE="check", ANNOUNCE_ENVIRONMENT="discord-announcements",
                GITHUB_REF=f"refs/tags/{TAG}", DISCORD_WEBHOOK_URL=webhook,
            )
            self.assertEqual(rdp.run(check_env, transport=recording, out=out, sleep=lambda _: None, now=NOW), 1)
            self.assertNotIn("::add-mask::", out.getvalue())
        self.assertTrue(requests)
        for method, url in requests:
            self.assertEqual(method, "GET")
            self.assertTrue(url.startswith(f"{rdp.GITHUB_API}/repos/{rdp.REPOSITORY}/"), url)

    def test_post_mode_still_refuses_a_tag_ref_and_modes_are_exact(self):
        self.world.add_release()
        self.assertEqual(self.runner.run(GITHUB_REF=f"refs/tags/{TAG}"), 1)
        for mode in ("Check", "post", "x", "check "):
            self.assertEqual(self.runner.check(ANNOUNCE_MODE=mode), 1, mode)
        self.assertEqual(self.world.calls, [])

    def test_it_logs_no_notes_text(self):
        self.world.add_release(body=body_with_highlights(
            "::warning::forged UNIQUE-NOTES-MARKER", "`ticks` and [x](https://evil.example/path)",
        ))
        self.assertEqual(self.runner.check(), 0)
        stdout = self.outcome()
        self.assertNotIn("UNIQUE-NOTES-MARKER", stdout)
        self.assertNotIn("evil", stdout)
        block = self.runner.summary.split("```")[1]
        self.assertNotIn("`", block)
        self.assertNotIn("https://", block)

    def test_large_notes_check_quickly(self):
        self.world.add_release(body="## Highlights\n\n- " + "a." * 62500)
        start = time.monotonic()
        self.runner.check()
        self.assertLess(time.monotonic() - start, 10)


def deadline(published_at: str) -> int:
    when = datetime.datetime.fromisoformat(published_at.replace("Z", "+00:00"))
    return int((when + rdp.FRESH_WINDOW).timestamp())


class TeamNotices(unittest.TestCase):
    """The line in a team channel when a release needs a person."""

    NAME = "AutoGPT Platform v0.12.1"
    WAITING = (
        "**AutoGPT Platform v0.12.1 isn't announced in Discord: its notes have no Highlights section.** Not "
        "every release needs one. If this one has changes worth announcing, add a `## Highlights` section "
        "before <t:{due}:f> and it posts automatically. " + NOTES_LINK
    )

    def setUp(self):
        self.world = FakeWorld()
        self.runner = Runner(self.world)

    def run_job(self, **overrides) -> int:
        return self.runner.run(**{**NOTIFY, **overrides})

    def texts(self, world: FakeWorld | None = None) -> list[str]:
        return [notice["content"] for notice in (world or self.world).notices]

    def assert_plain(self, payload: dict) -> None:
        self.assertEqual(payload["allowed_mentions"], {"parse": []})
        for key in ("username", "avatar_url", "embeds"):
            self.assertNotIn(key, payload)
        self.assertEqual(set(re.findall(r"(.)https://", payload["content"])), {"<"}, "every link inside < >")

    def ledger_reads(self, world: FakeWorld | None = None) -> int:
        return sum(1 for call in (world or self.world).calls if call == ("GET", "github:deployments"))

    # Test 26: each outcome and its text.

    def test_waiting(self):
        self.world.add_release(body=fixture("v0.12.2"))
        self.assertEqual(self.run_job(), 0)
        self.assertEqual(self.texts(), [self.WAITING.format(due=deadline("2026-12-06T11:00:00Z"))])
        self.assert_plain(self.world.notices[0])
        self.assertEqual(self.world.ledger(), ["v1 noticed waiting"])

    def test_unusable(self):
        self.world.add_release(body=body_with_highlights("odd ](x) text"))
        self.assertEqual(self.run_job(), 0)
        due = deadline("2026-12-06T11:00:00Z")
        self.assertEqual(self.texts(), [
            f"**{self.NAME} is not announced in Discord yet.** Its Highlights section has nothing that can be "
            f"posted. Fix it before <t:{due}:f> and it is announced automatically. What was left out: "
            f"{RUN_LINK} {NOTES_LINK}"
        ])

    def test_late(self):
        self.world.add_release(published_at=hours_ago(25))
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(self.texts(), [
            f"**{self.NAME} has highlights but is not announced.** It was published over 24 hours ago, so it "
            "takes a manual run, with no ping: <https://github.com/Significant-Gravitas/AutoGPT/actions/"
            "workflows/platform-release-announce.yml> (tag, target test, action sync)."
        ])
        self.assert_plain(self.world.notices[0])

    def test_lost(self):
        release = self.world.add_release()
        self.assertEqual(self.run_job(), 0)
        self.assertEqual(self.world.notices, [])
        release["body"] = fixture("v0.12.2")
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(self.texts(), [
            f"**The #announcements post for {self.NAME} now shows only its headline.** Its notes no longer "
            f"have a Highlights section. Put it back and the post is updated. {NOTES_LINK}"
        ])

    def test_failed(self):
        self.world.add_release()
        self.world.create_mode = "refuse"
        self.assertEqual(self.run_job(), 1)
        self.assertEqual(self.texts(), [f"**The Discord post for {self.NAME} needs a person.** Discord refused the post. {RUN_LINK}"])
        self.assert_plain(self.world.notices[0])

    def test_clean_and_quiet_runs_send_nothing(self):
        self.world.add_release()
        self.assertEqual(self.run_job(), 0)  # posted
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="released"), 0)  # unchanged
        quiet = FakeWorld()
        quiet.add_release(body=fixture("v0.12.2"), published_at=hours_ago(25))
        self.assertEqual(Runner(quiet).run(ANNOUNCE_EVENT="edited", **NOTIFY), 0)
        for world in (self.world, quiet):
            self.assertEqual(world.notices, [])
            self.assertEqual(world.ledger(), [])

    # Test 27.

    def test_nothing_from_the_release_reaches_a_notice(self):
        self.world.add_release(
            body="## Notes\n\n@everyone <@123456789012345678> https://evil.example [x](https://evil.example)\n",
            name="@here <@&1> https://evil.example", author={"login": "evil<@123>"},
        )
        self.assertEqual(self.run_job(), 0)
        self.assertEqual(self.texts(), [self.WAITING.format(due=deadline("2026-12-06T11:00:00Z"))])

    # Test 28.

    def test_a_waiting_release_is_noticed_once(self):
        self.world.add_release(body=fixture("v0.12.2"))
        for event in ("published", "released", "edited", "edited"):
            self.assertEqual(self.run_job(ANNOUNCE_EVENT=event), 0, event)
        self.assertEqual(len(self.world.notices), 1)

    def test_lost_restored_lost_is_noticed_twice(self):
        release = self.world.add_release()
        self.run_job()
        for body in (fixture("v0.12.2"), HIGHLIGHTS_BODY, fixture("v0.12.2")):
            release["body"] = body
            self.assertEqual(self.run_job(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual([text.split("**")[1] for text in self.texts()],
                         [f"The #announcements post for {self.NAME} now shows only its headline."] * 2)
        self.assertEqual(self.world.ledger(), ["v1 noticed lost", "v1 clear", "v1 noticed lost"])

    def test_different_failures_are_noticed_and_repeats_are_not(self):
        self.world.add_release()
        self.world.create_mode = "refuse"
        self.assertEqual(self.run_job(), 1)
        self.world.create_mode = "500"
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="edited"), 1)  # post state unknown
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="edited"), 1)  # the same again
        self.assertEqual(len(self.world.notices), 2)
        self.assertIn("Discord refused the post.", self.texts()[0])
        self.assertIn("Post state unknown", self.texts()[1])

    # Tests 29 and 30.

    def test_a_clean_run_clears_once(self):
        release = self.world.add_release(body=fixture("v0.12.2"))
        self.run_job()
        release["body"] = HIGHLIGHTS_BODY
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="edited"), 0)  # posts
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="edited"), 0)  # unchanged
        self.assertEqual(self.world.ledger(), ["v1 noticed waiting", "v1 clear"])
        self.assertEqual(len(self.world.notices), 1)

    def test_a_quiet_run_neither_sends_nor_clears(self):
        release = self.world.add_release(body=fixture("v0.12.2"))
        self.run_job()
        release["published_at"] = hours_ago(25)
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(self.world.ledger(), ["v1 noticed waiting"])
        self.assertEqual(len(self.world.notices), 1)

    def test_manual_runs_never_send_and_a_clean_one_clears(self):
        release = self.world.add_release(body=fixture("v0.12.2"))
        self.run_job()
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="manual"), 1)  # no highlights
        self.assertEqual(len(self.world.notices), 1)
        release["body"] = HIGHLIGHTS_BODY
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="manual"), 0)
        self.assertEqual(len(self.world.notices), 1)
        self.assertEqual(self.world.ledger(), ["v1 noticed waiting", "v1 clear"])

    # Test 31.

    def test_off_switches(self):
        self.world.add_release(body=fixture("v0.12.2"))
        self.assertEqual(self.runner.run(), 0)  # no notice secret
        self.assertIn("Team notices are off", self.runner.summary)
        self.assertEqual(self.ledger_reads(), 1)  # the post records only
        self.assertFalse([call for call in self.world.calls if call[1].startswith("notice:")])
        self.assertEqual(self.run_job(DISCORD_WEBHOOK_URL=""), 0)  # no post secret
        self.assertEqual(self.world.notices, [])
        calls = len(self.world.calls)
        self.assertEqual(self.runner.check(**NOTIFY, DISCORD_WEBHOOK_URL=WEBHOOK), 1)
        self.assertFalse([call for call in self.world.calls[calls:] if not call[1].startswith("github:")])

    # Test 32.

    def test_the_guard(self):
        for setup in (
            lambda world: {"DISCORD_NOTICE_WEBHOOK_URL": WEBHOOK},
            lambda world: setattr(world, "notice_channel", world.post_channel),
            lambda world: world.unreadable_webhooks.add("post"),
            lambda world: world.unreadable_webhooks.add("notice"),
        ):
            world = FakeWorld()
            world.add_release(body=fixture("v0.12.2"))
            runner = Runner(world)
            overrides = setup(world) or {}
            self.assertEqual(runner.run(**{**NOTIFY, **overrides}), 1)
            self.assertEqual(world.notices, [])
            self.assertFalse([call for call in world.calls if call[0] == "POST" and "wait" in call[1]])
            self.assertIn("The team notice could not be sent.", runner.out.getvalue())
            self.assertEqual(world.ledger(), [])

    # Test 33.

    def test_a_notice_that_fails_leaves_the_post_alone(self):
        for mode in ("refuse", "timeout", "500"):
            world = FakeWorld()
            release = world.add_release()
            runner = Runner(world)
            runner.run(**NOTIFY)
            [record] = world.deployments
            release["body"] = fixture("v0.12.2")
            world.notice_mode = mode
            self.assertEqual(runner.run(ANNOUNCE_EVENT="edited", **NOTIFY), 1, mode)
            [message] = world.messages.values()
            self.assertNotIn("Faster sign-up", message["content"], mode)  # the edit still happened
            self.assertTrue(world.newest_state(record["id"]).startswith("v1 posted"), mode)
            self.assertEqual(world.ledger(), [], mode)

    def test_a_lost_notice_that_failed_is_sent_by_the_next_run(self):
        release = self.world.add_release()
        self.run_job()
        release["body"] = fixture("v0.12.2")
        self.world.notice_mode = "refuse"
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="edited"), 1)
        self.world.notice_mode = "ok"
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="edited"), 0)  # the post is unchanged
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="edited"), 0)
        self.assertEqual(len(self.world.notices), 1)
        self.assertEqual(self.world.ledger(), ["v1 noticed lost"])

    def test_a_notice_secret_in_the_wrong_form_is_flagged_on_every_run(self):
        self.world.add_release()
        wrong = f"https://discordapp.com/api/webhooks/{NOTICE_ID}/{NOTICE_TOKEN}"
        self.assertEqual(self.runner.run(DISCORD_NOTICE_WEBHOOK_URL=wrong), 0)  # posted; nothing to notice
        output = self.runner.out.getvalue()
        self.assertIn("::warning::DISCORD_NOTICE_WEBHOOK_URL is not a Discord webhook URL", output)
        self.assertNotIn("discordapp.com", output)

    def test_a_notice_whose_ledger_write_fails_is_sent_again(self):
        self.world.add_release(body=fixture("v0.12.2"))
        self.world.ledger_write_failures = 3
        self.assertEqual(self.run_job(), 1)
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="released"), 0)
        self.assertEqual(len(self.world.notices), 2)

    def test_an_unreadable_ledger_still_sends(self):
        self.world.add_release(body=fixture("v0.12.2"))
        self.world.ledger_unreadable = True
        self.assertEqual(self.run_job(), 1)
        self.assertEqual(len(self.world.notices), 1)
        self.assertIn("its ledger could not be read", self.runner.out.getvalue())

    # Test 34.

    def test_ledger_and_post_records_stay_apart(self):
        release = self.world.add_release()
        github = rdp.GitHub("ghs_test", self.world.transport, lambda _: None)
        post_record = self.world.add_record(TAG, release["id"], posted())
        ledger = self.world.add_record(TAG, release["id"], "v1 noticed waiting", task=rdp.NOTICE_TASK)
        environment = "discord-announcements-test-record"
        self.assertEqual([r.deployment_id for r in rdp.read_records(github, TAG, environment, release["id"])], [post_record])
        self.assertEqual(rdp.read_ledger(github, TAG, environment, release["id"]), (ledger, "v1 noticed waiting"))

    def test_a_ledger_doesnt_change_the_ping(self):
        world = FakeWorld()
        release = world.add_release()
        world.add_record(TAG, release["id"], "v1 noticed lost", task=rdp.NOTICE_TASK, environment=PRODUCTION_RECORDS)
        Runner(world).run(**PING)
        [message] = world.messages.values()
        self.assertTrue(message["content"].endswith(f"<@&{ALERT_ROLE}>"))

    # Test 35.

    def test_the_notice_secret_is_kept_like_the_other(self):
        self.world.add_release(body=fixture("v0.12.2"))
        self.world.notice_mode = "timeout"
        self.run_job()
        output = self.runner.out.getvalue()
        self.assertIn(f"::add-mask::{NOTICE_TOKEN}", output)
        self.assertNotIn("discord.com", output)
        for line in output.splitlines():
            if NOTICE_TOKEN in line:
                self.assertTrue(line.startswith("::add-mask::"))
        self.assertFalse(hasattr(rdp.NoticeWebhook, "edit"))
        self.assertFalse(hasattr(rdp.NoticeWebhook, "delete"))
        self.assertFalse(hasattr(rdp.NoticeWebhook, "create"))

    # Test 36.

    def test_a_failure_for_a_deleted_release_is_noticed_without_a_ledger(self):
        release = self.world.add_release()
        self.world.add_record(TAG, release["id"], "v1 pending")
        del self.world.releases[TAG]
        self.assertEqual(self.run_job(ANNOUNCE_EVENT="deleted"), 1)
        self.assertEqual(len(self.world.notices), 1)
        self.assertIn("Post state unknown", self.texts()[0])
        self.assertEqual(self.ledger_reads(), 1)  # the post records only
        self.assertEqual(self.world.ledger(), [])

    def test_a_failure_for_a_gone_release_named_by_its_id_is_noticed_once(self):
        old = self.world.add_release()
        self.world.add_record(TAG, old["id"], "v1 pending")
        self.world.add_release()  # a new release takes the tag
        for _ in range(2):  # the failed run, then a re-run of it
            self.assertEqual(self.run_job(ANNOUNCE_EVENT="deleted", ANNOUNCE_RELEASE_ID=str(old["id"])), 1)
        self.assertEqual(len(self.world.notices), 1)
        self.assertIn("Post state unknown", self.texts()[0])
        [ledger] = [d for d in self.world.deployments if d["task"] == rdp.NOTICE_TASK]
        self.assertEqual(ledger["payload"], {"release_id": old["id"]})
        [noticed] = self.world.ledger()
        self.assertRegex(noticed, r"^v1 noticed failed [0-9a-f]{8}$")
        self.assertFalse([c for c in self.world.calls if c[1].startswith("github:releases/")])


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

    def test_the_history_says_whether_a_post_ever_went_out(self):
        self.world.add_record(TAG, self.release["id"], "v1 pending", posted(), "v1 pending", "v1 unposted")
        [record] = self.read(self.release["id"])
        self.assertEqual((record.state, record.reached), ("unposted", True))
        world = FakeWorld()
        release = world.add_release()
        world.add_record(TAG, release["id"], "v1 pending", "v1 unposted")
        [record] = rdp.read_records(rdp.GitHub("ghs_test", world.transport, lambda _: None), TAG,
                                    "discord-announcements-test-record", release["id"])
        self.assertEqual((record.state, record.reached), ("unposted", False))

    def test_a_try_whose_answer_was_lost_counts_as_reached(self):
        for history, reached in (
            (("v1 pending", "v1 pending", "v1 unposted"), True),
            (("v1 pending", "v1 unposted", "v1 pending", "v1 unposted"), False),
        ):
            world = FakeWorld()
            release = world.add_release()
            world.add_record(TAG, release["id"], *history)
            [record] = rdp.read_records(rdp.GitHub("ghs_test", world.transport, lambda _: None), TAG,
                                        "discord-announcements-test-record", release["id"])
            self.assertEqual((record.state, record.reached), ("unposted", reached), history)

    def test_a_long_history_is_read_to_the_end(self):
        self.world.add_record(TAG, self.release["id"], "v1 pending", posted(), *(["v1 pending", "v1 unposted"] * 100))
        [record] = self.read(self.release["id"])
        self.assertEqual((record.state, record.reached), ("unposted", True))

    def test_a_history_longer_than_is_read_counts_as_reached(self):
        self.world.add_record(TAG, self.release["id"], *(["v1 unposted"] * (rdp.STATUS_PAGES * 100)))
        [record] = self.read(self.release["id"])
        self.assertTrue(record.reached)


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
        self.assertEqual(set(inputs), {"tag", "target", "action", "event", "release_id"})
        self.assertEqual(inputs["target"]["options"], ["test", "production"])
        self.assertEqual(inputs["target"]["default"], "test")
        self.assertEqual(inputs["action"]["options"], list(rdp.ACTIONS))
        self.assertEqual(inputs["event"]["options"], list(rdp.EVENTS))
        for name in ("target", "action", "event"):
            self.assertEqual(inputs[name]["type"], "choice", name)
        # Older tags' relays don't send it, so it needs a default.
        self.assertEqual((inputs["release_id"]["type"], inputs["release_id"]["default"]), ("string", ""))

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

    def test_relay_is_exactly_this(self):
        # Every tag carries a frozen copy of the relay, so a change to it is a
        # change to all later tags' copies, never to earlier ones.
        self.assertEqual(self.jobs["relay"], {
            "if": "github.event_name == 'release' && github.repository == 'Significant-Gravitas/AutoGPT' "
                  "&& startsWith(github.event.release.tag_name, 'autogpt-platform-')",
            "name": "Ask master to post",
            "runs-on": "ubuntu-latest",
            "timeout-minutes": 2,
            "permissions": {"actions": "write"},
            "steps": [{
                "name": "Dispatch master's copy of this workflow",
                "env": {
                    "GH_TOKEN": "${{ github.token }}",
                    "TAG": "${{ github.event.release.tag_name }}",
                    "EVENT": "${{ github.event.action }}",
                    "RELEASE_ID": "${{ github.event.release.id }}",
                },
                "run": 'gh workflow run platform-release-announce.yml --repo "$GITHUB_REPOSITORY" '
                       '--ref refs/heads/master -f "tag=$TAG" -f "event=$EVENT" -f "release_id=$RELEASE_ID" '
                       '-f target=production -f action=sync',
            }],
        })

    def test_check_reads_only_and_runs_masters_script(self):
        check = self.jobs["check"]
        self.assertIn("github.event_name == 'release'", check["if"])
        self.assertIn("github.repository == 'Significant-Gravitas/AutoGPT'", check["if"])
        self.assertIn("startsWith(github.event.release.tag_name, 'autogpt-platform-')", check["if"])
        self.assertEqual(sorted(re.findall(r"github\.event\.action == '([a-z]+)'", check["if"])), ["edited", "released"])
        self.assertNotIn("environment", check)
        self.assertEqual(check["permissions"], {"contents": "read", "deployments": "read"})
        self.assertNotIn("secrets.", yaml.safe_dump(check))
        for job in self.jobs.values():
            self.assertNotIn("needs", job)
        checkout, script = check["steps"]
        self.assertEqual(checkout["uses"], self.jobs["post"]["steps"][0]["uses"])
        self.assertEqual(checkout["with"]["ref"], "refs/heads/master")
        self.assertIs(checkout["with"]["persist-credentials"], False)
        self.assertEqual(checkout["with"]["sparse-checkout"], ".github/workflows/scripts/release_discord_post.py")
        self.assertEqual(script["env"], {
            "ANNOUNCE_MODE": "check",
            "ANNOUNCE_TAG": "${{ github.event.release.tag_name }}",
            "ANNOUNCE_EVENT": "${{ github.event.action }}",
            "ANNOUNCE_ENVIRONMENT": "discord-announcements",
            "GH_TOKEN": "${{ github.token }}",
        })
        self.assertEqual(script["run"], "python3 -I .github/workflows/scripts/release_discord_post.py")

    def test_its_checks_never_hold_a_pull_request(self):
        for job in self.jobs.values():
            self.assertTrue(check_actions_status.is_advisory({"name": job["name"]}), job["name"])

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
        # Runs for one release and target go one at a time, and a waiting run is never replaced.
        self.assertEqual(
            post["concurrency"],
            {"group": "release-announce-${{ inputs.target }}-${{ inputs.tag }}", "cancel-in-progress": False,
             "queue": "max"},
        )
        checkout, script = post["steps"]
        self.assertEqual(checkout["with"]["persist-credentials"], False)
        self.assertEqual(checkout["with"]["ref"], "${{ github.sha }}")
        self.assertNotIn("env", checkout)
        self.assertEqual(script["env"]["ANNOUNCE_ENVIRONMENT"], expression)
        self.assertEqual(script["env"]["DISCORD_WEBHOOK_URL"], "${{ secrets.DISCORD_WEBHOOK_URL }}")
        self.assertEqual(script["env"]["DISCORD_NOTICE_WEBHOOK_URL"], "${{ secrets.DISCORD_NOTICE_WEBHOOK_URL }}")
        self.assertEqual(script["env"]["ANNOUNCE_RELEASE_ID"], "${{ inputs.release_id }}")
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
