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
OFFER_ID = "823456789012345678"
OFFER_TOKEN = "0ff3r" + "z" * 63
OFFER_WEBHOOK = f"https://discord.com/api/webhooks/{OFFER_ID}/{OFFER_TOKEN}"
OFFERS = {"DISCORD_OFFER_WEBHOOK_URL": OFFER_WEBHOOK}
BELL = {"reactions": [{"emoji": {"id": None, "name": "\U0001F514"}, "count": 1}]}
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
        # What Discord answered to each post and edit, oldest first, and what
        # each post asked for.
        self.replies: list[dict] = []
        self.created: list[dict] = []
        self.after_create = None  # called with each new post's id, to change the world mid-run
        self.delete_refused: set[str] = set()  # message ids Discord refuses to delete
        self.before_ping_record = None  # one-shot: runs as a ping record is made, before it
        self.after_ping_record = None  # one-shot: runs just after a ping record is made
        # The team notice webhook.
        self.notices: list[dict] = []
        self.notice_mode = "ok"  # ok, refuse, timeout, 500
        self.post_channel = "323456789012345678"
        self.notice_channel = "423456789012345678"
        self.unreadable_webhooks: set[str] = set()  # "post", "notice"
        self.ledger_write_failures = 0
        self.ledger_unreadable = False
        # The ping ledger, the hold records and the hold line's webhook.
        self.ping_ledger_unreadable = False
        self.ping_ledger_oldest_first = False
        self.ping_record_create_fails = False
        self.hold_record_create_fails = False
        self.hold_listing_unreadable = False
        self.post_guild = "223456789012345678"
        self.notice_guild = "523456789012345678"
        self.offer_guild = "623456789012345678"
        self.offer_channel = "723456789012345678"
        self.offers: list[dict] = []  # lines sent through the hold line's webhook
        self.offer_ids: list[str] = []  # and their ids
        self.offer_mode = "ok"  # ok, refuse, timeout, 500: answers to its sends
        self.team_edit_mode = "ok"  # ok, refuse, 500: answers to its edits
        self.team_edits: list[tuple[str, dict]] = []
        self.team_deleted: set[str] = set()
        self.after_team_delete = None  # called with each deleted line's id
        # Answers to reads of a line the notice or hold webhook sent, in
        # order; the last one repeats. A dict is merged into a 200 answer;
        # "gone" is Unknown Message; an int is that status; "timeout" and
        # "500" fail the read; a callable runs, to change the world, and
        # gives the answer.
        self.team_reads: list = [{}]
        self.team_messages: dict[str, dict] = {}  # id: content, and whether it was edited
        self.clock = None  # the Runner's clock, for message ids
        self.serial = 0
        # The clock at every call, beside `calls`; GitHub down from one time to another;
        # and each read of a deployment list: (task, ref, page).
        self.times: list[datetime.datetime] = []
        self.github_down: tuple[datetime.datetime, datetime.datetime] | None = None
        self.deployment_reads: list[tuple[str, str | None, str | None]] = []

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

    def add_line(self, line_id: str, content: str) -> str:
        """A line the hold webhook sent in an earlier run."""
        self.team_messages[line_id] = {"content": content, "edited": False}
        return line_id

    def now(self) -> datetime.datetime:
        return self.clock() if self.clock else NOW

    def newest_state(self, deployment_id: int) -> str:
        return self.statuses[deployment_id][0]["description"] if self.statuses[deployment_id] else ""

    def writes(self) -> list[tuple[str, str]]:
        """Every call that could change something: GitHub writes and any
        Discord call."""
        return [call for call in self.calls if call[0] != "GET" or call[1].startswith("discord:")]

    # -- transport --

    def transport(self, method, url, headers, body):
        payload = json.loads(body) if body else None
        self.times.append(self.now())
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
        if self.github_down and self.github_down[0] <= self.now() < self.github_down[1]:
            return self._json(502, {"message": "Bad Gateway"})
        if method == "GET" and parsed.path.startswith("releases/tags/"):
            release = self.releases.get(urllib.parse.unquote(parsed.path[len("releases/tags/"):]))
            if release is None or release["draft"]:
                return self._json(404, {"message": "Not Found"})
            return self._json(200, release)
        if method == "GET" and parsed.path == "deployments":
            self.deployment_reads.append((query["task"], query.get("ref"), query.get("page")))
            if self.ledger_unreadable and query["task"] == rdp.NOTICE_TASK:
                return self._json(500, {"message": "Server Error"})
            if self.hold_listing_unreadable and query["task"] == rdp.HOLD_TASK and "ref" not in query:
                return self._json(500, {"message": "Server Error"})
            found = [d for d in self.deployments
                     if ("ref" not in query or d["ref"] == query["ref"]) and d["task"] == query["task"]
                     and d["environment"] == query["environment"]]
            if self.ping_ledger_unreadable and query["task"] == rdp.PING_TASK:
                return self._json(500, {"message": "Server Error"})
            ordered = list(reversed(found)) if not self.ping_ledger_oldest_first else found
            per_page, page = int(query.get("per_page", 30)), int(query.get("page", 1))
            return self._json(200, ordered[(page - 1) * per_page : page * per_page])
        match = re.fullmatch(r"deployments/([0-9]+)/statuses", parsed.path)
        if method == "GET" and match:
            per_page, page = int(query.get("per_page", 30)), int(query.get("page", 1))
            return self._json(200, self.statuses.get(int(match[1]), [])[(page - 1) * per_page : page * per_page])
        if method == "POST" and parsed.path == "deployments":
            assert payload["auto_merge"] is False and payload["required_contexts"] == []
            if self.ping_record_create_fails and payload["task"] == rdp.PING_TASK:
                return self._json(502, {"message": "Bad Gateway"})
            if self.hold_record_create_fails and payload["task"] == rdp.HOLD_TASK:
                return self._json(502, {"message": "Bad Gateway"})
            if payload["task"] == rdp.PING_TASK and self.before_ping_record:
                hook, self.before_ping_record = self.before_ping_record, None
                hook()  # another run reserves its ping first
            deployment_id = self.next_id
            self.next_id += 1
            self.deployments.append({
                "id": deployment_id, "ref": payload["ref"], "task": payload["task"],
                "environment": payload["environment"], "payload": payload["payload"],
                "creator": {"login": rdp.BOT_LOGIN},
                "created_at": (self.clock() if self.clock else NOW).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "description": payload.get("description"),
            })
            self.statuses[deployment_id] = []
            if payload["task"] == rdp.PING_TASK and self.after_ping_record:
                hook, self.after_ping_record = self.after_ping_record, None
                hook()  # another run reserves its ping just after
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

    def snowflake(self) -> str:
        """A message id that holds the clock's time, as Discord's do."""
        now = self.clock() if self.clock else NOW
        self.serial += 1
        return str(((int(now.timestamp() * 1000) - rdp.DISCORD_EPOCH_MS) << 22) + self.serial)

    def _discord(self, method, path, payload):
        notice_base = f"/webhooks/{NOTICE_ID}/{NOTICE_TOKEN}"
        if path.startswith(notice_base):
            return self._notice(method, path[len(notice_base):], payload)
        offer_base = f"/webhooks/{OFFER_ID}/{OFFER_TOKEN}"
        if path.startswith(offer_base):
            return self._team("offer", method, path[len(offer_base):], payload)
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
            return self._json(200, {"guild_id": self.post_guild, "channel_id": self.post_channel})
        if method == "POST" and rest == "?wait=true":
            if self.create_mode == "refuse":
                return self._json(400, {"message": "Invalid Form Body"})
            if self.create_mode == "timeout":
                raise rdp.TransportError()
            if self.create_mode == "500":
                return self._json(500, {"message": "oops"})
            assert utf16(payload["content"]) <= rdp.CONTENT_LIMIT, "Discord refuses longer text"
            self.created.append(payload)
            message_id = self.add_message(payload["content"], payload.get("embeds"), payload.get("flags", 0))
            answer = self._message(message_id, payload)
            if self.after_create:
                self.after_create(message_id)
            return self._json(200, answer)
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
            if match[1] in self.delete_refused:
                return self._json(403, {"message": "Missing Permissions", "code": 50013})
            del self.messages[match[1]]
            return rdp.Response(204, b"")
        raise AssertionError(f"unexpected Discord call {method} {rest}")

    def _notice(self, method, rest, payload):
        return self._team("notice", method, rest, payload)

    def _team(self, kind, method, rest, payload):
        """The notice webhook, or the hold line's webhook."""
        self.calls.append((method, f"{kind}:" + re.sub(r"[0-9]{17,20}", "<id>", rest)))
        if method == "GET" and rest == "":
            if kind in self.unreadable_webhooks:
                return self._json(404, {"message": "Unknown Webhook"})
            guild, channel = ((self.notice_guild, self.notice_channel) if kind == "notice"
                              else (self.offer_guild, self.offer_channel))
            return self._json(200, {"guild_id": guild, "channel_id": channel})
        if method == "POST" and rest == "?wait=true":
            mode = self.notice_mode if kind == "notice" else self.offer_mode
            if mode == "refuse":
                return self._json(400, {"message": "Invalid Form Body"})
            if mode == "timeout":
                raise rdp.TransportError()
            if mode == "500":
                return self._json(500, {"message": "oops"})
            (self.notices if kind == "notice" else self.offers).append(payload)
            message_id = self.snowflake()
            if kind == "offer":
                self.offer_ids.append(message_id)
            self.team_messages[message_id] = {"content": payload["content"], "edited": False}
            return self._json(200, {"id": message_id, "content": payload["content"]})
        match = re.fullmatch(r"/messages/([0-9]+)", rest)
        assert kind == "offer" or (match and method == "GET"), "the notice webhook only sends and reads"
        unknown = self._json(404, {"message": "Unknown Message", "code": 10008})
        if match and (match[1] in self.team_deleted or match[1] not in self.team_messages):
            return unknown
        if method == "GET" and match:
            answer = self.team_reads.pop(0) if len(self.team_reads) > 1 else self.team_reads[0]
            if callable(answer):
                answer = answer()
            if answer == "timeout":
                raise rdp.TransportError()
            if answer == "500":
                return self._json(500, {"message": "oops"})
            if answer == "gone":
                return unknown
            if isinstance(answer, int):
                return self._json(answer, {"message": "Refused", "code": 50001})
            stored = self.team_messages[match[1]]
            message = {"id": match[1], "content": stored["content"],
                       "edited_timestamp": "2026-12-06T12:30:00+00:00" if stored["edited"] else None}
            message.update(answer)
            return self._json(200, message)
        if method == "PATCH" and match:
            if self.team_edit_mode == "refuse":
                return self._json(403, {"message": "Missing Permissions", "code": 50013})
            if self.team_edit_mode == "500":
                return self._json(500, {"message": "oops"})
            self.team_edits.append((match[1], payload))
            self.team_messages[match[1]] = {"content": payload["content"], "edited": True}
            return self._json(200, {"id": match[1], "content": payload["content"]})
        if method == "DELETE" and match:
            self.team_deleted.add(match[1])
            if self.after_team_delete:
                self.after_team_delete(match[1])
            return rdp.Response(204, b"")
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
        self.start = NOW
        world.clock = self.clock

    def clock(self) -> datetime.datetime:
        """The time: the start, moved on by every sleep the script asked for."""
        return self.start + datetime.timedelta(seconds=sum(self.slept))

    def run(self, **overrides) -> int:
        self.out = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            summary = pathlib.Path(directory) / "summary.md"
            code = rdp.run(
                env(**{"GITHUB_STEP_SUMMARY": str(summary), **overrides}),
                transport=self.world.transport,
                out=self.out,
                sleep=self.slept.append,
                now=self.clock(),
                clock=self.clock,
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
        return [d for d in self.world.deployments if d["environment"] == "discord-announcements-test-record" and d["task"] == rdp.TASK]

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
        [record] = [d for d in self.world.deployments if d["environment"] == PRODUCTION_RECORDS and d["task"] == rdp.TASK]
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
        # The old release's ping went out, so it still counts toward the weekly cap.
        self.assertNotIn("<@&", self.world.messages[new_message]["content"])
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


# --- The weekly cap (section 15) -----------------------------------------------


OTHER_TAG = "autogpt-platform-beta-v0.12.2"
POST_LINK = "https://discord.com/channels/223456789012345678/323456789012345678/"


def iso(when: datetime.datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def ping_record(world: FakeWorld, created: datetime.datetime, *history: str, tag: str = OTHER_TAG,
                creator: str = rdp.BOT_LOGIN, environment: str = PRODUCTION_RECORDS, release_id: int = 999) -> int:
    """A ping record as the workflow writes it, made at `created`, with its statuses oldest first."""
    return world.add_record(tag, release_id, *history, task=rdp.PING_TASK, environment=environment,
                            created_at=iso(created), creator=creator)


def pinged(world: FakeWorld) -> bool:
    [message] = world.messages.values()
    return message["content"].endswith(f"\n<@&{ALERT_ROLE}>")


def ping_records(world: FakeWorld) -> list[dict]:
    return [d for d in world.deployments if d["task"] == rdp.PING_TASK]


class PingCap(unittest.TestCase):
    """At most one ping by itself in PING_GAP, every ping on the ledger first."""

    def setUp(self):
        self.world = FakeWorld()
        self.runner = Runner(self.world)
        self.release = self.world.add_release()

    # Tests 40 and 43.

    def test_an_empty_ledger_pings_and_the_ping_is_recorded_before_the_call(self):
        self.assertEqual(self.runner.run(**PING), 0)
        self.assertTrue(pinged(self.world))
        [record] = ping_records(self.world)
        [message_id] = self.world.messages
        self.assertEqual(self.world.newest_state(record["id"]), f"v1 pinged {message_id}")
        status = self.world.statuses[record["id"]][0]
        self.assertEqual(status["state"], "inactive")
        self.assertIsNone(status["environment_url"])
        self.assertEqual((record["ref"], record["payload"]), (TAG, {"release_id": self.release["id"]}))
        calls = self.world.calls
        records_made = [i for i, call in enumerate(calls) if call == ("POST", "github:deployments")]
        self.assertEqual(len(records_made), 2)  # the post record, then the ping record
        self.assertLess(records_made[1], calls.index(("POST", "discord:?wait=true")))

    def test_the_cap(self):
        message = "923456789012345671"
        for created, history, pings in (
            (NOW - datetime.timedelta(days=5, hours=23), (f"v1 pinged {message}",), False),
            (NOW - datetime.timedelta(days=6, minutes=1), (f"v1 pinged {message}",), True),
            (NOW - datetime.timedelta(days=2), (), False),  # no status: a ping may have gone out
            (NOW - datetime.timedelta(days=2), ("v1 unpinged",), True),
            (NOW - datetime.timedelta(days=2), ("v1 unpinged", f"v1 pinged {message}"), False),
            (NOW - datetime.timedelta(days=2), (f"v1 pinged {message}", "v1 unpinged"), True),
        ):
            world = FakeWorld()
            world.add_release()
            ping_record(world, created, *history)
            self.assertEqual(Runner(world).run(**PING), 0)
            self.assertEqual(pinged(world), pings, (created, history))

    # Tests 41 and 58.

    def test_without_the_hold_webhook_a_capped_post_isnt_held(self):
        ping_record(self.world, NOW - datetime.timedelta(days=2), "v1 pinged 923456789012345671")
        self.assertEqual(self.runner.run(**PING, **NOTIFY), 0)
        self.assertFalse(pinged(self.world))
        self.assertEqual((self.world.notices, self.world.offers, self.runner.slept), ([], [], []))
        self.assertIn("holds are off (there is no DISCORD_OFFER_WEBHOOK_URL)", self.runner.summary)

    def test_only_the_workflows_ping_records_count(self):
        day_ago = NOW - datetime.timedelta(days=1)
        for setup in (
            lambda w: ping_record(w, day_ago, "v1 pinged 923456789012345671", creator="someone"),
            lambda w: ping_record(w, day_ago, "v1 pinged 923456789012345671", tag="not-a-platform-tag"),
            lambda w: ping_record(w, day_ago, "v1 pinged 923456789012345671", environment="discord-announcements-test-record"),
            lambda w: w.add_record(OTHER_TAG, 999, "v1 pinged 923456789012345671", task="another-task",
                                   environment=PRODUCTION_RECORDS, created_at=iso(day_ago)),
            lambda w: w.add_record(OTHER_TAG, 999, posted(), environment=PRODUCTION_RECORDS, created_at=iso(day_ago)),
            lambda w: w.add_record(OTHER_TAG, 999, "v1 noticed waiting", task=rdp.NOTICE_TASK,
                                   environment=PRODUCTION_RECORDS, created_at=iso(day_ago)),
        ):
            world = FakeWorld()
            world.add_release()
            setup(world)
            self.assertEqual(Runner(world).run(**PING), 0)
            self.assertTrue(pinged(world))

    def test_a_record_with_statuses_in_no_known_form_counts(self):
        ping_record(self.world, NOW - datetime.timedelta(days=1), "Deployed by hand", "v1 pinged 1", "v1 unpinged x")
        self.assertEqual(self.runner.run(**PING), 0)
        self.assertFalse(pinged(self.world))

    def test_ledger_and_post_records_stay_apart(self):
        github = rdp.GitHub("ghs_test", self.world.transport, lambda _: None)
        post_record = self.world.add_record(TAG, self.release["id"], posted(), environment=PRODUCTION_RECORDS)
        ping = ping_record(self.world, NOW - datetime.timedelta(days=1), "v1 pinged 923456789012345671",
                           tag=TAG, release_id=self.release["id"])
        self.assertEqual([r.deployment_id for r in rdp.read_records(github, TAG, PRODUCTION_RECORDS, self.release["id"])],
                         [post_record])
        self.assertEqual([r.deployment_id for r in rdp.recent_pings(github, PRODUCTION_RECORDS, NOW, rdp.PING_GAP)], [ping])

    # Re-check 4, S6: every page, any order, and doubt reads as capped.

    def test_records_that_dont_count_cant_hide_one_that_does(self):
        ping_record(self.world, NOW - datetime.timedelta(days=1), "v1 pinged 923456789012345671")
        for _ in range(100):
            ping_record(self.world, NOW - datetime.timedelta(hours=1), "v1 pinged 923456789012345672", creator="someone")
        self.assertEqual(self.runner.run(**PING), 0)
        self.assertFalse(pinged(self.world))

    def test_the_ledger_is_read_whatever_its_order(self):
        self.world.ping_ledger_oldest_first = True
        for _ in range(150):
            ping_record(self.world, NOW - datetime.timedelta(days=30), "v1 pinged 923456789012345671")
        ping_record(self.world, NOW - datetime.timedelta(days=1), "v1 pinged 923456789012345672")
        self.assertEqual(self.runner.run(**PING), 0)
        self.assertFalse(pinged(self.world))

    def test_a_ledger_longer_than_is_read_reads_as_capped_with_no_hold(self):
        for _ in range(rdp.LEDGER_PAGES * 100):
            ping_record(self.world, NOW - datetime.timedelta(days=30), "v1 pinged 923456789012345671")
        self.assertEqual(self.runner.run(**PING, **NOTIFY, **OFFERS), 0)
        self.assertFalse(pinged(self.world))
        self.assertEqual((self.world.notices, self.world.offers, self.runner.slept), ([], [], []))
        self.assertIn("more than the job reads", self.runner.out.getvalue())

    def test_a_record_with_more_statuses_than_are_read_counts(self):
        ping_record(self.world, NOW - datetime.timedelta(days=1), "v1 unpinged", *(["Deployed by hand"] * (rdp.STATUS_PAGES * 100)))
        self.assertEqual(self.runner.run(**PING), 0)
        self.assertFalse(pinged(self.world))

    def test_an_unreadable_ledger_fails_the_run_before_anything_is_posted(self):
        self.world.ping_ledger_unreadable = True
        self.assertEqual(self.runner.run(**PING), 1)
        self.assertEqual(self.world.messages, {})
        self.assertEqual([d for d in self.world.deployments], [])

    # Test 43.

    def test_a_refused_post_records_unpinged_and_a_retry_pings(self):
        self.world.create_mode = "refuse"
        self.assertEqual(self.runner.run(**PING), 1)
        [record] = ping_records(self.world)
        self.assertEqual(self.world.newest_state(record["id"]), "v1 unpinged")
        self.world.create_mode = "ok"
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="edited", **PING), 0)
        self.assertTrue(pinged(self.world))
        first, second = ping_records(self.world)
        self.assertTrue(self.world.newest_state(second["id"]).startswith("v1 pinged "))

    def test_a_refused_post_withdraws_its_ping_even_when_the_posts_status_cant_be_written(self):
        self.world.create_mode = "refuse"
        self.world.status_write_failure_re = re.compile(r"v1 unposted")
        self.world.status_write_failures = rdp.GITHUB_TRIES
        self.assertEqual(self.runner.run(**PING), 1)
        [record] = ping_records(self.world)
        self.assertEqual(self.world.newest_state(record["id"]), "v1 unpinged")

    def test_an_unclear_post_leaves_the_ping_record_counting(self):
        self.world.create_mode = "timeout"
        self.assertEqual(self.runner.run(**PING), 1)
        [record] = ping_records(self.world)
        self.assertEqual(self.world.statuses[record["id"]], [])
        github = rdp.GitHub("ghs_test", self.world.transport, lambda _: None)
        [ping] = rdp.recent_pings(github, PRODUCTION_RECORDS, NOW, rdp.PING_GAP)
        self.assertTrue(ping.counts)

    def test_a_ping_status_that_cant_be_written_keeps_the_run_green(self):
        self.world.status_write_failures = 3
        self.world.status_write_failure_re = re.compile(r"v1 pinged ")
        self.assertEqual(self.runner.run(**PING), 0)
        self.assertTrue(pinged(self.world))
        [record] = ping_records(self.world)
        self.assertEqual(self.world.statuses[record["id"]], [])
        self.assertIn("still counts as a ping", self.runner.out.getvalue())

    # Test 53.

    def test_there_is_no_anyway_mode(self):
        self.assertEqual(self.runner.run(ANNOUNCE_MODE="anyway", **PING, **NOTIFY, **OFFERS), 1)
        self.assertEqual(self.world.calls, [])
        self.assertIn("Failed: Unknown mode.", self.runner.out.getvalue())

    # Test 45.

    def test_a_ping_record_that_cant_be_made_posts_at_once_without_the_ping(self):
        self.world.ping_record_create_fails = True
        self.assertEqual(self.runner.run(**PING, **NOTIFY, **OFFERS), 0)
        self.assertFalse(pinged(self.world))
        self.assertEqual((self.world.offers, self.runner.slept), ([], []))  # no hold and no line
        self.assertIn("No ping: the ping could not be recorded.", self.runner.out.getvalue())

    # Test 57: the guards.

    def test_the_guards(self):
        for setup in (
            lambda w: setattr(w, "offer_guild", w.post_guild),
            lambda w: w.unreadable_webhooks.add("offer"),
            lambda w: w.unreadable_webhooks.add("post"),
            lambda w: setattr(w, "offer_channel", w.post_channel),
            lambda w: {"DISCORD_OFFER_WEBHOOK_URL": NOTICE_WEBHOOK},  # the notice webhook's own URL
        ):
            world = FakeWorld()
            world.add_release()
            ping_record(world, NOW - datetime.timedelta(days=2), "v1 pinged 923456789012345671")
            overrides = setup(world) or {}
            runner = Runner(world)
            self.assertEqual(runner.run(**{**PING, **NOTIFY, **OFFERS, **overrides}), 1)
            self.assertEqual((world.offers, runner.slept), ([], []))
            self.assertFalse(pinged(world))  # posted at once, without the ping
        # Another webhook in the notice channel passes.
        world = FakeWorld()
        world.add_release()
        ping_record(world, NOW - datetime.timedelta(days=2), "v1 pinged 923456789012345671")
        world.offer_guild, world.offer_channel = world.notice_guild, world.notice_channel
        world.team_reads = [SKIP]
        self.assertEqual(Runner(world).run(**PING, **NOTIFY, **OFFERS), 0)
        self.assertTrue(world.offers[0]["content"].startswith("**AutoGPT Platform v0.12.1 is waiting to be announced.**"))

    # Test 58: where the lines go.

    def test_the_hold_webhook_takes_the_line_and_the_notice_webhook_the_rest(self):
        ping_record(self.world, NOW - datetime.timedelta(days=2), "v1 pinged 923456789012345671")
        self.assertEqual(self.runner.run(DISCORD_OFFER_WEBHOOK_URL=OFFER_WEBHOOK, **PING, **NOTIFY), 0)
        self.assertEqual((len(self.world.offers), len(self.world.team_edits), self.world.notices), (1, 1, []))
        self.assertIn(f"::add-mask::{OFFER_TOKEN}", self.runner.out.getvalue())
        waiting = FakeWorld()
        waiting.add_release(body=fixture("v0.12.2"))
        self.assertEqual(Runner(waiting).run(DISCORD_OFFER_WEBHOOK_URL=OFFER_WEBHOOK, **PING, **NOTIFY), 0)
        self.assertEqual((len(waiting.notices), waiting.offers), (1, []))  # other notices stay on the notice webhook

    def test_a_hold_secret_in_the_wrong_form_is_flagged_and_sends_nothing(self):
        ping_record(self.world, NOW - datetime.timedelta(days=2), "v1 pinged 923456789012345671")
        wrong = f"https://discordapp.com/api/webhooks/{OFFER_ID}/{OFFER_TOKEN}"
        self.assertEqual(self.runner.run(DISCORD_OFFER_WEBHOOK_URL=wrong, **PING, **NOTIFY), 1)
        self.assertIn("::warning::DISCORD_OFFER_WEBHOOK_URL is not a Discord webhook URL", self.runner.out.getvalue())
        self.assertEqual((self.world.offers, len(self.world.messages), self.runner.slept), ([], 1, []))
        self.assertNotIn("discordapp.com", self.runner.out.getvalue())

    # The review bot on #18744: another run's ping reserved between the cap's read and this one's.

    def test_a_ping_reserved_first_by_another_run_holds_this_one_back(self):
        self.world.before_ping_record = lambda: ping_record(self.world, NOW, "v1 pinged 923456789012345675")
        self.assertEqual(self.runner.run(**PING, **NOTIFY, **OFFERS), 0)
        self.assertFalse(pinged(self.world))
        [ours] = [d for d in ping_records(self.world) if d["ref"] == TAG]
        self.assertEqual(self.world.newest_state(ours["id"]), "v1 unpinged")
        self.assertEqual((self.world.offers, self.runner.slept), ([], []))  # posted at once: no hold

    def test_a_ping_reserved_just_after_this_one_doesnt_hold_it_back(self):
        self.world.after_ping_record = lambda: ping_record(self.world, NOW, "v1 pinged 923456789012345675")
        self.assertEqual(self.runner.run(**PING), 0)
        self.assertTrue(pinged(self.world))

    def test_a_ledger_that_cant_be_read_again_holds_the_ping_back_and_posts_at_once(self):
        self.world.after_ping_record = lambda: setattr(self.world, "ping_ledger_unreadable", True)
        self.assertEqual(self.runner.run(**PING, **NOTIFY, **OFFERS), 0)
        self.assertFalse(pinged(self.world))
        self.assertEqual(self.world.offers, [])
        self.assertNotIn(rdp.HOLD_POLL, self.runner.slept)  # only GitHub's retries: no hold

    def test_a_post_record_written_late_still_records_the_ping_or_closes_the_hold(self):
        self.world.status_write_lost = 1
        self.assertEqual(self.runner.run(**PING), 0)
        self.assertTrue(pinged(self.world))
        [record] = ping_records(self.world)
        self.assertTrue(self.world.newest_state(record["id"]).startswith("v1 pinged "))
        capped = FakeWorld()
        capped.add_release()
        ping_record(capped, NOW - datetime.timedelta(days=2), "v1 pinged 923456789012345671")
        capped.status_write_lost = 1
        self.assertEqual(Runner(capped).run(**PING, **NOTIFY, **OFFERS), 0)
        [hold] = holds(capped)
        self.assertTrue(capped.newest_state(hold["id"]).startswith("v1 closed "))
        self.assertEqual(len(capped.team_edits), 1)

    def test_a_first_posts_ping_is_taken_down_with_its_post(self):
        self.assertEqual(self.runner.run(**PING), 0)
        del self.world.releases[TAG]
        self.assertEqual(self.runner.run(ANNOUNCE_EVENT="deleted", ANNOUNCE_RELEASE_ID=str(self.release["id"]), **PING), 0)
        self.assertEqual(self.world.messages, {})


class ReactionMatch(unittest.TestCase):
    """Test 47: only a standard 🔔, with an integer count, of normal reactions where the read says."""

    def entry(self, **fields):
        return {"reactions": [{"emoji": {"id": None, "name": "\U0001F514"}, "count": 1, **fields}]}

    def test_the_match(self):
        self.assertEqual(rdp.reaction_count(BELL), 1)
        for message in (
            {"reactions": [{"emoji": {"id": "1234567890123456789", "name": "bell"}, "count": 3}]},
            {"reactions": [{"emoji": {"id": "1234567890123456789", "name": "\U0001F514"}, "count": 3}]},
            {"reactions": [{"emoji": {"id": None, "name": "\U0001F44D"}, "count": 3}]},
            {"reactions": [{"emoji": {"id": None, "name": "\U0001F515"}, "count": 3}]},
            self.entry(count=0),
            self.entry(count=True),
            self.entry(count="1"),
            {"reactions": [{"count": 2}]},
            {"reactions": [None, "x"]},
            {"reactions": "x"},
            {},
            [],
        ):
            self.assertEqual(rdp.reaction_count(message), 0, message)

    def test_super_reactions_dont_count_when_the_read_says_how_many(self):
        self.assertEqual(rdp.reaction_count(self.entry(count=1, count_details={"normal": 0, "burst": 1})), 0)
        self.assertEqual(rdp.reaction_count(self.entry(count=2, count_details={"normal": 1, "burst": 1})), 1)
        self.assertEqual(rdp.reaction_count(self.entry(count=2, count_details={"normal": 2, "burst": 0})), 2)
        self.assertEqual(rdp.reaction_count(self.entry(count=2, count_details={"normal": True})), 0)

    def test_a_skip_counts_normal_and_super_alike(self):
        def skip(**fields):
            return {"reactions": [{"emoji": {"id": None, "name": "\U0001F515"}, **fields}]}

        self.assertEqual(rdp.skip_count(skip(count=1)), 1)
        self.assertEqual(rdp.skip_count(skip(count=1, count_details={"normal": 0, "burst": 1})), 1)
        self.assertEqual(rdp.skip_count(skip(count=3, count_details={"normal": 2, "burst": 1})), 3)
        for message in (skip(count=True), skip(count="1"), skip(count=0), skip(count_details={"normal": True}),
                        {"reactions": [{"emoji": {"id": "1234567890123456789", "name": "\U0001F515"}, "count": 1}]},
                        BELL, {}, []):
            self.assertEqual(rdp.skip_count(message), 0, message)


# --- Holding a capped release for the team's answer (section 16) ---------------


HELD = {**PING, **NOTIFY, **OFFERS}
LAST_PING = NOW - datetime.timedelta(days=2)
SKIP = {"reactions": [{"emoji": {"id": None, "name": "\U0001F515"}, "count": 1}]}
SUPER_SKIP = {"reactions": [{"emoji": {"id": None, "name": "\U0001F515"}, "count": 1,
                             "count_details": {"normal": 0, "burst": 1}}]}
THUMBS = {"reactions": [{"emoji": {"id": None, "name": "\U0001F44D"}, "count": 3}]}
BOTH = {"reactions": BELL["reactions"] + SKIP["reactions"]}
EDITED = {"edited_timestamp": "2026-12-06T12:05:00+00:00"}
RUN_URL = "https://github.com/Significant-Gravitas/AutoGPT/actions/runs/42"
NEWER_TAG = "autogpt-platform-beta-v0.12.3"


def bells(count: int, *others: dict) -> dict:
    """A read with `count` 🔔, and the reactions of `others`."""
    return {"reactions": [{"emoji": {"id": None, "name": "\U0001F514"}, "count": count}]
            + [entry for other in others for entry in other["reactions"]]}


def capped(world: FakeWorld, when: datetime.datetime = LAST_PING) -> None:
    """A counting ping two days old, so the next fresh release with highlights is held."""
    ping_record(world, when, "v1 pinged 923456789012345671")


def line_at(when: datetime.datetime, serial: int = 7) -> str:
    """A message id that holds a time, as Discord's do."""
    return str(((int(when.timestamp() * 1000) - rdp.DISCORD_EPOCH_MS) << 22) + serial)


def last_ping(state: str = "pinged") -> rdp.PingRecord:
    return rdp.PingRecord(1, OTHER_TAG, 999, LAST_PING, state)


def held_line(tag: str = TAG, sent: datetime.datetime = NOW) -> str:
    """The line a run sends when it holds `tag` at `sent`, two days after the last ping."""
    return rdp.hold_line(tag, int((sent + rdp.HOLD_WINDOW).timestamp()), last_ping())


def check(words: str, deployment_id: int, release_id: int = 1, tag: str = TAG,
          environment: str = PRODUCTION_RECORDS, key: str = OFFER_TOKEN) -> str:
    """A hold status with its check value."""
    return f"{words} {rdp.hold_check(key, environment, tag, release_id, deployment_id, words)}"


def add_status(world: FakeWorld, deployment_id: int, description: str) -> None:
    world.statuses[deployment_id].insert(0, {"description": description, "state": "inactive",
                                             "creator": {"login": rdp.BOT_LOGIN}})


def hold_record(world: FakeWorld, created: datetime.datetime, *words: str, tag: str = TAG, release_id: int = 1,
                environment: str = PRODUCTION_RECORDS, key: str = OFFER_TOKEN) -> int:
    """A hold record made at `created`, its statuses oldest first, each with the check value made with `key`."""
    deployment_id = world.add_record(tag, release_id, task=rdp.HOLD_TASK, environment=environment,
                                     created_at=iso(created))
    for text in words:
        add_status(world, deployment_id, check(text, deployment_id, release_id, tag, environment, key))
    return deployment_id


def holds(world: FakeWorld) -> list[dict]:
    return [d for d in world.deployments if d["task"] == rdp.HOLD_TASK]


def history(world: FakeWorld, deployment_id: int) -> list[str]:
    """A record's statuses, oldest first."""
    return [status["description"] for status in reversed(world.statuses[deployment_id])]


def lines(world: FakeWorld) -> list[str]:
    return [payload["content"] for payload in world.offers]


def line_reads(world: FakeWorld) -> int:
    return sum(1 for call in world.calls if call == ("GET", "offer:/messages/<id>"))


def handover_wait(runner: Runner) -> float:
    return sum(seconds for seconds in runner.slept if seconds == rdp.HOLD_HANDOVER_POLL)


def deadline_of(world: FakeWorld) -> datetime.datetime:
    """The deadline of the first line the hold webhook sent in this world."""
    return rdp.snowflake_time(world.offer_ids[0]) + rdp.HOLD_WINDOW


def posted_at(world: FakeWorld) -> datetime.datetime:
    [index] = [i for i, call in enumerate(world.calls) if call == ("POST", "discord:?wait=true")]
    return world.times[index]


def outcome(world: FakeWorld) -> str:
    """What the hold's line says at the end: its last edit, or the last line sent."""
    return world.team_edits[-1][1]["content"] if world.team_edits else lines(world)[-1]


def announced(post_id: str, why: str | None = None, ping: bool = False) -> str:
    if ping:
        return f"**AutoGPT Platform v0.12.1 was announced with the Alert ping.** <{POST_LINK}{post_id}>"
    if why is None:
        return f"**AutoGPT Platform v0.12.1 was announced.** <{POST_LINK}{post_id}>"
    return f"**AutoGPT Platform v0.12.1 was announced without the Alert ping.** {why} <{POST_LINK}{post_id}>"


def held_world(reads=({},), last: datetime.timedelta | None = NOW - LAST_PING,
               **release) -> tuple[FakeWorld, dict, Runner]:
    """A fresh release with highlights, and the job's last ping `last` ago."""
    world = FakeWorld()
    release = world.add_release(**release)
    if last is not None:
        capped(world, NOW - last)
    world.team_reads = list(reads)
    return world, release, Runner(world)


def picked_up_world(content: str | None = None, minutes_ago: float = 10, tag: str = TAG,
                    **release) -> tuple[FakeWorld, dict, str, int]:
    """A release on `tag` whose hold began `minutes_ago` in a run that stopped: its record is open, and its line
    is there."""
    world = FakeWorld()
    release = world.add_release(tag, **release)
    capped(world)
    began = NOW - datetime.timedelta(minutes=minutes_ago)
    line_id = world.add_line(line_at(began), held_line(tag, began) if content is None else content)
    hold_id = hold_record(world, began, f"v1 holding {line_id}", tag=tag, release_id=release["id"])
    return world, release, line_id, hold_id


class HoldVerdict(unittest.TestCase):
    """Test 63: ping, hold, or neither, for an automatic first post."""

    def test_over_the_last_pings_age(self):
        for age, pings, held in (
            (datetime.timedelta(days=6, minutes=1), True, False),
            (datetime.timedelta(days=5, hours=23), False, True),
            (datetime.timedelta(hours=25), False, True),
            (datetime.timedelta(hours=23), False, False),
        ):
            world, release, runner = held_world(last=age)
            self.assertEqual(runner.run(**HELD), 0, age)
            self.assertEqual(pinged(world), pings, age)
            self.assertEqual(
                [line.startswith("**AutoGPT Platform v0.12.1 is waiting to be announced.**") for line in lines(world)],
                [True] if held else [], age)
            if not held:
                self.assertEqual(runner.slept, [], age)  # posted at once
        world, release, runner = held_world(last=datetime.timedelta(hours=23))
        self.assertEqual(runner.run(**HELD), 0)
        self.assertIn("No ping and no hold: the role was pinged under 24 hours ago.", runner.summary)

    def test_runs_that_are_never_held(self):
        began = NOW - datetime.timedelta(minutes=30)
        for name, overrides, setup, said in (
            ("a manual run", {"ANNOUNCE_EVENT": "manual"}, None, None),
            ("the role unset", {"DISCORD_PING_ROLE_ID": ""}, None, None),
            ("the hold webhook unset", {"DISCORD_OFFER_WEBHOOK_URL": ""}, None, "holds are off"),
            ("a closed hold record", {}, lambda w, r: hold_record(
                w, began, f"v1 holding {line_at(began)}", "v1 closed", release_id=r), "held once already"),
            ("a hold record with no status", {}, lambda w, r: hold_record(w, began, release_id=r), "can't be read"),
            ("an older record with no valid status", {}, lambda w, r: (
                hold_record(w, began - datetime.timedelta(minutes=1), release_id=r),
                hold_record(w, began, f"v1 holding {line_at(began)}", release_id=r)), "can't be read"),
            ("another release's post on the tag", {}, lambda w, r: w.add_record(
                TAG, 999, posted(), environment=PRODUCTION_RECORDS), "another release's post is recorded"),
            ("a post that reached the channel before", {}, lambda w, r: w.add_record(
                TAG, r, "v1 pending", posted(), "v1 removed", environment=PRODUCTION_RECORDS), None),
        ):
            world, release, runner = held_world()
            if setup:
                setup(world, release["id"])
            self.assertEqual(runner.run(**{**HELD, **overrides}), 0, name)
            self.assertFalse(pinged(world), name)
            self.assertEqual((world.offers, runner.slept, world.team_edits), ([], [], []), name)
            if said:
                self.assertIn(said, runner.out.getvalue(), name)
        # Published over 24 hours ago: not posted at all.
        world, release, runner = held_world(published_at=hours_ago(25))
        self.assertEqual(runner.run(ANNOUNCE_EVENT="edited", **HELD), 0)
        self.assertEqual((world.messages, world.offers), ({}, []))


class HoldNoAnswer(unittest.TestCase):
    """Test 64: a hold with no answer posts once, at the deadline, without the ping."""

    def test_it(self):
        world, release, runner = held_world()
        self.assertEqual(runner.run(**HELD), 0)
        [hold] = holds(world)
        [line_id] = world.offer_ids
        self.assertEqual(lines(world), [held_line()])
        # The record is made before the line is sent.
        sent = world.calls.index(("POST", "offer:?wait=true"))
        self.assertLess(world.calls.index(("POST", "github:deployments")), sent)
        self.assertEqual(history(world, hold["id"]), [check(f"v1 holding {line_id}", hold["id"]),
                                                       check("v1 closed", hold["id"])])
        # The first read is one poll after the send.
        first_read = world.calls.index(("GET", "offer:/messages/<id>"))
        self.assertEqual(world.times[first_read] - world.times[sent], datetime.timedelta(seconds=rdp.HOLD_POLL))
        # Nothing reaches the post webhook, and no post record is made, before the deadline.
        for index, call in enumerate(world.calls[sent:], start=sent):
            if call[1].startswith("discord:") or call == ("POST", "github:deployments"):
                self.assertGreaterEqual(world.times[index], deadline_of(world), call)
        [payload] = world.created
        self.assertEqual(payload["content"], rdp.render(TAG, HIGHLIGHTS_BODY).content)
        self.assertEqual(payload["allowed_mentions"], {"parse": []})
        [post_id] = world.messages
        # `v1 closed` is written, then the line is edited.
        writes = [i for i, call in enumerate(world.calls) if call == ("POST", f"github:deployments/{hold['id']}/statuses")]
        self.assertLess(writes[-1], world.calls.index(("PATCH", "offer:/messages/<id>")))
        self.assertEqual(world.team_edits, [(line_id, {"content": announced(post_id, "Nobody reacted in time."),
                                                       "allowed_mentions": {"parse": []}})])


class HoldBell(unittest.TestCase):
    """Test 65: a 🔔 on two reads in a row posts once, with the ping."""

    def test_a_bell_on_the_third_and_fourth_reads(self):
        world, release, runner = held_world([{}, {}, BELL])
        self.assertEqual(runner.run(**HELD), 0)
        [payload] = world.created  # one message to the post webhook, never a second
        self.assertEqual(payload, rdp.payload_for_create(rdp.render(TAG, HIGHLIGHTS_BODY), ALERT_ROLE))
        self.assertEqual(payload["allowed_mentions"], {"parse": [], "roles": [ALERT_ROLE]})
        self.assertEqual(world.replies[-1]["mention_roles"], [ALERT_ROLE])
        [post_id] = world.messages
        [record] = [d for d in ping_records(world) if d["ref"] == TAG]
        self.assertEqual(world.newest_state(record["id"]), f"v1 pinged {post_id}")
        records_made = [i for i, call in enumerate(world.calls) if call == ("POST", "github:deployments")]
        self.assertLess(records_made[-1], world.calls.index(("POST", "discord:?wait=true")))  # the ping record
        self.assertEqual(outcome(world), announced(post_id, ping=True))
        self.assertIn("The role ping was asked for by a reaction on the team's line.", runner.summary)
        self.assertEqual(line_reads(world), 5)  # four watching, one more just before the post
        self.assertLess(posted_at(world), deadline_of(world))


class HoldAnswersWithoutThePing(unittest.TestCase):
    """Test 66."""

    def test_answers_that_dont_ping(self):
        for name, reads, at_once in (
            ("a 🔕 on two reads", [SKIP], True),
            ("🔔 and 🔕 together", [BOTH], True),
            ("a 🔔 on one read, gone on the next", [BELL, {}], False),
            ("a failed read between two matches", [BELL, "timeout", BELL, {}], False),
            ("👍 only", [THUMBS], False),
        ):
            world, release, runner = held_world(reads)
            self.assertEqual(runner.run(**HELD), 0, name)
            self.assertFalse(pinged(world), name)
            self.assertEqual(len(world.created), 1, name)
            self.assertEqual(posted_at(world) < deadline_of(world), at_once, name)
        world, release, runner = held_world([SKIP])
        runner.run(**HELD)
        [post_id] = world.messages
        self.assertEqual(outcome(world), announced(post_id, "Someone reacted \U0001F515."))

    def test_a_bell_first_seen_on_the_last_read_before_the_deadline(self):
        world, release, runner = held_world()

        def read():
            return BELL if runner.clock() + datetime.timedelta(seconds=rdp.HOLD_POLL) >= deadline_of(world) else {}

        world.team_reads = [read]
        self.assertEqual(runner.run(**HELD), 0)
        self.assertFalse(pinged(world))
        self.assertGreaterEqual(posted_at(world), deadline_of(world))

    def test_at_a_minimum_of_two(self):
        for name, reads in (
            ("two 🔔 and one 🔕", [bells(2, SKIP)]),
            ("two 🔔 and one super 🔕", [bells(2, SUPER_SKIP)]),
            ("a 🔕 between two 🔔 reads", [bells(2), bells(2, SKIP), bells(2), {}]),
        ):
            world, release, runner = held_world(reads)
            with mock.patch.object(rdp, "HOLD_MIN_REACTIONS", 2):
                self.assertEqual(runner.run(**HELD), 0, name)
            self.assertFalse(pinged(world), name)
        world, release, runner = held_world([bells(2)])
        with mock.patch.object(rdp, "HOLD_MIN_REACTIONS", 2):
            self.assertEqual(runner.run(**HELD), 0)
        self.assertTrue(pinged(world))


class HoldLineGoneOrChanged(unittest.TestCase):
    """Test 67."""

    def test_a_line_deleted_on_two_reads_posts_at_once_and_says_so_on_a_new_line(self):
        world, release, runner = held_world(["gone", "gone", {}])
        self.assertEqual(runner.run(**HELD), 0)
        reads = [world.times[i] for i, call in enumerate(world.calls) if call == ("GET", "offer:/messages/<id>")]
        self.assertEqual(reads[1] - reads[0], datetime.timedelta(seconds=rdp.HOLD_GONE_RECHECK))
        self.assertEqual(len(reads), 2)
        self.assertLess(posted_at(world), deadline_of(world))
        self.assertFalse(pinged(world))
        [post_id] = world.messages
        self.assertEqual(world.team_edits, [])
        self.assertEqual(lines(world), [held_line(), announced(post_id, "Its line was removed.")])

    def test_one_unknown_message_then_a_good_read_goes_on(self):
        world, release, runner = held_world(["gone", BELL, BELL])
        self.assertEqual(runner.run(**HELD), 0)
        self.assertTrue(pinged(world))  # the read after "gone" was a skipped read, and the hold went on
        world, release, runner = held_world(["gone", {}])
        self.assertEqual(runner.run(**HELD), 0)
        self.assertGreaterEqual(posted_at(world), deadline_of(world))

    def test_an_edited_line_posts_without_the_ping_and_fails_the_run(self):
        world, release, runner = held_world([{**EDITED, **BELL}])
        self.assertEqual(runner.run(**HELD), 1)
        self.assertFalse(pinged(world))
        self.assertLess(posted_at(world), deadline_of(world))
        [post_id] = world.messages
        self.assertEqual(outcome(world), announced(post_id, "This line was changed, so its reactions weren't counted."))
        [notice] = world.notices
        self.assertTrue(notice["content"].startswith("**The Discord post for AutoGPT Platform v0.12.1 needs a person.**"))

    def test_for_the_run_that_sent_it_any_text_but_the_one_it_sent_is_changed(self):
        for change in (lambda text: text + " ", lambda text: text.replace("React", "Please react"), lambda text: ""):
            world, release, runner = held_world()
            world.team_reads = [lambda: {"content": change(world.offers[0]["content"]), **BELL}]
            self.assertEqual(runner.run(**HELD), 1)
            self.assertFalse(pinged(world))

    def test_a_picked_up_line_must_be_the_whole_line_for_its_tag(self):
        began = NOW - datetime.timedelta(minutes=10)
        for name, tag, content in (
            ("v0.12.2's run against v0.12.24's line", OTHER_TAG, held_line("autogpt-platform-beta-v0.12.24", began)),
            ("an outcome line sent new", TAG, announced("923456789012345600", "Its line was removed.")),
            ("the right opening and a reworded ask", TAG, held_line(TAG, began).replace(
                "React \U0001F514 to post it now with the ping", "React \U0001F514 to ping everyone now")),
            ("the whole line, and more", TAG, held_line(TAG, began) + " Then react again."),
        ):
            world, release, line_id, hold_id = picked_up_world(content, tag=tag)
            world.team_reads = [BELL]
            self.assertEqual(Runner(world).run(ANNOUNCE_TAG=tag, ANNOUNCE_EVENT="released", **HELD), 1, name)
            self.assertFalse(pinged(world), name)
        world, release, line_id, hold_id = picked_up_world()
        world.team_reads = [BELL]
        self.assertEqual(Runner(world).run(ANNOUNCE_EVENT="released", **HELD), 0)
        self.assertTrue(pinged(world))

    def test_refused_reads_post_at_once_and_fail_the_run(self):
        for status in (401, 403, 404):
            world, release, runner = held_world([status])
            self.assertEqual(runner.run(**HELD), 1, status)
            self.assertFalse(pinged(world))
            self.assertLess(posted_at(world), deadline_of(world))
            self.assertEqual(line_reads(world), 1, status)

    def test_reads_that_fail_for_the_whole_window_post_at_the_deadline(self):
        for failure in ("timeout", "500"):
            world, release, runner = held_world([failure])
            self.assertEqual(runner.run(**HELD), 0, failure)
            self.assertFalse(pinged(world))
            self.assertGreaterEqual(posted_at(world), deadline_of(world))


class HoldChecksAfterABell(unittest.TestCase):
    """Test 68: the checks after a 🔔; the first that fails posts without the ping."""

    def own_pings(self, world: FakeWorld) -> list[dict]:
        return [d for d in ping_records(world) if d["ref"] == TAG]

    def bell_after(self, world: FakeWorld, change) -> list:
        """Reads that show the 🔔, and change the world on the first."""
        done = []

        def read():
            if not done:
                done.append(change(world))
            return BELL

        return [read]

    def test_a_ping_by_another_release_during_the_hold(self):
        world, release, runner = held_world()
        world.team_reads = self.bell_after(world, lambda w: ping_record(w, w.now(), "v1 pinged 923456789012345675"))
        self.assertEqual(runner.run(**HELD), 0)
        self.assertFalse(pinged(world))
        self.assertEqual(self.own_pings(world), [])
        [post_id] = world.messages
        [made] = [d for d in ping_records(world) if d["created_at"] != iso(LAST_PING)]
        when = int(datetime.datetime.fromisoformat(made["created_at"].replace("Z", "+00:00")).timestamp())
        self.assertEqual(outcome(world), announced(post_id, f"Alert was pinged <t:{when}:R>."))

    def test_a_ledger_that_cant_be_read_or_is_too_long(self):
        for change in (
            lambda w: setattr(w, "ping_ledger_unreadable", True),
            lambda w: [ping_record(w, NOW - datetime.timedelta(days=30), "v1 pinged 923456789012345671")
                       for _ in range(rdp.LEDGER_PAGES * 100)],
        ):
            world, release, runner = held_world()
            world.team_reads = self.bell_after(world, change)
            self.assertEqual(runner.run(**HELD), 0)  # not a failed run
            self.assertFalse(pinged(world))
            [post_id] = world.messages
            self.assertEqual(outcome(world), announced(
                post_id, "The ping records couldn't all be read, so a recent ping can't be ruled out."))

    def test_a_ping_record_that_cant_be_made(self):
        world, release, runner = held_world([BELL])
        world.ping_record_create_fails = True
        self.assertEqual(runner.run(**HELD), 0)
        self.assertFalse(pinged(world))
        [post_id] = world.messages
        self.assertEqual(outcome(world), announced(post_id, "The ping couldn't be recorded."))

    def test_a_lost_claim(self):
        world, release, runner = held_world([BELL])
        world.before_ping_record = lambda: ping_record(world, world.now(), "v1 pinged 923456789012345675")
        self.assertEqual(runner.run(**HELD), 0)
        self.assertFalse(pinged(world))
        [ours] = self.own_pings(world)
        self.assertEqual(world.newest_state(ours["id"]), "v1 unpinged")
        self.assertIn(" Alert was pinged <t:", outcome(world))

    def test_a_last_read_without_the_bell(self):
        for name, last, code, why in (
            ("no 🔔", [{}], 0, "The \U0001F514 was taken back."),
            ("a 🔕", [BOTH], 0, "Someone reacted \U0001F515."),
            ("an edit", [{**EDITED, **BELL}], 1, "This line was changed, so its reactions weren't counted."),
            ("a deletion", ["gone", "gone", {}], 0, "Its line was removed."),
            ("a failed read", ["timeout", {}], 0, "Its reactions couldn't be read."),
        ):
            world, release, runner = held_world([BELL, BELL, *last])
            self.assertEqual(runner.run(**HELD), code, name)
            self.assertFalse(pinged(world), name)
            [ours] = self.own_pings(world)
            self.assertEqual(world.newest_state(ours["id"]), "v1 unpinged", name)  # the reservation is withdrawn
            [post_id] = world.messages
            self.assertEqual(outcome(world), announced(post_id, why), name)


class HoldFinishReadsEverythingAgain(unittest.TestCase):
    """Test 69."""

    def go(self, change) -> tuple[FakeWorld, Runner, int]:
        world, release, runner = held_world()
        done = []

        def read():
            if not done:
                done.append(change(world, release))
            return {}

        world.team_reads = [read]
        return world, runner, runner.run(**HELD)

    def test_notes_edited_during_the_hold_are_in_the_post(self):
        world, runner, code = self.go(
            lambda w, r: w.releases[TAG].update(body=body_with_highlights("**Edited.** New text.")))
        self.assertEqual(code, 0)
        [message] = world.messages.values()
        self.assertIn("**Edited.** New text.", message["content"])

    def test_highlights_taken_out_give_no_post(self):
        for body, start in (
            (fixture("v0.12.2"), "**AutoGPT Platform v0.12.1 isn't announced in Discord: its notes have no Highlights section.**"),
            (body_with_highlights("odd ](x) text"), "**AutoGPT Platform v0.12.1 is not announced in Discord yet.**"),
        ):
            world, runner, code = self.go(lambda w, r, body=body: w.releases[TAG].update(body=body))
            self.assertEqual((code, world.messages), (0, {}))
            [hold] = holds(world)
            self.assertTrue(world.newest_state(hold["id"]).startswith("v1 closed "))
            self.assertEqual(outcome(world), "**AutoGPT Platform v0.12.1 wasn't announced.** Its notes no longer have a "
                                             "Highlights section.")
            [notice] = world.notices
            self.assertTrue(notice["content"].startswith(start))

    def test_a_release_gone_or_unpublished_gives_no_post_and_no_failure(self):
        for change in (
            lambda w, r: w.releases.pop(TAG),
            lambda w, r: w.releases[TAG].update(draft=True),
            lambda w, r: w.releases[TAG].update(prerelease=True),
            lambda w, r: w.add_release(),  # another release takes the tag
        ):
            world, runner, code = self.go(change)
            self.assertEqual((code, world.created), (0, []))
            [hold] = holds(world)
            self.assertTrue(world.newest_state(hold["id"]).startswith("v1 closed "))
            self.assertEqual(outcome(world), "**AutoGPT Platform v0.12.1 wasn't announced.** The release is no longer published.")

    def test_a_post_record_that_says_posted_gives_no_second_post(self):
        rendered = rdp.render(TAG, HIGHLIGHTS_BODY)
        made = {}

        def change(world, release):
            made["post"] = world.add_message(rendered.content)
            world.add_record(TAG, release["id"], f"v1 posted {made['post']} sha256:{rendered.digest}",
                             environment=PRODUCTION_RECORDS)

        world, runner, code = self.go(change)
        self.assertEqual((code, world.created), (0, []))
        self.assertEqual(outcome(world), announced(made["post"]))


class HoldFreshness(unittest.TestCase):
    """Test 70: an open hold keeps its release fresh until 24 hours after its record was made."""

    def test_a_release_published_23_and_a_half_hours_before_its_hold_is_posted_when_it_ends(self):
        world, release, runner = held_world(published_at=hours_ago(23.5))
        self.assertEqual(runner.run(**HELD), 0)
        self.assertEqual(len(world.created), 1)
        self.assertGreaterEqual(posted_at(world) - NOW, rdp.HOLD_WINDOW)

    def test_a_bell_pings_in_the_run_that_held_and_in_a_pick_up_alike(self):
        world, release, runner = held_world([{}] * 110 + [BELL], published_at=hours_ago(23.5))
        self.assertEqual(runner.run(**HELD), 0)
        self.assertTrue(pinged(world))
        self.assertGreater(posted_at(world) - NOW, datetime.timedelta(minutes=55))
        # This hold began 50 minutes ago, when the release was 23 and a half hours old.
        world, release, line_id, hold_id = picked_up_world(minutes_ago=50, published_at=hours_ago(24 + 20 / 60))
        world.team_reads = [BELL]
        self.assertEqual(Runner(world).run(ANNOUNCE_EVENT="released", **HELD), 0)
        self.assertTrue(pinged(world))

    def test_up_to_24_hours_after_the_records_created_at_whatever_the_lines_id_says(self):
        for record_age, line_age, posted in (
            (datetime.timedelta(hours=23, minutes=59), datetime.timedelta(minutes=70), True),
            (datetime.timedelta(hours=24, minutes=1), datetime.timedelta(minutes=10), False),
        ):
            world = FakeWorld()
            release = world.add_release(published_at=hours_ago(72))
            capped(world)
            line_id = world.add_line(line_at(NOW - line_age), held_line(TAG, NOW - line_age))
            hold_record(world, NOW - record_age, f"v1 holding {line_id}", release_id=release["id"])
            world.team_reads = [{}]
            self.assertEqual(Runner(world).run(ANNOUNCE_EVENT="edited", **HELD), 0)
            self.assertEqual(bool(world.created), posted, record_age)
            self.assertEqual(line_reads(world), 0, record_age)

    def test_after_a_hold_no_time_test_reads_the_runs_start(self):
        # Picked up with 30 minutes of its lift left and 50 to its deadline: when the hold ends, the release is no
        # longer fresh, so it isn't posted. Measured from the run's start, it would be.
        world = FakeWorld()
        release = world.add_release(published_at=hours_ago(24))
        capped(world)
        began = NOW - datetime.timedelta(minutes=10)
        line_id = world.add_line(line_at(began), held_line(TAG, began))
        hold_record(world, NOW - datetime.timedelta(hours=23, minutes=30), f"v1 holding {line_id}",
                    release_id=release["id"])
        world.team_reads = [{}]
        runner = Runner(world)
        self.assertEqual(runner.run(ANNOUNCE_EVENT="edited", **HELD), 0)
        self.assertGreater(line_reads(world), 0)
        self.assertEqual(world.created, [])
        self.assertIn("over 24 hours ago", runner.out.getvalue())

    def test_check_mode_is_unchanged(self):
        world = FakeWorld()
        release = world.add_release(published_at=hours_ago(25))
        began = NOW - datetime.timedelta(minutes=10)
        hold_record(world, began, f"v1 holding {line_at(began)}", release_id=release["id"])
        runner = Runner(world)
        self.assertEqual(runner.check(), 1)
        self.assertIn(rdp.LATE, runner.out.getvalue())
        self.assertFalse([call for call in world.calls if call[0] != "GET" or not call[1].startswith("github:")])


class HoldPickUp(unittest.TestCase):
    """Test 71: a run that finds its release's hold open goes on with it."""

    def test_before_the_deadline_it_reads_the_same_line_and_a_bell_pings(self):
        world, release, line_id, hold_id = picked_up_world()
        world.team_reads = [BELL]
        self.assertEqual(Runner(world).run(ANNOUNCE_EVENT="released", **HELD), 0)
        self.assertEqual((world.offers, len(holds(world))), ([], 1))  # no second line, no second record
        self.assertTrue(pinged(world))
        [post_id] = world.messages
        self.assertEqual(world.team_edits, [(line_id, {"content": announced(post_id, ping=True),
                                                       "allowed_mentions": {"parse": []}})])

    def test_after_the_deadline_a_bell_doesnt_ping(self):
        world, release, line_id, hold_id = picked_up_world(minutes_ago=70)
        world.team_reads = [BELL]
        runner = Runner(world)
        self.assertEqual(runner.run(ANNOUNCE_EVENT="released", **HELD), 0)
        self.assertFalse(pinged(world))
        self.assertEqual((line_reads(world), runner.slept), (0, []))
        [post_id] = world.messages
        self.assertEqual(outcome(world), announced(post_id, "Nobody reacted in time."))

    def test_a_manual_sync_closes_the_hold_posts_and_marks_the_line_with_one_edit_and_no_read(self):
        world, release, line_id, hold_id = picked_up_world()
        world.team_reads = [BELL]
        self.assertEqual(Runner(world).run(ANNOUNCE_EVENT="manual", **HELD), 0)
        self.assertFalse(pinged(world))
        self.assertEqual(line_reads(world), 0)
        [post_id] = world.messages
        self.assertEqual(world.team_edits, [(line_id, {"content": announced(post_id, "A manual run posted it."),
                                                       "allowed_mentions": {"parse": []}})])
        self.assertEqual(world.newest_state(hold_id), check("v1 closed", hold_id))

    def test_the_guards_run_before_any_call_on_the_line(self):
        world, release, line_id, hold_id = picked_up_world()
        world.offer_guild = world.post_guild
        self.assertEqual(Runner(world).run(ANNOUNCE_EVENT="released", **HELD), 1)
        self.assertEqual(world.newest_state(hold_id), check("v1 closed", hold_id))
        self.assertFalse(pinged(world))
        self.assertFalse([call for call in world.calls if call[1].startswith("offer:/messages")])
        # With the hold secret unset, the record can't be read: posted at once, and nothing touches the line.
        world, release, line_id, hold_id = picked_up_world()
        runner = Runner(world)
        self.assertEqual(runner.run(ANNOUNCE_EVENT="released", **{**HELD, "DISCORD_OFFER_WEBHOOK_URL": ""}), 0)
        self.assertFalse(pinged(world))
        self.assertEqual(runner.slept, [])
        self.assertFalse([call for call in world.calls if call[1].startswith("offer:")])


class HoldOncePerRelease(unittest.TestCase):
    """Test 72."""

    def test_a_refused_post_after_a_hold_comes_back_without_the_ping_or_a_second_hold(self):
        world, release, runner = held_world([BELL])
        world.create_mode = "refuse"
        self.assertEqual(runner.run(**HELD), 1)
        [hold] = holds(world)
        self.assertTrue(world.newest_state(hold["id"]).startswith("v1 closed "))
        self.assertEqual(outcome(world), f"**The announcement of AutoGPT Platform v0.12.1 needs a person.** <{RUN_URL}>")
        world.create_mode = "ok"
        before = len(runner.slept)
        self.assertEqual(runner.run(ANNOUNCE_EVENT="edited", **HELD), 0)
        self.assertEqual((len(world.offers), runner.slept[before:]), (1, []))
        self.assertFalse(pinged(world))
        self.assertIn("held once already", runner.out.getvalue())

    def test_a_hold_record_with_no_status_isnt_held_again(self):
        world, release, runner = held_world()
        hold_record(world, NOW - datetime.timedelta(minutes=5), release_id=release["id"])
        self.assertEqual(runner.run(**HELD), 0)
        self.assertEqual((world.offers, runner.slept), ([], []))
        self.assertFalse(pinged(world))


class HoldOrder(unittest.TestCase):
    """Test 73: the newest release keeps the question."""

    def held_elsewhere(self, world: FakeWorld, tag: str, minutes_ago: float = 10, serial: int = 7) -> tuple[dict, str, int]:
        """A release on `tag` whose hold is open, with its run elsewhere."""
        release = world.add_release(tag)
        began = NOW - datetime.timedelta(minutes=minutes_ago)
        line_id = world.add_line(line_at(began, serial), held_line(tag, began))
        hold_id = hold_record(world, began, f"v1 holding {line_id}", tag=tag, release_id=release["id"])
        return release, line_id, hold_id

    def test_a_newer_release_ends_the_older_hold_waits_for_it_then_holds(self):
        world = FakeWorld()
        capped(world)
        older, older_line, older_hold = self.held_elsewhere(world, TAG)
        world.add_release(NEWER_TAG)
        world.after_team_delete = lambda line_id: add_status(
            world, older_hold, check("v1 closed", older_hold, older["id"])) if line_id == older_line else None
        runner = Runner(world)
        self.assertEqual(runner.run(ANNOUNCE_TAG=NEWER_TAG, **HELD), 0)
        self.assertEqual(world.team_deleted, {older_line})
        self.assertEqual(handover_wait(runner), rdp.HOLD_HANDOVER_POLL)  # closed at the first look
        made = world.calls.index(("POST", "github:deployments"))
        deleted = world.calls.index(("DELETE", "offer:/messages/<id>"))
        self.assertLess(made, deleted)  # its own record first
        self.assertLess(deleted, world.calls.index(("POST", "offer:?wait=true")))
        self.assertTrue(lines(world)[0].startswith("**AutoGPT Platform v0.12.3 is waiting to be announced.**"))
        self.assertEqual(len(world.created), 1)

    def test_older_holds_that_dont_close_cost_one_wait_of_the_handover(self):
        world = FakeWorld()
        capped(world)
        self.held_elsewhere(world, TAG, serial=7)
        self.held_elsewhere(world, "autogpt-platform-v0.12.1", serial=8)
        world.add_release(NEWER_TAG)
        runner = Runner(world)
        self.assertEqual(runner.run(ANNOUNCE_TAG=NEWER_TAG, **HELD), 0)
        self.assertEqual(len(world.team_deleted), 2)
        self.assertEqual(handover_wait(runner), rdp.HOLD_HANDOVER)

    def test_an_older_release_with_a_newer_hold_open_posts_at_once_and_deletes_nothing(self):
        world = FakeWorld()
        capped(world)
        world.add_release(TAG)
        self.held_elsewhere(world, NEWER_TAG)
        runner = Runner(world)
        self.assertEqual(runner.run(**HELD), 0)
        self.assertEqual((world.offers, world.team_deleted, world.team_edits, runner.slept), ([], set(), [], []))
        self.assertFalse(pinged(world))
        self.assertIn("a newer release is being held", runner.out.getvalue())

    def test_of_two_equal_versions_the_later_is_newer(self):
        world = FakeWorld()
        capped(world)
        first, first_line, _ = self.held_elsewhere(world, "autogpt-platform-v0.12.1")
        world.add_release(TAG)
        self.assertEqual(Runner(world).run(**HELD), 0)
        self.assertEqual(world.team_deleted, {first_line})
        self.assertTrue(lines(world)[0].startswith("**AutoGPT Platform v0.12.1 is waiting to be announced.**"))

    def test_an_unreadable_listing_skips_the_rule_and_still_posts(self):
        world = FakeWorld()
        capped(world)
        self.held_elsewhere(world, TAG)
        world.add_release(NEWER_TAG)
        world.hold_listing_unreadable = True
        runner = Runner(world)
        self.assertEqual(runner.run(ANNOUNCE_TAG=NEWER_TAG, **HELD), 0)
        self.assertEqual((world.team_deleted, len(world.created)), (set(), 1))
        self.assertIn("the order of releases wasn't checked", runner.out.getvalue())

    def test_an_older_hold_past_its_deadline_keeps_its_line(self):
        world = FakeWorld()
        capped(world)
        self.held_elsewhere(world, TAG, minutes_ago=65)
        world.add_release(NEWER_TAG)
        runner = Runner(world)
        self.assertEqual(runner.run(ANNOUNCE_TAG=NEWER_TAG, **HELD), 0)
        self.assertEqual((world.team_deleted, handover_wait(runner)), (set(), 0))

    def test_a_listing_whose_first_page_has_nothing_recent_is_read_no_further(self):
        world = FakeWorld()
        capped(world)
        self.held_elsewhere(world, TAG)  # listed last, on the second page
        for _ in range(100):
            hold_record(world, NOW - datetime.timedelta(days=30), tag=OTHER_TAG, release_id=999)
        world.add_release(NEWER_TAG)
        self.assertEqual(Runner(world).run(ANNOUNCE_TAG=NEWER_TAG, **HELD), 0)
        listing = [page for task, ref, page in world.deployment_reads if task == rdp.HOLD_TASK and ref is None]
        self.assertEqual(listing, ["1"])
        self.assertEqual(world.team_deleted, set())


class HoldStopped(unittest.TestCase):
    """Test 74: a hold whose run stopped, as the next release's run finds it."""

    STALE = ("**AutoGPT Platform v0.12.1 may not be announced.** Its hold stopped before it posted. To post it without a "
             "ping, run a sync: <https://github.com/Significant-Gravitas/AutoGPT/actions/workflows/"
             "platform-release-announce.yml> (tag, target, action sync).")

    def stopped(self, minutes_past: float = 11, **release) -> tuple[FakeWorld, dict, str, int]:
        world = FakeWorld()
        ping_record(world, NOW - datetime.timedelta(hours=23), "v1 pinged 923456789012345671")  # later releases post at once
        older = world.add_release(TAG, **release)
        began = NOW - rdp.HOLD_WINDOW - datetime.timedelta(minutes=minutes_past)
        line_id = world.add_line(line_at(began), held_line(TAG, began))
        hold_id = hold_record(world, began, f"v1 holding {line_id}", release_id=older["id"])
        world.add_release(OTHER_TAG)
        return world, older, line_id, hold_id

    def test_with_no_post_and_the_release_live_the_team_is_told_once(self):
        world, older, line_id, hold_id = self.stopped()
        runner = Runner(world)
        self.assertEqual(runner.run(ANNOUNCE_TAG=OTHER_TAG, **HELD), 0)
        self.assertEqual(lines(world), [self.STALE])
        self.assertEqual(world.newest_state(hold_id), check("v1 stale", hold_id, older["id"]))
        world.add_release(NEWER_TAG)
        self.assertEqual(runner.run(ANNOUNCE_TAG=NEWER_TAG, **HELD), 0)
        self.assertEqual((lines(world), world.team_edits), ([self.STALE], []))

    def test_with_a_post_it_is_closed_and_its_line_marked(self):
        world, older, line_id, hold_id = self.stopped()
        rendered = rdp.render(TAG, HIGHLIGHTS_BODY)
        post_id = world.add_message(rendered.content)
        world.add_record(TAG, older["id"], f"v1 posted {post_id} sha256:{rendered.digest}", environment=PRODUCTION_RECORDS)
        self.assertEqual(Runner(world).run(ANNOUNCE_TAG=OTHER_TAG, **HELD), 0)
        self.assertEqual(world.newest_state(hold_id), check("v1 closed", hold_id, older["id"]))
        self.assertEqual(world.team_edits, [(line_id, {"content": announced(post_id), "allowed_mentions": {"parse": []}})])
        self.assertEqual(lines(world), [])

    def test_with_the_release_gone_or_not_live_it_is_closed_and_marked(self):
        for change in (lambda w: w.releases.pop(TAG), lambda w: w.releases[TAG].update(draft=True),
                       lambda w: w.releases[TAG].update(prerelease=True)):
            world, older, line_id, hold_id = self.stopped()
            change(world)
            self.assertEqual(Runner(world).run(ANNOUNCE_TAG=OTHER_TAG, **HELD), 0)
            self.assertEqual(world.newest_state(hold_id), check("v1 closed", hold_id, older["id"]))
            self.assertEqual(outcome(world), "**AutoGPT Platform v0.12.1 wasn't announced.** The release is no longer published.")
            self.assertEqual(lines(world), [])

    def test_one_nine_minutes_past_is_left_alone(self):
        world, older, line_id, hold_id = self.stopped(minutes_past=9)
        self.assertEqual(Runner(world).run(ANNOUNCE_TAG=OTHER_TAG, **HELD), 0)
        self.assertEqual((lines(world), world.team_edits), ([], []))
        self.assertEqual(history(world, hold_id), [check(f"v1 holding {line_id}", hold_id, older["id"])])

    def test_a_stale_record_is_still_picked_up_by_its_own_release(self):
        world, older, line_id, hold_id = self.stopped()
        runner = Runner(world)
        self.assertEqual(runner.run(ANNOUNCE_TAG=OTHER_TAG, **HELD), 0)
        self.assertEqual(runner.run(ANNOUNCE_EVENT="edited", **HELD), 0)
        self.assertEqual(world.newest_state(hold_id), check("v1 closed", hold_id, older["id"]))
        [own] = [mid for mid, message in world.messages.items() if "v0.12.1" in message["content"]]
        self.assertEqual(world.team_edits[-1], (line_id, {"content": announced(own, "Nobody reacted in time."),
                                                          "allowed_mentions": {"parse": []}}))


class HoldFailures(unittest.TestCase):
    """Test 75: failures at the edges."""

    def test_a_hold_record_that_cant_be_made(self):
        world, release, runner = held_world()
        world.hold_record_create_fails = True
        self.assertEqual(runner.run(**HELD), 0)
        self.assertEqual((world.offers, runner.slept, len(world.created)), ([], [], 1))
        self.assertIn("the hold record could not be made", runner.out.getvalue())

    def test_a_line_that_cant_be_sent(self):
        world, release, runner = held_world()
        world.offer_mode = "refuse"
        self.assertEqual(runner.run(**HELD), 1)
        [hold] = holds(world)
        self.assertEqual(history(world, hold["id"]), [check("v1 closed", hold["id"])])
        self.assertEqual((runner.slept, len(world.created)), ([], 1))
        self.assertFalse(pinged(world))

    def test_a_holding_status_that_cant_be_written(self):
        world, release, runner = held_world()
        world.status_write_failure_re = re.compile(r"v1 holding ")
        world.status_write_failures = rdp.GITHUB_TRIES
        self.assertEqual(runner.run(**HELD), 0)
        self.assertGreaterEqual(posted_at(world), deadline_of(world))  # it held as usual
        [hold] = holds(world)
        self.assertEqual(history(world, hold["id"]), [check("v1 closed", hold["id"])])
        self.assertEqual(len(world.team_edits), 1)

    def test_github_down_when_the_hold_ends_then_the_next_run_picks_it_up(self):
        world, release, runner = held_world([{}] * 18 + [BELL])
        world.github_down = (NOW + datetime.timedelta(minutes=9), NOW + datetime.timedelta(days=1))
        self.assertEqual(runner.run(**HELD), 1)
        self.assertEqual(world.messages, {})
        [hold] = holds(world)
        [line_id] = world.offer_ids
        self.assertEqual(history(world, hold["id"]), [check(f"v1 holding {line_id}", hold["id"])])  # still open
        self.assertEqual((world.team_edits, world.team_deleted), ([], set()))
        self.assertTrue(world.notices[-1]["content"].startswith("**The Discord post for AutoGPT Platform v0.12.1 needs a person.**"))
        self.assertGreaterEqual(runner.clock() - NOW, datetime.timedelta(minutes=14))
        self.assertLess(runner.clock(), deadline_of(world))
        world.github_down = None
        self.assertEqual(runner.run(ANNOUNCE_EVENT="released", **HELD), 0)
        self.assertTrue(pinged(world))
        self.assertEqual(world.offer_ids, [line_id])

    def test_a_pick_up_after_the_role_is_cleared_posts_without_the_ping_and_says_so(self):
        world, release, runner = held_world([{}] * 18 + [BELL])
        world.github_down = (NOW + datetime.timedelta(minutes=9), NOW + datetime.timedelta(days=1))
        self.assertEqual(runner.run(**HELD), 1)
        world.github_down = None
        self.assertEqual(runner.run(ANNOUNCE_EVENT="released", **{**HELD, "DISCORD_PING_ROLE_ID": ""}), 0)
        self.assertFalse(pinged(world))
        [post_id] = world.messages
        self.assertEqual(outcome(world),
                         f"**AutoGPT Platform v0.12.1 was announced without the Alert ping.** <{POST_LINK}{post_id}>")

    def test_a_post_whose_hold_cant_be_closed_leaves_the_line_for_the_next_run(self):
        world, release, runner = held_world()
        world.status_write_failure_re = re.compile(r"v1 closed ")
        world.status_write_failures = rdp.GITHUB_TRIES
        self.assertEqual(runner.run(**HELD), 0)
        self.assertEqual((len(world.created), world.team_edits), (1, []))
        self.assertEqual(runner.run(ANNOUNCE_EVENT="released", **HELD), 0)
        [hold] = holds(world)
        self.assertTrue(world.newest_state(hold["id"]).startswith("v1 closed "))
        [post_id] = world.messages
        self.assertEqual(outcome(world), announced(post_id))
        self.assertEqual(len(world.created), 1)

    def test_a_refused_post_after_a_hold_needs_a_person(self):
        world, release, runner = held_world()
        world.create_mode = "refuse"
        self.assertEqual(runner.run(**HELD), 1)
        [hold] = holds(world)
        self.assertTrue(world.newest_state(hold["id"]).startswith("v1 closed "))
        self.assertEqual(outcome(world), f"**The announcement of AutoGPT Platform v0.12.1 needs a person.** <{RUN_URL}>")

    def test_an_outcome_that_cant_be_edited_is_sent_as_a_new_line(self):
        world, release, runner = held_world()
        world.team_edit_mode = "refuse"
        self.assertEqual(runner.run(**HELD), 0)
        [post_id] = world.messages
        self.assertEqual(lines(world), [held_line(), announced(post_id, "Nobody reacted in time.")])

    def test_an_outcome_that_cant_be_edited_or_sent_keeps_the_run_green(self):
        world, release, runner = held_world()
        world.team_edit_mode = "refuse"
        world.team_reads = [lambda: (setattr(world, "offer_mode", "refuse"), {})[1]]
        self.assertEqual(runner.run(**HELD), 0)
        self.assertEqual(len(world.offers), 1)
        self.assertIn("its outcome could not be sent as a new line", runner.out.getvalue())


class HoldTakeDown(unittest.TestCase):
    """Test 76: take-downs close the hold, and never read the ping records."""

    def held(self, with_post: bool, **release) -> tuple[FakeWorld, dict, str, int, str]:
        world = FakeWorld()
        release = world.add_release(**release)
        began = NOW - datetime.timedelta(minutes=10)
        line_id = world.add_line(line_at(began), held_line(TAG, began))
        hold_id = hold_record(world, began, f"v1 holding {line_id}", release_id=release["id"])
        if with_post:
            post_id = world.add_message("posted")
            world.add_record(TAG, release["id"], f"v1 posted {post_id} sha256:{'a' * 64}", environment=PRODUCTION_RECORDS)
        # Another of the post webhook's messages, named by a ping record: never deleted.
        other = world.add_message("another message")
        ping_record(world, NOW - datetime.timedelta(days=1), f"v1 pinged {other}", tag=TAG, release_id=release["id"])
        return world, release, line_id, hold_id, other

    def test_each_take_down(self):
        for name, prepare, overrides, why in (
            ("deleted", lambda w: w.releases.pop(TAG), {"ANNOUNCE_EVENT": "deleted", "ANNOUNCE_RELEASE_ID": "1"},
             "The release is no longer published."),
            ("not live", lambda w: w.releases[TAG].update(draft=True), {"ANNOUNCE_EVENT": "edited"},
             "The release is no longer published."),
            ("a manual remove", lambda w: None, {"ANNOUNCE_EVENT": "manual", "ANNOUNCE_ACTION": "remove"},
             "A manual run removed it."),
        ):
            for with_post in (True, False):
                world, release, line_id, hold_id, other = self.held(with_post)
                prepare(world)
                self.assertEqual(Runner(world).run(**{**HELD, **overrides}), 0, (name, with_post))
                self.assertEqual(list(world.messages), [other], name)
                self.assertFalse([read for read in world.deployment_reads if read[0] == rdp.PING_TASK], name)
                self.assertEqual(world.newest_state(hold_id), check("v1 closed", hold_id), name)
                self.assertEqual(world.team_edits, [(line_id, {
                    "content": f"**AutoGPT Platform v0.12.1 wasn't announced.** {why}", "allowed_mentions": {"parse": []},
                })], name)

    def test_after_a_remove_an_edited_run_doesnt_post_a_release_published_25_hours_ago(self):
        world, release, line_id, hold_id, other = self.held(False, published_at=hours_ago(25))
        runner = Runner(world)
        self.assertEqual(runner.run(ANNOUNCE_EVENT="manual", ANNOUNCE_ACTION="remove", **HELD), 0)
        self.assertEqual(runner.run(ANNOUNCE_EVENT="edited", **HELD), 0)
        self.assertEqual(world.created, [])


class HoldTexts(unittest.TestCase):
    """Test 77: the team's texts, byte for byte."""

    DEADLINE = 1765025940
    LAST = int(LAST_PING.timestamp())
    NOTES = "Notes: <https://github.com/Significant-Gravitas/AutoGPT/releases/tag/autogpt-platform-beta-v0.12.1>"
    POST = "<https://discord.com/channels/223456789012345678/323456789012345678/923456789012345600>"

    def assert_quiet(self, text: str) -> None:
        for word in ("anyone", "eng-general", "#announcements", "release-announce-test", "release-notice-test", "fail"):
            self.assertNotIn(word, text.lower())
        self.assertLessEqual(set(re.findall(r"(.)https://", text)), {"<"}, "every link inside < >")

    def test_the_hold_line(self):
        went = (f"**AutoGPT Platform v0.12.1 is waiting to be announced.** It posts at <t:{self.DEADLINE}:t> without "
                f"the Alert ping: release posts ping at most once a week, and the last ping went out <t:{self.LAST}:R>. "
                f"React \U0001F514 to post it now with the ping, or \U0001F515 to post it now without. {self.NOTES}")
        maybe = (f"**AutoGPT Platform v0.12.1 is waiting to be announced.** It posts at <t:{self.DEADLINE}:t> without "
                 f"the Alert ping: release posts ping at most once a week, and a ping may have gone out "
                 f"<t:{self.LAST}:R>. React \U0001F514 to post it now with the ping, or \U0001F515 to post it now "
                 f"without. {self.NOTES}")
        two = (f"**AutoGPT Platform v0.12.1 is waiting to be announced.** It posts at <t:{self.DEADLINE}:t> without "
               f"the Alert ping: release posts ping at most once a week, and the last ping went out <t:{self.LAST}:R>. "
               f"React \U0001F514 to post it now with the ping (2 reactions are needed), or \U0001F515 to post it now "
               f"without. {self.NOTES}")
        self.assertEqual(rdp.hold_line(TAG, self.DEADLINE, last_ping()), went)
        self.assertEqual(rdp.hold_line(TAG, self.DEADLINE, last_ping("unknown")), maybe)
        with mock.patch.object(rdp, "HOLD_MIN_REACTIONS", 2):
            self.assertEqual(rdp.hold_line(TAG, self.DEADLINE, last_ping()), two)
        for text in (went, maybe, two):
            self.assertTrue(rdp.hold_line_form(TAG).fullmatch(text))
            self.assertFalse(rdp.hold_line_form(OTHER_TAG).fullmatch(text))
            self.assert_quiet(text)

    def test_the_outcomes_and_the_stale_line(self):
        ctx = rdp.Context(github=None, discord=None, tag=TAG, environment="discord-announcements",
                          record_environment=PRODUCTION_RECORDS, event="published", action="sync", ping_role=None,
                          log_url=RUN_URL, out=io.StringIO(), summary=[], now=NOW)
        ctx.offer_place = ("223456789012345678", "323456789012345678")
        post_id = "923456789012345600"
        without = "**AutoGPT Platform v0.12.1 was announced without the Alert ping.**"
        for given, text in (
            (("pinged", None, post_id), f"**AutoGPT Platform v0.12.1 was announced with the Alert ping.** {self.POST}"),
            (("unpinged", rdp.HOLD_NO_ANSWER, post_id), f"{without} Nobody reacted in time. {self.POST}"),
            (("unpinged", rdp.HOLD_TAKEN_BACK, post_id), f"{without} The \U0001F514 was taken back. {self.POST}"),
            (("unpinged", None, post_id), f"{without} {self.POST}"),
            (("unpinged", rdp.HOLD_SKIPPED, post_id), f"{without} Someone reacted \U0001F515. {self.POST}"),
            (("unpinged", rdp._ping_line(last_ping()), post_id),
             f"{without} Alert was pinged <t:{self.LAST}:R>. {self.POST}"),
            (("unpinged", rdp._ping_line(last_ping("unknown")), post_id),
             f"{without} A ping may have gone out <t:{self.LAST}:R>. {self.POST}"),
            (("unpinged", rdp.HOLD_UNRECORDED, post_id), f"{without} The ping couldn't be recorded. {self.POST}"),
            (("unpinged", rdp.HOLD_CHANGED, post_id),
             f"{without} This line was changed, so its reactions weren't counted. {self.POST}"),
            (("unpinged", rdp.HOLD_LINE_GONE, post_id), f"{without} Its line was removed. {self.POST}"),
            (("unpinged", rdp.HOLD_UNREAD, post_id), f"{without} Its reactions couldn't be read. {self.POST}"),
            (("unpinged", rdp.HOLD_MANUAL_POST, post_id), f"{without} A manual run posted it. {self.POST}"),
            (("unannounced", rdp.HOLD_NOT_PUBLISHED, None),
             "**AutoGPT Platform v0.12.1 wasn't announced.** The release is no longer published."),
            (("unannounced", rdp.HOLD_NO_SECTION, None),
             "**AutoGPT Platform v0.12.1 wasn't announced.** Its notes no longer have a Highlights section."),
            (("unannounced", rdp.HOLD_MANUAL_REMOVE, None),
             "**AutoGPT Platform v0.12.1 wasn't announced.** A manual run removed it."),
            (("person", None, None), f"**The announcement of AutoGPT Platform v0.12.1 needs a person.** <{RUN_URL}>"),
            (("announced", None, post_id), f"**AutoGPT Platform v0.12.1 was announced.** {self.POST}"),
        ):
            self.assertEqual(rdp.outcome_text(ctx, TAG, given), text)
            self.assert_quiet(text)
        self.assertEqual(rdp.stale_line(TAG), HoldStopped.STALE)
        self.assert_quiet(HoldStopped.STALE)


class HoldWebhooks(unittest.TestCase):
    """Test 78: the hold webhook edits and deletes by message id, through its own URL; the notice webhook can't."""

    def test_edits_and_deletes(self):
        world = FakeWorld()
        offer = rdp.OfferWebhook(OFFER_WEBHOOK, world.transport, lambda _: None)
        line_id = offer.send("A line.")
        self.assertTrue(offer.edit(line_id, "An edit."))
        self.assertEqual(world.team_edits, [(line_id, {"content": "An edit.", "allowed_mentions": {"parse": []}})])
        offer.delete(line_id)
        self.assertEqual(world.calls[-2:], [("PATCH", "offer:/messages/<id>"), ("DELETE", "offer:/messages/<id>")])
        self.assertFalse(offer.edit(line_id, "Gone."))  # Unknown Message
        offer.delete(line_id)  # gone already: fine
        for bad in ("", "1", "../x", f"{line_id}/reactions", f"{line_id}?wait=true"):
            calls = len(world.calls)
            with self.assertRaises(rdp.AnnounceError):
                offer.edit(bad, "x")
            with self.assertRaises(rdp.AnnounceError):
                offer.delete(bad)
            self.assertEqual(len(world.calls), calls)
        for name in ("edit", "delete"):
            self.assertFalse(hasattr(rdp.NoticeWebhook, name))
            self.assertTrue(hasattr(rdp.OfferWebhook, name))

    def test_every_edit_of_a_line_carries_allowed_mentions(self):
        for reads in ([{}], [BELL], [SKIP]):
            world, release, runner = held_world(reads)
            runner.run(**HELD)
            self.assertTrue(world.team_edits)
            for _, payload in world.team_edits:
                self.assertEqual(payload["allowed_mentions"], {"parse": []})


class HoldHygiene(unittest.TestCase):
    """Test 79."""

    def test_a_noisy_read_logs_only_fixed_text(self):
        noisy = {"author": {"username": "evil<@123>"}, "embeds": [{"url": "https://evil.example"}],
                 "mentions": [{"id": "1"}], **BELL}
        world, release, runner = held_world([noisy])
        self.assertEqual(runner.run(**HELD), 0)
        self.assertTrue(pinged(world))
        world2, release2, runner2 = held_world([{"content": "@everyone <@&1> https://evil.example UNIQUE-READ-MARKER", **BELL}])
        self.assertEqual(runner2.run(**HELD), 1)
        for text in (runner.out.getvalue(), runner.summary, runner2.out.getvalue(), runner2.summary):
            self.assertNotIn("evil", text)
            self.assertNotIn("UNIQUE-READ-MARKER", text)

    def test_the_lines_id_the_check_value_and_the_token_appear_nowhere_else(self):
        world, release, runner = held_world()
        self.assertEqual(runner.run(**HELD), 0)
        [line_id] = world.offer_ids
        [hold] = holds(world)
        value = rdp.hold_check(OFFER_TOKEN, PRODUCTION_RECORDS, TAG, release["id"], hold["id"], f"v1 holding {line_id}")
        stdout = "\n".join(line for line in runner.out.getvalue().splitlines() if not line.startswith("::add-mask::"))
        for secret in (line_id, value, OFFER_TOKEN):
            self.assertNotIn(secret, stdout)
            self.assertNotIn(secret, runner.summary)
            for payload in world.created + world.notices + world.offers:
                self.assertNotIn(secret, json.dumps(payload))
        for deployment_id, statuses in world.statuses.items():
            for status in statuses:
                self.assertNotIn(OFFER_TOKEN, status["description"])
                if deployment_id != hold["id"]:
                    self.assertNotIn(line_id, status["description"])
                    self.assertNotIn(value, status["description"])

    def test_the_left_out_block_comes_from_the_last_render(self):
        world, release, runner = held_world(body=body_with_highlights("**One.** See https://first.example/x"))
        done = []

        def read():
            if not done:
                done.append(world.releases[TAG].update(body=body_with_highlights("**One.** See https://second.example/x")))
            return {}

        world.team_reads = [read]
        self.assertEqual(runner.run(**HELD), 0)
        self.assertIn("hxxps://second.example/x", runner.summary)
        self.assertNotIn("first.example", runner.summary)
        self.assertEqual(runner.summary.count("Left out of the post"), 1)
        # A release deleted during the hold leaves no list at all.
        world, release, runner = held_world([lambda: (world.releases.pop(TAG, None), {})[1]],
                                            body=body_with_highlights("**One.** See https://first.example/x"))
        self.assertEqual(runner.run(**HELD), 0)
        self.assertNotIn("first.example", runner.summary)


class HoldRecordsNothingObeys(unittest.TestCase):
    """Test 81: hold records nothing obeys."""

    def unchecked(self, world: FakeWorld, tag: str, release_id: int, description: str,
               created: datetime.datetime = NOW - datetime.timedelta(minutes=10)) -> int:
        deployment_id = world.add_record(tag, release_id, task=rdp.HOLD_TASK, environment=PRODUCTION_RECORDS,
                                         created_at=iso(created))
        add_status(world, deployment_id, description)
        return deployment_id

    def test_statuses_without_their_check_value(self):
        began = NOW - datetime.timedelta(minutes=10)
        other_line = line_at(began, 99)
        outcome_line = line_at(began, 98)
        for name, description in (
            ("no check value", lambda d, r, t: f"v1 holding {other_line}"),
            ("a wrong value", lambda d, r, t: f"v1 holding {other_line} 0123456789abcdef"),
            ("copied from another record", lambda d, r, t: check(f"v1 holding {other_line}", d + 1, r, t)),
            ("copied from another tag", lambda d, r, t: check(f"v1 holding {other_line}", d, r, "autogpt-platform-beta-v0.12.9")),
            ("copied from another release id", lambda d, r, t: check(f"v1 holding {other_line}", d, r + 1, t)),
            ("copied from another environment", lambda d, r, t: check(
                f"v1 holding {other_line}", d, r, t, environment="discord-announcements-test-record")),
            ("naming an outcome line", lambda d, r, t: f"v1 holding {outcome_line} {'a' * 16}"),
            ("naming an id that doesn't exist", lambda d, r, t: f"v1 holding {line_at(began, 97)} {'b' * 16}"),
            ("an id of twenty 9s", lambda d, r, t: f"v1 holding {'9' * 20} {'c' * 16}"),
            ("closed with a wrong value", lambda d, r, t: f"v1 closed {'d' * 16}"),
        ):
            for own in (True, False):
                world, release, runner = held_world([SKIP])
                world.add_line(other_line, held_line(OTHER_TAG, began))
                world.add_line(outcome_line, announced("923456789012345600"))
                tag, release_id = (TAG, release["id"]) if own else (OTHER_TAG, 999)
                self.unchecked(world, tag, release_id, description(world.next_id, release_id, tag))
                self.assertEqual(runner.run(**HELD), 0, (name, own))
                self.assertEqual((world.team_deleted, handover_wait(runner)), (set(), 0), (name, own))
                self.assertEqual({line_id for line_id, _ in world.team_edits}, set(world.offer_ids[:1]), (name, own))
                if own:  # its release posts at once, with no hold and no ping
                    self.assertEqual((world.offers, runner.slept), ([], []), name)
                    self.assertFalse(pinged(world), name)
                else:  # held as usual: the only line is its own
                    self.assertEqual(len(world.offers), 1, name)
                    self.assertTrue(lines(world)[0].startswith("**AutoGPT Platform v0.12.1 is waiting"), name)

    def test_a_release_published_three_days_ago_with_an_unchecked_open_record_isnt_posted(self):
        world = FakeWorld()
        release = world.add_release(published_at=hours_ago(72))
        capped(world)
        self.unchecked(world, TAG, release["id"], f"v1 holding {line_at(NOW - datetime.timedelta(minutes=10))} {'0' * 16}")
        self.assertEqual(Runner(world).run(ANNOUNCE_EVENT="edited", **HELD), 0)
        self.assertEqual((world.created, line_reads(world)), ([], 0))

    def test_fifty_unchecked_open_records_hold_up_nothing(self):
        world, release, runner = held_world([SKIP])
        began = NOW - datetime.timedelta(minutes=5)
        for n in range(50):
            tag = "autogpt-platform-beta-v99.99.99" if n == 0 else f"autogpt-platform-beta-v0.13.{n}"
            self.unchecked(world, tag, 1000 + n, f"v1 holding {line_at(began, n)} {'0' * 16}", began)
        self.assertEqual(runner.run(**HELD), 0)
        self.assertEqual(len(world.offers), 1)
        self.assertTrue(lines(world)[0].startswith("**AutoGPT Platform v0.12.1 is waiting to be announced.**"))
        self.assertEqual((world.team_deleted, handover_wait(runner)), (set(), 0))

    def test_closed_is_final(self):
        world, release, runner = held_world([BELL])
        began = NOW - datetime.timedelta(minutes=10)
        line_id = world.add_line(line_at(began), held_line(TAG, began))
        hold_record(world, began, f"v1 holding {line_id}", "v1 closed", f"v1 holding {line_id}", release_id=release["id"])
        self.assertEqual(runner.run(**HELD), 0)
        self.assertEqual((world.offers, line_reads(world), world.team_edits, runner.slept), ([], 0, [], []))
        self.assertFalse(pinged(world))

    def test_of_two_records_for_one_release_the_oldest_counts(self):
        world, release, runner = held_world([BELL])
        began = NOW - datetime.timedelta(minutes=10)
        line_id = world.add_line(line_at(began), held_line(TAG, began))
        hold_record(world, began - datetime.timedelta(minutes=1), f"v1 holding {line_at(began, 3)}", "v1 closed",
                    release_id=release["id"])
        hold_record(world, began, f"v1 holding {line_id}", release_id=release["id"])
        self.assertEqual(runner.run(**HELD), 0)
        self.assertEqual((line_reads(world), world.team_edits, runner.slept), (0, [], []))
        self.assertFalse(pinged(world))

    def test_a_record_made_with_another_token_reads_as_unknown(self):
        world, release, runner = held_world([BELL])
        began = NOW - datetime.timedelta(minutes=10)
        line_id = world.add_line(line_at(began), held_line(TAG, began))
        hold_record(world, began, f"v1 holding {line_id}", release_id=release["id"], key="0ld" + "t" * 65)
        self.assertEqual(runner.run(**HELD), 0)
        self.assertEqual((world.offers, line_reads(world), world.team_edits, runner.slept), ([], 0, [], []))
        self.assertFalse(pinged(world))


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
        for name in ("relay", "check"):
            self.assertNotIn("needs", self.jobs[name])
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


class WorkflowJobs(unittest.TestCase):
    """Test 55, and test 61's public text."""

    @classmethod
    def setUpClass(cls):
        cls.text = WORKFLOW.read_text(encoding="utf-8")
        cls.jobs = yaml.safe_load(cls.text)["jobs"]

    def test_three_jobs_and_none_waits_on_another(self):
        self.assertEqual(set(self.jobs), {"relay", "check", "post"})
        for name, job in self.jobs.items():
            self.assertNotIn("needs", job, name)
            self.assertNotIn("outputs", job, name)
        self.assertNotIn("Ping the role when the team asks", check_actions_status.ADVISORY_CHECK_RUNS)

    def test_post_is_as_on_master_with_the_hold_line_secret_and_its_limits(self):
        environment = "${{ inputs.target == 'production' && 'discord-announcements' || 'discord-announcements-test' }}"
        self.assertEqual(self.jobs["post"], {
            "if": "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/master' "
                  "&& github.repository == 'Significant-Gravitas/AutoGPT'",
            "name": "Post, edit or remove the release's message",
            "runs-on": "ubuntu-latest",
            "timeout-minutes": 90,
            "permissions": {"contents": "read", "deployments": "write"},
            "environment": environment,
            "concurrency": {"group": "release-announce-${{ inputs.target }}-${{ inputs.tag }}",
                            "cancel-in-progress": False, "queue": "max"},
            "steps": [
                {
                    "uses": "actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803",
                    "timeout-minutes": 5,
                    "with": {"ref": "${{ github.sha }}", "persist-credentials": False,
                             "sparse-checkout": ".github/workflows/scripts/release_discord_post.py",
                             "sparse-checkout-cone-mode": False},
                },
                {
                    "name": "Sync the post with the release",
                    "env": {
                        "DISCORD_WEBHOOK_URL": "${{ secrets.DISCORD_WEBHOOK_URL }}",
                        "DISCORD_NOTICE_WEBHOOK_URL": "${{ secrets.DISCORD_NOTICE_WEBHOOK_URL }}",
                        "DISCORD_OFFER_WEBHOOK_URL": "${{ secrets.DISCORD_OFFER_WEBHOOK_URL }}",
                        "DISCORD_PING_ROLE_ID": "${{ vars.DISCORD_PING_ROLE_ID }}",
                        "GH_TOKEN": "${{ github.token }}",
                        "ANNOUNCE_TAG": "${{ inputs.tag }}",
                        "ANNOUNCE_ACTION": "${{ inputs.action }}",
                        "ANNOUNCE_EVENT": "${{ inputs.event }}",
                        "ANNOUNCE_RELEASE_ID": "${{ inputs.release_id }}",
                        "ANNOUNCE_ENVIRONMENT": environment,
                    },
                    "run": "python3 -I .github/workflows/scripts/release_discord_post.py",
                },
            ],
        })

    def test_public_text_names_no_member_count_channel_or_who(self):
        runbook = RUNBOOK.read_text(encoding="utf-8")
        cap = runbook.split("## The weekly ping cap", 1)[1].split("\n## ", 1)[0]
        for name, text in (("workflow", self.text), ("runbook's cap section", cap)):
            for word in ("3,127", "3127", "eng-general", "anyone", "enough"):
                self.assertFalse(word in text.lower(), f"{name}: {word}")


if __name__ == "__main__":
    unittest.main()
