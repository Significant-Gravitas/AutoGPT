"""Post a platform release's highlights to #announcements in the AutoGPT Discord.

`.github/workflows/platform-release-announce.yml` runs this on `master` only.
Each run reads the release fresh from GitHub, renders one message from its
notes, and posts, edits or removes that message through the channel's
webhook. Which Discord message belongs to which release is kept in a GitHub
deployment record on the release's tag. Runbook:
docs/engineering/release-announcements.md

Python's standard library only: nothing is installed in the job that holds
the webhook. Nothing taken from the release notes is printed to the log.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Mapping

REPOSITORY = "Significant-Gravitas/AutoGPT"
RELEASE_URL = f"https://github.com/{REPOSITORY}/releases/tag/"
PULL_URL = f"https://github.com/{REPOSITORY}/pull/"
GITHUB_API = "https://api.github.com"
DISCORD_API = "https://discord.com/api/v10"

# The oldest release this job may post: the older of the two releases that
# were posted by hand when the job started. Older releases are never posted.
MIN_VERSION = (0, 12, 1)

# A release whose notes have no Highlights section: list its New Features
# PR titles as plain text (True), or post the headline and link only (False).
USE_PR_TITLE_FALLBACK = True

# The only roles a release post may ping, per environment. The environment
# variable DISCORD_PING_ROLE_ID picks one of these to turn the ping on; any
# other value is ignored.
ALLOWED_PING_ROLE_IDS = {
    "discord-announcements": frozenset({"1143463625097494538"}),  # Alert
    "discord-announcements-test": frozenset(),
}
ENVIRONMENTS = tuple(ALLOWED_PING_ROLE_IDS)
RECORD_SUFFIX = "-record"
TASK = "discord-release-post"
BOT_LOGIN = "github-actions[bot]"

ACTIONS = ("sync", "remove")
EVENTS = ("manual", "published", "released", "edited", "deleted", "unpublished")
# Events that may make a first post. A manual run makes one only with `sync`.
FIRST_POST_EVENTS = ("published", "released")
# Only a post started by publishing a release may ping.
PING_EVENTS = ("published", "released")
HEAL_WINDOW = datetime.timedelta(hours=24)

DESCRIPTION_BUDGET = 3500
FALLBACK_BULLETS = 12
FALLBACK_TITLE_CHARS = 120
MORE_LINE = "More in the full release notes."
BREAKING_FOOTER = "Self-hosting? This release has a breaking change. See the notes."
SUMMARY_ITEM_CHARS = 200
MAX_BYTES = 2 * 1024 * 1024
HTTP_TIMEOUT = 20
RATE_LIMIT_TRIES = 3
RATE_LIMIT_BUDGET = 60.0
GITHUB_TRIES = 3

TAG_RE = re.compile(r"autogpt-platform-(?:beta-)?v([0-9]+)\.([0-9]+)\.([0-9]+)")
ID_RE = re.compile(r"[0-9]{17,20}")
WEBHOOK_RE = re.compile(
    r"https://discord\.com/api/(?:v[0-9]{1,2}/)?webhooks/([0-9]{17,20})/([A-Za-z0-9_-]{20,100})"
)
STATUS_RE = re.compile(
    r"v1 (?:(posted) ([0-9]{17,20}) sha256:([0-9a-f]{64})|(removed)|(unposted)|(pending))"
)

USER_AGENT = f"DiscordBot (https://github.com/{REPOSITORY}, 1)"
ZWSP = "​"
UNKNOWN_STATE = (
    "Post state unknown: check #announcements, delete any post for this "
    "release, then run the workflow with action sync."
)

# --- Links -------------------------------------------------------------------

_PLATFORM_TAG = r"autogpt-platform-(?:beta-)?v[0-9]+\.[0-9]+\.[0-9]+"
_SEGMENTS = r"(?:/[A-Za-z0-9._-]+)"
_FRAGMENT = r"(?:#[A-Za-z0-9._-]+)?"
# A link survives only if the whole URL matches one of these. Nothing is
# matched by prefix. Add a shape here, with a test, to allow more.
ALLOWED_LINKS = (
    re.compile(rf"https://github\.com/{REPOSITORY}/(?:pull|issues)/[0-9]{{1,7}}"),
    re.compile(rf"https://github\.com/{REPOSITORY}/releases/tag/{_PLATFORM_TAG}"),
    re.compile(
        rf"https://github\.com/{REPOSITORY}/(?:blob|tree)/(?:master|dev){_SEGMENTS}+{_FRAGMENT}"
    ),
    re.compile(
        rf"https://(?:agpt\.co|docs\.agpt\.co|platform\.agpt\.co){_SEGMENTS}*/?{_FRAGMENT}"
    ),
    re.compile(r"https://discord\.gg/autogpt"),
)
# Compare links hold `...` between the tags, so they have a shape of their own
# and skip the check below, which refuses `..` anywhere else.
COMPARE_LINK = re.compile(
    rf"https://github\.com/{REPOSITORY}/compare/{_PLATFORM_TAG}\.\.\.{_PLATFORM_TAG}"
)
REFUSED_IN_LINKS = re.compile(r"@|\\|%2e|\.\.|/\./|/\.$|\?|:[0-9]|[^\x21-\x7e]", re.I)

LINK_RE = re.compile(
    r"\[([^\[\]\n]*)\]\(\s*<?([^()\s<>]*)>?(?:\s+\"[^\"\n]*\")?\s*\)"
)
BARE_URL_RE = re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^\s<>()\[\]]+")
AUTOLINK_RE = re.compile(r"(?i)<([a-z][a-z0-9+.-]*://[^\s<>]+)>")
DOMAIN_RE = re.compile(r"(?i)\b((?:[a-z0-9-]+\.)+[a-z]{2,})\b")
IMAGE_RE = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)")
HTML_COMMENT_RE = re.compile(r"<!--.*?(?:-->|\Z)", re.S)
HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>\n]*>")
HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.*?)[ \t#]*$")
THEMATIC_BREAK_RE = re.compile(r"^[ \t]*(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$")
FENCE_RE = re.compile(r"^[ \t]*(?:```|~~~)")
TABLE_RULE_RE = re.compile(r"^[ \t]*\|?[ \t]*:?-{3,}")
TABLE_ROW_RE = re.compile(r"^[ \t]*\|(.*)\|[ \t]*$")
BULLET_RE = re.compile(r"^[ \t]*[-*+][ \t]+")
PR_ITEM_RE = re.compile(
    r"^[ \t]*[-*+][ \t]+\*\*#([0-9]{1,7})\*\*[ \t]*[-–—:][ \t]*(.+?)[ \t]*$"
)
BY_HANDLE_RE = re.compile(r"[ \t]*\(by[ \t]+@[^)]*\)[ \t]*$")
WHATS_NEW_RE = re.compile(r"(?i)what['’]?s[ \t]+new")
FALLBACK_SECTION_RE = re.compile(r"(?i)\bnew[ \t]+(?:features|blocks)\b")
MASS_MENTION_RE = re.compile(r"(?i)@(everyone|here)\b")
MARKDOWN_SPECIALS = re.compile(r"([\\*_~`|>#\[\]()])")


class AnnounceError(Exception):
    """A failure whose message is fixed text, safe to print in a public log."""


class DiscordRefused(AnnounceError):
    """Discord clearly refused the request: nothing was posted or changed."""


class DiscordUnclear(AnnounceError):
    """No clear answer from Discord: the request may or may not have landed."""


class TransportError(Exception):
    """A request got no HTTP response (timeout, connection error)."""


# --- Validation --------------------------------------------------------------


def parse_tag(tag: str) -> tuple[int, int, int]:
    match = TAG_RE.fullmatch(tag)
    if not match:
        raise AnnounceError("The tag is not a platform release tag.")
    return (int(match[1]), int(match[2]), int(match[3]))


def check_inputs(env: Mapping[str, str]) -> tuple[str, tuple[int, int, int], str, str, str]:
    tag = env.get("ANNOUNCE_TAG", "")
    version = parse_tag(tag)
    if version < MIN_VERSION:
        raise AnnounceError("Releases older than the job's minimum version are never posted.")
    action = env.get("ANNOUNCE_ACTION", "")
    if action not in ACTIONS:
        raise AnnounceError("Unknown action.")
    event = env.get("ANNOUNCE_EVENT", "")
    if event not in EVENTS:
        raise AnnounceError("Unknown event.")
    environment = env.get("ANNOUNCE_ENVIRONMENT", "")
    if environment not in ENVIRONMENTS:
        raise AnnounceError("Unknown environment.")
    if env.get("GITHUB_REPOSITORY") != REPOSITORY:
        raise AnnounceError("This job runs only in the AutoGPT repository.")
    if env.get("GITHUB_REF") != "refs/heads/master":
        raise AnnounceError("This job runs only on master.")
    return tag, version, action, event, environment


def ping_role_for(env: Mapping[str, str], environment: str) -> tuple[str | None, bool]:
    """The role to ping on a first post, and whether a set value was ignored."""
    role = env.get("DISCORD_PING_ROLE_ID", "").strip()
    if not role:
        return None, False
    if ID_RE.fullmatch(role) and role in ALLOWED_PING_ROLE_IDS[environment]:
        return role, False
    return None, True


def version_text(version: tuple[int, int, int]) -> str:
    return "v{}.{}.{}".format(*version)


# --- Rendering ---------------------------------------------------------------


@dataclasses.dataclass
class Rendered:
    content: str
    embed: dict | None
    digest: str
    source: str  # "highlights", "features" or "none"
    removed: list[str]


def utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def strip_invisible(text: str) -> str:
    """Drop control, format (bidirectional overrides, zero-width) and private
    characters, keeping line breaks. Tabs become spaces."""
    text = text.replace("\t", " ")
    return "".join(
        ch
        for ch in text
        if ch == "\n" or unicodedata.category(ch) not in ("Cc", "Cf", "Co", "Cs")
    )


def link_allowed(url: str) -> bool:
    if COMPARE_LINK.fullmatch(url):
        return True
    if REFUSED_IN_LINKS.search(url):
        return False
    return any(shape.fullmatch(url) for shape in ALLOWED_LINKS)


def link_host(url: str) -> str:
    return urllib.parse.urlsplit(url).hostname or ""


def misleading(text: str, url: str) -> bool:
    """Whether a link's visible text names a URL or a domain other than its
    target's."""
    if "://" in text:
        return True
    host = link_host(url).lower()
    return any(domain.lower() != host for domain in DOMAIN_RE.findall(text))


def break_mentions(text: str) -> str:
    text = MASS_MENTION_RE.sub(lambda m: "@" + ZWSP + m.group(1), text)
    return text.replace("<", "<" + ZWSP)


class _Links:
    """Holds the links the renderer keeps, so the rest of the text can be
    cleaned without touching them and the output can be checked against them."""

    def __init__(self) -> None:
        self.segments: list[str] = []
        self.removed: list[str] = []

    def keep(self, segment: str) -> str:
        self.segments.append(segment)
        return f"\x00{len(self.segments) - 1}\x00"

    def restore(self, text: str) -> str:
        return re.sub(r"\x00([0-9]+)\x00", lambda m: self.segments[int(m[1])], text)


def _replace_links(text: str, links: _Links) -> str:
    def one(match: re.Match) -> str:
        label, url = match.group(1).strip(), match.group(2).strip()
        label = re.sub(r"[\[\]()]", "", label)
        if not label or "://" in label:
            # Discord would link a URL left in the visible text.
            links.removed.append(url or label)
            return ""
        if link_allowed(url) and not misleading(label, url):
            return links.keep(f"[{break_mentions(label)}]({url})")
        links.removed.append(url)
        return label

    for _ in range(5):  # nested brackets: the inner link first, then the outer
        replaced = LINK_RE.sub(one, text)
        if replaced == text:
            break
        text = replaced
    return text


def _replace_bare_urls(text: str, links: _Links) -> str:
    def one(match: re.Match) -> str:
        url = match.group(0)
        trail = ""
        while url and url[-1] in ".,;:!?'\"":
            trail = url[-1] + trail
            url = url[:-1]
        if link_allowed(url):
            return links.keep(url) + trail
        links.removed.append(url)
        return trail

    return BARE_URL_RE.sub(one, text)


def _plain_table_row(line: str) -> str | None:
    if TABLE_RULE_RE.match(line) and set(line.strip()) <= set("|:- "):
        return None
    row = TABLE_ROW_RE.match(line)
    if not row:
        return line
    cells = [cell.strip() for cell in row.group(1).split("|")]
    return " — ".join(cell for cell in cells if cell)


def convert_section(lines: list[str]) -> tuple[str, _Links]:
    """A Highlights section as Discord embed text: bullets and emphasis pass
    through; headings become bold lines; HTML, images, tables and code fences
    become plain text; links are kept only when allowed."""
    links = _Links()
    text = HTML_COMMENT_RE.sub("", "\n".join(lines))
    text = strip_invisible(text)
    kept_lines = []
    for line in text.split("\n"):
        if FENCE_RE.match(line):
            continue
        plain = _plain_table_row(line)
        if plain is None:
            continue
        heading = HEADING_RE.match(plain)
        if heading:
            plain = f"**{heading.group(2).strip()}**" if heading.group(2).strip() else ""
        kept_lines.append(plain)
    text = "\n".join(kept_lines)
    text = IMAGE_RE.sub("", text)
    text = AUTOLINK_RE.sub(lambda m: m.group(1), text)
    text = HTML_TAG_RE.sub("", text)
    text = _replace_links(text, links)
    text = _replace_bare_urls(text, links)
    text = break_mentions(text)
    text = links.restore(text)
    return tidy(text), links


def plain_title(title: str, links: _Links) -> str | None:
    """A PR title as inert text, or None when it should be left out."""
    title = strip_invisible(HTML_COMMENT_RE.sub("", title)).replace("\n", " ")
    title = IMAGE_RE.sub("", title)
    title = LINK_RE.sub(lambda m: m.group(1), title)
    for url in BARE_URL_RE.findall(title):
        links.removed.append(url)
    title = BARE_URL_RE.sub("", title)
    if "://" in title:
        return None
    title = HTML_TAG_RE.sub("", title)
    title = re.sub(r"\s+", " ", title).strip()
    if not title:
        return None
    if len(title) > FALLBACK_TITLE_CHARS:
        cut = title[: FALLBACK_TITLE_CHARS - 1]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        title = cut.rstrip(" ,;:.-") + "…"
    title = MARKDOWN_SPECIALS.sub(r"\\\1", title)
    return break_mentions(title)


def tidy(text: str) -> str:
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """(line index, level, text) for each ATX heading outside code fences."""
    found = []
    fenced = False
    for index, line in enumerate(lines):
        if FENCE_RE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        match = HEADING_RE.match(line)
        if match:
            found.append((index, len(match.group(1)), match.group(2)))
    return found


def section_after(lines: list[str], start: int, stop_level: int) -> list[str]:
    """The lines after heading `start`, up to the next heading of level
    `stop_level` or higher, or a thematic break."""
    body = []
    fenced = False
    for line in lines[start + 1 :]:
        if FENCE_RE.match(line):
            fenced = not fenced
        if not fenced:
            match = HEADING_RE.match(line)
            if match and len(match.group(1)) <= stop_level:
                break
            if THEMATIC_BREAK_RE.match(line):
                break
        body.append(line)
    return body


def blocks_within(text: str, budget: int) -> str:
    """Whole bullets (and paragraphs) from the top that fit in `budget`
    UTF-16 units, with the "more" line when anything was dropped."""
    if utf16_len(text) <= budget:
        return text
    # A block is one unindented line (a bullet or a paragraph line) with the
    # indented and blank lines after it, so a bullet is never cut in half.
    blocks: list[str] = []
    for line in text.split("\n"):
        if not blocks or (line.strip() and not line.startswith((" ", "\t"))):
            blocks.append(line)
        else:
            blocks[-1] += "\n" + line
    room = budget - utf16_len("\n\n" + MORE_LINE)
    kept: list[str] = []
    for block in blocks:
        candidate = "\n".join(kept + [block])
        if utf16_len(candidate) > room:
            break
        kept.append(block)
    return (tidy("\n".join(kept)) + "\n\n" + MORE_LINE).strip()


def output_is_clean(text: str, links: _Links) -> bool:
    """Every `://` and `](` left in the final text belongs to a link the
    renderer kept. Discord links any bare URL in an embed, so this is checked
    on the output, not trusted from the input."""
    rest = text
    for segment in sorted(set(links.segments), key=len, reverse=True):
        rest = rest.replace(segment, "\x00")
    return "://" not in rest and "](" not in rest


def render(tag: str, body: str | None) -> Rendered:
    version = version_text(parse_tag(tag))
    url = RELEASE_URL + tag
    content = f"**AutoGPT Platform {version} is out.** Full release notes: <{url}>"
    lines = (body or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    found = headings(lines)
    breaking = any(
        level in (2, 3) and "breaking" in text.lower() for _, level, text in found
    )
    description = ""
    source = "none"
    links = _Links()

    highlights = next(
        (index for index, level, text in found if level == 2 and "highlights" in text.lower()),
        None,
    )
    if highlights is not None:
        description, links = convert_section(section_after(lines, highlights, 2))
        source = "highlights" if description else "none"
        description = blocks_within(description, DESCRIPTION_BUDGET) if description else ""

    if not description and USE_PR_TITLE_FALLBACK:
        description, links = fallback_list(lines, found)
        source = "features" if description else "none"

    if description and not output_is_clean(description, links):
        links.removed.append("the whole highlights text: a link could not be checked")
        description = ""
        source = "none"

    embed = None
    if description:
        embed = {"title": f"What's new in {version}", "url": url, "description": description}
        if breaking:
            embed["footer"] = {"text": BREAKING_FOOTER}
        if not embed_fits(embed):
            links.removed.append("the whole highlights text: too long for Discord")
            embed, source = None, "none"
    digest = hashlib.sha256(
        json.dumps({"v": 1, "embed": embed}, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    return Rendered(content, embed, digest, source, links.removed)


def fallback_list(lines: list[str], found: list[tuple[int, int, str]]) -> tuple[str, _Links]:
    links = _Links()
    whats_new = next(
        (index for index, level, text in found if level == 2 and WHATS_NEW_RE.search(text)),
        None,
    )
    if whats_new is None:
        return "", links
    section_end = next(
        (index for index, level, _ in found if index > whats_new and level <= 2), len(lines)
    )
    items = []
    for index, level, text in found:
        if not (whats_new < index < section_end and level == 3 and FALLBACK_SECTION_RE.search(text)):
            continue
        for line in section_after(lines, index, 3):
            match = PR_ITEM_RE.match(line)
            if match:
                number, title = match.group(1), BY_HANDLE_RE.sub("", match.group(2))
            elif BULLET_RE.match(line):
                number, title = None, BY_HANDLE_RE.sub("", BULLET_RE.sub("", line, 1))
            else:
                continue
            clean = plain_title(title, links)
            if clean is None:
                continue
            if number:
                clean += " (" + links.keep(f"[#{number}]({PULL_URL}{number})") + ")"
            items.append("- " + clean)
    if not items:
        return "", links
    more = len(items) > FALLBACK_BULLETS
    text = "\n".join(items[:FALLBACK_BULLETS])
    text = links.restore(text)
    if more:
        text += "\n\n" + MORE_LINE
    return blocks_within(text, DESCRIPTION_BUDGET), links


def embed_fits(embed: dict) -> bool:
    title = utf16_len(embed.get("title", ""))
    description = utf16_len(embed.get("description", ""))
    footer = utf16_len(embed.get("footer", {}).get("text", ""))
    return (
        title <= 256
        and description <= 4096
        and footer <= 2048
        and title + description + footer <= 6000
    )


# --- HTTP --------------------------------------------------------------------


@dataclasses.dataclass
class Response:
    status: int
    body: bytes

    def json(self):
        try:
            return json.loads(self.body or b"null")
        except ValueError:
            return None


Transport = Callable[[str, str, Mapping[str, str], "bytes | None"], Response]


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise TransportError()


def urllib_transport(method: str, url: str, headers: Mapping[str, str], body: bytes | None) -> Response:
    # No proxies, no redirects, nothing inherited from the environment.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirects())
    request = urllib.request.Request(url, data=body, method=method, headers=dict(headers))
    try:
        with opener.open(request, timeout=HTTP_TIMEOUT) as response:
            return Response(response.status, response.read(MAX_BYTES))
    except urllib.error.HTTPError as error:
        try:
            data = error.read(MAX_BYTES)
        except Exception:
            data = b""
        return Response(error.code, data)
    except Exception:
        # The exception would name the URL, which holds the webhook token.
        raise TransportError() from None


class GitHub:
    def __init__(self, token: str, transport: Transport, sleep: Callable[[float], None]):
        self.token = token
        self.transport = transport
        self.sleep = sleep

    def _call(self, method: str, path: str, payload: dict | None = None, retry: bool = True) -> Response:
        if not path.startswith(f"/repos/{REPOSITORY}/"):
            raise AnnounceError("Refused a GitHub path outside the repository.")
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self.token}",
            "User-Agent": "autogpt-release-announce",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode()
        tries = GITHUB_TRIES if retry else 1
        for attempt in range(tries):
            try:
                response = self.transport(method, GITHUB_API + path, headers, body)
            except TransportError:
                response = None
            if response is not None and response.status < 500:
                return response
            if attempt + 1 < tries:
                self.sleep(2.0)
        raise AnnounceError("GitHub's API did not answer.")

    def release(self, tag: str) -> dict | None:
        response = self._call("GET", f"/repos/{REPOSITORY}/releases/tags/{urllib.parse.quote(tag)}")
        if response.status == 404:
            return None
        data = response.json()
        if response.status != 200 or not isinstance(data, dict):
            raise AnnounceError("Could not read the release from GitHub.")
        return data

    def deployments(self, tag: str, environment: str) -> list[dict]:
        query = urllib.parse.urlencode(
            {"ref": tag, "task": TASK, "environment": environment, "per_page": 100}
        )
        response = self._call("GET", f"/repos/{REPOSITORY}/deployments?{query}")
        data = response.json()
        if response.status != 200 or not isinstance(data, list):
            raise AnnounceError("Could not read the post records from GitHub.")
        return [item for item in data if isinstance(item, dict)]

    def statuses(self, deployment_id: int) -> list[dict]:
        response = self._call(
            "GET", f"/repos/{REPOSITORY}/deployments/{int(deployment_id)}/statuses?per_page=100"
        )
        data = response.json()
        if response.status != 200 or not isinstance(data, list):
            raise AnnounceError("Could not read a post record's statuses from GitHub.")
        return [item for item in data if isinstance(item, dict)]

    def create_deployment(self, tag: str, environment: str, release_id: int) -> int:
        # Not retried: a retry after a lost answer could leave a second record.
        response = self._call(
            "POST",
            f"/repos/{REPOSITORY}/deployments",
            {
                "ref": tag,
                "task": TASK,
                "environment": environment,
                "payload": {"release_id": release_id},
                "auto_merge": False,
                "required_contexts": [],
                "transient_environment": False,
                "production_environment": False,
                "description": "Discord post for this release",
            },
            retry=False,
        )
        data = response.json()
        if response.status != 201 or not isinstance(data, dict) or not isinstance(data.get("id"), int):
            raise AnnounceError("Could not create the post record on GitHub.")
        return data["id"]

    def add_status(self, deployment_id: int, state: str, description: str, environment_url: str | None, log_url: str | None) -> None:
        payload = {"state": state, "description": description, "auto_inactive": False}
        if environment_url:
            payload["environment_url"] = environment_url
        if log_url:
            payload["log_url"] = log_url
        response = self._call(
            "POST", f"/repos/{REPOSITORY}/deployments/{int(deployment_id)}/statuses", payload
        )
        if response.status != 201:
            raise AnnounceError("Could not write the post record's status on GitHub.")


class Discord:
    def __init__(self, webhook_url: str, transport: Transport, sleep: Callable[[float], None]):
        match = WEBHOOK_RE.fullmatch(webhook_url)
        if not match:
            raise AnnounceError("DISCORD_WEBHOOK_URL is not a Discord webhook URL.")
        self.webhook_id, self.token = match.group(1), match.group(2)
        self.base = f"{DISCORD_API}/webhooks/{self.webhook_id}/{self.token}"
        self.transport = transport
        self.sleep = sleep

    def mask(self, out) -> None:
        # GitHub masks the whole secret already; this also hides the token if
        # it ever appears inside some other text.
        out.write(f"::add-mask::{self.token}\n")

    def _call(self, method: str, suffix: str, payload: dict | None = None) -> Response:
        headers = {"User-Agent": USER_AGENT}
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode()
        waited = 0.0
        for attempt in range(RATE_LIMIT_TRIES):
            try:
                response = self.transport(method, self.base + suffix, headers, body)
            except TransportError:
                raise DiscordUnclear("Discord did not answer.") from None
            if response.status >= 500:
                raise DiscordUnclear("Discord answered with a server error.")
            if response.status != 429:
                return response
            data = response.json()
            retry_after = data.get("retry_after") if isinstance(data, dict) else None
            if not isinstance(retry_after, (int, float)) or retry_after < 0:
                retry_after = 1.0
            if attempt + 1 == RATE_LIMIT_TRIES or waited + retry_after > RATE_LIMIT_BUDGET:
                break
            self.sleep(float(retry_after))
            waited += float(retry_after)
        raise DiscordRefused("Discord kept rate-limiting the request.")

    def channel_link_base(self) -> str | None:
        """For the record's "View deployment" link only. Never fails: it runs
        between a post and its record."""
        try:
            response = self._call("GET", "")
        except AnnounceError:
            return None
        data = response.json()
        if response.status != 200 or not isinstance(data, dict):
            return None
        guild, channel = str(data.get("guild_id") or ""), str(data.get("channel_id") or "")
        if not (ID_RE.fullmatch(guild) and ID_RE.fullmatch(channel)):
            return None
        return f"https://discord.com/channels/{guild}/{channel}/"

    def create(self, payload: dict) -> dict:
        response = self._call("POST", "?wait=true", payload)
        data = response.json()
        if response.status == 200 and isinstance(data, dict) and ID_RE.fullmatch(str(data.get("id", ""))):
            return data
        if 400 <= response.status < 500:
            raise DiscordRefused("Discord refused the post.")
        raise DiscordUnclear("Discord's answer to the post was not understood.")

    def edit(self, message_id: str, payload: dict) -> dict | None:
        response = self._call("PATCH", f"/messages/{message_id}", payload)
        if response.status == 404:
            return None
        data = response.json()
        if response.status == 200 and isinstance(data, dict):
            return data
        if 400 <= response.status < 500:
            raise DiscordRefused("Discord refused the edit.")
        raise DiscordUnclear("Discord's answer to the edit was not understood.")

    def delete(self, message_id: str) -> None:
        response = self._call("DELETE", f"/messages/{message_id}")
        if response.status in (204, 404):
            return
        if 400 <= response.status < 500:
            raise DiscordRefused("Discord refused to delete the post.")
        raise DiscordUnclear("Discord's answer to the delete was not understood.")


# --- Post records ------------------------------------------------------------


@dataclasses.dataclass
class Record:
    deployment_id: int
    state: str  # posted, removed, unposted, pending, or unknown (no status yet)
    message_id: str | None = None
    digest: str | None = None

    @property
    def half_written(self) -> bool:
        return self.state in ("pending", "unknown")


def _release_id(deployment: dict) -> int | None:
    payload = deployment.get("payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return None
    if isinstance(payload, dict) and isinstance(payload.get("release_id"), int):
        return payload["release_id"]
    return None


def read_records(github: GitHub, tag: str, environment: str, release_id: int | None) -> list[Record]:
    """This tag's records, oldest first. With a release id, only that
    release's; without one (the release is gone), every record for the tag.
    Only records the workflow wrote count; that filters out accidents, not a
    determined writer, and a record can only point at this webhook's posts."""
    counting = [
        deployment
        for deployment in github.deployments(tag, environment)
        if (deployment.get("creator") or {}).get("login") == BOT_LOGIN
        and deployment.get("ref") == tag
        and deployment.get("task") == TASK
        and isinstance(deployment.get("id"), int)
        and (release_id is None or _release_id(deployment) == release_id)
    ]
    counting.sort(key=lambda deployment: (str(deployment.get("created_at", "")), deployment["id"]))
    records = []
    for deployment in counting:
        record = Record(deployment["id"], "unknown")
        for status in github.statuses(deployment["id"]):  # newest first
            if (status.get("creator") or {}).get("login") != BOT_LOGIN:
                continue
            match = STATUS_RE.fullmatch(str(status.get("description") or ""))
            if not match:
                continue
            if match.group(1):
                record = Record(deployment["id"], "posted", match.group(2), match.group(3))
            else:
                state = next(group for group in match.groups()[3:] if group)
                record = Record(deployment["id"], state)
            break
        records.append(record)
    return records


# --- The job -----------------------------------------------------------------


@dataclasses.dataclass
class Context:
    github: GitHub
    discord: Discord
    tag: str
    environment: str
    record_environment: str
    event: str
    action: str
    ping_role: str | None
    log_url: str | None
    out: object
    summary: list[str]
    now: datetime.datetime

    def say(self, text: str) -> None:
        """Fixed text and validated values only: never anything from the notes."""
        self.out.write(text + "\n")
        self.summary.append(text)


def check_mentions(message: dict, allowed_role: str | None, first_post: bool) -> bool:
    if message.get("mention_everyone"):
        return False
    if message.get("mentions"):
        return False
    if first_post:
        roles = [str(role) for role in message.get("mention_roles") or []]
        return roles == ([allowed_role] if allowed_role else [])
    return True


def payload_for_create(rendered: Rendered, ping_role: str | None) -> dict:
    content = rendered.content
    allowed = {"parse": []}
    if ping_role:
        content += f" <@&{ping_role}>"
        allowed = {"parse": [], "roles": [ping_role]}
    return {
        "content": content,
        "embeds": [rendered.embed] if rendered.embed else [],
        "allowed_mentions": allowed,
    }


def payload_for_edit(rendered: Rendered) -> dict:
    # Edits never touch `content`, and carry their own allowed_mentions:
    # without it Discord rebuilds mentions from its defaults.
    return {"embeds": [rendered.embed] if rendered.embed else [], "allowed_mentions": {"parse": []}}


def post(ctx: Context, release: dict, rendered: Rendered, record: Record | None) -> None:
    """A first post, or a post again. The record is written before Discord is
    called, so a post can never exist without one."""
    ping = ctx.ping_role if record is None and ctx.event in PING_EVENTS else None
    deployment_id = (
        record.deployment_id
        if record is not None
        else ctx.github.create_deployment(ctx.tag, ctx.record_environment, release["id"])
    )
    ctx.github.add_status(deployment_id, "in_progress", "v1 pending", None, ctx.log_url)
    try:
        message = ctx.discord.create(payload_for_create(rendered, ping))
    except DiscordRefused:
        ctx.github.add_status(deployment_id, "failure", "v1 unposted", None, ctx.log_url)
        raise
    except DiscordUnclear:
        raise AnnounceError(UNKNOWN_STATE) from None
    message_id = str(message["id"])
    if not check_mentions(message, ping, first_post=True):
        ctx.discord.delete(message_id)
        ctx.github.add_status(deployment_id, "inactive", "v1 removed", None, ctx.log_url)
        raise AnnounceError(
            "The post mentioned someone it should not have, so it was deleted. "
            f"Mentions: everyone={bool(message.get('mention_everyone'))}, "
            f"users={len(message.get('mentions') or [])}, roles={len(message.get('mention_roles') or [])}."
        )
    description = f"v1 posted {message_id} sha256:{rendered.digest}"
    link_base = ctx.discord.channel_link_base()
    try:
        ctx.github.add_status(
            deployment_id, "success", description, link_base + message_id if link_base else None, ctx.log_url
        )
    except AnnounceError:
        # Read back once: the write may have landed even though no answer came.
        try:
            landed = [
                record
                for record in read_records(ctx.github, ctx.tag, ctx.record_environment, release["id"])
                if record.deployment_id == deployment_id
            ]
        except AnnounceError:
            raise AnnounceError(UNKNOWN_STATE) from None
        if landed and landed[0].state == "posted" and landed[0].message_id == message_id:
            ctx.say(f"Posted message {message_id}.")
            return
        ctx.discord.delete(message_id)
        raise AnnounceError(
            "The post went out but its record could not be written, so the post was "
            "deleted. Run the workflow again with action sync."
        ) from None
    ctx.say(f"Posted message {message_id}{' with the role ping' if ping else ''}.")


def edit(ctx: Context, release: dict, rendered: Rendered, record: Record) -> None:
    if record.digest == rendered.digest:
        ctx.say("Unchanged: the post already matches the release notes.")
        return
    message = ctx.discord.edit(record.message_id, payload_for_edit(rendered))
    if message is None:
        if ctx.event == "manual" and ctx.action == "sync":
            ctx.say("The post was deleted in Discord; posting it again.")
            post(ctx, release, rendered, record)
            return
        ctx.github.add_status(record.deployment_id, "inactive", "v1 removed", None, ctx.log_url)
        ctx.say("The post was deleted in Discord, so it stays deleted. Run a sync to post it again.")
        return
    if not check_mentions(message, None, first_post=False):
        ctx.discord.delete(record.message_id)
        ctx.github.add_status(record.deployment_id, "inactive", "v1 removed", None, ctx.log_url)
        raise AnnounceError(
            "The edited post mentioned someone it should not have, so it was deleted. "
            f"Mentions: everyone={bool(message.get('mention_everyone'))}, "
            f"users={len(message.get('mentions') or [])}."
        )
    link_base = ctx.discord.channel_link_base()
    ctx.github.add_status(
        record.deployment_id,
        "success",
        f"v1 posted {record.message_id} sha256:{rendered.digest}",
        link_base + record.message_id if link_base else None,
        ctx.log_url,
    )
    ctx.say(f"Edited message {record.message_id} to match the release notes.")


def remove(ctx: Context, record: Record) -> None:
    ctx.discord.delete(record.message_id)
    ctx.github.add_status(record.deployment_id, "inactive", "v1 removed", None, ctx.log_url)
    ctx.say(f"Removed message {record.message_id}.")


def published_recently(release: dict, now: datetime.datetime) -> bool:
    published = str(release.get("published_at") or "")
    try:
        when = datetime.datetime.fromisoformat(published.replace("Z", "+00:00"))
    except ValueError:
        return False
    return now - when < HEAL_WINDOW


def sync(ctx: Context) -> None:
    if ctx.action == "remove":
        records = read_records(ctx.github, ctx.tag, ctx.record_environment, None)
        removed_any = False
        for record in records:
            if record.state == "posted":
                remove(ctx, record)
                removed_any = True
            elif record.half_written:
                ctx.github.add_status(record.deployment_id, "inactive", "v1 removed", None, ctx.log_url)
                ctx.say("A half-written record was marked removed. Delete any stray post for this release in #announcements by hand.")
                removed_any = True
        if not removed_any:
            ctx.say("Nothing to remove: no post is recorded for this release.")
        return

    release = ctx.github.release(ctx.tag)
    live = release is not None and not release.get("draft") and not release.get("prerelease")
    if not live:
        release_id = release.get("id") if release and isinstance(release.get("id"), int) else None
        records = read_records(ctx.github, ctx.tag, ctx.record_environment, release_id)
        if any(record.half_written for record in records):
            raise AnnounceError(UNKNOWN_STATE)
        posted = [record for record in records if record.state == "posted"]
        for record in posted:
            remove(ctx, record)
        if not posted:
            ctx.say("The release is not published, and no post is recorded: nothing to do.")
        return

    if not isinstance(release.get("id"), int):
        raise AnnounceError("The release from GitHub has no id.")
    rendered = render(ctx.tag, release.get("body"))
    ctx.summary.extend(_summary_of_render(rendered))
    records = read_records(ctx.github, ctx.tag, ctx.record_environment, release["id"])
    record = records[0] if records else None
    first_post_event = ctx.event in FIRST_POST_EVENTS or (ctx.event == "manual" and ctx.action == "sync")

    if record is None or record.state == "unposted":
        if first_post_event or published_recently(release, ctx.now):
            post(ctx, release, rendered, record)
        else:
            ctx.say("No post is recorded and this event does not make one: nothing to do.")
    elif record.state == "posted":
        edit(ctx, release, rendered, record)
    elif record.state == "removed":
        if first_post_event:
            post(ctx, release, rendered, record)
        else:
            ctx.say("The post was removed, and this event does not post it again.")
    elif record.half_written:
        if ctx.event == "manual" and ctx.action == "sync":
            post(ctx, release, rendered, record)
        else:
            raise AnnounceError(UNKNOWN_STATE)


def _summary_of_render(rendered: Rendered) -> list[str]:
    lines = [f"Rendered from: {rendered.source}."]
    if rendered.removed:
        lines.append(f"Left out of the post ({len(rendered.removed)}):")
        lines.append("```")
        for item in rendered.removed:
            item = item.replace("`", "").replace("\n", " ").replace("\r", " ")
            item = re.sub(r"(?i)https://", "hxxps://", item)
            item = re.sub(r"(?i)http://", "hxxp://", item)
            lines.append(item[:SUMMARY_ITEM_CHARS])
        lines.append("```")
    return lines


def run(
    env: Mapping[str, str],
    transport: Transport = urllib_transport,
    out=sys.stdout,
    sleep: Callable[[float], None] = time.sleep,
    now: datetime.datetime | None = None,
) -> int:
    summary: list[str] = []
    try:
        tag, version, action, event, environment = check_inputs(env)
        # A secret saved from a pipe or a paste can end in a newline.
        webhook = env.get("DISCORD_WEBHOOK_URL", "").strip()
        if not webhook:
            text = f"Not configured: {environment} has no DISCORD_WEBHOOK_URL secret, so nothing was posted."
            out.write(text + "\n")
            summary.append(text)
            return 0
        discord = Discord(webhook, transport, sleep)
        discord.mask(out)
        ping_role, ignored = ping_role_for(env, environment)
        if ignored:
            text = "DISCORD_PING_ROLE_ID is not one of the allowed roles, so posts don't ping."
            out.write(text + "\n")
            summary.append(text)
        server = env.get("GITHUB_SERVER_URL", "https://github.com")
        run_id = env.get("GITHUB_RUN_ID", "")
        log_url = f"{server}/{REPOSITORY}/actions/runs/{run_id}" if run_id.isascii() and run_id.isdigit() else None
        ctx = Context(
            github=GitHub(env.get("GH_TOKEN", ""), transport, sleep),
            discord=discord,
            tag=tag,
            environment=environment,
            record_environment=environment + RECORD_SUFFIX,
            event=event,
            action=action,
            ping_role=ping_role,
            log_url=log_url,
            out=out,
            summary=summary,
            now=now or datetime.datetime.now(datetime.timezone.utc),
        )
        ctx.say(f"{tag}: {action} after {event}, in {environment}.")
        sync(ctx)
        return 0
    except AnnounceError as error:
        text = f"Failed: {error}"
        out.write(f"::error::{text}\n")
        summary.append(text)
        return 1
    except Exception as error:
        # An unexpected error's message could quote the release notes or a
        # URL holding the webhook token, so only its type is logged.
        text = f"Failed: unexpected {type(error).__name__}; no details are logged."
        out.write(f"::error::{text}\n")
        summary.append(text)
        return 1
    finally:
        _write_summary(env, summary)


def _write_summary(env: Mapping[str, str], summary: list[str]) -> None:
    path = env.get("GITHUB_STEP_SUMMARY")
    if not path or not summary:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("### Release announcement\n\n" + "\n\n".join(summary) + "\n")


if __name__ == "__main__":
    sys.exit(run(os.environ))
