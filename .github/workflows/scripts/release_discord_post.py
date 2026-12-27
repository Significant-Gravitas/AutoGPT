"""Post a platform release's highlights to #announcements in the AutoGPT Discord.

`.github/workflows/platform-release-announce.yml` posts with this on `master`
only. Each run reads the release fresh from GitHub, renders one message from
its notes' Highlights section, and posts, edits or removes that message
through the channel's webhook. Which Discord message belongs to which release
is kept in a GitHub deployment record on the release's tag.

With ANNOUNCE_MODE=check, the release's own run uses it read-only: the run
fails when the release needs a person, such as notes with no Highlights
section. A first post pings the role at most once per PING_GAP; one the cap
holds back is offered to the team, and with ANNOUNCE_MODE=anyway the same run
watches that offer and pings if the team asks. Runbook:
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
GITHUB_API = "https://api.github.com"
DISCORD_API = "https://discord.com/api/v10"

# The oldest release this job may post: the older of the two releases that
# were posted by hand when the job started. Older releases are never posted.
MIN_VERSION = (0, 12, 1)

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
# The ledger of team notices: its own task, so the post records and the
# ledger are never read as each other.
NOTICE_TASK = "discord-release-notice"
# The ledger of pings: one record per try at a ping, across every release, so
# the weekly cap can find the job's last ping. The record's description says
# whether the ping rode on the release's post or went out as its own message.
PING_TASK = "discord-release-ping"
PING_ON_POST = "Role ping on the release's post"
PING_MESSAGE = "Role ping message for this release"
BOT_LOGIN = "github-actions[bot]"
WORKFLOW_URL = f"https://github.com/{REPOSITORY}/actions/workflows/platform-release-announce.yml"

MODES = ("", "check", "anyway")
ACTIONS = ("sync", "remove")
EVENTS = ("manual", "published", "released", "edited", "deleted", "unpublished")
# Automatic runs that post a removed release again.
REPOST_EVENTS = ("published", "released")
# Automatic runs whose post may ping.
PING_EVENTS = ("published", "released", "edited")
# Automatic runs for a release that went. Given its id, they remove only that
# release's post.
GONE_EVENTS = ("deleted", "unpublished")
# An automatic run posts only a release published this recently.
FRESH_WINDOW = datetime.timedelta(hours=24)
STATUS_PAGES = 10

# A release post pings by itself only when the job's last ping is at least
# this old: about once a week, with a day of slack, so a release on the same
# weekday as last week's ping still pings.
PING_GAP = datetime.timedelta(days=6)
# No ping at all, asked for or not, within this long of the last one.
ANYWAY_GAP = datetime.timedelta(hours=24)
# How long after a capped post the team can ask for its ping.
ANYWAY_WINDOW = datetime.timedelta(hours=2)
ANYWAY_POLL = 30.0
# The reaction that asks for the ping, how many of it, and on how many reads
# in a row, so one that is added and taken back at once doesn't ping.
ANYWAY_EMOJI = "\U0001F514"
ANYWAY_MIN_REACTIONS = 1
ANYWAY_CONFIRM_READS = 2
# Failed reads of the offer in a row before the job gives up.
ANYWAY_READ_FAILURES = 20
# Reads of the post after a ping, before the job asks a person instead.
POST_RECHECK_TRIES = 3
# Pages of the ping ledger read. A longer ledger reads as capped.
LEDGER_PAGES = 10
DISCORD_EPOCH_MS = 1420070400000

# Discord's cap on a message's text.
CONTENT_LIMIT = 2000
# Room kept for the longest role ping line, so the highlights are cut at the
# same place whether or not the post pings.
PING_RESERVE = len("\n<@&" + "0" * 20 + ">")
# How much of a Highlights section is read. A post holds under CONTENT_LIMIT;
# reading more would only cost time.
SECTION_CHARS = 20000
FULL_NOTES = "Full release notes"
# The last line's link text when highlights were left out to fit.
MORE_NOTES = "More in the full release notes"
BREAKING_LINE = "**Self-hosting?** This release has a breaking change. See the notes."
# Asks Discord not to add link previews under the post.
SUPPRESS_EMBEDS = 1 << 2
# Discord's error code for a message that no longer exists.
UNKNOWN_MESSAGE = 10008
# The digest a record carries while an edit is under way. It matches no
# render, so if the edit isn't recorded, the next run edits again.
UNKNOWN_DIGEST = "0" * 64
SUMMARY_ITEM_CHARS = 200
MAX_BYTES = 2 * 1024 * 1024
HTTP_TIMEOUT = 20
RATE_LIMIT_TRIES = 3
RATE_LIMIT_BUDGET = 60.0
GITHUB_TRIES = 3

TAG_RE = re.compile(r"autogpt-platform-(?:beta-)?v([0-9]+)\.([0-9]+)\.([0-9]+)")
ID_RE = re.compile(r"[0-9]{17,20}")
RELEASE_ID_RE = re.compile(r"[0-9]{1,20}")
WEBHOOK_RE = re.compile(
    r"https://discord\.com/api/(?:v[0-9]{1,2}/)?webhooks/([0-9]{17,20})/([A-Za-z0-9_-]{20,100})"
)
STATUS_RE = re.compile(
    r"v1 (?:(posted) ([0-9]{17,20}) sha256:([0-9a-f]{64})|(removed)|(unposted)|(pending))"
)
# What a run can leave for the team notice, and the ledger's status forms.
NOTICE_KINDS = ("waiting", "unusable", "late", "lost")
LEDGER_RE = re.compile(r"v1 (?:noticed (?:waiting|unusable|late|lost|failed [0-9a-f]{8})|clear)")
PING_STATUS_RE = re.compile(r"v1 (?:(pinged) ([0-9]{17,20})|(unpinged)|(cleared))")
# The post job's output for `anyway`: the offer's message id, then the post's.
OFFER_RE = re.compile(r"([0-9]{17,20}),([0-9]{17,20})")

USER_AGENT = f"DiscordBot (https://github.com/{REPOSITORY}, 1)"
ZWSP = "​"
UNKNOWN_STATE = (
    "Post state unknown: check #announcements, delete any post for this "
    "release, then run the workflow with action sync."
)
NO_HIGHLIGHTS = (
    "This release isn't announced in Discord because its notes have no Highlights section. "
    "Not every release needs one."
)
UNUSABLE_HIGHLIGHTS = (
    "The notes' Highlights section has nothing that can be posted, so this release is not "
    "announced in Discord. The run summary lists anything left out."
)
LOST_HIGHLIGHTS = (
    "The notes have no Highlights section, so this release's Discord post shows only its "
    "headline and link. Put the section back and the post is updated."
)
LATE = (
    "This release has not been announced, and it was published over 24 hours ago. "
    "Run this workflow by hand with action sync."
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
# Group 2 is the heading's text; its trailing spaces and #s are stripped in
# heading_text, not in the pattern.
HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.*)$")
THEMATIC_BREAK_RE = re.compile(r"^[ \t]*(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$")
FENCE_RE = re.compile(r"^[ \t]*(?:```|~~~)")
# A fence's marker: a code block closes only on the same character, at least
# as many times, with nothing after it.
FENCE_MARK_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
TABLE_RULE_RE = re.compile(r"^[ \t]*\|?[ \t]*:?-{3,}")
TABLE_ROW_RE = re.compile(r"^[ \t]*\|(.*)\|[ \t]*$")
MASS_MENTION_RE = re.compile(r"(?i)@(everyone|here)\b")


class AnnounceError(Exception):
    """A failure whose message is fixed text, safe to print in a public log."""


class DiscordRefused(AnnounceError):
    """Discord clearly refused the request: nothing was posted or changed."""


class DiscordUnclear(AnnounceError):
    """No clear answer from Discord: the request may or may not have landed."""


class GuardRefused(AnnounceError):
    """The two webhooks failed the guard, so nothing is sent to the team channel."""


class TransportError(Exception):
    """A request got no HTTP response (timeout, connection error)."""


# --- Validation --------------------------------------------------------------


def parse_tag(tag: str) -> tuple[int, int, int]:
    match = TAG_RE.fullmatch(tag)
    if not match:
        raise AnnounceError("The tag is not a platform release tag.")
    return (int(match[1]), int(match[2]), int(match[3]))


def check_mode(env: Mapping[str, str]) -> str:
    mode = env.get("ANNOUNCE_MODE", "")
    if mode not in MODES:
        raise AnnounceError("Unknown mode.")
    return mode


def check_inputs(env: Mapping[str, str], mode: str = "") -> tuple[str, tuple[int, int, int], str, str, str]:
    tag = env.get("ANNOUNCE_TAG", "")
    version = parse_tag(tag)
    if version < MIN_VERSION:
        raise AnnounceError("Releases older than the job's minimum version are never posted.")
    action = env.get("ANNOUNCE_ACTION", "")
    if mode != "check" and action not in ACTIONS:
        raise AnnounceError("Unknown action.")
    event = env.get("ANNOUNCE_EVENT", "")
    if event not in EVENTS:
        raise AnnounceError("Unknown event.")
    environment = env.get("ANNOUNCE_ENVIRONMENT", "")
    if environment not in ENVIRONMENTS:
        raise AnnounceError("Unknown environment.")
    if env.get("GITHUB_REPOSITORY") != REPOSITORY:
        raise AnnounceError("This job runs only in the AutoGPT repository.")
    # Check mode runs in the release's own run, on its tag, and only reads.
    if mode != "check" and env.get("GITHUB_REF") != "refs/heads/master":
        raise AnnounceError("This job runs only on master.")
    return tag, version, action, event, environment


def release_id_input(env: Mapping[str, str]) -> int | None:
    """The id of the release the event was about, which the relay passes.
    Empty from older tags' relays and from runs started by hand."""
    value = env.get("ANNOUNCE_RELEASE_ID", "")
    if not value:
        return None
    if not RELEASE_ID_RE.fullmatch(value):
        raise AnnounceError("Unknown release id.")
    return int(value)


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
    content: str  # the whole message, without the role ping
    highlights: str  # the highlights as the message shows them; "" when there are none
    digest: str
    found: bool  # the notes have a Highlights heading, usable or not
    removed: list[str]

    @property
    def has_highlights(self) -> bool:
        return bool(self.highlights)

    @property
    def source(self) -> str:
        return "highlights" if self.highlights else "none"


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
    """A Highlights section as Discord message text: bullets and emphasis pass
    through; headings become bold lines; HTML, images, tables and code fences
    become plain text; links are kept only when allowed."""
    links = _Links()
    text = HTML_COMMENT_RE.sub("", "\n".join(lines))
    text = strip_invisible(text)
    if len(text) > SECTION_CHARS:
        text = text[:SECTION_CHARS]
        line_break = text.rfind("\n")
        if line_break > 0:
            text = text[:line_break]  # a whole line, so the cut never splits a link
    kept_lines = []
    for line in text.split("\n"):
        if FENCE_RE.match(line):
            continue
        plain = _plain_table_row(line)
        if plain is None:
            continue
        heading = HEADING_RE.match(plain)
        if heading:
            plain = f"**{heading_text(heading)}**" if heading_text(heading) else ""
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


def tidy(text: str) -> str:
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _comment_open_after(line: str, open_before: bool) -> bool:
    """Whether an HTML comment is still open at the end of `line`."""
    position, inside = 0, open_before
    while True:
        if inside:
            end = line.find("-->", position)
            if end < 0:
                return True
            inside, position = False, end + 3
        else:
            start = line.find("<!--", position)
            if start < 0:
                return False
            inside, position = True, start + 4


def hidden_lines(lines: list[str]) -> list[bool]:
    """For each line, whether it is a code fence, inside one, or inside an
    HTML comment. Such a line never starts or ends a section."""
    hidden = []
    fence = None  # the open code block's marker, such as "```" or "~~~~"
    commented = False
    for line in lines:
        mark = FENCE_MARK_RE.match(line)
        if commented:
            hidden.append(True)
            commented = _comment_open_after(line, True)
        elif fence is not None:
            hidden.append(True)
            if (
                mark
                and mark.group(1)[0] == fence[0]
                and len(mark.group(1)) >= len(fence)
                and not line[mark.end():].strip()
            ):
                fence = None
        elif mark:
            fence = mark.group(1)
            hidden.append(True)
        else:
            hidden.append(False)
            commented = _comment_open_after(line, False)
    return hidden


def heading_text(match: re.Match) -> str:
    return match.group(2).rstrip(" \t#").strip()


def headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """(line index, level, text) for each ATX heading outside code fences
    and HTML comments."""
    hidden = hidden_lines(lines)
    found = []
    for index, line in enumerate(lines):
        match = None if hidden[index] else HEADING_RE.match(line)
        if match:
            found.append((index, len(match.group(1)), heading_text(match)))
    return found


def section_after(lines: list[str], start: int, stop_level: int) -> list[str]:
    """The lines after heading `start`, up to the next heading of level
    `stop_level` or higher, or a thematic break, outside code fences and
    HTML comments."""
    hidden = hidden_lines(lines)
    # A comment the heading line leaves open hides the lines after it, so the
    # body starts with that opening and the comment is stripped with them.
    body = ["<!--"] if _comment_open_after(lines[start], False) else []
    for index in range(start + 1, len(lines)):
        line = lines[index]
        if not hidden[index]:
            match = HEADING_RE.match(line)
            if (match and len(match.group(1)) <= stop_level) or THEMATIC_BREAK_RE.match(line):
                break
        body.append(line)
    return body


def blocks_within(text: str, budget: int) -> tuple[str, bool]:
    """Whole bullets (and paragraphs) from the top that fit in `budget`
    UTF-16 units, and whether any were left out. Empty when not even the
    first one fits."""
    if utf16_len(text) <= budget:
        return text, False
    # A block is one unindented line (a bullet or a paragraph line) with the
    # indented and blank lines after it, so a bullet is never cut in half.
    blocks: list[str] = []
    for line in text.split("\n"):
        if not blocks or (line.strip() and not line.startswith((" ", "\t"))):
            blocks.append(line)
        else:
            blocks[-1] += "\n" + line
    kept: list[str] = []
    for block in blocks:
        candidate = "\n".join(kept + [block])
        if utf16_len(candidate) > budget:
            break
        kept.append(block)
    return tidy("\n".join(kept)), True


def output_is_clean(text: str, links: _Links) -> bool:
    """Every `://` and `](` left in the final text belongs to a link the
    renderer kept. Discord links any bare URL in a message, so this is checked
    on the output, not trusted from the input."""
    rest = text
    for segment in sorted(set(links.segments), key=len, reverse=True):
        rest = rest.replace(segment, "\x00")
    return "://" not in rest and "](" not in rest


def message_text(version: str, url: str, highlights: str, breaking: bool, cut: bool) -> str:
    """The post: a heading, the highlights, then a link to the full notes.
    With no highlights, the heading and the link only. Only `highlights`
    comes from the notes; the rest is the tag and fixed text."""
    heading = f"## AutoGPT Platform {version} is out"
    if not highlights:
        return f"{heading}\n[{FULL_NOTES}]({url})"
    link = f"[{MORE_NOTES if cut else FULL_NOTES}]({url})"
    tail = f"{BREAKING_LINE}\n{link}" if breaking else link
    return f"{heading}\n{highlights}\n\n{tail}"


def render(tag: str, body: str | None) -> Rendered:
    version = version_text(parse_tag(tag))
    url = RELEASE_URL + tag
    lines = (body or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    found = headings(lines)
    breaking = any(
        level in (2, 3) and "breaking" in text.lower() for _, level, text in found
    )
    highlights = ""
    cut = False
    links = _Links()

    # The highlights come from this section only. Without it there are no
    # highlights, and a release without them is never posted (see sync).
    start = next(
        (index for index, level, text in found if level == 2 and "highlights" in text.lower()),
        None,
    )
    if start is not None:
        highlights, links = convert_section(section_after(lines, start, 2))
        if highlights:
            # The rest of the message at its longest: the "more" link, and room for the ping.
            rest = utf16_len(message_text(version, url, "x", breaking, cut=True)) - 1 + PING_RESERVE
            highlights, cut = blocks_within(highlights, CONTENT_LIMIT - rest)
            if not highlights:
                links.removed.append("the whole highlights text: its first item is too long for Discord")

    if highlights and not output_is_clean(highlights, links):
        links.removed.append("the whole highlights text: a link could not be checked")
        highlights = ""

    content = message_text(version, url, highlights, breaking, cut)
    if highlights and not content_fits(content):
        links.removed.append("the whole highlights text: too long for Discord")
        highlights = ""
        content = message_text(version, url, "", breaking, False)
    digest = hashlib.sha256(
        json.dumps({"v": 2, "content": content}, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    return Rendered(
        content=content,
        highlights=highlights,
        digest=digest,
        found=start is not None,
        removed=links.removed,
    )


def highlights_problem(rendered: Rendered, fresh: bool) -> str:
    """The fixed message for a live release with no usable highlights."""
    if rendered.found:
        then = (
            "Fix it within 24 hours of publishing and it is announced automatically."
            if fresh
            else "Fix it, then run this workflow by hand with action sync."
        )
        return f"{UNUSABLE_HIGHLIGHTS} {then}"
    then = (
        "If this one has changes worth announcing, add a `## Highlights` section within 24 hours of "
        "publishing and it posts automatically."
        if fresh
        else "If this one has changes worth announcing, add one, then run this workflow by hand with action sync."
    )
    return f"{NO_HIGHLIGHTS} {then}"


def content_fits(content: str) -> bool:
    """Whether the post, with the longest ping line, is inside Discord's cap.
    Counted in UTF-16 units, the larger of the ways Discord might count."""
    return utf16_len(content) + PING_RESERVE <= CONTENT_LIMIT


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

    def deployments(self, tag: str, environment: str, task: str = TASK) -> list[dict]:
        query = urllib.parse.urlencode(
            {"ref": tag, "task": task, "environment": environment, "per_page": 100}
        )
        response = self._call("GET", f"/repos/{REPOSITORY}/deployments?{query}")
        data = response.json()
        if response.status != 200 or not isinstance(data, list):
            raise AnnounceError("Could not read the post records from GitHub.")
        return [item for item in data if isinstance(item, dict)]

    def deployment_page(self, environment: str, task: str, page: int, tag: str | None = None) -> tuple[list[dict], bool]:
        """One page of the environment's records for a task, on every tag or
        on one, and whether GitHub filled it: "full" counts what came back,
        before any filter, so records that don't count can't hide one that does."""
        params = {"task": task, "environment": environment, "per_page": 100, "page": int(page)}
        if tag is not None:
            params = {"ref": tag, **params}
        query = urllib.parse.urlencode(params)
        response = self._call("GET", f"/repos/{REPOSITORY}/deployments?{query}")
        data = response.json()
        if response.status != 200 or not isinstance(data, list):
            raise AnnounceError("Could not read the ping records from GitHub.")
        return [item for item in data if isinstance(item, dict)], len(data) >= 100

    def statuses(self, deployment_id: int, page: int = 1) -> list[dict]:
        response = self._call(
            "GET",
            f"/repos/{REPOSITORY}/deployments/{int(deployment_id)}/statuses?per_page=100&page={int(page)}",
        )
        data = response.json()
        if response.status != 200 or not isinstance(data, list):
            raise AnnounceError("Could not read a post record's statuses from GitHub.")
        return [item for item in data if isinstance(item, dict)]

    def create_deployment(self, tag: str, environment: str, release_id: int, task: str = TASK,
                          description: str = "Discord post for this release", noun: str = "post record") -> int:
        # Not retried: a retry after a lost answer could leave a second record.
        response = self._call(
            "POST",
            f"/repos/{REPOSITORY}/deployments",
            {
                "ref": tag,
                "task": task,
                "environment": environment,
                "payload": {"release_id": release_id},
                "auto_merge": False,
                "required_contexts": [],
                "transient_environment": False,
                "production_environment": False,
                "description": description,
            },
            retry=False,
        )
        data = response.json()
        if response.status != 201 or not isinstance(data, dict) or not isinstance(data.get("id"), int):
            raise AnnounceError(f"Could not create the {noun} on GitHub.")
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


class _Webhook:
    """A channel webhook: the URL's checks, its masking and its HTTP calls."""

    secret_name = "DISCORD_WEBHOOK_URL"

    def __init__(self, webhook_url: str, transport: Transport, sleep: Callable[[float], None]):
        match = WEBHOOK_RE.fullmatch(webhook_url)
        if not match:
            raise AnnounceError(f"{self.secret_name} is not a Discord webhook URL.")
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

    def channel_id(self) -> str | None:
        """The channel the webhook posts to, read from the webhook. Never fails."""
        try:
            response = self._call("GET", "")
        except AnnounceError:
            return None
        data = response.json()
        if response.status != 200 or not isinstance(data, dict):
            return None
        channel = str(data.get("channel_id") or "")
        return channel if ID_RE.fullmatch(channel) else None

    def where(self) -> tuple[str, str] | None:
        """The server and channel the webhook posts to. Never fails."""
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
        return guild, channel


class NoticeWebhook(_Webhook):
    """The team channel's webhook. It sends, and reads back the offer it sent;
    it never edits or deletes."""

    secret_name = "DISCORD_NOTICE_WEBHOOK_URL"

    def send(self, text: str) -> str | None:
        """Sends one line; returns its message id, or None if the answer had none."""
        response = self._call("POST", "?wait=true", {"content": text, "allowed_mentions": {"parse": []}})
        if response.status == 200:
            data = response.json()
            message_id = str(data.get("id", "")) if isinstance(data, dict) else ""
            return message_id if ID_RE.fullmatch(message_id) else None
        if 400 <= response.status < 500:
            raise DiscordRefused("Discord refused the team notice.")
        raise DiscordUnclear("Discord's answer to the team notice was not understood.")

    def read(self, message_id: str) -> Response:
        """One read of a message this webhook sent: the offer and its reactions."""
        return self._call("GET", f"/messages/{message_id}")


class Discord(_Webhook):
    """The #announcements webhook."""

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

    def exists(self, message_id: str) -> bool:
        """Whether the post is still in the channel. This only reads, so
        Discord never marks the post as edited."""
        response = self._call("GET", f"/messages/{message_id}")
        if response.status == 200:
            return True
        data = response.json()
        if response.status == 404 and isinstance(data, dict) and data.get("code") == UNKNOWN_MESSAGE:
            return False
        if 400 <= response.status < 500:
            raise DiscordRefused("Discord refused to read the post.")
        raise DiscordUnclear("Discord's answer to reading the post was not understood.")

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
    # Any status in the record's history says posted or removed, so a post
    # for this release may have reached the channel at some point.
    reached: bool = False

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
        newer = None  # the state of the status read just before, one step newer
        for page in range(1, STATUS_PAGES + 1):
            statuses = github.statuses(deployment["id"], page)
            for status in statuses:  # newest first
                if (status.get("creator") or {}).get("login") != BOT_LOGIN:
                    continue
                match = STATUS_RE.fullmatch(str(status.get("description") or ""))
                if not match:
                    continue
                state = "posted" if match.group(1) else next(group for group in match.groups()[3:] if group)
                if newer is None:
                    record = Record(deployment["id"], state, match.group(2), match.group(3))
                # A pending followed by another pending is a try whose answer
                # was lost, so its post may have gone out.
                if state in ("posted", "removed") or (state == "pending" and newer == "pending"):
                    record.reached = True
                newer = state
            if len(statuses) < 100:
                break
        else:
            # A history longer than this reads is taken as having reached
            # the channel.
            record.reached = True
        records.append(record)
    return records


# --- Ping records ------------------------------------------------------------


@dataclasses.dataclass
class PingRecord:
    deployment_id: int
    tag: str
    release_id: int | None
    created_at: datetime.datetime  # set by GitHub just before the ping's Discord call
    state: str  # pinged, unpinged, cleared (handled by a person, no id), or unknown (no known status)
    message_id: str | None = None
    on_post: bool = False  # the ping rode on the release's post, so it goes when the post goes

    @property
    def counts(self) -> bool:
        """A ping may have gone out: anything but a clear refusal."""
        return self.state != "unpinged"


def _created_at(deployment: dict) -> datetime.datetime | None:
    try:
        when = datetime.datetime.fromisoformat(str(deployment.get("created_at") or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo is not None else None


def _ping_record(github: GitHub, deployment: dict) -> PingRecord | None:
    """A ping record the workflow wrote, with its newest status in a known
    form (a person's mark never hides an older message id), read over bounded
    pages; or None for anything else."""
    tag, created = deployment.get("ref"), _created_at(deployment)
    if (
        (deployment.get("creator") or {}).get("login") != BOT_LOGIN
        or deployment.get("task") != PING_TASK
        or not isinstance(deployment.get("id"), int)
        or not isinstance(tag, str)
        or not TAG_RE.fullmatch(tag)
        or created is None
    ):
        return None
    record = PingRecord(deployment["id"], tag, _release_id(deployment), created, "unknown",
                        on_post=deployment.get("description") == PING_ON_POST)
    for page in range(1, STATUS_PAGES + 1):
        statuses = github.statuses(deployment["id"], page)
        for status in statuses:  # newest first
            if (status.get("creator") or {}).get("login") != BOT_LOGIN:
                continue
            match = PING_STATUS_RE.fullmatch(str(status.get("description") or ""))
            if not match:
                continue
            if match.group(1):
                record.state, record.message_id = "pinged", match.group(2)
                return record
            if match.group(4):
                # A person's mark never hides a message id written before it, by a run that was still
                # sending when the remove read the record: look on for one.
                record.state = "cleared"
            elif record.state != "cleared":
                record.state = "unpinged"
                return record
        if len(statuses) < 100:
            break
    return record  # cleared, or no status in a known form: it counts


def recent_pings(github: GitHub, environment: str, now: datetime.datetime,
                 within: datetime.timedelta) -> list[PingRecord] | None:
    """The ping records made within `within` before now, on any tag, newest
    first. Every page is read, whatever order GitHub lists them in, up to
    LEDGER_PAGES; a longer ledger returns None, which callers read as capped.
    Raises AnnounceError when the ledger can't be read."""
    found = []
    for page in range(1, LEDGER_PAGES + 1):
        deployments, full = github.deployment_page(environment, PING_TASK, page)
        for deployment in deployments:
            created = _created_at(deployment)
            if created is None or now - created >= within:
                continue
            record = _ping_record(github, deployment)
            if record is not None:
                found.append(record)
        if not full:
            found.sort(key=lambda record: (record.created_at, record.deployment_id), reverse=True)
            return found
    return None


def newest_counting(records: list[PingRecord]) -> PingRecord | None:
    return next((record for record in records if record.counts), None)


def release_pings(github: GitHub, tag: str, environment: str,
                  release_id: int | None) -> tuple[list[PingRecord], bool]:
    """This release's ping records (without an id, every one on the tag), and
    whether the listing was read to its end, up to LEDGER_PAGES pages."""
    records = []
    for page in range(1, LEDGER_PAGES + 1):
        deployments, full = github.deployment_page(environment, PING_TASK, page, tag=tag)
        for deployment in deployments:
            if deployment.get("ref") != tag or (release_id is not None and _release_id(deployment) != release_id):
                continue
            record = _ping_record(github, deployment)
            if record is not None:
                records.append(record)
        if not full:
            return records, True
    return records, False


def pinged_first(ctx: "Context", ping_id: int, within: datetime.timedelta,
                 now: datetime.datetime) -> tuple[PingRecord | None, bool]:
    """After this run's ping record is made: whether another run's counting
    record, made earlier (a lower id), appeared within `within` in the
    meantime. Two runs that both passed the cap then each see the other, and
    only the older goes on. Returns that record, and whether the ledger could
    be read at all; an unreadable one counts as no."""
    try:
        recent = recent_pings(ctx.github, ctx.record_environment, now, within)
    except AnnounceError:
        return None, False
    if recent is None:
        return None, False
    earlier = [record for record in recent if record.counts and record.deployment_id < ping_id]
    return (earlier[0] if earlier else None), True


def _withdraw_ping_record(ctx: "Context", ping_id: int) -> None:
    """A ping record whose ping will not go out: it stops counting."""
    try:
        write_ping_status(ctx, ping_id, "v1 unpinged")
    except AnnounceError:
        pass  # no status: it counts, which only holds pings back


def snowflake_time(message_id: str) -> datetime.datetime:
    """When Discord created a message, from its id."""
    millis = (int(message_id) >> 22) + DISCORD_EPOCH_MS
    return datetime.datetime.fromtimestamp(millis / 1000, datetime.timezone.utc)


def write_ping_status(ctx: "Context", deployment_id: int, description: str) -> None:
    """Ping-record statuses are written like the notice ledger's: inactive,
    never auto-inactivated, and with no link, so nothing GitHub does by itself
    changes them."""
    ctx.github.add_status(deployment_id, "inactive", description, None, ctx.log_url)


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
    # For the team notice: what the post work ended as ("clean", one of
    # NOTICE_KINDS, or "quiet"), its fixed failure message, and the release.
    outcome: str = "clean"
    failure: str | None = None
    release: dict | None = None
    # The release the event was about, from the relay; None without one.
    release_id: int | None = None
    # A first post the weekly cap held back: its message id, for the offer to
    # ping anyway, why it didn't ping, and the job's last ping, if known.
    offer_post: str | None = None
    # cap; long: more ping records than the job reads; unrecorded: the ping record couldn't be made
    offer_reason: str = "cap"
    last_ping: PingRecord | None = None

    def say(self, text: str) -> None:
        """Fixed text and validated values only: never anything from the notes."""
        self.out.write(text + "\n")
        self.summary.append(text)


def check_mentions(message: dict, allowed_role: str | None) -> bool:
    """The message Discord returned mentions nobody, or only the role this
    call was allowed to ping."""
    if message.get("mention_everyone"):
        return False
    if message.get("mentions"):
        return False
    roles = [str(role) for role in message.get("mention_roles") or []]
    return roles == ([allowed_role] if allowed_role else [])


def payload_for_create(rendered: Rendered, ping_role: str | None) -> dict:
    content = rendered.content
    allowed = {"parse": []}
    if ping_role:
        content += f"\n<@&{ping_role}>"
        allowed = {"parse": [], "roles": [ping_role]}
    return {"content": content, "allowed_mentions": allowed, "flags": SUPPRESS_EMBEDS}


def payload_for_edit(rendered: Rendered) -> dict:
    # An edit sends the whole message again, never the ping, and carries its
    # own allowed_mentions: without it Discord rebuilds mentions from its
    # defaults. `embeds: []` leaves no card on the message.
    return {
        "content": rendered.content,
        "embeds": [],
        "allowed_mentions": {"parse": []},
        "flags": SUPPRESS_EMBEDS,
    }


def may_ping(ctx: Context, release: dict, record: Record | None) -> bool:
    """At most one ping per release: an automatic run, a release published
    under 24 hours ago, and no earlier try that could have reached the
    channel (no record, or only clear refusals so far)."""
    if ctx.event not in PING_EVENTS or not published_recently(release, ctx.now):
        return False
    return record is None or (record.state == "unposted" and not record.reached)


def post(ctx: Context, release: dict, rendered: Rendered, record: Record | None) -> None:
    """A first post, or a post again. The record is written before Discord is
    called, so a post can never exist without one.

    A post that may ping reads the ping ledger first. Within PING_GAP of the
    job's last ping it goes out without the ping, and the team is offered the
    ping. A ping is recorded just before the Discord call that carries it, so
    every doubt lands on "a ping went out" and the cap holds."""
    if not rendered.has_highlights:
        raise AnnounceError("Refused to post a release with no highlights.")
    ping = ctx.ping_role if may_ping(ctx, release, record) else None
    capped = False
    if ping:
        # Read before anything is written: a ledger that can't be read fails the run here.
        recent = recent_pings(ctx.github, ctx.record_environment, ctx.now, PING_GAP)
        last = newest_counting(recent) if recent is not None else None
        if recent is None or last is not None:
            ping, capped, ctx.last_ping = None, True, last
            ctx.offer_reason = "cap" if recent is not None else "long"
    deployment_id = (
        record.deployment_id
        if record is not None
        else ctx.github.create_deployment(ctx.tag, ctx.record_environment, release["id"])
    )
    ctx.github.add_status(deployment_id, "in_progress", "v1 pending", None, ctx.log_url)
    ping_id = None
    if ping:
        try:
            ping_id = ctx.github.create_deployment(
                ctx.tag, ctx.record_environment, release["id"], task=PING_TASK, description=PING_ON_POST,
                noun="ping record",
            )
        except AnnounceError:
            ping, capped, ctx.offer_reason = None, True, "unrecorded"
    if ping_id is not None:
        first, readable = pinged_first(ctx, ping_id, PING_GAP, ctx.now)
        if first is not None or not readable:
            ping, capped = None, True
            ctx.last_ping, ctx.offer_reason = first, ("cap" if readable else "unrecorded")
            _withdraw_ping_record(ctx, ping_id)
            ping_id = None
    try:
        message = ctx.discord.create(payload_for_create(rendered, ping))
    except DiscordRefused:
        if ping_id is not None:
            _withdraw_ping_record(ctx, ping_id)  # no ping went out, whatever happens to the post's status
        ctx.github.add_status(deployment_id, "failure", "v1 unposted", None, ctx.log_url)
        raise
    except DiscordUnclear:
        raise AnnounceError(UNKNOWN_STATE) from None
    message_id = str(message["id"])
    if not check_mentions(message, ping):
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
            ctx.say(f"Posted message {message_id}{' with the role ping' if ping else ''}.")
            _after_post(ctx, message_id, ping_id, capped)
            return
        ctx.discord.delete(message_id)
        raise AnnounceError(
            "The post went out but its record could not be written, so the post was "
            "deleted. Run the workflow again with action sync."
        ) from None
    ctx.say(f"Posted message {message_id}{' with the role ping' if ping else ''}.")
    _after_post(ctx, message_id, ping_id, capped)


def _after_post(ctx: Context, message_id: str, ping_id: int | None, capped: bool) -> None:
    """Records the ping, or readies the offer for a post the cap held back."""
    if ping_id is not None:
        try:
            write_ping_status(ctx, ping_id, f"v1 pinged {message_id}")
        except AnnounceError:
            ctx.say("The ping went out, but its record's status could not be written. The record still counts as a ping.")
    if not capped:
        return
    floor_hours = int(ANYWAY_GAP.total_seconds() // 3600)
    if ctx.offer_reason == "long":
        ctx.say("Posted without the ping: the ping records are more than the job reads, so it can't tell when the "
                "last ping was. No offer to ping anyway.")
    elif ctx.last_ping is not None and ctx.now - ctx.last_ping.created_at < ANYWAY_GAP:
        ctx.say(f"Posted without the ping, and no offer to ping anyway: the role was pinged under {floor_hours} hours ago.")
    else:
        ctx.offer_post = message_id
        ctx.say(f"Posted without the ping: the role was pinged in the last {PING_GAP.days} days."
                if ctx.offer_reason == "cap" else "Posted without the ping: the ping could not be recorded.")


def deleted_in_discord(ctx: Context, release: dict, rendered: Rendered, record: Record) -> None:
    """The post is gone from Discord. A manual sync posts it again, without
    the ping; any other run records it removed."""
    manual = ctx.event == "manual" and ctx.action == "sync"
    if manual and rendered.has_highlights:
        ctx.say("The post was deleted in Discord; posting it again.")
        post(ctx, release, rendered, record)
        return
    ctx.github.add_status(record.deployment_id, "inactive", "v1 removed", None, ctx.log_url)
    if manual:
        raise AnnounceError(
            "The post was deleted in Discord. "
            + highlights_problem(rendered, published_recently(release, ctx.now))
        )
    ctx.say("The post was deleted in Discord, so it stays deleted. Run a sync to post it again.")


def edit(ctx: Context, release: dict, rendered: Rendered, record: Record) -> None:
    if record.digest == rendered.digest:
        # A manual sync also checks the post is still there, so one deleted in
        # Discord comes back. Automatic runs make no call here.
        if ctx.event == "manual" and ctx.action == "sync" and not ctx.discord.exists(record.message_id):
            deleted_in_discord(ctx, release, rendered, record)
            return
        ctx.say("Unchanged: the post already matches the release notes.")
        if not rendered.has_highlights:
            ctx.outcome = "lost"  # still cut to its headline; the ledger stops repeats
        return
    link_base = ctx.discord.channel_link_base()
    link = link_base + record.message_id if link_base else None
    # Recorded before Discord changes: if the status after the edit can't be
    # written, the record must not keep the old digest, or notes changed back
    # to it would read as unchanged while the post shows the edit.
    ctx.github.add_status(
        record.deployment_id, "in_progress", f"v1 posted {record.message_id} sha256:{UNKNOWN_DIGEST}",
        link, ctx.log_url,
    )
    message = ctx.discord.edit(record.message_id, payload_for_edit(rendered))
    if message is None:
        deleted_in_discord(ctx, release, rendered, record)
        return
    if not check_mentions(message, None):
        ctx.discord.delete(record.message_id)
        ctx.github.add_status(record.deployment_id, "inactive", "v1 removed", None, ctx.log_url)
        raise AnnounceError(
            "The edited post mentioned someone it should not have, so it was deleted. "
            f"Mentions: everyone={bool(message.get('mention_everyone'))}, "
            f"users={len(message.get('mentions') or [])}, roles={len(message.get('mention_roles') or [])}."
        )
    ctx.github.add_status(
        record.deployment_id,
        "success",
        f"v1 posted {record.message_id} sha256:{rendered.digest}",
        link,
        ctx.log_url,
    )
    if not rendered.has_highlights:
        ctx.outcome = "lost"
        ctx.say(f"Edited message {record.message_id} down to its headline: the notes have no usable highlights.")
    else:
        ctx.say(f"Edited message {record.message_id} to match the release notes.")


def remove(ctx: Context, record: Record) -> None:
    ctx.discord.delete(record.message_id)
    ctx.github.add_status(record.deployment_id, "inactive", "v1 removed", None, ctx.log_url)
    ctx.say(f"Removed message {record.message_id}.")


def remove_pings(ctx: Context, release_id: int | None, post_ids: set[str]) -> None:
    """After the release's posts are gone: deletes its "ping anyway" messages.
    It runs last, so a ping record never stops a post's removal; but when a
    ping message may be left behind, the run fails and says how to finish."""
    left = []
    try:
        pings, complete = release_pings(ctx.github, ctx.tag, ctx.record_environment, release_id)
        if not complete:
            left.append("its ping records are more than the job reads")
    except AnnounceError:
        pings, left = [], ["its ping records could not be read"]
    for ping in pings:
        if ping.state == "pinged" and ping.message_id and ping.message_id not in post_ids:
            try:
                ctx.discord.delete(ping.message_id)  # a 404 is fine
                ctx.say(f"Removed ping message {ping.message_id}.")
            except AnnounceError:
                left.append(f"ping message {ping.message_id} could not be removed: delete it in #announcements "
                            "by hand, or run a remove again")
        elif ping.state == "unknown" and not ping.on_post:
            if ctx.event == "manual":
                # A person asked for this removal: say what to check, and mark the record handled. It still
                # counts for the weekly cap; it just stops asking.
                try:
                    write_ping_status(ctx, ping.deployment_id, "v1 cleared")
                    ctx.say("A ping for this release may have gone out without a record of its message: check "
                            "#announcements and delete any leftover ping message by hand. Its record is now "
                            "marked handled.")
                except AnnounceError:
                    left.append("a ping record without a message id could not be marked handled")
            else:
                left.append("a ping message may have gone out without a record of its id: check #announcements "
                            "and delete any leftover by hand. A later manual remove marks its record handled. If a "
                            "newer release uses this tag, leave it unmarked: it counts for the weekly cap either way")
    if left:
        raise AnnounceError(
            "The post was removed, but not every ping message for it: " + "; ".join(left) + ". "
            "A manual remove acts on everything recorded on the tag, including the post of a newer release on "
            "the same tag."
        )


def take_down(ctx: Context, release_id: int | None) -> None:
    """Removes the post recorded for one release, or, without an id, every
    post recorded on the tag, and then its ping messages."""
    records = read_records(ctx.github, ctx.tag, ctx.record_environment, release_id)
    if any(record.half_written for record in records):
        raise AnnounceError(UNKNOWN_STATE)
    posted = [record for record in records if record.state == "posted"]
    for record in posted:
        remove(ctx, record)
    if not posted:
        ctx.say("The release is not published, and no post is recorded: nothing to do.")
    remove_pings(ctx, release_id, {record.message_id for record in records if record.message_id})


def published_recently(release: dict, now: datetime.datetime) -> bool:
    published = str(release.get("published_at") or "")
    try:
        when = datetime.datetime.fromisoformat(published.replace("Z", "+00:00"))
    except ValueError:
        return False
    return now - when < FRESH_WINDOW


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
        remove_pings(ctx, None, {record.message_id for record in records if record.message_id})
        return

    if ctx.event in GONE_EVENTS and ctx.release_id is not None:
        # The release the event named is gone. Its post is found by that id,
        # never by what is at the tag now: a release published again on the
        # same tag is posted by its own events.
        take_down(ctx, ctx.release_id)
        return

    release = ctx.github.release(ctx.tag)
    ctx.release = release
    live = release is not None and not release.get("draft") and not release.get("prerelease")
    if not live:
        take_down(ctx, release.get("id") if release and isinstance(release.get("id"), int) else None)
        return

    if not isinstance(release.get("id"), int):
        raise AnnounceError("The release from GitHub has no id.")
    rendered = render(ctx.tag, release.get("body"))
    ctx.summary.extend(_summary_of_render(rendered))
    records = read_records(ctx.github, ctx.tag, ctx.record_environment, release["id"])
    record = records[0] if records else None
    manual = ctx.event == "manual"
    fresh = published_recently(release, ctx.now)
    has_highlights = rendered.has_highlights

    if record is not None and record.state == "posted":
        edit(ctx, release, rendered, record)
        return
    if record is not None and record.half_written:
        if not manual:
            raise AnnounceError(UNKNOWN_STATE)
        if not has_highlights:
            raise AnnounceError(highlights_problem(rendered, fresh))
        post(ctx, release, rendered, record)
        return

    # No record, or one that says unposted or removed.
    if manual:
        if not has_highlights:
            raise AnnounceError(highlights_problem(rendered, fresh))
        post(ctx, release, rendered, record)
        return
    if record is not None and record.state == "removed" and ctx.event not in REPOST_EVENTS:
        ctx.say("The post was removed, and this event does not post it again.")
        return
    never_announced = record is None or (record.state == "unposted" and not record.reached)
    if not has_highlights:
        if fresh:
            ctx.say("Waiting for a Highlights section in the notes: nothing was posted.")
            if never_announced:
                ctx.outcome = "unusable" if rendered.found else "waiting"
        else:
            ctx.say("Not posted: the notes have no Highlights section, and the release was published over 24 hours ago.")
            if never_announced:
                ctx.outcome = "quiet"  # the team was told while it was fresh
        return
    if not fresh:
        ctx.say("Not posted: the release was published over 24 hours ago, so it takes a manual sync.")
        if never_announced:
            ctx.outcome = "late"
        return
    post(ctx, release, rendered, record)


def check_release(github: GitHub, tag: str, record_environment: str, now: datetime.datetime,
                  say: Callable[[str], None], summary: list[str]) -> None:
    """Check mode. Raises AnnounceError, with a fixed message, when the
    release needs a person. Sends GET requests to GitHub only."""
    release = github.release(tag)
    if release is None or release.get("draft") or release.get("prerelease"):
        say("The release is not published: nothing to check.")
        return
    if not isinstance(release.get("id"), int):
        raise AnnounceError("The release from GitHub has no id.")
    rendered = render(tag, release.get("body"))
    summary.extend(_summary_of_render(rendered))
    fresh = published_recently(release, now)
    if not rendered.has_highlights:
        records = read_records(github, tag, record_environment, release["id"])
        if records and records[0].state == "posted":
            raise AnnounceError(LOST_HIGHLIGHTS)
        raise AnnounceError(highlights_problem(rendered, fresh))
    if fresh:
        say("The notes have a Highlights section.")
        return
    records = read_records(github, tag, record_environment, release["id"])
    record = records[0] if records else None
    if record is not None and record.state in ("posted", "removed"):
        say("The notes have a Highlights section, and the release was announced.")
        return
    if record is not None and record.half_written:
        raise AnnounceError(UNKNOWN_STATE)
    raise AnnounceError(LATE)


# --- Team notices ------------------------------------------------------------


def deadline_of(release: dict | None) -> int | None:
    """When the 24 hours for an automatic post end, as a Unix time."""
    published = str((release or {}).get("published_at") or "")
    try:
        when = datetime.datetime.fromisoformat(published.replace("Z", "+00:00"))
    except ValueError:
        return None
    return int((when + FRESH_WINDOW).timestamp())


def notice_text(ctx: Context, kind: str) -> str:
    """One team notice: fixed text, the validated tag, links the script
    builds and one number. Nothing from the release notes, its title or its
    author."""
    name = f"AutoGPT Platform {version_text(parse_tag(ctx.tag))}"
    notes = f"Notes: <{RELEASE_URL}{ctx.tag}>"
    run_link = f"<{ctx.log_url}>" if ctx.log_url else ""
    deadline = deadline_of(ctx.release)
    before = f"before <t:{deadline}:f>" if deadline else "within 24 hours of publishing"
    if kind == "waiting":
        return (
            f"**{name} isn't announced in Discord: its notes have no Highlights section.** Not every release "
            f"needs one. If this one has changes worth announcing, add a `## Highlights` section {before} and "
            f"it posts automatically. {notes}"
        )
    if kind == "unusable":
        left_out = f" What was left out: {run_link}" if run_link else ""
        return (
            f"**{name} is not announced in Discord yet.** Its Highlights section has nothing that can be "
            f"posted. Fix it {before} and it is announced automatically.{left_out} {notes}"
        )
    if kind == "late":
        target = "production" if ctx.environment == "discord-announcements" else "test"
        return (
            f"**{name} has highlights but is not announced.** It was published over 24 hours ago, so it "
            f"takes a manual run, with no ping: <{WORKFLOW_URL}> (tag, target {target}, action sync)."
        )
    if kind == "lost":
        return (
            f"**The #announcements post for {name} now shows only its headline.** Its notes no longer have "
            f"a Highlights section. Put it back and the post is updated. {notes}"
        )
    return f"**The Discord post for {name} needs a person.** {ctx.failure} {run_link}".rstrip()


def read_ledger(github: GitHub, tag: str, environment: str, release_id: int) -> tuple[int | None, str | None]:
    """This release's notice ledger: its deployment id, and its newest state
    such as "v1 noticed waiting" or "v1 clear". Read like a post record."""
    counting = [
        deployment
        for deployment in github.deployments(tag, environment, NOTICE_TASK)
        if (deployment.get("creator") or {}).get("login") == BOT_LOGIN
        and deployment.get("ref") == tag
        and deployment.get("task") == NOTICE_TASK
        and isinstance(deployment.get("id"), int)
        and _release_id(deployment) == release_id
    ]
    if not counting:
        return None, None
    counting.sort(key=lambda deployment: (str(deployment.get("created_at", "")), deployment["id"]))
    ledger_id = counting[0]["id"]
    for status in github.statuses(ledger_id):  # newest first
        if (status.get("creator") or {}).get("login") != BOT_LOGIN:
            continue
        description = str(status.get("description") or "")
        if LEDGER_RE.fullmatch(description):
            return ledger_id, description
    return ledger_id, None


def _clear_ledger(ctx: Context, release_id: int) -> None:
    try:
        ledger_id, newest = read_ledger(ctx.github, ctx.tag, ctx.record_environment, release_id)
        if ledger_id is not None and newest and newest.startswith("v1 noticed"):
            ctx.github.add_status(ledger_id, "inactive", "v1 clear", None, ctx.log_url)
    except AnnounceError:
        ctx.say("The team notice ledger could not be updated.")


def notify(ctx: Context, notice_url: str, transport: Transport, sleep: Callable[[float], None]) -> int:
    """Runs after the post work, which it can't change: sends at most one
    team notice and keeps the ledger. Returns the exit code it adds."""
    if ctx.failure is not None:
        state = "failed " + hashlib.sha256(ctx.failure.encode()).hexdigest()[:8]
        kind = "failed"
    elif ctx.outcome in NOTICE_KINDS:
        state = kind = ctx.outcome
    elif ctx.outcome == "clean":
        state = kind = None
    else:
        return 0  # quiet: the team was told while the release was fresh
    release_id = (ctx.release or {}).get("id")
    # Without a release read from GitHub, as when a gone release's run takes
    # its post down by id, the ledger is the event's release's.
    release_id = release_id if isinstance(release_id, int) else ctx.release_id
    if kind is None or ctx.event == "manual":
        # Manual runs never send. A clean run, manual or automatic, clears.
        if kind is None and release_id is not None:
            _clear_ledger(ctx, release_id)
        return 0

    ledger_id, newest, ledger_read = None, None, True
    if release_id is not None:
        try:
            ledger_id, newest = read_ledger(ctx.github, ctx.tag, ctx.record_environment, release_id)
        except AnnounceError:
            ledger_read = False  # send anyway
    if newest == f"v1 noticed {state}":
        ctx.say("The team was already told about this release.")
        return 0

    try:
        notifier = NoticeWebhook(notice_url, transport, sleep)
        post_channel, notice_channel = ctx.discord.channel_id(), notifier.channel_id()
        if (
            post_channel is None
            or notice_channel is None
            or notifier.webhook_id == ctx.discord.webhook_id
            or notice_channel == post_channel
        ):
            raise AnnounceError(
                "Its webhook could not be read, or it posts to the release post's channel."
            )
        notifier.send(notice_text(ctx, kind))
    except AnnounceError as error:
        return _failed(ctx.out, ctx.summary, f"The team notice could not be sent. {error}")

    if release_id is None:
        ctx.say("Sent the team notice.")
        return 0
    if not ledger_read:
        return _failed(ctx.out, ctx.summary, "Sent the team notice, but its ledger could not be read, so the next run may send it again.")
    try:
        if ledger_id is None:
            ledger_id = ctx.github.create_deployment(
                ctx.tag, ctx.record_environment, release_id, task=NOTICE_TASK,
                description="Team notices for this release",
            )
        ctx.github.add_status(ledger_id, "inactive", f"v1 noticed {state}", None, ctx.log_url)
    except AnnounceError:
        return _failed(ctx.out, ctx.summary, "Sent the team notice, but it could not be recorded, so the next run may send it again.")
    ctx.say("Sent the team notice.")
    return 0


# --- The offer to ping anyway ------------------------------------------------


def guard_offer(discord: Discord, notifier: NoticeWebhook) -> tuple[str, str]:
    """An offer can ping the public server, so its channel is a boundary: the
    two webhooks must be readable, different, in different channels and in
    different servers. Returns the post webhook's server and channel; raises
    GuardRefused otherwise."""
    post_place, notice_place = discord.where(), notifier.where()
    if (
        post_place is None
        or notice_place is None
        or notifier.webhook_id == discord.webhook_id
        or notice_place[1] == post_place[1]
        or notice_place[0] == post_place[0]
    ):
        raise GuardRefused(
            "Its webhook could not be read, or it posts to the release post's channel or server."
        )
    return post_place


def offer_text(ctx: Context, post_link: str) -> str:
    """The offer: fixed text, the validated tag, times and links the script
    builds. The deadline shown is from the run's start, a little before the
    window really closes."""
    name = f"AutoGPT Platform {version_text(parse_tag(ctx.tag))}"
    deadline = int((ctx.now + ANYWAY_WINDOW).timestamp())
    last = ctx.last_ping
    if ctx.offer_reason == "unrecorded" or last is None:
        why = "The job couldn't record a ping, so it didn't send one."
    elif last.state == "pinged":
        why = f"Release posts ping at most once a week, and the last ping went out <t:{int(last.created_at.timestamp())}:R>."
    else:
        # A record with no status: the job doesn't know that a ping went out.
        why = f"Release posts ping at most once a week, and a ping may have gone out <t:{int(last.created_at.timestamp())}:R>."
    how_many = "" if ANYWAY_MIN_REACTIONS == 1 else f" ({ANYWAY_MIN_REACTIONS} reactions are needed)"
    return (
        f"**{name} was announced without the Alert ping.** {why} To ping Alert for this release anyway, "
        f"react to this message with {ANYWAY_EMOJI} before <t:{deadline}:t>{how_many}. Post: <{post_link}>"
    )


class OfferWebhook(NoticeWebhook):
    """The webhook of a channel made for offers, when there is one."""

    secret_name = "DISCORD_OFFER_WEBHOOK_URL"


def offer_client(env: Mapping[str, str], transport: Transport, sleep: Callable[[float], None]) -> NoticeWebhook | None:
    """Offers, and every line about one, go through DISCORD_OFFER_WEBHOOK_URL;
    None without it, which keeps offers off. Nothing falls back to the notice
    webhook: a reaction that pings the public server is turned on by its own
    secret. Raises AnnounceError for a secret that isn't a webhook URL."""
    offer = env.get("DISCORD_OFFER_WEBHOOK_URL", "").strip()
    return OfferWebhook(offer, transport, sleep) if offer else None


def make_offer(ctx: Context, env: Mapping[str, str], transport: Transport, sleep: Callable[[float], None]) -> int:
    """After a capped first post, as the post job's last Discord call: one
    line in the offer channel offering the ping, and the job output that hands
    it to `anyway`. Returns the exit code it adds. The script never prints the
    offer's id or puts it in a record; the `anyway` step's environment, which
    the job log lists, does show it, and that is harmless: reading the offer
    takes the webhook's token."""
    try:
        notifier = offer_client(env, transport, sleep)
    except AnnounceError as error:
        return _failed(ctx.out, ctx.summary, f"The offer to ping anyway could not be sent. {error}")
    if notifier is None:
        ctx.say("Posted without the ping, and no offer: offers are off (there is no DISCORD_OFFER_WEBHOOK_URL).")
        return 0
    output_path = env.get("GITHUB_OUTPUT")
    if not output_path:
        return _failed(ctx.out, ctx.summary, "No offer to ping anyway: the job has no output to hand it on with.")
    try:
        guild, channel = guard_offer(ctx.discord, notifier)
        post_link = f"https://discord.com/channels/{guild}/{channel}/{ctx.offer_post}"
        offer_id = notifier.send(offer_text(ctx, post_link))
    except AnnounceError as error:
        return _failed(ctx.out, ctx.summary, f"The offer to ping anyway could not be sent. {error}")
    if offer_id is None:
        return _failed(ctx.out, ctx.summary, "The offer to ping anyway was sent, but nothing can watch it.")
    with open(output_path, "a", encoding="utf-8") as handle:
        handle.write(f"offer={offer_id},{ctx.offer_post}\n")
    ctx.say("Sent the team an offer to ping anyway.")
    return 0


def _ping_line(record: PingRecord | None) -> str:
    """What the team is told about the ping that stopped this one: only what the record says. With no
    record, the ping records couldn't all be read."""
    if record is None:
        return "The ping records couldn't all be read, so a recent ping can't be ruled out."
    when = f"<t:{int(record.created_at.timestamp())}:R>"
    return f"Alert was pinged {when}." if record.state == "pinged" else f"A ping may have gone out {when}."


def _team_line(notifier: NoticeWebhook, text: str, ctx: Context) -> None:
    """A line for the team after an offer. Never fails the run on its own."""
    try:
        notifier.send(text)
    except AnnounceError:
        ctx.say("The line for the team could not be sent.")


def reaction_count(message: object) -> int:
    """How many of ANYWAY_EMOJI the offer carries, with every type checked:
    a standard emoji (no id), the exact code point, an integer that isn't a
    bool. Normal reactions only when the read says how many those are, so a
    super reaction alone doesn't count."""
    reactions = message.get("reactions") if isinstance(message, dict) else None
    if not isinstance(reactions, list):
        return 0
    for entry in reactions:
        emoji = entry.get("emoji") if isinstance(entry, dict) else None
        if not isinstance(emoji, dict) or emoji.get("id") is not None or emoji.get("name") != ANYWAY_EMOJI:
            continue
        details = entry.get("count_details")
        count = details.get("normal") if isinstance(details, dict) and "normal" in details else entry.get("count")
        return count if type(count) is int else 0
    return 0


def anyway(ctx: Context, notifier: NoticeWebhook, offer_id: str, post_id: str,
           clock: Callable[[], datetime.datetime], sleep: Callable[[float], None]) -> None:
    """`anyway` mode: watches the offer until its window closes, and pings
    once the reaction is there on ANYWAY_CONFIRM_READS reads in a row.
    Raises AnnounceError, with a fixed message, when it needs a person."""
    deadline = snowflake_time(offer_id) + ANYWAY_WINDOW
    if clock() >= deadline:
        ctx.say("The offer's window has closed: nothing to do.")
        return
    if ctx.ping_role is None:
        ctx.say("Pings are off (DISCORD_PING_ROLE_ID is not set to an allowed role): nothing to do.")
        return
    place = guard_offer(ctx.discord, notifier)
    seen, failures = 0, 0
    while clock() < deadline:
        try:
            response = notifier.read(offer_id)
        except (DiscordUnclear, DiscordRefused):  # no answer, a server error, rate limits
            failures, seen = failures + 1, 0  # a failed read starts the two-read count again
            if failures >= ANYWAY_READ_FAILURES:
                raise AnnounceError("The offer could not be read, many times in a row.") from None
            sleep(ANYWAY_POLL)
            continue
        data = response.json()
        if response.status == 404 and isinstance(data, dict) and data.get("code") == UNKNOWN_MESSAGE:
            ctx.say("The offer was withdrawn: its message was deleted.")
            return
        if response.status != 200 or not isinstance(data, dict):
            raise AnnounceError("Discord refused to read the offer, so it can't be watched.")
        failures = 0
        if data.get("edited_timestamp"):
            raise AnnounceError("The offer was edited, so it no longer counts.")
        seen = seen + 1 if reaction_count(data) >= ANYWAY_MIN_REACTIONS else 0
        if seen >= ANYWAY_CONFIRM_READS:
            ping_anyway(ctx, notifier, offer_id, post_id, deadline, clock, sleep, place)
            return
        sleep(ANYWAY_POLL)
    ctx.say("No reaction: the post stays as it is, without a ping.")


def ping_anyway(ctx: Context, notifier: NoticeWebhook, offer_id: str, post_id: str, deadline: datetime.datetime,
                clock: Callable[[], datetime.datetime], sleep: Callable[[float], None], place: tuple[str, str]) -> None:
    """The team asked. Each check stops at the first that fails; nothing is
    pinged unless all pass. The release's post and its record are never
    touched. The window limits when a reaction is taken: a ping one asked for
    goes out a few seconds later, even if that is just past the deadline."""
    name = f"AutoGPT Platform {version_text(parse_tag(ctx.tag))}"
    if clock() >= deadline:
        ctx.say("The offer's window closed before the ping: nothing was sent.")
        return

    def stop(why: str, line: str | None = None) -> None:
        ctx.say(f"Not pinged: {why}")
        if line:
            _team_line(notifier, f"**{name} wasn't pinged.** {line}", ctx)

    release = ctx.github.release(ctx.tag)
    ctx.release = release
    if release is None or release.get("draft") or release.get("prerelease") or not isinstance(release.get("id"), int):
        return stop("the release is no longer published.")
    records = read_records(ctx.github, ctx.tag, ctx.record_environment, release["id"])
    record = records[0] if records else None
    if record is None or record.state != "posted" or record.message_id != post_id:
        return stop("the release's post record has changed since the offer.")
    if not ctx.discord.exists(post_id):  # any answer but 200 or "Unknown Message" raises: red, no ping
        return stop("the post was deleted in Discord.", "Its post is no longer in the channel.")
    own_records, complete = release_pings(ctx.github, ctx.tag, ctx.record_environment, release["id"])
    own = [ping for ping in own_records if ping.counts]
    recent = recent_pings(ctx.github, ctx.record_environment, clock(), ANYWAY_GAP)
    last = newest_counting(recent) if recent is not None else None
    if own or not complete or recent is None or last is not None:
        newest = last or (max(own, key=lambda ping: ping.created_at) if own else None)
        why = ("another ping is too recent, or this release was already pinged." if newest
               else "the ping records couldn't all be read.")
        return stop(why, _ping_line(newest))
    # The team can take the offer back during the checks above: read it once
    # more, just before the ping is reserved and sent.
    try:
        response = notifier.read(offer_id)
    except (DiscordUnclear, DiscordRefused):
        raise AnnounceError("The offer could not be read again just before the ping, so nothing was sent.") from None
    data = response.json()
    if response.status == 404 and isinstance(data, dict) and data.get("code") == UNKNOWN_MESSAGE:
        return stop("the offer was withdrawn during the last checks.")
    if response.status != 200 or not isinstance(data, dict):
        raise AnnounceError("Discord refused to read the offer, so it can't be watched.")
    if data.get("edited_timestamp"):
        raise AnnounceError("The offer was edited, so it no longer counts.")
    if reaction_count(data) < ANYWAY_MIN_REACTIONS:
        return stop("the reaction was taken back during the last checks.")

    ping_id = ctx.github.create_deployment(
        ctx.tag, ctx.record_environment, release["id"], task=PING_TASK, description=PING_MESSAGE, noun="ping record",
    )
    first, readable = pinged_first(ctx, ping_id, ANYWAY_GAP, clock())
    if not readable:
        _withdraw_ping_record(ctx, ping_id)
        raise AnnounceError("The ping records could not be read again after this ping's was made, so nothing was sent.")
    if first is not None:
        _withdraw_ping_record(ctx, ping_id)
        return stop("another ping was reserved first.", _ping_line(first))
    # Once more, right before the send: a take-down may have run during the reads above.
    try:
        post_still_there = ctx.discord.exists(post_id)
    except AnnounceError:
        _withdraw_ping_record(ctx, ping_id)  # nothing was sent, so the record must not count
        raise
    if not post_still_there:
        _withdraw_ping_record(ctx, ping_id)
        return stop("the post was deleted in Discord.", "Its post is no longer in the channel.")
    link_base = f"https://discord.com/channels/{place[0]}/{place[1]}/"
    post_link = link_base + post_id
    payload = {
        "content": f"**{name} is out.** [See what's new](<{post_link}>)\n<@&{ctx.ping_role}>",
        "allowed_mentions": {"parse": [], "roles": [ctx.ping_role]},
        "flags": SUPPRESS_EMBEDS,
    }
    try:
        message = ctx.discord.create(payload)
    except DiscordRefused:
        try:
            write_ping_status(ctx, ping_id, "v1 unpinged")
        except AnnounceError:
            pass  # no status: the record counts
        raise AnnounceError("Discord refused the ping message.") from None
    except DiscordUnclear:
        raise AnnounceError("Ping state unknown: check #announcements for a ping message for this release.") from None
    message_id = str(message["id"])
    if not check_mentions(message, ctx.ping_role):
        ctx.discord.delete(message_id)
        raise AnnounceError(
            "The ping message mentioned something it should not have, so it was deleted. "
            f"Mentions: everyone={bool(message.get('mention_everyone'))}, "
            f"users={len(message.get('mentions') or [])}, roles={len(message.get('mention_roles') or [])}."
        )
    try:
        write_ping_status(ctx, ping_id, f"v1 pinged {message_id}")
    except AnnounceError:
        ctx.say("The ping went out, but its record's status could not be written. The record still counts as a ping.")
    # A take-down that ran while the ping went out can have missed it. If the
    # post is gone now, the ping message goes too, so it never links to nothing.
    # A read that keeps failing proves nothing either way, so a person looks.
    post_still_there = None
    for attempt in range(POST_RECHECK_TRIES):
        try:
            post_still_there = ctx.discord.exists(post_id)
            break
        except AnnounceError:
            if attempt + 1 < POST_RECHECK_TRIES:
                sleep(2.0)
    if post_still_there is None:
        raise AnnounceError(
            "The ping went out, but the job couldn't tell whether the release's post is still in the channel. "
            "Check #announcements, and delete the ping message if the post is gone."
        )
    if not post_still_there:
        ctx.discord.delete(message_id)
        ctx.say(f"The post was removed while the ping went out, so ping message {message_id} was deleted too.")
        _team_line(notifier, f"**{name} was pinged, but its post was removed meanwhile.** The ping message was deleted too.", ctx)
        return
    ctx.say(f"Pinged the role for this release: message {message_id}.")
    _team_line(notifier, f"**Pinged Alert for {name}.** <{link_base}{message_id}>", ctx)


def _failed(out, summary: list[str], text: str) -> int:
    out.write(f"::error::{text}\n")
    summary.append(text)
    return 1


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


def run_anyway(ctx: Context, env: Mapping[str, str], transport: Transport, sleep: Callable[[float], None],
               clock: Callable[[], datetime.datetime]) -> int:
    """`anyway` mode: the post job's offer, read from its output."""
    match = OFFER_RE.fullmatch(env.get("ANNOUNCE_OFFER", ""))
    if not match:
        return _failed(ctx.out, ctx.summary, "Failed: the offer to watch is not in the expected form.")
    offer_id, post_id = match.group(1), match.group(2)
    try:
        notifier = offer_client(env, transport, sleep)
        if notifier is None:
            raise AnnounceError("There is no DISCORD_OFFER_WEBHOOK_URL, so the offer can't be read.")
    except AnnounceError as error:
        return _failed(ctx.out, ctx.summary, f"Failed: {error}")
    ctx.say(f"{ctx.tag}: watching the offer to ping anyway, in {ctx.environment}.")
    name = f"AutoGPT Platform {version_text(parse_tag(ctx.tag))}"
    run_link = f"<{ctx.log_url}>" if ctx.log_url else ""
    try:
        anyway(ctx, notifier, offer_id, post_id, clock, sleep)
        return 0
    except GuardRefused as error:
        # The offer channel failed the guard: nothing is sent there.
        return _failed(ctx.out, ctx.summary, f"Failed: {error}")
    except AnnounceError as error:
        code = _failed(ctx.out, ctx.summary, f"Failed: {error}")
        _team_line(notifier, f"**The Alert ping for {name} needs a person.** {error} {run_link}".rstrip(), ctx)
        return code
    except Exception as error:
        # Only the type: its message could quote a URL holding a webhook token.
        text = f"Unexpected {type(error).__name__}; no details are logged."
        code = _failed(ctx.out, ctx.summary, f"Failed: {text}")
        _team_line(notifier, f"**The Alert ping for {name} needs a person.** {text} {run_link}".rstrip(), ctx)
        return code


def run(
    env: Mapping[str, str],
    transport: Transport = urllib_transport,
    out=sys.stdout,
    sleep: Callable[[float], None] = time.sleep,
    now: datetime.datetime | None = None,
    clock: Callable[[], datetime.datetime] | None = None,
) -> int:
    summary: list[str] = []
    clock = clock or (lambda: datetime.datetime.now(datetime.timezone.utc))
    try:
        mode = check_mode(env)
        tag, version, action, event, environment = check_inputs(env, mode)
        release_id = release_id_input(env)
        if mode == "check":
            # Read-only: no Discord client, and the webhook variable is never read.
            def say(text: str) -> None:
                out.write(text + "\n")
                summary.append(text)

            say(f"{tag}: check after {event}.")
            check_release(
                GitHub(env.get("GH_TOKEN", ""), transport, sleep),
                tag,
                environment + RECORD_SUFFIX,
                now or datetime.datetime.now(datetime.timezone.utc),
                say,
                summary,
            )
            return 0
        # A secret saved from a pipe or a paste can end in a newline.
        webhook = env.get("DISCORD_WEBHOOK_URL", "").strip()
        if not webhook:
            text = f"Not configured: {environment} has no DISCORD_WEBHOOK_URL secret, so nothing was posted."
            out.write(text + "\n")
            summary.append(text)
            return 0
        discord = Discord(webhook, transport, sleep)
        discord.mask(out)
        # The team notice's webhook: masked now, used only after the post work.
        notice_url = env.get("DISCORD_NOTICE_WEBHOOK_URL", "").strip()
        notice_match = WEBHOOK_RE.fullmatch(notice_url)
        if notice_match:
            out.write(f"::add-mask::{notice_match.group(2)}\n")
        elif notice_url:
            text = "DISCORD_NOTICE_WEBHOOK_URL is not a Discord webhook URL, so team notices can't be sent."
            out.write(f"::warning::{text}\n")
            summary.append(text)
        # The offers channel's webhook, when there is one: masked now too.
        offer_url = env.get("DISCORD_OFFER_WEBHOOK_URL", "").strip()
        offer_match = WEBHOOK_RE.fullmatch(offer_url)
        if offer_match:
            out.write(f"::add-mask::{offer_match.group(2)}\n")
        elif offer_url:
            text = "DISCORD_OFFER_WEBHOOK_URL is not a Discord webhook URL, so offers to ping anyway can't be sent."
            out.write(f"::warning::{text}\n")
            summary.append(text)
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
            now=now or clock(),
            release_id=release_id,
        )
        if mode == "anyway":
            return run_anyway(ctx, env, transport, sleep, clock)
        ctx.say(f"{tag}: {action} after {event}, in {environment}.")
        code = 0
        try:
            sync(ctx)
        except AnnounceError as error:
            ctx.failure = str(error)
            code = _failed(out, summary, f"Failed: {error}")
        except Exception as error:
            # An unexpected error's message could quote the release notes or
            # a URL holding the webhook token, so only its type is logged.
            ctx.failure = f"Unexpected {type(error).__name__}; no details are logged."
            code = _failed(out, summary, f"Failed: unexpected {type(error).__name__}; no details are logged.")
        if notice_url:
            code = max(code, notify(ctx, notice_url, transport, sleep))
        else:
            ctx.say("Team notices are off: there is no DISCORD_NOTICE_WEBHOOK_URL secret.")
        # The offer is the last Discord call, so no later failure can leave
        # an offer that nothing reads.
        if ctx.offer_post is not None and ctx.failure is None:
            code = max(code, make_offer(ctx, env, transport, sleep))
        return code
    except AnnounceError as error:
        return _failed(out, summary, f"Failed: {error}")
    except Exception as error:
        # An unexpected error's message could quote the release notes or a
        # URL holding the webhook token, so only its type is logged.
        return _failed(out, summary, f"Failed: unexpected {type(error).__name__}; no details are logged.")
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
