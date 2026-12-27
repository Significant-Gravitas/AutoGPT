"""Post a platform release's highlights to #announcements in the AutoGPT Discord.

`.github/workflows/platform-release-announce.yml` posts with this on `master`
only. Each run reads the release fresh from GitHub, renders one message from
its notes' Highlights section, and posts, edits or removes that message
through the channel's webhook. Which Discord message belongs to which release
is kept in a GitHub deployment record on the release's tag.

With ANNOUNCE_MODE=check, the release's own run uses it read-only: the run
fails when the release needs a person, such as notes with no Highlights
section. A first post pings the role at most once per PING_GAP. Between
PING_FLOOR and PING_GAP after the last ping, a first post is held: a line in a
team channel asks whether it pings, and the post goes out once, within
HOLD_WINDOW. Runbook: docs/engineering/release-announcements.md

Python's standard library only: nothing is installed in the job that holds
the webhook. Nothing taken from the release notes is printed to the log.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import hmac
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
# the weekly cap can find the job's last ping.
PING_TASK = "discord-release-ping"
# One record per held release. Its statuses name the team's line and say when
# the hold is over.
HOLD_TASK = "discord-release-hold"
BOT_LOGIN = "github-actions[bot]"
WORKFLOW_URL = f"https://github.com/{REPOSITORY}/actions/workflows/platform-release-announce.yml"

MODES = ("", "check")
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
PING_FLOOR = datetime.timedelta(hours=24)
# How long a held release's first post waits for the team's answer.
HOLD_WINDOW = datetime.timedelta(hours=1)
HOLD_POLL = 30.0
# The reaction that asks for the ping, how many of it, and on how many reads
# in a row, so one that is added and taken back at once doesn't ping.
HOLD_EMOJI = "\U0001F514"
HOLD_MIN_REACTIONS = 1
HOLD_CONFIRM_READS = 2
# The reaction that posts now without the ping: one, normal or super, on as
# many reads in a row.
HOLD_SKIP_EMOJI = "\U0001F515"
# How long, in all, a newer release waits for the older holds it ended to close,
# and how often it looks.
HOLD_HANDOVER = 90.0
HOLD_HANDOVER_POLL = 10.0
# A line read as gone is read again this much later before it counts as deleted.
HOLD_GONE_RECHECK = 5.0
# An open hold this long past its deadline has stopped, and the next release's
# run tells the team.
HOLD_STALE_AFTER = datetime.timedelta(minutes=10)
# The hold records the order rule reads: those made this recently.
HOLD_LISTING = datetime.timedelta(hours=25)
# When a hold is over, how long a GitHub read that fails is tried again.
HOLD_FINISH_RETRY = datetime.timedelta(minutes=5)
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
PING_STATUS_RE = re.compile(r"v1 (?:(pinged) ([0-9]{17,20})|(unpinged))")
# A hold status: its words (with the team line's id in `holding`), then the
# check value that hold_check makes for them.
HOLD_STATUS_RE = re.compile(r"(v1 (?:holding ([0-9]{17,20})|closed|stale)) ([0-9a-f]{16})")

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
# What a held release's line says once its hold is over: why the post went
# out without the ping, or why it wasn't posted.
HOLD_NO_ANSWER = "Nobody reacted in time."
HOLD_TAKEN_BACK = f"The {HOLD_EMOJI} was taken back."
HOLD_SKIPPED = f"Someone reacted {HOLD_SKIP_EMOJI}."
HOLD_UNRECORDED = "The ping couldn't be recorded."
HOLD_CHANGED = "This line was changed, so its reactions weren't counted."
HOLD_LINE_GONE = "Its line was removed."
HOLD_UNREAD = "Its reactions couldn't be read."
HOLD_MANUAL_POST = "A manual run posted it."
HOLD_MANUAL_REMOVE = "A manual run removed it."
HOLD_NOT_PUBLISHED = "The release is no longer published."
HOLD_NO_SECTION = "Its notes no longer have a Highlights section."
# How a hold can end without the ping: what the run says, and the reason its
# line gives.
HOLD_ENDINGS = {
    "deadline": ("nobody reacted in time.", HOLD_NO_ANSWER),
    "skip": (f"someone reacted {HOLD_SKIP_EMOJI}.", HOLD_SKIPPED),
    "gone": ("the team's line was deleted.", HOLD_LINE_GONE),
    "changed": ("the team's line was changed.", HOLD_CHANGED),
    "refused": ("Discord refused to read the team's line.", HOLD_UNREAD),
}
LINE_CHANGED = "The team's line was changed, so its reactions weren't counted, and the release was posted without the ping."
LINE_REFUSED = "Discord refused to read the team's line, so the release was posted without the ping."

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

    def deployment_page(self, environment: str, task: str, page: int) -> tuple[list[dict], bool]:
        """One page of the environment's records for a task, on every tag, and
        whether GitHub filled it: "full" counts what came back, before any
        filter, so records that don't count can't hide one that does."""
        query = urllib.parse.urlencode({"task": task, "environment": environment, "per_page": 100, "page": int(page)})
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
    """The team channel's webhook. It sends, and reads back a line it sent;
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
        """One read of a message this webhook sent: a line and its reactions."""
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
    state: str  # pinged, unpinged, or unknown (no status in a known form)
    message_id: str | None = None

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
    form, read over bounded pages; or None for anything else."""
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
    record = PingRecord(deployment["id"], tag, _release_id(deployment), created, "unknown")
    for page in range(1, STATUS_PAGES + 1):
        statuses = github.statuses(deployment["id"], page)
        for status in statuses:  # newest first
            if (status.get("creator") or {}).get("login") != BOT_LOGIN:
                continue
            match = PING_STATUS_RE.fullmatch(str(status.get("description") or ""))
            if match:
                record.state, record.message_id = ("pinged", match.group(2)) if match.group(1) else ("unpinged", None)
                return record
        if len(statuses) < 100:
            break
    return record  # no status in a known form: it counts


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


# --- Hold records ------------------------------------------------------------


@dataclasses.dataclass
class Hold:
    """A held release's record: its state as read, or this run's own hold."""

    deployment_id: int
    tag: str
    release_id: int | None
    created_at: datetime.datetime | None  # set by GitHub as the hold began
    state: str  # open, closed, or unknown (no status in a known form)
    line_id: str | None = None  # the team's line, named by `v1 holding`
    stale: bool = False  # the team was told this hold stopped
    text: str | None = None  # the line exactly as this run sent it
    gone: bool = False  # this run found the line deleted

    @property
    def deadline(self) -> datetime.datetime:
        """The line's own creation time, from its id, plus HOLD_WINDOW."""
        return snowflake_time(self.line_id) + HOLD_WINDOW

    def keeps_fresh(self, now: datetime.datetime) -> bool:
        """An open hold keeps its release fresh until FRESH_WINDOW after the
        hold began. A hold is only made for a fresh release, so "fresh when
        its hold began" gives every run the same answer."""
        return self.state == "open" and self.created_at is not None and now - self.created_at < FRESH_WINDOW


def hold_check(key: str, environment: str, tag: str, release_id: int, deployment_id: int, words: str) -> str:
    """The check value that ends every hold status: the first 16 hex digits of
    an HMAC-SHA256, keyed with the hold line webhook's token, over the record
    the status is on and the status's words."""
    message = json.dumps([HOLD_TASK, environment, tag, release_id, deployment_id, words], separators=(",", ":"))
    return hmac.new(key.encode(), message.encode(), hashlib.sha256).hexdigest()[:16]


def hold_check_matches(key: str, environment: str, hold: Hold, words: str, value: str) -> bool:
    """Whether a status's check value is the one hold_check makes for its record and words."""
    expected = hold_check(key, environment, hold.tag, hold.release_id, hold.deployment_id, words)
    return hmac.compare_digest(value, expected)


def write_hold_status(ctx: "Context", hold: Hold, words: str) -> None:
    """A hold status, written like the ping records' (inactive, never
    auto-inactivated, no link), ending in its check value."""
    value = hold_check(ctx.offer.token, ctx.record_environment, hold.tag, hold.release_id, hold.deployment_id, words)
    ctx.github.add_status(hold.deployment_id, "inactive", f"{words} {value}", None, ctx.log_url)


def _hold_of(deployment: dict) -> Hold | None:
    """A hold record the workflow wrote on a platform tag, before its statuses
    are read; or None for anything else."""
    tag = deployment.get("ref")
    if (
        (deployment.get("creator") or {}).get("login") != BOT_LOGIN
        or deployment.get("task") != HOLD_TASK
        or not isinstance(deployment.get("id"), int)
        or not isinstance(tag, str)
        or not TAG_RE.fullmatch(tag)
    ):
        return None
    return Hold(deployment["id"], tag, _release_id(deployment), _created_at(deployment), "unknown")


def read_hold_state(github: GitHub, hold: Hold, key: str | None, environment: str) -> Hold:
    """Sets a hold's state from its statuses, over bounded pages. Only a
    status whose check value is right counts. A valid `v1 closed` anywhere in
    the history closes it, whatever came after; otherwise a valid `v1 holding`
    opens it. Without a key to check with, or with a history longer than is
    read, its state is unknown."""
    hold.state, hold.line_id, hold.stale = "unknown", None, False
    if key is None or hold.release_id is None or hold.created_at is None:
        return hold
    line_id, stale = None, False
    for page in range(1, STATUS_PAGES + 1):
        statuses = github.statuses(hold.deployment_id, page)
        for status in statuses:  # newest first
            if (status.get("creator") or {}).get("login") != BOT_LOGIN:
                continue
            match = HOLD_STATUS_RE.fullmatch(str(status.get("description") or ""))
            if not match or not hold_check_matches(key, environment, hold, match.group(1), match.group(3)):
                continue
            if match.group(1) == "v1 closed":
                hold.state = "closed"
                return hold
            if match.group(2):
                line_id = line_id or match.group(2)
            else:
                stale = True
        if len(statuses) < 100:
            break
    else:
        return hold
    if line_id is not None:
        hold.state, hold.line_id, hold.stale = "open", line_id, stale
    return hold


def read_holds(ctx: "Context", release_id: int | None) -> list[Hold]:
    """The tag's hold records with their states, oldest first. With a release
    id, only that release's oldest: when a release has more than one, the
    oldest counts, as for post records."""
    found = []
    for deployment in ctx.github.deployments(ctx.tag, ctx.record_environment, HOLD_TASK):
        hold = _hold_of(deployment)
        if hold is not None and hold.tag == ctx.tag and (release_id is None or hold.release_id == release_id):
            found.append((str(deployment.get("created_at", "")), hold.deployment_id, hold))
    found.sort(key=lambda item: item[:2])
    holds = [hold for _, _, hold in found]
    if release_id is not None:
        holds = holds[:1]
    key = ctx.offer.token if ctx.offer is not None else None
    return [read_hold_state(ctx.github, hold, key, ctx.record_environment) for hold in holds]


@dataclasses.dataclass
class Order:
    """What the order rule found among other releases' open holds."""

    newer: bool = False  # a newer release is being held
    older: list[Hold] = dataclasses.field(default_factory=list)  # older holds still before their deadline
    stopped: list[Hold] = dataclasses.field(default_factory=list)  # holds HOLD_STALE_AFTER past their deadline


def read_order(ctx: "Context", release_id: int, now: datetime.datetime) -> Order:
    """The order rule's one listing: the environment's hold records made within
    HOLD_LISTING, up to LEDGER_PAGES pages and no further than the first page
    with none that recent. "Newer" is the tag's version, and of two equal
    versions the one that comes later is newer. Raises AnnounceError when the
    listing can't be read."""
    version, order = parse_tag(ctx.tag), Order()
    for page in range(1, LEDGER_PAGES + 1):
        deployments, full = ctx.github.deployment_page(ctx.record_environment, HOLD_TASK, page)
        recent = 0
        for deployment in deployments:
            created = _created_at(deployment)
            if created is None or now - created >= HOLD_LISTING:
                continue
            recent += 1
            hold = _hold_of(deployment)
            if hold is None or (hold.tag == ctx.tag and hold.release_id == release_id):
                continue
            if read_hold_state(ctx.github, hold, ctx.offer.token, ctx.record_environment).state != "open":
                continue
            if now < hold.deadline:
                if parse_tag(hold.tag) > version:
                    order.newer = True
                else:
                    order.older.append(hold)
            elif now - hold.deadline > HOLD_STALE_AFTER:
                order.stopped.append(hold)
        if not recent or not full:
            break
    return order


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
    # The hold line's webhook, or None when its secret isn't set or isn't a
    # webhook URL (malformed); and the notice webhook's id.
    offer: OfferWebhook | None = None
    offer_malformed: bool = False
    notice_webhook_id: str | None = None
    # The guards' answer, asked once per run before any call on a line: the
    # post webhook's server and channel, or why they refused.
    offer_place: tuple[str, str] | None = None
    guard_error: str | None = None
    # This release's open hold, read or made by this run, and why its post
    # goes out without the ping.
    hold: Hold | None = None
    hold_why: str | None = None
    # A failure that didn't stop the post work: the run ends red with it.
    late_failure: str | None = None
    # Where the render's lines are in the summary, so the last render's replace them.
    render_lines: tuple[int, int] | None = None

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


def may_ping(ctx: Context, fresh: bool, record: Record | None) -> bool:
    """At most one ping per release: an automatic run, a fresh release
    (published under 24 hours ago, or kept fresh by its open hold), and no
    earlier try that could have reached the channel (no record, or only
    clear refusals so far)."""
    if ctx.event not in PING_EVENTS or not fresh:
        return False
    return record is None or (record.state == "unposted" and not record.reached)


def post(ctx: Context, release: dict, rendered: Rendered, record: Record | None, ping: str | None = None,
         window: datetime.timedelta = PING_GAP, now: datetime.datetime | None = None,
         last_read: Callable[[], str | None] | None = None) -> None:
    """A first post, or a post again. The record is written before Discord is
    called, so a post can never exist without one.

    A post with `ping` records the ping just before the Discord call that
    carries it, then reads the ledger again over `window`, so every doubt
    lands on "a ping went out" and the cap holds. After a hold, `last_read`
    reads the team's line once more just before the send. A held release's
    post then closes its hold and marks the line; a post that fails marks it
    as needing a person."""
    if not rendered.has_highlights:
        raise AnnounceError("Refused to post a release with no highlights.")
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
                ctx.tag, ctx.record_environment, release["id"], task=PING_TASK, description="Role ping for this release",
                noun="ping record",
            )
        except AnnounceError:
            ping = _no_ping(ctx, "the ping could not be recorded.", HOLD_UNRECORDED)
    if ping_id is not None:
        first, readable = pinged_first(ctx, ping_id, window, now or ctx.now)
        if first is not None or not readable:
            _withdraw_ping_record(ctx, ping_id)
            ping_id = None
            ping = (_no_ping(ctx, "another run reserved a ping first.", _ping_line(first)) if readable else
                    _no_ping(ctx, "the ping records could not be read again after this ping's was made.", _ping_line(None)))
    if ping_id is not None and last_read is not None:
        why = last_read()
        if why is not None:
            _withdraw_ping_record(ctx, ping_id)
            ping_id = None
            ping = _no_ping(ctx, "the team's line no longer asked for it.", why)
    try:
        message = ctx.discord.create(payload_for_create(rendered, ping))
    except DiscordRefused:
        if ping_id is not None:
            _withdraw_ping_record(ctx, ping_id)  # no ping went out, whatever happens to the post's status
        ctx.github.add_status(deployment_id, "failure", "v1 unposted", None, ctx.log_url)
        _hold_needs_person(ctx)
        raise
    except DiscordUnclear:
        _hold_needs_person(ctx)
        raise AnnounceError(UNKNOWN_STATE) from None
    message_id = str(message["id"])
    if not check_mentions(message, ping):
        ctx.discord.delete(message_id)
        ctx.github.add_status(deployment_id, "inactive", "v1 removed", None, ctx.log_url)
        _hold_needs_person(ctx)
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
            _hold_needs_person(ctx)
            raise AnnounceError(UNKNOWN_STATE) from None
        if landed and landed[0].state == "posted" and landed[0].message_id == message_id:
            ctx.say(f"Posted message {message_id}{' with the role ping' if ping else ''}.")
            _after_post(ctx, message_id, ping_id, ping)
            return
        ctx.discord.delete(message_id)
        _hold_needs_person(ctx)
        raise AnnounceError(
            "The post went out but its record could not be written, so the post was "
            "deleted. Run the workflow again with action sync."
        ) from None
    ctx.say(f"Posted message {message_id}{' with the role ping' if ping else ''}.")
    _after_post(ctx, message_id, ping_id, ping)


def _no_ping(ctx: Context, said: str, why: str) -> None:
    """A ping that won't go out: the summary says why, and so will a held
    release's line. Returns the ping to use: none."""
    ctx.say(f"No ping: {said}")
    ctx.hold_why = why


def _after_post(ctx: Context, message_id: str, ping_id: int | None, ping: str | None) -> None:
    """Records the ping, then closes the release's hold, when it has one
    open, and marks its line with what happened."""
    if ping_id is not None:
        try:
            write_ping_status(ctx, ping_id, f"v1 pinged {message_id}")
        except AnnounceError:
            ctx.say("The ping went out, but its record's status could not be written. The record still counts as a ping.")
    hold = ctx.hold
    if hold is None or hold.state != "open":
        return
    if ping:
        ctx.say("The role ping was asked for by a reaction on the team's line.")
        close_hold(ctx, hold, ("pinged", None, message_id))
        return
    why = HOLD_MANUAL_POST if ctx.event == "manual" else ctx.hold_why
    close_hold(ctx, hold, ("unpinged", why, message_id))


def _hold_needs_person(ctx: Context) -> None:
    """A held release whose post failed: its hold is closed, and its line
    says the announcement needs a person."""
    if ctx.hold is not None and ctx.hold.state == "open":
        close_hold(ctx, ctx.hold, ("person", None, None))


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


def take_down(ctx: Context, release_id: int | None) -> None:
    """Removes the post recorded for one release, or, without an id, every
    post recorded on the tag, then closes the open holds of the same."""
    records = read_records(ctx.github, ctx.tag, ctx.record_environment, release_id)
    if any(record.half_written for record in records):
        raise AnnounceError(UNKNOWN_STATE)
    posted = [record for record in records if record.state == "posted"]
    for record in posted:
        remove(ctx, record)
    if not posted:
        ctx.say("The release is not published, and no post is recorded: nothing to do.")
    close_holds(ctx, release_id, HOLD_NOT_PUBLISHED)


def published_recently(release: dict, now: datetime.datetime) -> bool:
    published = str(release.get("published_at") or "")
    try:
        when = datetime.datetime.fromisoformat(published.replace("Z", "+00:00"))
    except ValueError:
        return False
    return now - when < FRESH_WINDOW


def sync(ctx: Context, clock: Callable[[], datetime.datetime] | None = None,
         sleep: Callable[[float], None] = time.sleep, answer: str | None = None) -> None:
    """Brings the post in line with the release. `answer` is set only when a
    hold is over: the decision then runs once more, on the release, its notes
    and its post record read again, with the team's answer in place of the
    cap's verdict, and every time test uses `clock`."""
    clock = clock or (lambda: ctx.now)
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
        close_holds(ctx, None, HOLD_MANUAL_REMOVE)
        return

    if ctx.event in GONE_EVENTS and ctx.release_id is not None:
        # The release the event named is gone. Its post is found by that id,
        # never by what is at the tag now: a release published again on the
        # same tag is posted by its own events.
        take_down(ctx, ctx.release_id)
        return

    read = (lambda fetch: _read_after_hold(fetch, clock, sleep)) if answer is not None else (lambda fetch: fetch())
    release = read(lambda: ctx.github.release(ctx.tag))
    ctx.release = release
    if answer is not None:
        _note_render(ctx, None)  # what the summary lists comes from the last render only
    live = release is not None and not release.get("draft") and not release.get("prerelease")
    if not live:
        take_down(ctx, release.get("id") if release and isinstance(release.get("id"), int) else None)
        return

    if not isinstance(release.get("id"), int):
        raise AnnounceError("The release from GitHub has no id.")
    if answer is not None and release["id"] != ctx.hold.release_id:
        # Another release took the tag during the hold. The held one isn't
        # posted; the new one's own runs decide for it.
        ctx.say("The held release is no longer published: nothing was posted.")
        close_hold(ctx, ctx.hold, ("unannounced", HOLD_NOT_PUBLISHED, None))
        return
    rendered = render(ctx.tag, release.get("body"))
    _note_render(ctx, rendered)
    records = read(lambda: read_records(ctx.github, ctx.tag, ctx.record_environment, release["id"]))
    record = records[0] if records else None
    manual = ctx.event == "manual"
    now = clock() if answer is not None else ctx.now
    # This release's hold record, before the freshness and "no record"
    # branches: an open one keeps the release fresh, and is picked up or closed.
    hold = ctx.hold
    if answer is None and ctx.offer is not None:
        hold = next(iter(read_holds(ctx, release["id"])), None)
        ctx.hold = hold if hold is not None and hold.state == "open" else None
    fresh = published_recently(release, now) or (ctx.hold is not None and ctx.hold.keeps_fresh(now))
    has_highlights = rendered.has_highlights

    if record is not None and record.state == "posted":
        edit(ctx, release, rendered, record)
        if ctx.hold is not None and ctx.hold.state == "open":
            close_hold(ctx, ctx.hold, ("announced", None, record.message_id))
        return
    if record is not None and record.half_written:
        if not manual:
            raise AnnounceError(UNKNOWN_STATE)
        if not has_highlights:
            _close_without_section(ctx)
            raise AnnounceError(highlights_problem(rendered, fresh))
        post(ctx, release, rendered, record)
        return

    # No record, or one that says unposted or removed.
    if manual:
        if not has_highlights:
            _close_without_section(ctx)
            raise AnnounceError(highlights_problem(rendered, fresh))
        post(ctx, release, rendered, record)
        return
    if record is not None and record.state == "removed" and ctx.event not in REPOST_EVENTS:
        ctx.say("The post was removed, and this event does not post it again.")
        return
    never_announced = record is None or (record.state == "unposted" and not record.reached)
    if not has_highlights:
        _close_without_section(ctx)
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
    first_post(ctx, release, rendered, record, hold, fresh, now, clock, sleep, answer)


def _read_after_hold(fetch: Callable[[], object], clock: Callable[[], datetime.datetime],
                     sleep: Callable[[float], None]):
    """When a hold is over, a GitHub read that fails is tried again for up to
    HOLD_FINISH_RETRY. Then the run fails, and the hold stays open for the
    release's next run."""
    end = clock() + HOLD_FINISH_RETRY
    while True:
        try:
            return fetch()
        except AnnounceError:
            if clock() >= end:
                raise
            sleep(HOLD_POLL)


def _note_render(ctx: Context, rendered: Rendered | None) -> None:
    """The render's lines in the summary. A later render, or none, after a
    hold replaces an earlier one's, so text taken out meanwhile isn't kept."""
    if ctx.render_lines is not None:
        start, count = ctx.render_lines
        del ctx.summary[start:start + count]
        ctx.render_lines = None
    if rendered is not None:
        lines = _summary_of_render(rendered)
        ctx.render_lines = (len(ctx.summary), len(lines))
        ctx.summary.extend(lines)


def _close_without_section(ctx: Context) -> None:
    """A held release whose notes lost their Highlights section isn't posted:
    its hold is closed, and its line says why."""
    if ctx.hold is not None and ctx.hold.state == "open":
        close_hold(ctx, ctx.hold, ("unannounced", HOLD_NO_SECTION, None))


def first_post(ctx: Context, release: dict, rendered: Rendered, record: Record | None, hold: Hold | None,
               fresh: bool, now: datetime.datetime, clock: Callable[[], datetime.datetime],
               sleep: Callable[[float], None], answer: str | None) -> None:
    """An automatic first post: with the ping, without it, or held for the
    team's answer and then posted once. A hold that starts ends in sync's
    decision run again."""
    if answer is not None:
        finish(ctx, release, rendered, record, fresh, now, answer, sleep)
        return
    kind, last, order = verdict(ctx, release, record, hold, fresh, now)
    if order is not None and order.stopped:
        settle_stopped(ctx, order.stopped)
    if kind == "pick up":
        answer = pick_up(ctx, clock, sleep)
    elif kind == "hold":
        answer = hold_release(ctx, release, last, order, clock, sleep)
    elif order is not None and order.older:
        end_older_holds(ctx, order.older, clock, sleep)
    if answer is not None:
        sync(ctx, clock, sleep, answer)
        return
    post(ctx, release, rendered, record, ping=ctx.ping_role if kind == "ping" else None, now=now)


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


# --- Holding a release for the team's answer ---------------------------------


def guard_offer(discord: Discord, notifier: NoticeWebhook, notice_id: str | None = None) -> tuple[str, str]:
    """The hold line's webhook must be readable, another webhook than the post
    webhook and the notice webhook, and in another channel and another server
    than the post webhook. Returns the post webhook's server and channel;
    raises GuardRefused otherwise."""
    post_place, notice_place = discord.where(), notifier.where()
    if (
        post_place is None
        or notice_place is None
        or notifier.webhook_id == discord.webhook_id
        or notice_place[1] == post_place[1]
        or notice_place[0] == post_place[0]
        or notifier.webhook_id == notice_id
    ):
        raise GuardRefused(
            "The hold line's webhook could not be read, or it posts to the release post's channel or server, "
            "or it is the notice webhook."
        )
    return post_place


class OfferWebhook(NoticeWebhook):
    """The webhook of the team's hold lines. Beside sending and reading, it
    edits and deletes, each by message id and on its own messages only."""

    secret_name = "DISCORD_OFFER_WEBHOOK_URL"

    def edit(self, message_id: str, text: str) -> bool:
        """Edits one of its lines; False when the line is gone. The edit
        carries allowed_mentions: without it, Discord rebuilds the mentions."""
        if not ID_RE.fullmatch(message_id):
            raise AnnounceError("Refused to edit a line not named by its id.")
        response = self._call("PATCH", f"/messages/{message_id}", {"content": text, "allowed_mentions": {"parse": []}})
        data = response.json()
        if response.status == 200:
            return True
        if response.status == 404 and isinstance(data, dict) and data.get("code") == UNKNOWN_MESSAGE:
            return False
        if 400 <= response.status < 500:
            raise DiscordRefused("Discord refused to edit the team's line.")
        raise DiscordUnclear("Discord's answer to editing the team's line was not understood.")

    def delete(self, message_id: str) -> None:
        """Deletes one of its lines; a line already gone is fine."""
        if not ID_RE.fullmatch(message_id):
            raise AnnounceError("Refused to delete a line not named by its id.")
        response = self._call("DELETE", f"/messages/{message_id}")
        if response.status in (204, 404):
            return
        if 400 <= response.status < 500:
            raise DiscordRefused("Discord refused to delete the team's line.")
        raise DiscordUnclear("Discord's answer to deleting the team's line was not understood.")


def offer_client(env: Mapping[str, str], transport: Transport, sleep: Callable[[float], None]) -> OfferWebhook | None:
    """The team's hold lines go through DISCORD_OFFER_WEBHOOK_URL; None without
    it, which keeps holds off. Nothing falls back to the notice webhook: a
    reaction that pings the public server is turned on by its own secret.
    Raises AnnounceError for a secret that isn't a webhook URL."""
    offer = env.get("DISCORD_OFFER_WEBHOOK_URL", "").strip()
    return OfferWebhook(offer, transport, sleep) if offer else None


def offer_guarded(ctx: Context) -> bool:
    """Runs the hold line webhook's guards, once per run and before any call
    on a line. True when they pass."""
    if ctx.offer_place is None and ctx.guard_error is None:
        if ctx.offer is None:
            ctx.guard_error = ("DISCORD_OFFER_WEBHOOK_URL is not a Discord webhook URL." if ctx.offer_malformed
                               else "There is no DISCORD_OFFER_WEBHOOK_URL.")
        else:
            try:
                ctx.offer_place = guard_offer(ctx.discord, ctx.offer, ctx.notice_webhook_id)
            except GuardRefused as error:
                ctx.guard_error = str(error)
    return ctx.offer_place is not None


def _guard_failed(ctx: Context) -> None:
    """The guards refused: the run ends red once its post work is done."""
    ctx.late_failure = ctx.late_failure or (
        f"{ctx.guard_error} No release is held, and no line is changed, until that is fixed."
    )


def _ping_line(record: PingRecord | None) -> str:
    """What the team is told about the ping that stopped this one: only what the record says. With no
    record, the ping records couldn't all be read."""
    if record is None:
        return "The ping records couldn't all be read, so a recent ping can't be ruled out."
    when = f"<t:{int(record.created_at.timestamp())}:R>"
    return f"Alert was pinged {when}." if record.state == "pinged" else f"A ping may have gone out {when}."


def hold_line(tag: str, deadline: int, last: PingRecord) -> str:
    """The team's line for a held release: fixed text, the validated tag,
    two times and the notes link the script builds. Nothing from the notes."""
    name = f"AutoGPT Platform {version_text(parse_tag(tag))}"
    when = f"<t:{int(last.created_at.timestamp())}:R>"
    went = f"the last ping went out {when}" if last.state == "pinged" else f"a ping may have gone out {when}"
    how_many = "" if HOLD_MIN_REACTIONS == 1 else f" ({HOLD_MIN_REACTIONS} reactions are needed)"
    return (
        f"**{name} is waiting to be announced.** It posts at <t:{deadline}:t> without the Alert ping: release "
        f"posts ping at most once a week, and {went}. React {HOLD_EMOJI} to post it now with the ping{how_many}, "
        f"or {HOLD_SKIP_EMOJI} to post it now without. Notes: <{RELEASE_URL}{tag}>"
    )


def hold_line_form(tag: str) -> re.Pattern:
    """The one form a hold line for this tag has, for a run that picks the
    hold up: the whole line, with only its two times and the count open."""
    name = re.escape(f"AutoGPT Platform {version_text(parse_tag(tag))}")
    return re.compile(
        rf"\*\*{name} is waiting to be announced\.\*\* It posts at <t:[0-9]{{1,12}}:t> without the Alert ping: "
        rf"release posts ping at most once a week, and (?:the last ping went out|a ping may have gone out) "
        rf"<t:[0-9]{{1,12}}:R>\. React {HOLD_EMOJI} to post it now with the ping(?: \([0-9]{{1,3}} reactions "
        rf"are needed\))?, or {HOLD_SKIP_EMOJI} to post it now without\. Notes: <{re.escape(RELEASE_URL + tag)}>"
    )


def outcome_text(ctx: Context, tag: str, outcome: tuple[str, str | None, str | None]) -> str:
    """What a hold's line says once the hold is over: fixed text, the
    validated tag, a reason and links the script builds."""
    kind, why, post_id = outcome
    name = f"AutoGPT Platform {version_text(parse_tag(tag))}"
    post_link = f"<https://discord.com/channels/{ctx.offer_place[0]}/{ctx.offer_place[1]}/{post_id}>"
    if kind == "pinged":
        return f"**{name} was announced with the Alert ping.** {post_link}"
    if kind == "unpinged":
        return f"**{name} was announced without the Alert ping.** {why + ' ' if why else ''}{post_link}"
    if kind == "announced":
        return f"**{name} was announced.** {post_link}"
    if kind == "unannounced":
        return f"**{name} wasn't announced.** {why}"
    run_link = f" <{ctx.log_url}>" if ctx.log_url else ""
    return f"**The announcement of {name} needs a person.**{run_link}"


def stale_line(tag: str) -> str:
    """For a hold whose run stopped before it posted: fixed text, the
    validated tag and the workflow's link."""
    name = f"AutoGPT Platform {version_text(parse_tag(tag))}"
    return (
        f"**{name} may not be announced.** Its hold stopped before it posted. To post it without a ping, run a "
        f"sync: <{WORKFLOW_URL}> (tag, target, action sync)."
    )


def close_hold(ctx: Context, hold: Hold, outcome: tuple[str, str | None, str | None] | None) -> bool:
    """Ends a hold: writes `v1 closed`, and only once that is written, and
    after the guards, edits the team's line to the outcome. A line that is
    gone or can't be edited gets the outcome as a new line. Nothing else edits
    a line. Returns whether the record was closed."""
    try:
        write_hold_status(ctx, hold, "v1 closed")
    except AnnounceError:
        ctx.say("The hold record could not be closed, so its line was left as it is for the next run.")
        return False
    hold.state = "closed"
    if outcome is None:
        return True
    if not offer_guarded(ctx):
        _guard_failed(ctx)
        return True
    text = outcome_text(ctx, hold.tag, outcome)
    try:
        if hold.line_id is not None and not hold.gone and ctx.offer.edit(hold.line_id, text):
            return True
    except AnnounceError:
        pass  # sent as a new line below
    try:
        ctx.offer.send(text)
    except AnnounceError:
        ctx.say("The team's line could not be changed, and its outcome could not be sent as a new line.")
    return True


def close_holds(ctx: Context, release_id: int | None, why: str) -> None:
    """Closes the open holds of one release, or of every release on the tag,
    and marks each line: not announced, and why."""
    holds = []
    if ctx.hold is not None and ctx.hold.state == "open" and release_id in (None, ctx.hold.release_id):
        holds.append(ctx.hold)
    if ctx.offer is not None:
        try:
            found = read_holds(ctx, release_id)
        except AnnounceError:
            found = []
            ctx.late_failure = ctx.late_failure or "The hold records could not be read, so an open hold may be left."
        known = {hold.deployment_id for hold in holds}
        holds += [hold for hold in found if hold.state == "open" and hold.deployment_id not in known]
    for hold in holds:
        close_hold(ctx, hold, ("unannounced", why, None))


def reaction_count(message: object, name: str = HOLD_EMOJI) -> int:
    """How many of the reaction `name` the line carries, with every type
    checked: a standard emoji (no id), the exact code point, an integer that
    isn't a bool. Normal reactions only when the read says how many those
    are, so a super reaction alone doesn't count."""
    reactions = message.get("reactions") if isinstance(message, dict) else None
    if not isinstance(reactions, list):
        return 0
    for entry in reactions:
        emoji = entry.get("emoji") if isinstance(entry, dict) else None
        if not isinstance(emoji, dict) or emoji.get("id") is not None or emoji.get("name") != name:
            continue
        details = entry.get("count_details")
        count = details.get("normal") if isinstance(details, dict) and "normal" in details else entry.get("count")
        return count if type(count) is int else 0
    return 0


def skip_count(message: object) -> int:
    """How many HOLD_SKIP_EMOJI the line carries, normal and super alike,
    with the same type checks as reaction_count."""
    reactions = message.get("reactions") if isinstance(message, dict) else None
    if not isinstance(reactions, list):
        return 0
    for entry in reactions:
        emoji = entry.get("emoji") if isinstance(entry, dict) else None
        if not isinstance(emoji, dict) or emoji.get("id") is not None or emoji.get("name") != HOLD_SKIP_EMOJI:
            continue
        details = entry.get("count_details")
        counts = [details.get("normal"), details.get("burst")] if isinstance(details, dict) else [entry.get("count")]
        return sum(count for count in counts if type(count) is int and count > 0)
    return 0


def line_matches(ctx: Context, hold: Hold, content: object) -> bool:
    """Whether a line read back is still the whole hold line: exactly the text
    this run sent, or, for a hold picked up, the one form of a hold line for
    this tag."""
    if not isinstance(content, str):
        return False
    if hold.text is not None:
        return content == hold.text
    return hold_line_form(ctx.tag).fullmatch(content) is not None


def read_line(ctx: Context, hold: Hold, sleep: Callable[[float], None]) -> tuple[str, dict | None]:
    """One read of the team's line: "ok" with the message; "skipped" for a
    read that shows nothing for sure; "gone" for "Unknown Message" on two
    reads HOLD_GONE_RECHECK apart; "refused" for any other 4xx; "changed" for
    a line that was edited or isn't the whole hold line."""

    def once() -> tuple[str, dict | None]:
        try:
            response = ctx.offer.read(hold.line_id)
        except (DiscordUnclear, DiscordRefused):  # no answer, a server error, rate limits
            return "skipped", None
        data = response.json()
        if response.status == 404 and isinstance(data, dict) and data.get("code") == UNKNOWN_MESSAGE:
            return "gone", None
        if 400 <= response.status < 500:
            return "refused", None
        if response.status != 200 or not isinstance(data, dict):
            return "skipped", None
        return "ok", data

    state, data = once()
    if state == "gone":
        sleep(HOLD_GONE_RECHECK)
        state, data = once()
        if state not in ("gone", "refused"):
            return "skipped", None  # one "Unknown Message", then another answer
    if state == "ok" and (data.get("edited_timestamp") is not None or not line_matches(ctx, hold, data.get("content"))):
        return "changed", None
    return state, data


def watch(ctx: Context, hold: Hold, clock: Callable[[], datetime.datetime], sleep: Callable[[float], None]) -> str:
    """Reads the team's line every HOLD_POLL, the first read a poll after the
    line went out, until it answers or the deadline passes. The answer is
    "ping" for a 🔔 on HOLD_CONFIRM_READS reads in a row, all before the
    deadline and with no 🔕 on them; "skip" for a 🔕 on as many reads;
    otherwise how the reads ended. A read that shows nothing for sure starts
    both counts again. Polls make no GitHub call."""
    bells = skips = 0
    while True:
        sleep(HOLD_POLL)
        if clock() >= hold.deadline:
            return "deadline"
        state, data = read_line(ctx, hold, sleep)
        if state != "ok":
            if state != "skipped":
                return state  # gone, refused or changed
            bells = skips = 0
            continue
        if skip_count(data) >= 1:
            skips, bells = skips + 1, 0
        elif reaction_count(data, HOLD_EMOJI) >= HOLD_MIN_REACTIONS:
            bells, skips = bells + 1, 0
        else:
            bells = skips = 0
        if skips >= HOLD_CONFIRM_READS:
            return "skip"
        if bells >= HOLD_CONFIRM_READS:
            return "ping"


def last_read(ctx: Context, hold: Hold, sleep: Callable[[float], None]) -> str | None:
    """The line read once more, just before the ping it asked for: None when
    it is still there, unchanged, with the 🔔 and no 🔕; otherwise why the
    post goes out without the ping."""
    state, data = read_line(ctx, hold, sleep)
    if state == "gone":
        hold.gone = True
        return HOLD_LINE_GONE
    if state in ("changed", "refused"):
        ctx.late_failure = ctx.late_failure or (LINE_CHANGED if state == "changed" else LINE_REFUSED)
        return HOLD_CHANGED if state == "changed" else HOLD_UNREAD
    if state == "skipped":
        return HOLD_UNREAD
    if skip_count(data) >= 1:
        return HOLD_SKIPPED
    if reaction_count(data, HOLD_EMOJI) < HOLD_MIN_REACTIONS:
        return HOLD_TAKEN_BACK
    return None


def verdict(ctx: Context, release: dict, record: Record | None, hold: Hold | None, fresh: bool,
            now: datetime.datetime) -> tuple[str, PingRecord | None, Order | None]:
    """For an automatic first post: "ping", "hold", "pick up" (this
    release's hold is open), or "post" without the ping and without a hold;
    with the job's last counting ping and the order rule's listing. The
    summary says why there is no ping."""
    kind, last = "post", None
    if ctx.ping_role is not None and may_ping(ctx, fresh, record):
        if hold is not None and hold.state == "open":
            return "pick up", None, None
        if hold is None and ctx.offer is None:
            hold = next(iter(read_holds(ctx, release["id"])), None)  # with no key, its state is unknown
        if hold is not None:
            ctx.say("No ping and no hold: this release was held once already." if hold.state == "closed" else
                    "No ping and no hold: this release has a hold record whose state can't be read.")
        else:
            kind, last = _cap(ctx, now)
    order = None
    if ctx.offer is not None:
        try:
            order = read_order(ctx, release["id"], now)
        except AnnounceError:
            ctx.say("The hold records could not be read, so the order of releases wasn't checked.")
    if order is not None and order.newer:
        order.older = []  # the newest release keeps the question
        if kind in ("ping", "hold"):
            ctx.say("No ping and no hold: a newer release is being held.")
            kind = "post"
    if kind == "hold" and another_post_on_tag(ctx, release["id"]):
        ctx.say("No ping and no hold: another release's post is recorded on this tag.")
        kind = "post"
    if (kind == "hold" or (order is not None and (order.older or order.stopped))) and not offer_guarded(ctx):
        _guard_failed(ctx)
        if kind == "hold":
            ctx.say("No ping and no hold: the team's line can't be sent.")
            kind = "post"
        order = None
    return kind, last, order


def _cap(ctx: Context, now: datetime.datetime) -> tuple[str, PingRecord | None]:
    """The weekly cap, from the ping ledger over PING_GAP: "ping" when no
    counting ping is in it; within PING_FLOOR of one, "post"; otherwise
    "hold", when holds are on."""
    # Read before anything is written: a ledger that can't be read fails the run here.
    recent = recent_pings(ctx.github, ctx.record_environment, now, PING_GAP)
    if recent is None:
        ctx.say("No ping and no hold: the ping records are more than the job reads, so it can't tell when the "
                "last ping was.")
        return "post", None
    last = newest_counting(recent)
    if last is None:
        return "ping", None
    if now - last.created_at < PING_FLOOR:
        ctx.say(f"No ping and no hold: the role was pinged under {int(PING_FLOOR.total_seconds() // 3600)} hours ago.")
        return "post", last
    if ctx.offer is None and not ctx.offer_malformed:
        ctx.say("No ping and no hold: holds are off (there is no DISCORD_OFFER_WEBHOOK_URL).")
        return "post", last
    return "hold", last


def another_post_on_tag(ctx: Context, release_id: int) -> bool:
    """Whether another release's post is recorded on this tag, as when a
    deleted release's tag was used again. A post that may be up counts."""
    own = {record.deployment_id for record in read_records(ctx.github, ctx.tag, ctx.record_environment, release_id)}
    return any(
        record.state == "posted" or record.half_written
        for record in read_records(ctx.github, ctx.tag, ctx.record_environment, None)
        if record.deployment_id not in own
    )


def hold_release(ctx: Context, release: dict, last: PingRecord, order: Order | None,
                 clock: Callable[[], datetime.datetime], sleep: Callable[[float], None]) -> str | None:
    """Holds a release's first post: makes its hold record, ends older
    releases' holds, sends the team's line and writes `v1 holding`, then
    watches the line. Returns the answer, or None when the hold couldn't start
    and the release posts now without the ping."""
    older = order.older if order is not None else []
    try:
        hold_id = ctx.github.create_deployment(
            ctx.tag, ctx.record_environment, release["id"], task=HOLD_TASK,
            description="Hold of this release's first post", noun="hold record",
        )
    except AnnounceError:
        ctx.say("No ping and no hold: the hold record could not be made.")
        if older:
            end_older_holds(ctx, older, clock, sleep)
        return None
    hold = ctx.hold = Hold(hold_id, ctx.tag, release["id"], clock(), "unknown")
    if older:
        end_older_holds(ctx, older, clock, sleep)
    hold.text = hold_line(ctx.tag, int((clock() + HOLD_WINDOW).timestamp()), last)
    try:
        line_id = ctx.offer.send(hold.text)
    except AnnounceError:
        line_id = None
    if line_id is None:
        ctx.say("No ping and no hold: the team's line could not be sent.")
        close_hold(ctx, hold, None)
        ctx.late_failure = ctx.late_failure or "The team's line could not be sent, so the release was posted without the ping."
        return None
    hold.line_id, hold.state = line_id, "open"
    try:
        write_hold_status(ctx, hold, f"v1 holding {line_id}")
    except AnnounceError:
        ctx.say("The team's line went out, but the hold record's status could not be written. This run holds as usual.")
    ctx.say(f"Held: a line in the team channel asks whether this release pings. It posts within "
            f"{int(HOLD_WINDOW.total_seconds() // 60)} minutes.")
    return watch(ctx, hold, clock, sleep)


def pick_up(ctx: Context, clock: Callable[[], datetime.datetime], sleep: Callable[[float], None]) -> str | None:
    """Goes on with this release's open hold, from its record: before the
    deadline it reads the same line; after it, the answer is the deadline's.
    When the guards refuse, the record is closed, the line is left alone and
    the release posts without the ping."""
    hold = ctx.hold
    if not offer_guarded(ctx):
        _guard_failed(ctx)
        ctx.say("No ping: the team's line can't be used, so the hold was closed.")
        close_hold(ctx, hold, None)
        return None
    ctx.say("Picked up this release's hold from its record.")
    if clock() >= hold.deadline:
        return "deadline"
    return watch(ctx, hold, clock, sleep)


def finish(ctx: Context, release: dict, rendered: Rendered, record: Record | None, fresh: bool,
           now: datetime.datetime, answer: str, sleep: Callable[[float], None]) -> None:
    """When a hold is over, the post goes out once: with the ping only when
    the team asked for it and every check still passes, the first that fails
    posting without it."""
    hold = ctx.hold
    if answer != "ping":
        said, why = HOLD_ENDINGS[answer]
        _no_ping(ctx, said, why)
        hold.gone = answer == "gone"
        if answer in ("changed", "refused"):
            ctx.late_failure = ctx.late_failure or (LINE_CHANGED if answer == "changed" else LINE_REFUSED)
        post(ctx, release, rendered, record, now=now)
        return
    if ctx.ping_role is None or not may_ping(ctx, fresh, record):
        post(ctx, release, rendered, record, now=now)
        return
    # A ledger that can't be read, or is longer than the job reads, means no ping here, not a failed run.
    try:
        recent = recent_pings(ctx.github, ctx.record_environment, now, PING_FLOOR)
    except AnnounceError:
        recent = None
    last = newest_counting(recent) if recent is not None else None
    if recent is None or last is not None:
        said = "the role was pinged under 24 hours ago." if last is not None else "the ping records couldn't all be read."
        _no_ping(ctx, said, _ping_line(last))
        post(ctx, release, rendered, record, now=now)
        return
    post(ctx, release, rendered, record, ping=ctx.ping_role, window=PING_FLOOR, now=now,
         last_read=lambda: last_read(ctx, hold, sleep))


def end_older_holds(ctx: Context, older: list[Hold], clock: Callable[[], datetime.datetime],
                    sleep: Callable[[float], None]) -> None:
    """Deletes the line of each older release's open hold, which its run
    reads as "post now, without the ping", then waits up to HOLD_HANDOVER in
    all for those records to close, so the posts keep their order."""
    for hold in older:
        try:
            ctx.offer.delete(hold.line_id)
        except AnnounceError:
            ctx.say("An older release's hold line could not be deleted.")
    ctx.say("Ended the holds of older releases, so they post first.")
    end = clock() + datetime.timedelta(seconds=HOLD_HANDOVER)
    waiting = list(older)
    while waiting and clock() + datetime.timedelta(seconds=HOLD_HANDOVER_POLL) <= end:
        sleep(HOLD_HANDOVER_POLL)
        still = []
        for hold in waiting:
            try:
                state = read_hold_state(ctx.github, hold, ctx.offer.token, ctx.record_environment).state
            except AnnounceError:
                state = "open"
            if state == "open":
                still.append(hold)
        waiting = still
    if waiting:
        ctx.say("An older release's hold didn't close in time, so this release goes ahead.")


def settle_stopped(ctx: Context, holds: list[Hold]) -> None:
    """Holds whose run stopped, as another release's run finds them: closed,
    with the line marked, when the release is posted or no longer published;
    otherwise the team is told once that it may not be announced."""
    for hold in holds:
        try:
            records = read_records(ctx.github, hold.tag, ctx.record_environment, hold.release_id)
            if records and records[0].state == "posted":
                close_hold(ctx, hold, ("announced", None, records[0].message_id))
                continue
            release = ctx.github.release(hold.tag)
            if (release is None or release.get("draft") or release.get("prerelease")
                    or release.get("id") != hold.release_id):
                close_hold(ctx, hold, ("unannounced", HOLD_NOT_PUBLISHED, None))
                continue
            if not hold.stale:
                ctx.offer.send(stale_line(hold.tag))
                write_hold_status(ctx, hold, "v1 stale")
                ctx.say("Told the team that a release whose hold stopped may not be announced.")
        except AnnounceError:
            ctx.say("A stopped hold could not be settled. A later run tries again.")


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
        # The hold line's webhook, when there is one: masked now too.
        offer_url = env.get("DISCORD_OFFER_WEBHOOK_URL", "").strip()
        offer_match = WEBHOOK_RE.fullmatch(offer_url)
        if offer_match:
            out.write(f"::add-mask::{offer_match.group(2)}\n")
        elif offer_url:
            text = "DISCORD_OFFER_WEBHOOK_URL is not a Discord webhook URL, so releases can't be held."
            out.write(f"::warning::{text}\n")
            summary.append(text)
        try:
            offer = offer_client(env, transport, sleep)
        except AnnounceError:
            offer = None  # flagged above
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
            offer=offer,
            offer_malformed=bool(offer_url) and offer is None,
            notice_webhook_id=notice_match.group(1) if notice_match else None,
        )
        ctx.say(f"{tag}: {action} after {event}, in {environment}.")
        code = 0
        try:
            sync(ctx, clock, sleep)
            if ctx.late_failure is not None:
                raise AnnounceError(ctx.late_failure)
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
