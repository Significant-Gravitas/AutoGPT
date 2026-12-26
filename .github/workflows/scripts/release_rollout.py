"""Write the rollout sheet and the weekly shipped digest, and post them to the team.

`.github/workflows/platform-release-rollout.yml` runs this on `master` in two
jobs. With ROLLOUT_STEP=collect it reads only the repository and GitHub's
release list and writes a facts file; that job holds only a read-only GitHub
token. With ROLLOUT_STEP=report it reads the facts file and PostHog's flags,
builds the text and posts it to a team Discord channel as Markdown; that job
runs no git command. No PostHog key is stored anywhere: the report job
trades its GitHub OIDC token for a PostHog token that lasts minutes
(PostHog's workload identity).

- The rollout sheet (ROLLOUT_MODE=sheet) says which flags are not on for
  everyone, since when, and which pull requests in a release range touch
  each one. The release lead pastes it under GitHub's generated notes.
- The weekly digest (ROLLOUT_MODE=digest) says what shipped in the last seven
  days: the releases, and every flag whose audience changed.

Python's standard library only. Nothing taken from PostHog, a pull request or
the release notes is printed to the log. Runbook: docs/engineering/release-rollout.md
"""

from __future__ import annotations

import ast
import dataclasses
import datetime
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Iterator, Mapping

REPOSITORY = "Significant-Gravitas/AutoGPT"
RELEASE_URL = f"https://github.com/{REPOSITORY}/releases/tag/"
GITHUB_API = "https://api.github.com"
POSTHOG_HOST = "https://eu.posthog.com"
DISCORD_API = "https://discord.com/api/v10"

# PostHog's workload identity: the job asks GitHub for an OIDC token whose
# audience is PostHog, and trades it here (RFC 8693) for a token that reads
# one project with the scopes of the trusted workload PostHog matched.
# feature_flag_check.py keeps the same constants; a test keeps them equal.
POSTHOG_TOKEN_URL = f"{POSTHOG_HOST}/oauth/token/"
TOKEN_EXCHANGE = "urn:ietf:params:oauth:grant-type:token-exchange"
ID_TOKEN = "urn:ietf:params:oauth:token-type:id_token"
WORKLOAD_ERROR_RE = re.compile(r"workload_[a-z_]{1,60}|temporarily_unavailable")
# PostHog answers these when no trusted workload matches the job yet.
NOT_TRUSTED = ("workload_no_matching_policy", "workload_policy_request_pending")
# A token is one line of URL-safe characters, so masking it hides all of it.
TOKEN_RE = re.compile(r"[A-Za-z0-9._~+/=-]{16,8192}")
# PostHog's token lasts at most 10 minutes and never past GitHub's, which
# lasts about 5, so a long run trades again. This bounds how often.
MAX_TRADES = 5

# Environment -> (PostHog project id, how the text names it). The project is
# never taken from an input.
ENVIRONMENTS = {
    "release-rollout": (117338, "production"),
    "release-rollout-test": (281733, "Dev project"),
}
# The employees cohort, known by id so that no cohort is ever read. The Dev
# project has none, so test runs show employee-only flags as beta.
EMPLOYEE_COHORTS = {117338: frozenset({272761}), 281733: frozenset()}

TAG_RE = re.compile(r"autogpt-platform-(?:beta-)?v([0-9]+)\.([0-9]+)\.([0-9]+)")
KEY_RE = re.compile(r"[A-Za-z0-9_-]{1,400}")
PR_RE = re.compile(r"\s*\(#([0-9]{1,7})\)\s*$")
CITED_RE = re.compile(r"#([0-9]{3,6})\b")
TICKET_RE = re.compile(r"\b(?:SECRT|OPEN|SEC)-[0-9]+\b,?\s*")
WEBHOOK_RE = re.compile(
    r"https://discord\.com/api/(?:v[0-9]{1,2}/)?webhooks/([0-9]{17,20})/([A-Za-z0-9_-]{20,100})"
)
RUN_ID_RE = re.compile(r"[0-9]{1,20}")
COMMIT_RE = re.compile(r"[0-9a-f]{7,40}")
HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")
# A link or image whose text hides its address, as [text](address). The address
# may hold parentheses, one level deep. The text holds no "[", so a long run of
# them isn't read again from each one.
MASKED_LINK_RE = re.compile(
    r"(?<!\\)!?\[((?:\\.|[^\[\]\\\n])*)\]\([^()\n]*(?:\([^()\n]*\)[^()\n]*)*\)"
)
OPEN_BRACKET_RE = re.compile(r"(?<!\\)\\*\[")
# What Discord reads as Markdown inside a line, or a web address, which it links
# as it stands: a backslash in one would break it. An address here ends before a
# square bracket or a backslash, so each of those is escaped wherever it is: a
# link needs a "[" to hide its address behind its text.
MARKDOWN_RE = re.compile(r"(https?://[^\s\\\[\]]*)|[\\*_~|\[\]]", re.IGNORECASE)

STEPS = ("collect", "report")
MODES = ("sheet", "digest")
TO_REFS = {"dev": "refs/remotes/origin/dev", "master": "refs/remotes/origin/master"}

BACKEND = "autogpt_platform/backend/backend"
FLAG_FILE = f"{BACKEND}/util/feature_flag/__init__.py"
FRONTEND_FILE = f"{BACKEND}/util/feature_flag/frontend.py"
EXPERIMENT_FILE = f"{BACKEND}/data/experiments.py"
CATALOG_EXPERTS = "autogpt_platform/catalog/experts"
INTRODUCED_PATHS = (
    f"{BACKEND}/util/feature_flag",
    f"{BACKEND}/util/feature_flag.py",
    EXPERIMENT_FILE,
    CATALOG_EXPERTS,
    "autogpt_platform/frontend/src/services/feature-flags",
)
# As feature_flag_check.py reads it: the indent, the key quoted or not, the value.
ACCESS_FLAG = re.compile(r"""^( *)(["']?)access_flag\2\s*:\s*(.*?)\s*$""")
BARE_NULLS = ("null", "~")  # YAML's null, as the roster reader takes it

FACTS_VERSION = 1
SHEET_HORIZON = datetime.timedelta(days=120)
DIGEST_WINDOW = datetime.timedelta(days=7)
# The week ends at the schedule's own time, Thursday 09:17 UTC (weekday 3,
# Monday being 0), as the workflow's cron "17 9 * * 4". A run that starts
# late still ends its week there, so no change is dropped or counted twice.
DIGEST_CUTOFF = (3, 9, 17)
RELEASE_PAGE_SIZE = 100
MAX_RELEASE_PAGES = 10
FLAG_PAGE_SIZE = 200
MAX_FLAG_PAGES = 50
ACTIVITY_PAGE_SIZE = 100
MAX_ACTIVITY_PAGES = 40
HTTP_TIMEOUT = 20
MAX_BYTES = 20 * 1024 * 1024
TRIES = 3
RETRY_WAIT = 2.0
RATE_LIMIT_TRIES = 3
RATE_LIMIT_BUDGET = 60.0
MESSAGE_BUDGET = 1900
SUPPRESS_EMBEDS = 1 << 2  # Discord's message flag: no preview under a link
MAX_MESSAGES = 12
DESCRIPTION_CHARS = 300
PR_LIST_CAP = 15
HIGHLIGHTS_CHARS = 1500
USER_AGENT = f"DiscordBot (https://github.com/{REPOSITORY}, 1)"
API_USER_AGENT = "autogpt-release-rollout"

# The definition fields whose earlier values the audit trail can restore.
RESTORED_FIELDS = (
    "active",
    "filters",
    "archived",
    "is_remote_configuration",
    "has_encrypted_payloads",
    "evaluation_runtime",
    "evaluation_contexts",
)
# Read by the class rules, but an entry's "before" can't put them back.
UNRESTORED_FIELDS = ("experiment_set", "features")
TRAIL_UNREAD = "The audit trail could not be read; dates and changes are not shown."


class RolloutError(Exception):
    """A failure whose message is fixed text, safe for the public log."""


class Unauthorized(RolloutError):
    """The answer was 401: the credential was refused, or had run out."""


class TransportError(Exception):
    """A request got no HTTP response."""


# --- HTTP ----------------------------------------------------------------------


@dataclasses.dataclass
class Response:
    status: int
    body: bytes
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict)

    def json(self):
        try:
            return json.loads(self.body or b"null")
        except ValueError:
            return None

    def retry_after(self, default: float) -> float:
        """The seconds a 429 asks to wait, from Retry-After, else *default*."""
        for name, value in self.headers.items():
            if name.lower() == "retry-after":
                try:
                    seconds = float(value)
                except (TypeError, ValueError):
                    return default  # an HTTP date; not worth reading here
                return seconds if 0 <= seconds else default
        return default


Transport = Callable[[str, str, Mapping[str, str], "bytes | None"], Response]


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise TransportError()


def urllib_transport(
    method: str, url: str, headers: Mapping[str, str], body: bytes | None
) -> Response:
    # No proxies, no redirects, nothing inherited from the environment.
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _NoRedirects()
    )
    request = urllib.request.Request(
        url, data=body, method=method, headers=dict(headers)
    )
    try:
        with opener.open(request, timeout=HTTP_TIMEOUT) as response:
            return Response(
                response.status, response.read(MAX_BYTES), dict(response.headers)
            )
    except urllib.error.HTTPError as error:
        try:
            data = error.read(MAX_BYTES)
        except Exception:
            data = b""
        return Response(error.code, data, dict(error.headers or {}))
    except Exception:
        # The exception's text could name the URL, which may hold a token.
        raise TransportError() from None


def get_json(
    transport: Transport,
    sleep: Callable[[float], None],
    url: str,
    headers: Mapping[str, str],
    what: str,
):
    """GET *url*, trying again on a server error, a rate limit or no answer."""
    status = None
    for attempt in range(TRIES):
        try:
            response = transport("GET", url, headers, None)
        except TransportError:
            response = None
        if response is not None:
            status = response.status
            if status == 200:
                data = response.json()
                if data is None:
                    raise RolloutError(f"{what} was not JSON.")
                return data
            if status == 401:
                raise Unauthorized(f"{what}: the answer was 401.")
            if status != 429 and status < 500:
                raise RolloutError(f"{what}: the answer was {status}.")
        if attempt + 1 < TRIES:
            sleep(RETRY_WAIT)
    if status is None:
        raise RolloutError(f"{what}: no answer.")
    raise RolloutError(f"{what}: the answer was {status}.")


# --- Collect: the repository and GitHub's releases --------------------------------


class Git:
    def __init__(self, repo: Path):
        self.repo = repo

    def run(self, *args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(self.repo), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode != 0:
            raise RolloutError(f"git {args[0]} failed.")
        return result.stdout

    def show(self, ref: str, path: str) -> str:
        return self.run("show", f"{ref}:{path}")


@dataclasses.dataclass
class Code:
    """The flags one revision of the code declares."""

    names: dict[str, list[str]]  # key -> ["Flag.NAME", ...]
    config: set[str]

    @property
    def keys(self) -> list[str]:
        return sorted(self.names)

    def patterns(self) -> dict[str, re.Pattern]:
        result = {}
        for key, names in self.names.items():
            members = sorted({name.split(".", 1)[1] for name in names if "." in name})
            parts = [
                r"[\"'`]" + re.escape(key) + r"[\"'`]",
                # A roster expert's access_flag, whose YAML value needs no quotes.
                r"access_flag[\"']?\s*:\s*" + _access_value(key) + r"(?![A-Za-z0-9_-])",
            ]
            if members:
                parts.append(
                    r"(?<![A-Za-z0-9_])(?:Flag|FrontendFlag|Experiment)\.(?:"
                    + "|".join(re.escape(member) for member in members)
                    + r")\b"
                )
            result[key] = re.compile("|".join(parts))
        return result


def read_code(git: Git, ref: str) -> Code:
    """The keys declared at *ref*, and which of them carry a value, not a switch.

    feature_flag_check.py's ``declared_flags`` reads the same declarations
    from a checkout, for the CI flag check, and a test keeps the two in step.
    It reports a malformed declaration; this reader skips one, as the check
    fails any pull request that adds it before it can reach a release."""
    flag_tree = _parse(git.show(ref, FLAG_FILE), FLAG_FILE)
    frontend_tree = _parse(git.show(ref, FRONTEND_FILE), FRONTEND_FILE)
    experiment_tree = _parse(git.show(ref, EXPERIMENT_FILE), EXPERIMENT_FILE)
    flags = _members(flag_tree, "Flag", {})
    frontend = _members(frontend_tree, "FrontendFlag", flags)
    experiments = _members(experiment_tree, "Experiment", {})
    names: dict[str, list[str]] = {}
    for enum, members in (
        ("Flag", flags),
        ("FrontendFlag", frontend),
        ("Experiment", experiments),
    ):
        for member, key in members.items():
            names.setdefault(key, []).append(f"{enum}.{member}")
    for key in _access_flags(git, ref):
        names.setdefault(key, [])
    config = (
        {
            flags[m]
            for m in _referenced(flag_tree, "_NON_BOOLEAN_FLAG_VALUES", "Flag", flags)
        }
        | {
            frontend[m]
            for m in _referenced(
                frontend_tree, "PAYLOAD_FLAGS", "FrontendFlag", frontend
            )
        }
        | set(experiments.values())
    )
    return Code(
        names={key: sorted(value) for key, value in names.items()}, config=config
    )


def _parse(text: str, path: str) -> ast.Module:
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError):
        raise RolloutError(f"Could not parse {path}.") from None


def _members(
    tree: ast.Module, class_name: str, known: dict[str, str]
) -> dict[str, str]:
    body = next(
        (
            node.body
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        ),
        None,
    )
    if body is None:
        raise RolloutError(f"{class_name} is not defined where it should be.")
    members: dict[str, str] = {}
    for node in body:
        target, value = _assignment(node)
        if target is None or target.startswith("_"):
            continue
        key = None
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            key = value.value
        elif _is_flag_value(value):
            key = known.get(value.value.attr)
        if key is None or not KEY_RE.fullmatch(key):
            raise RolloutError(f"Could not read the key of {class_name}.{target}.")
        members[target] = key
    if not members:
        raise RolloutError(f"{class_name} has no members.")
    return members


def _assignment(node: ast.stmt) -> tuple[str | None, ast.expr | None]:
    if (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    ):
        return node.targets[0].id, node.value
    if (
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.value is not None
    ):
        return node.target.id, node.value
    return None, None


def _is_flag_value(value) -> bool:
    return (
        isinstance(value, ast.Attribute)
        and value.attr == "value"
        and isinstance(value.value, ast.Attribute)
        and isinstance(value.value.value, ast.Name)
        and value.value.value.id == "Flag"
    )


def _referenced(
    tree: ast.Module, constant: str, enum: str, members: dict[str, str]
) -> set[str]:
    """The members of *enum* that a module-level *constant* names."""
    for node in tree.body:
        target, value = _assignment(node)
        if target != constant or value is None:
            continue
        found = {
            sub.attr
            for sub in ast.walk(value)
            if isinstance(sub, ast.Attribute)
            and isinstance(sub.value, ast.Name)
            and sub.value.id == enum
            and sub.attr in members
        }
        if found:
            return found
    raise RolloutError(f"Could not read {constant}.")


def _access_flags(git: Git, ref: str) -> list[str]:
    try:
        listing = git.run("ls-tree", "--name-only", f"{ref}:{CATALOG_EXPERTS}")
    except RolloutError:
        return []  # a revision from before the catalog
    keys = []
    for name in listing.splitlines():
        if not name.endswith(".yml"):
            continue
        lines = git.show(ref, f"{CATALOG_EXPERTS}/{name}").splitlines()
        root = _root_indent(lines)
        for line in lines:
            match = ACCESS_FLAG.match(line)
            # Only the root mapping's access_flag gates the expert, as the
            # roster loader and the CI flag check read it.
            if not match or len(match.group(1)) != root:
                continue
            value = match.group(3).split(" #", 1)[0].strip()
            # Only a bare null gates nothing; a quoted "null" is a key.
            if value in ("", *BARE_NULLS):
                continue
            value = value.strip("\"'")
            if KEY_RE.fullmatch(value):
                keys.append(value)
    return keys


def _root_indent(lines: list[str]) -> int:
    """How far the root mapping's keys are indented: its first line with content."""
    for line in lines:
        content = line.strip()
        if content and not content.startswith(("#", "---", "%")):
            return len(line) - len(line.lstrip(" "))
    return 0


def parse_tag(tag: str) -> tuple[int, int, int]:
    match = TAG_RE.fullmatch(tag)
    if not match:
        raise RolloutError("The tag is not a platform release tag.")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def resolve_to(git: Git, to: str) -> str:
    if to in TO_REFS:
        ref = TO_REFS[to]
    else:
        parse_tag(to)
        ref = f"refs/tags/{to}"
    git.run("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    return ref


def range_commits(
    git: Git, base: str, head: str, code: Code, introduced: dict
) -> list[dict]:
    """Each pull request's squash commit in *base*..*head*, with the flags it touches."""
    patterns = code.patterns()
    commits = []
    for line in git.run(
        "log", "--no-merges", "--format=%H%x00%s", f"{base}..{head}"
    ).splitlines():
        sha, _, subject = line.partition("\x00")
        match = PR_RE.search(subject)
        if not match:
            continue
        diff = git.run(
            "show", "--format=", "--unified=0", "--no-color", "--no-ext-diff", sha
        )
        changed = "\n".join(
            row
            for row in diff.splitlines()
            if row[:1] in ("+", "-") and not row.startswith(("+++", "---"))
        )
        commits.append(
            {
                "pr": int(match.group(1)),
                "title": subject[: match.start()],
                "touched": sorted(
                    key for key, pattern in patterns.items() if pattern.search(changed)
                ),
                "introduced": sorted(
                    key for key, found in introduced.items() if found.get("sha") == sha
                ),
            }
        )
    return commits


def introduced_by(git: Git, code: Code, head: str) -> dict[str, dict]:
    """The commit that first declared each key in the flag files, and its pull
    request: the oldest commit whose diff adds an enum member set to the key, or
    an access_flag naming it. A longer key that holds it, or a comment that
    quotes it, is not its declaration."""
    found = {}
    for key in code.keys:
        # A POSIX extended regex; a key holds no character special to one.
        whole = (
            f"[\"'`]{key}[\"'`]"
            f"|access_flag[\"']?[[:space:]]*:[[:space:]]*[\"']?{key}([^A-Za-z0-9_-]|$)"
        )
        # -G lists every commit whose added or removed lines match, unlike -S,
        # which misses one that turns a comment quoting the key into its
        # declaration: the count of matches doesn't change.
        log = git.run(
            "log",
            "--no-merges",
            f"-G{whole}",
            "--format=%H%x00%s",
            head,
            "--",
            *INTRODUCED_PATHS,
        )
        declares = _declaration(key)
        for line in reversed(log.splitlines()):  # oldest first
            sha, _, subject = line.partition("\x00")
            diff = git.run(
                "show",
                "--format=",
                "--unified=0",
                "--no-color",
                "--no-ext-diff",
                sha,
                "--",
                *INTRODUCED_PATHS,
            )
            if declares.search(diff):
                match = PR_RE.search(subject)
                found[key] = {"sha": sha, "pr": int(match.group(1)) if match else None}
                break
    return found


def _declaration(key: str) -> re.Pattern:
    """An added diff line that declares *key*: an enum member set to it, or an
    expert's access_flag naming it."""
    quoted = re.escape(key)
    return re.compile(
        r"^\+\s*(?:[A-Za-z_]\w*\s*(?::[^=\n]*)?=\s*[\"'`]" + quoted + r"[\"'`]"
        r"|[\"']?access_flag[\"']?\s*:\s*" + _access_value(key) + r"\s*(?:#.*)?$)",
        re.M,
    )


def _access_value(key: str) -> str:
    """How an access_flag's YAML value names *key*: quoted or not, except that a
    bare null is no key at all, so a key spelled like one needs its quotes."""
    quoted = re.escape(key)
    if key in BARE_NULLS:
        return r"[\"']" + quoted + r"[\"']"
    return r"[\"']?" + quoted + r"[\"']?"


def commit_date(git: Git, ref: str) -> str:
    stamp = git.run("log", "-1", "--format=%cI", ref).strip()
    return _iso(_parse_time(stamp))


def previous_tag(git: Git, tag: str) -> str | None:
    """The platform tag just before *tag*, by version."""
    return _highest_below(git.run("tag", "-l", "autogpt-platform-*").split(), tag)


def _highest_below(tags: list[str], tag: str) -> str | None:
    """The highest-versioned platform tag in *tags* below *tag*'s version."""
    version = parse_tag(tag)
    older = [
        (parse_tag(name), name)
        for name in tags
        if TAG_RE.fullmatch(name) and parse_tag(name) < version
    ]
    return max(older)[1] if older else None


def published_releases(transport: Transport, sleep, token: str) -> list[dict]:
    """Published platform releases, oldest first: no drafts, no prereleases, and
    no tag that was never published as a release. GitHub doesn't say in what
    order it lists releases, so every page is read, up to MAX_RELEASE_PAGES,
    and the list is sorted here."""
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": API_USER_AGENT,
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    releases = []
    for page in range(1, MAX_RELEASE_PAGES + 1):
        data = get_json(
            transport,
            sleep,
            f"{GITHUB_API}/repos/{REPOSITORY}/releases"
            f"?per_page={RELEASE_PAGE_SIZE}&page={page}",
            headers,
            "GitHub's release list",
        )
        if not isinstance(data, list):
            raise RolloutError("GitHub's release list was not a list.")
        releases.extend(release for release in map(_release, data) if release)
        if len(data) < RELEASE_PAGE_SIZE:
            break
    return sorted(releases, key=lambda release: release["published_at"])


def _release(item) -> dict | None:
    if not isinstance(item, dict) or item.get("draft") or item.get("prerelease"):
        return None
    tag = item.get("tag_name")
    published = item.get("published_at")
    if (
        not isinstance(tag, str)
        or not TAG_RE.fullmatch(tag)
        or not isinstance(published, str)
    ):
        return None
    body = item.get("body") if isinstance(item.get("body"), str) else ""
    return {"tag": tag, "published_at": _iso(_parse_time(published)), "body": body}


def previous_release(published: list[dict], tag: str) -> str | None:
    """The published release just before *tag*, by version. A tag between two
    releases that was never published is not one."""
    return _highest_below([release["tag"] for release in published], tag)


def digest_cutoff(now: datetime.datetime) -> datetime.datetime:
    """The last weekly cutoff at or before *now*: where the digest's week ends."""
    weekday, hour, minute = DIGEST_CUTOFF
    day = now - datetime.timedelta(days=(now.weekday() - weekday) % 7)
    cutoff = day.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return cutoff if cutoff <= now else cutoff - datetime.timedelta(days=7)


def highlights(body: str) -> list[str]:
    """The release notes' Highlights section, as published, cut at a line end.
    Its bold text and lists stay. A heading becomes bold text, and a link keeps
    its text only: the digest links the whole notes instead."""
    lines = body.replace("\r\n", "\n").split("\n")
    start = next(
        (
            i
            for i, line in enumerate(lines)
            if re.match(r"^##\s", line) and "highlights" in line.lower()
        ),
        None,
    )
    if start is None:
        return []
    kept: list[str] = []
    size = 0
    for line in lines[start + 1 :]:
        if re.match(r"^##\s", line) or line.strip() == "---":
            break
        text = clean(line).rstrip()
        text = HEADING_RE.sub(lambda m: f"**{m[1].replace('**', '')}**", text)
        text = MASKED_LINK_RE.sub(r"\1", text)
        # One backslash before each "[" left, however many it had: two would
        # show as one, and leave the bracket free to open a link. This goes
        # last, as dropping text can bring two together.
        text = OPEN_BRACKET_RE.sub(r"\\[", text)
        if not text.strip():
            continue
        if size + len(text) + 1 > HIGHLIGHTS_CHARS:
            break
        kept.append(text)
        size += len(text) + 1
    return kept


def collect(
    env: Mapping[str, str], transport: Transport, sleep, now: datetime.datetime, out
) -> int:
    mode = env.get("ROLLOUT_MODE", "")
    if mode not in MODES:
        raise RolloutError("ROLLOUT_MODE must be sheet or digest.")
    path = env.get("ROLLOUT_FACTS_PATH", "")
    if not path:
        raise RolloutError("ROLLOUT_FACTS_PATH is not set.")
    git = Git(Path(env.get("ROLLOUT_REPO") or os.getcwd()))
    facts: dict = {"version": FACTS_VERSION, "mode": mode}
    if mode == "sheet":
        from_tag = env.get("ROLLOUT_FROM_TAG", "")
        if not from_tag:
            raise RolloutError(
                "A sheet needs from_tag, the last release's tag, such as autogpt-platform-beta-v0.12.2."
            )
        parse_tag(from_tag)
        base = f"refs/tags/{from_tag}"
        git.run("rev-parse", "--verify", "--quiet", f"{base}^{{commit}}")
        to = env.get("ROLLOUT_TO") or "dev"
        head = resolve_to(git, to)
        if to not in TO_REFS and parse_tag(to) < parse_tag(from_tag):
            raise RolloutError(
                "The range runs backwards: to is an older release than from_tag."
            )
        code = read_code(git, head)
        introduced = introduced_by(git, code, head)
        commits = range_commits(git, base, head, code, introduced)
        # The commit `to` named when the facts were collected, so a sheet
        # posted later, or posted again, says which tip it covers.
        to_commit = git.run("rev-parse", "--short=10", f"{head}^{{commit}}").strip()
        facts.update(
            from_tag=from_tag,
            from_date=commit_date(git, base),
            to=to,
            to_commit=to_commit,
            commits=commits,
        )
        out(
            f"Collected {len(commits)} pull requests from {from_tag} to {to}, and {len(code.keys)} declared flags."
        )
    else:
        # Production runs the code on master; the test target reads dev's.
        production = env.get("ROLLOUT_ENVIRONMENT") == "release-rollout"
        head = TO_REFS["master" if production else "dev"]
        code = read_code(git, head)
        introduced = introduced_by(git, code, head)
        end = digest_cutoff(now)
        start = end - DIGEST_WINDOW
        published = published_releases(transport, sleep, env.get("GH_TOKEN", ""))
        releases = []
        for release in published:
            if not start <= _parse_time(release["published_at"]) < end:
                continue
            tag = release["tag"]
            previous = previous_release(published, tag) or previous_tag(git, tag)
            commits = (
                range_commits(
                    git, f"refs/tags/{previous}", f"refs/tags/{tag}", code, introduced
                )
                if previous
                else []
            )
            releases.append(
                {
                    "tag": tag,
                    "published_at": release["published_at"],
                    "highlights": highlights(release["body"]),
                    "commits": commits,
                }
            )
        facts.update(window_start=_iso(start), window_end=_iso(end), releases=releases)
        out(
            f"Collected {len(releases)} releases from the week to {_iso(end)}, and {len(code.keys)} declared flags."
        )
    facts.update(
        declared=code.keys,
        config=sorted(code.config),
        introduced={key: value["pr"] for key, value in introduced.items()},
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(facts, indent=1, sort_keys=True), encoding="utf-8")
    return 0


# --- Report: PostHog's flags and the audience of each ------------------------------


@dataclasses.dataclass
class FlagDef:
    id: int
    key: str
    description: str
    state: dict  # the fields the class rules read


@dataclasses.dataclass
class Entry:
    id: str
    item_id: str
    activity: str
    at: datetime.datetime
    changes: list[tuple[str, object]]  # (field, value before)
    # It changed something the class rules read but replay can't put back, so
    # the trail can't say what the flag was before it.
    opaque: bool = False
    name: str = ""  # the flag's key, as PostHog names the entry
    deleted: bool = False  # the flag was deleted

    @property
    def edits_targeting(self) -> bool:
        """Whether it changed something the class rules read."""
        return bool(self.changes) or self.opaque or self.activity == "created"


@dataclasses.dataclass
class Trail:
    entries: list[Entry]
    reaches: datetime.datetime | None  # the oldest moment it is complete from
    read: bool = True
    complete: bool = True  # False when the page limit stopped it short of the horizon


class WorkloadToken:
    """A PostHog token for one project, traded for the job's GitHub OIDC
    token, so no PostHog key is stored. PostHog gives it the scopes of the
    trusted workload that matches this repository and the job's environment.

    Both tokens are masked in the log the moment they arrive.
    """

    def __init__(
        self,
        env: Mapping[str, str],
        project_id: int,
        environment: str,
        transport: Transport,
        sleep,
        out,
    ):
        # GitHub sets both for a job with the id-token: write permission.
        self.request_url = env.get("ACTIONS_ID_TOKEN_REQUEST_URL", "")
        self.request_token = env.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "")
        self.project_id = project_id
        self.environment = environment
        self.transport = transport
        self.sleep = sleep
        self.out = out
        self.value = ""
        self.trades = 0
        self.waited = 0.0  # seconds slept on retries, across every trade

    def get(self) -> str:
        return self.value or self.renew()

    def renew(self) -> str:
        """Trade a fresh OIDC token for a fresh PostHog token."""
        if self.trades >= MAX_TRADES:
            raise RolloutError(
                f"Stopped after trading for {MAX_TRADES} PostHog tokens in one run."
            )
        self.trades += 1
        failure = ""
        for attempt in range(TRIES):
            # A fresh OIDC token for each offer: one PostHog turned away may
            # count as used. Each attempt asks GitHub once, so only this loop
            # tries again.
            oidc_token, failure = self._oidc_token()
            wait = RETRY_WAIT
            if oidc_token is not None:
                response = self._offer(oidc_token)
                failure = "PostHog's token exchange: no answer."
                if response is not None:
                    status = response.status
                    data = response.json()
                    if status == 200:
                        token = (
                            data.get("access_token") if isinstance(data, dict) else None
                        )
                        if not isinstance(token, str) or not TOKEN_RE.fullmatch(token):
                            raise RolloutError(
                                "PostHog's token exchange answer held no usable token."
                            )
                        self.out(f"::add-mask::{token}")
                        self.value = token
                        return token
                    if status != 429 and status < 500:
                        raise RolloutError(self._refusal(status, data))
                    failure = f"PostHog's token exchange: the answer was {status}."
                    if status == 429:
                        # PostHog says how long its rate limit lasts.
                        wait = response.retry_after(RETRY_WAIT)
            # One budget for the whole run, however many tokens it trades for.
            if attempt + 1 == TRIES or self.waited + wait > RATE_LIMIT_BUDGET:
                break
            self.sleep(wait)
            self.waited += wait
        raise RolloutError(failure)

    def _oidc_token(self) -> tuple[str | None, str]:
        """A fresh OIDC token from one request to GitHub, or None and why
        not when GitHub's answer is worth trying again."""
        if not self.request_url.startswith("https://") or not self.request_token:
            raise RolloutError(
                "The job can't ask GitHub for an OIDC token: it needs the id-token: write permission."
            )
        separator = "&" if "?" in self.request_url else "?"
        url = (
            self.request_url
            + separator
            + urllib.parse.urlencode({"audience": POSTHOG_HOST})
        )
        headers = {
            "Authorization": f"Bearer {self.request_token}",
            "Accept": "application/json",
            "User-Agent": API_USER_AGENT,
        }
        try:
            response = self.transport("GET", url, headers, None)
        except TransportError:
            return None, "GitHub didn't answer the OIDC token request."
        if response.status == 429 or response.status >= 500:
            return None, f"GitHub answered {response.status} to the OIDC token request."
        if response.status != 200:
            raise RolloutError(
                f"GitHub answered {response.status} to the OIDC token request."
            )
        data = response.json()
        token = data.get("value") if isinstance(data, dict) else None
        if not isinstance(token, str) or not TOKEN_RE.fullmatch(token):
            raise RolloutError("GitHub's OIDC token answer held no usable token.")
        self.out(f"::add-mask::{token}")
        return token, ""

    def _offer(self, oidc_token: str) -> Response | None:
        """PostHog's answer to one trade, or None if it gave none."""
        body = urllib.parse.urlencode(
            {
                "grant_type": TOKEN_EXCHANGE,
                "subject_token_type": ID_TOKEN,
                "subject_token": oidc_token,
                "resource": f"{POSTHOG_HOST}/api/projects/{self.project_id}",
            }
        ).encode()
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "User-Agent": API_USER_AGENT,
        }
        try:
            return self.transport("POST", POSTHOG_TOKEN_URL, headers, body)
        except TransportError:
            return None

    def _refusal(self, status: int, data) -> str:
        """Fixed text for a refusal. Only PostHog's error code is kept, and
        only when it has the expected form: the rest of the answer can echo
        the job's claims."""
        code = data.get("error_code") if isinstance(data, dict) else None
        if not isinstance(code, str) or not WORKLOAD_ERROR_RE.fullmatch(code):
            return f"PostHog's token exchange: the answer was {status}."
        if code in NOT_TRUSTED:
            return (
                f"PostHog doesn't trust this job ({code}): add a trusted workload "
                f"to project {self.project_id} for {REPOSITORY} in the "
                f"{self.environment} environment."
            )
        return f"PostHog refused the job's OIDC token ({code})."


class PostHog:
    def __init__(
        self, project_id: int, token: WorkloadToken, transport: Transport, sleep
    ):
        self.base = f"{POSTHOG_HOST}/api/projects/{project_id}"
        self.token = token
        self.transport = transport
        self.sleep = sleep

    def _headers(self, token: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "User-Agent": API_USER_AGENT,
        }

    def _get(self, url: str, what: str):
        headers = self._headers(self.token.get())
        try:
            return get_json(self.transport, self.sleep, url, headers, what)
        except Unauthorized:
            # The token lasts minutes, so a 401 most likely means it ran out:
            # trade for a new one and ask once more.
            headers = self._headers(self.token.renew())
            return get_json(self.transport, self.sleep, url, headers, what)

    def flags(self) -> list[FlagDef]:
        """Every flag the project defines, archived ones included. The list
        leaves archived flags out unless asked, and ``archived=true`` returns
        only those, so each kind is read in a pass of its own."""
        flags: dict[int, FlagDef] = {}
        for archived in ("false", "true"):
            for flag in self._flag_pages(archived):
                flags.setdefault(flag.id, flag)
        return list(flags.values())

    def _flag_pages(self, archived: str) -> list[FlagDef]:
        """One pass of the list. Pages go by offset on the fixed host; the
        ``next`` link only says whether there are more."""
        flags: list[FlagDef] = []
        offset = 0
        for _ in range(MAX_FLAG_PAGES):
            url = (
                f"{self.base}/feature_flags/?archived={archived}"
                f"&limit={FLAG_PAGE_SIZE}&offset={offset}"
            )
            data = self._get(url, "PostHog's flag list")
            results = data.get("results") if isinstance(data, dict) else None
            if not isinstance(results, list):
                raise RolloutError("PostHog's flag list was not the expected JSON.")
            for item in results:
                flag = _flag_def(item)
                if flag is not None:
                    flags.append(flag)
            if not results or not data.get("next"):
                return flags
            offset += len(results)
        raise RolloutError(f"PostHog's flag list had more than {MAX_FLAG_PAGES} pages.")

    def activity(self, horizon: datetime.datetime) -> Trail:
        """The flags' audit trail back to *horizon*, newest first."""
        entries: dict[str, Entry] = {}
        oldest = None
        for page in range(1, MAX_ACTIVITY_PAGES + 1):
            url = f"{self.base}/feature_flags/activity/?limit={ACTIVITY_PAGE_SIZE}&page={page}"
            data = self._get(url, "PostHog's audit trail")
            results = data.get("results") if isinstance(data, dict) else None
            if not isinstance(results, list):
                raise RolloutError("PostHog's audit trail was not the expected JSON.")
            for item in results:
                entry = _entry(item)
                if entry is not None:
                    entries.setdefault(entry.id, entry)
                    oldest = entry.at if oldest is None else min(oldest, entry.at)
            if oldest is not None and oldest < horizon:
                return Trail(list(entries.values()), horizon)
            if not results or not data.get("next"):
                # The whole trail: complete back to its oldest entry.
                return Trail(list(entries.values()), oldest)
        return Trail(list(entries.values()), oldest, complete=False)


def _flag_def(item) -> FlagDef | None:
    if (
        not isinstance(item, dict)
        or not isinstance(item.get("key"), str)
        or not isinstance(item.get("id"), int)
    ):
        raise RolloutError("PostHog's flag list held an entry without a key.")
    if item.get("deleted") is True:
        return None
    state = {
        name: item.get(name)
        # Every field the class rules read. Replay restores the first group
        # and stops at the second, so no field is read that replay ignores.
        for name in (*RESTORED_FIELDS, *UNRESTORED_FIELDS)
    }
    description = item.get("name") if isinstance(item.get("name"), str) else ""
    return FlagDef(id=item["id"], key=item["key"], description=description, state=state)


def _entry(item) -> Entry | None:
    if not isinstance(item, dict):
        return None
    created = item.get("created_at")
    if item.get("id") is None or not isinstance(created, str):
        return None
    try:
        at = _parse_time(created)
    except ValueError:
        return None
    detail = item.get("detail") if isinstance(item.get("detail"), dict) else {}
    activity = str(item.get("activity") or "")
    changes = []
    opaque = False
    deleted = activity == "deleted"
    for change in detail.get("changes") or []:
        if not isinstance(change, dict):
            continue
        field = change.get("field")
        if field in RESTORED_FIELDS:
            before = change.get("before")
            if field == "filters" and not isinstance(before, dict):
                opaque = True
            changes.append((field, before))
        elif field in UNRESTORED_FIELDS:
            opaque = True
        elif field == "deleted" and change.get("after") is True:
            deleted = True
    name = detail.get("name")
    return Entry(
        id=str(item["id"]),
        item_id=str(item.get("item_id")),
        activity=activity,
        at=at,
        changes=changes,
        opaque=opaque,
        name=name if isinstance(name, str) else "",
        deleted=deleted,
    )


@dataclasses.dataclass(frozen=True)
class Audience:
    """Who a flag is on for. Two audiences are equal when they reach the same
    people, so ``reason`` takes no part in ``==``: UNDEFINED, CHANGED_DURING_READ
    and any other unknown compare equal. Tell those apart with ``is``."""

    kind: str  # everyone, percent, beta, employees, off, config or unknown
    percent: float = 0
    reason: str = dataclasses.field(default="", compare=False)

    def who(self) -> str:
        return {
            "everyone": "everyone",
            "percent": f"gradual rollout: {_percent_text(self.percent)} of users",
            "beta": "beta: selected users only",
            "employees": "internal: employees only",
            "off": "off",
            "config": "config",
            "unknown": "unknown",
        }[self.kind]


UNDEFINED = Audience(
    "unknown",
    reason="the code reads it and this project doesn't define it, so it runs on its code default",
)
CHANGED_DURING_READ = Audience(
    "unknown",
    reason="it was changed while this was being read, so run it again",
)


def classify(
    key: str, state: dict, config_keys: set[str], cohorts: frozenset[int]
) -> Audience:
    """Who a flag is on for, by fixed rules. Every doubt lands in ``unknown``:
    calling a restricted feature ``everyone`` would announce what users can't get."""
    if key in config_keys:
        return Audience("config")
    filters = state.get("filters")
    if not isinstance(filters, dict):
        return Audience("unknown", reason="its targeting could not be read")
    groups = filters.get("groups", [])
    if _carries_a_value(state, filters):
        return Audience("config")
    # Switched off or archived, it is off for everyone whatever its targeting.
    if state.get("active") is not True or state.get("archived") is True:
        return Audience("off")
    reason = _unknown_reason(state, filters, groups)
    if reason:
        return Audience("unknown", reason=reason)
    live = [group for group in groups if _percent(group) > 0]
    if not live:
        return Audience("off")
    unfiltered = [_percent(group) for group in live if not group.get("properties")]
    if unfiltered and max(unfiltered) >= 100:
        return Audience("everyone")
    if unfiltered:
        return Audience("percent", percent=max(unfiltered))
    if all(_has_cohort(group, cohorts) for group in live):
        return Audience("employees")
    return Audience("beta")


def _carries_a_value(state: dict, filters: dict) -> bool:
    multivariate = filters.get("multivariate")
    variants = multivariate.get("variants") if isinstance(multivariate, dict) else None
    payloads = filters.get("payloads")
    return bool(
        variants
        or (
            isinstance(payloads, dict)
            and any(value not in (None, "", "null") for value in payloads.values())
        )
        or state.get("is_remote_configuration") is True
        or state.get("has_encrypted_payloads") is True
    )


def _unknown_reason(state: dict, filters: dict, groups) -> str:
    if not isinstance(groups, list) or not all(
        isinstance(group, dict) and isinstance(group.get("properties", []), list)
        for group in groups
    ):
        return "its targeting could not be read"
    if filters.get("version") == 2:
        return "it uses PostHog's newer rules format"
    if state.get("evaluation_runtime") == "client":
        return "it is evaluated in the browser only"
    if state.get("evaluation_contexts"):
        return "it is evaluated only in some contexts"
    if filters.get("early_exit") and len(groups) > 1:
        # PostHog then stops at the first condition whose properties match,
        # even when its rollout leaves the user out, so a later 100% condition
        # may never be reached.
        return "it stops at the first condition that matches"
    if any(
        filters.get(name) for name in ("super_groups", "holdout", "holdout_groups")
    ) or any(state.get(name) for name in ("features", "experiment_set")):
        return "it is tied to an early-access feature, a holdout or an experiment"
    if filters.get("aggregation_group_type_index") is not None or any(
        group.get("aggregation_group_type_index") is not None for group in groups
    ):
        return "it targets groups, not users"
    for group in groups:
        if group.get("variant"):
            return "a condition forces a variant"
        percent = group.get("rollout_percentage", 100)
        if percent is not None and (
            isinstance(percent, bool)
            or not isinstance(percent, (int, float))
            or not 0 <= percent <= 100
        ):
            return "a rollout percentage could not be read"
        for prop in group.get("properties", []):
            if not isinstance(prop, dict):
                return "its targeting could not be read"
            kind = prop.get("type")
            if kind == "flag":
                return "it depends on another flag"
            if kind not in ("person", "cohort"):
                return "a condition is on something other than the user"
            if kind == "cohort" and prop.get("operator") not in (None, "in"):
                return "a condition excludes a cohort"
            if kind == "person" and prop.get("key") in ("environment", "is_anonymous"):
                return "a condition depends on the deployment or on signing in"
    return ""


def _percent(group: dict) -> float:
    percent = group.get("rollout_percentage", 100)
    return 100 if percent is None else percent


def _percent_text(percent: float) -> str:
    """A rollout to one decimal, never shown as 0% while it reaches anyone or as
    100% while it leaves anyone out."""
    shown = round(percent, 1)
    if 0 < percent and shown == 0:
        return "under 0.1%"
    if percent < 100 and shown == 100:
        return "over 99.9%"
    return f"{shown:g}%"


def _has_cohort(group: dict, cohorts: frozenset[int]) -> bool:
    for prop in group.get("properties", []):
        if prop.get("type") == "cohort":
            try:
                if int(prop.get("value")) in cohorts:
                    return True
            except (TypeError, ValueError):
                continue
    return False


@dataclasses.dataclass
class Change:
    """A flag's audience now, and what the audit trail says about it."""

    now: Audience
    since: str  # "since 2026-12-05", "since before 2026-08-09" or "since unknown"
    changed_at: datetime.datetime | None = None
    before: Audience | None = None


def history(
    flag: FlagDef,
    trail: Trail,
    config_keys: set[str],
    cohorts: frozenset[int],
    read_at: datetime.datetime,
) -> Change:
    """Since when *flag* has had its current audience, walking the trail back.
    *read_at* is when the flag list began to be read; a change after it may or
    may not be in the list, so the flag is unknown."""
    state = dict(flag.state)
    now = classify(flag.key, state, config_keys, cohorts)
    if not trail.read:
        return Change(now, "since unknown")
    entries = _entries_for(flag, trail)
    if _changed_after(entries, read_at):
        return Change(CHANGED_DURING_READ, "since unknown")
    for entry in entries:
        if entry.activity == "created":
            # Before it existed in PostHog, the code ran on its default.
            return Change(now, f"since {_day(entry.at)}", entry.at, UNDEFINED)
        if entry.opaque:
            return Change(now, f"since {_day(entry.at)} or earlier")
        for field, before in entry.changes:
            state[field] = before
        earlier = classify(flag.key, state, config_keys, cohorts)
        if earlier != now:
            return Change(now, f"since {_day(entry.at)}", entry.at, earlier)
    if trail.reaches is None:
        return Change(now, "since unknown")
    return Change(now, f"since before {_day(trail.reaches)}")


def edited_since(flag: FlagDef, trail: Trail, since: datetime.datetime) -> bool:
    """Whether the trail shows *flag*'s targeting or value changing after *since*."""
    return any(
        entry.at >= since and entry.edits_targeting
        for entry in _entries_for(flag, trail)
    )


@dataclasses.dataclass
class Week:
    start: Audience
    end: Audience
    # Each change of audience as (at, from, to), newest first.
    moves: list[tuple[datetime.datetime, Audience, Audience]]
    edits: int  # entries in the window that changed what the class rules read
    readable: bool = True


def week(
    flag: FlagDef,
    trail: Trail,
    start: datetime.datetime,
    end: datetime.datetime,
    read_at: datetime.datetime,
    config_keys: set[str],
    cohorts: frozenset[int],
) -> Week:
    """A flag's audience at *start* and at *end*, each change of audience between,
    newest first, and how many edits there were. The week holds *start* and
    stops short of *end*, so the next week starts at the same moment without
    counting it twice. Entries from *end* to *read_at*, when the flag list began
    to be read, are undone without being counted. A change after *read_at* may
    or may not be in the list, so the week can't be told."""
    state = dict(flag.state)
    audience = classify(flag.key, state, config_keys, cohorts)
    entries = _entries_for(flag, trail)
    if _changed_after(entries, read_at):
        return Week(audience, audience, [], 0, readable=False)
    at_end: Audience | None = None
    moves: list[tuple[datetime.datetime, Audience, Audience]] = []
    edits = 0
    for entry in entries:
        if entry.at < start:
            break
        in_window = entry.at < end
        if in_window and at_end is None:
            at_end = audience
        if entry.activity == "created":
            if in_window:
                edits += 1
                moves.append((entry.at, UNDEFINED, audience))
            audience = UNDEFINED
            break
        if entry.opaque:
            return Week(audience, at_end or audience, [], 0, readable=False)
        for field, before in entry.changes:
            state[field] = before
        earlier = classify(flag.key, state, config_keys, cohorts)
        if in_window and entry.changes:
            edits += 1
            if earlier != audience:
                moves.append((entry.at, earlier, audience))
        audience = earlier
    return Week(audience, audience if at_end is None else at_end, moves, edits)


def _entries_for(flag: FlagDef, trail: Trail) -> list[Entry]:
    return sorted(
        (entry for entry in trail.entries if entry.item_id == str(flag.id)),
        key=lambda entry: entry.at,
        reverse=True,
    )


def _changed_after(entries: list[Entry], read_at: datetime.datetime) -> bool:
    return any(entry.at > read_at and entry.edits_targeting for entry in entries)


# --- The text -----------------------------------------------------------------


# The posts are Discord Markdown, built as blocks: a flag with its details, or a
# heading with the first thing under it. messages() never parts a block that
# fits one message.


def clean(text: str) -> str:
    """Outside-written text without control or format characters, backticks,
    mentions or angle brackets."""
    text = "".join(
        ch
        for ch in text.replace("\t", " ")
        if ch == "\n" or unicodedata.category(ch) not in ("Cc", "Cf", "Co", "Cs")
    )
    # A zero-width space after each @, so none of them names anyone.
    return (
        text.replace("`", "").replace("@", "@\u200b").replace("<", "").replace(">", "")
    )


def inert(text: str) -> str:
    """One clean line with Discord's Markdown switched off, so that a flag's
    description can't open a heading, a list, a link or bold text."""
    text = MARKDOWN_RE.sub(
        lambda match: match[0] if match[1] else f"\\{match[0]}", text
    )
    # What opens a heading or a list, only at the start of a line.
    text = re.sub(r"^([#+-])", r"\\\1", text)
    return re.sub(r"^(\d+)(?=\.\s)", r"\1\\", text)


def one_line(text: str, limit: int) -> str:
    text = " ".join(clean(text).split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def describe(flag: FlagDef | None) -> str:
    text = TICKET_RE.sub("", flag.description if flag else "").strip()
    return inert(one_line(text, DESCRIPTION_CHARS)) if text else "(no description)"


def cited(flag: FlagDef | None) -> list[int]:
    return sorted(
        {int(number) for number in CITED_RE.findall(flag.description if flag else "")}
    )


def pr_list(numbers: list, suffix: Callable[[int], str] = lambda number: "") -> str:
    numbers = list(numbers)
    if not numbers:
        return "none"
    shown = [f"#{number}{suffix(number)}" for number in numbers[:PR_LIST_CAP]]
    if len(numbers) > PR_LIST_CAP:
        shown.append(f"+{len(numbers) - PR_LIST_CAP} more")
    return ", ".join(shown)


def plural(number: int, thing: str) -> str:
    return f"{number} {thing}{'' if number == 1 else 's'}"


def bullet(first: str, *details: str) -> str:
    """A list item, with its details as items under it."""
    return "\n".join([f"- {first}", *(f"  - {detail}" for detail in details)])


def section(heading: str, entries: list[str]) -> list[str]:
    """Blocks for a heading and its entries, the heading with the first one."""
    first, *rest = entries or ["- none"]
    return [f"### {heading}\n{first}", *rest]


def labelled(label: str, entries: list[str]) -> list[str]:
    """As section(), under a bold label. With no entries, the label's own line
    says none."""
    if not entries:
        return [f"**{label}:** none"]
    return [f"**{label}:**\n{entries[0]}", *entries[1:]]


@dataclasses.dataclass
class Context:
    facts: dict
    flags: dict[str, FlagDef]
    trail: Trail
    where: str
    cohorts: frozenset[int]
    now: datetime.datetime

    @property
    def declared(self) -> list[str]:
        return [key for key in self.facts["declared"] if KEY_RE.fullmatch(key)]

    @property
    def config_keys(self) -> set[str]:
        return set(self.facts["config"])

    def unread_by_code(self) -> list[str]:
        declared = set(self.declared)
        # PostHog's keys are posted as code, so they must be keys and nothing more.
        return sorted(
            key for key in self.flags if key not in declared and KEY_RE.fullmatch(key)
        )

    def head(self) -> list[str]:
        if not self.trail.read:
            return [f"**{TRAIL_UNREAD}**"]
        if not self.trail.complete and self.trail.reaches is not None:
            return [
                f"**The audit trail could be read back to {_day(self.trail.reaches)} only; earlier changes are not shown.**"
            ]
        return []


def sheet_blocks(ctx: Context) -> list[str]:
    facts = ctx.facts
    commits = facts["commits"]
    touched: dict[str, list[int]] = {}
    introduced_here: dict[str, set[int]] = {}
    for commit in commits:
        for key in commit["touched"]:
            touched.setdefault(key, []).append(commit["pr"])
        for key in commit["introduced"]:
            touched.setdefault(key, []).append(commit["pr"])
            introduced_here.setdefault(key, set()).add(commit["pr"])
    since_release = _parse_time(facts["from_date"])
    restricted, turned_on, unknown = [], [], []
    config = 0
    config_changes = 0

    def mentions(key: str, prs: list[int]) -> str:
        return "PRs in this release whose code mentions it: " + pr_list(
            prs,
            lambda number: (
                " (introduced)"
                if number in introduced_here.get(key, ())
                else " (touched)"
            ),
        )

    for key in ctx.declared:
        flag = ctx.flags.get(key)
        prs = sorted(set(touched.get(key, [])))
        if flag is None:
            unknown.append(
                bullet(
                    f"`{key}`: {UNDEFINED.reason}", describe(None), mentions(key, prs)
                )
            )
            continue
        change = history(flag, ctx.trail, ctx.config_keys, ctx.cohorts, ctx.now)
        audience = change.now
        if audience.kind == "config":
            config += 1
            config_changes += edited_since(flag, ctx.trail, since_release)
            continue
        if audience.kind == "unknown":
            unknown.append(
                bullet(
                    f"`{key}`: {audience.reason}", describe(flag), mentions(key, prs)
                )
            )
            continue
        if audience.kind == "everyone":
            if (
                change.changed_at
                and change.changed_at >= since_release
                and change.before
            ):
                turned_on.append(
                    bullet(
                        f"`{key}`, **everyone**, {change.since}, was {_was(change.before)}",
                        describe(flag),
                        f"Shipped in {pr_list(_shipped(key, prs, facts))}",
                    )
                )
            continue
        behind = [mentions(key, prs)]
        if facts["introduced"].get(key):
            behind.append(f"introduced by #{facts['introduced'][key]}")
        if cited(flag):
            behind.append(f"cited: {pr_list(cited(flag))}")
        restricted.append(
            bullet(
                f"`{key}`, **{audience.who()}**, {change.since}",
                describe(flag),
                "; ".join(behind),
            )
        )
    for key in ctx.unread_by_code():
        flag = ctx.flags[key]
        if classify(key, flag.state, ctx.config_keys, ctx.cohorts).kind == "config":
            config += 1
    to_commit = facts.get("to_commit")
    at = (
        f" at `{to_commit}`"
        if isinstance(to_commit, str) and COMMIT_RE.fullmatch(to_commit)
        else ""
    )
    unread = ", ".join(f"`{key}`" for key in ctx.unread_by_code())
    return [
        *ctx.head(),
        "## Rollout sheet\n"
        f"`{facts['from_tag']}` to `{facts['to']}`{at}, {ctx.where}, read {ctx.now:%Y-%m-%d %H:%M} UTC\n"
        # Small print to a person; the release-notes agent reads it all.
        f"-# The {ctx.where} feature flags that are not on for everyone, read from PostHog and the code. "
        "A change belongs to one of them when its code mentions the flag, and also when it is plainly "
        "about the feature the flag's description names, even if its code never mentions the flag. "
        "Finding no flag for a change doesn't prove it is live for everyone: when you can't tell "
        "whether a change belongs to one of them, list it in your Flag check for the release lead "
        "to confirm instead of calling it live.",
        # The long list goes last: past the message cap the end is cut, and
        # the sections the release lead must act on are the short ones.
        *section(
            f"Turned on for everyone since {facts['from_tag']} ({since_release:%Y-%m-%d})",
            turned_on,
        ),
        *section("Unknown, check by hand", unknown),
        f"### Other flags\n- Defined in PostHog, no code reads it: {unread or 'none'}\n"
        f"- Config flags: {config}, with {plural(config_changes, 'config change')} since {facts['from_tag']}",
        *section("Not on for everyone", restricted),
    ]


def _route(span: Week) -> str:
    """Each audience a flag had through the week, oldest first."""
    stops = [span.moves[-1][1]] + [to for _, _, to in reversed(span.moves)]
    return " to ".join(f"**{_was(stop)}**" for stop in stops)


def _was(before: Audience) -> str:
    if before is UNDEFINED:
        return "not defined in PostHog, so on its code default"
    return before.who()


def _shipped(key: str, prs: list[int], facts: dict) -> list[int]:
    first = facts["introduced"].get(key)
    return sorted(set(prs) | ({first} if first else set()))


def digest_blocks(ctx: Context) -> list[str]:
    facts = ctx.facts
    start = _parse_time(facts["window_start"])
    end = _parse_time(facts["window_end"])
    blocks = ctx.head() + [f"## Shipped, {_short(start)} to {_short(end)}"]
    releases = facts["releases"]
    if not releases:
        blocks.append("Nothing was released this week.")
    for release in releases:
        version = ".".join(str(part) for part in parse_tag(release["tag"]))
        when = _parse_time(release["published_at"])
        title = (
            f"### [AutoGPT Platform v{version}]({RELEASE_URL}{release['tag']})\n"
            f"Released {_long(when)}, {plural(len(release['commits']), 'PR')}"
        )
        # Its Highlights, as published.
        first, rest = release["highlights"][:1], release["highlights"][1:]
        blocks += ["\n".join([title, *first]), *rest]
    on, off, changed, back, edited = [], [], [], [], []
    config_changes = 0
    undefined = [key for key in ctx.declared if key not in ctx.flags]
    unknown = []
    spans: dict[str, Week] = {}
    for key in ctx.declared:
        flag = ctx.flags.get(key)
        if flag is None:
            if _deleted_in(key, ctx.trail, end):
                # Deleted after the week ended, so it was still defined then,
                # with an audience the deletion's entry doesn't hold.
                undefined.remove(key)
                unknown.append(key)
                continue
            deleted = _deleted_in(key, ctx.trail, start, end)
            if deleted:
                changed.append(
                    bullet(
                        f"`{key}`, deleted from PostHog on {_long(deleted)}, so it now runs on its code default"
                    )
                )
            continue
        span = week(flag, ctx.trail, start, end, ctx.now, ctx.config_keys, ctx.cohorts)
        spans[key] = span
        if span.end is UNDEFINED:
            continue  # created after the window closed: next week's
        if not span.readable or span.end.kind == "unknown":
            unknown.append(key)
            continue
        if span.end.kind == "config":
            config_changes += bool(span.edits)
            continue
        if not span.moves:
            if span.edits:
                edited.append(key)
            continue
        when = _long(span.moves[0][0])
        times = (
            f", {len(span.moves)} changes of audience" if len(span.moves) > 1 else ""
        )
        if span.start == span.end:
            back.append(
                bullet(f"`{key}`, {_route(span)}, last on {when}", describe(flag))
            )
        elif span.end.kind == "everyone":
            shipped = pr_list(_shipped(key, _release_prs(key, releases), facts))
            on.append(
                bullet(
                    f"`{key}` on {when} (was {_was(span.start)}{times})",
                    describe(flag),
                    f"Shipped in {shipped}",
                )
            )
        elif span.end.kind == "off" and span.moves[0][1] is not UNDEFINED:
            # Its last change turned it off. A flag created off this week
            # turned nothing off that PostHog knew of, so it goes with the
            # other changes, from its code default.
            off.append(
                bullet(
                    f"`{key}` on {when} (was {_was(span.start)}{times})", describe(flag)
                )
            )
        else:
            changed.append(
                bullet(
                    f"`{key}`, from **{_was(span.start)}** to **{span.end.who()}** on {when}{times}",
                    describe(flag),
                )
            )
    read = ctx.trail.read
    reaches = ctx.trail.reaches
    # The week's end is replayed from the trail's newest entries. When they
    # don't reach back to it, a replay could stop at a passing audience, so
    # the list says who has each flag as read instead.
    as_read_now = not read or (
        not ctx.trail.complete and (reaches is None or reaches > end)
    )
    restricted = []
    prs_in_releases = set()
    for key in ctx.declared:
        prs = _release_prs(key, releases)
        if not prs:
            continue
        # Who had it when the week ended, not when it was read. Every flag not
        # known to be on for everyone is listed, a doubtful one as such, so
        # no release PR behind it drops out of sight.
        span = spans.get(key)
        flag = ctx.flags.get(key)
        if as_read_now:
            now = (
                classify(key, flag.state, ctx.config_keys, ctx.cohorts)
                if flag
                else UNDEFINED
            )
            if now.kind in ("everyone", "config"):
                continue
            who = _was(now)
        elif span is None:
            # Not in PostHog now: unknown if it was deleted after the week
            # ended, and otherwise on its code default.
            who = "unknown" if key in unknown else _was(UNDEFINED)
        elif not span.readable:
            who = "unknown"
        elif span.end is UNDEFINED:
            who = _was(UNDEFINED)
        elif span.end.kind in ("everyone", "config"):
            continue
        else:
            who = span.end.who()
        restricted.append(bullet(f"`{key}`, **{who}**: {pr_list(prs)}"))
        prs_in_releases.update(prs)
    which = "this release" if len(releases) == 1 else "these releases"
    unread = ctx.unread_by_code()
    # A trail cut short by the page limit misses the week's first changes, so
    # its rows would start the week from the wrong audience.
    full = read and ctx.trail.complete
    if full:
        changes = [
            *labelled("Turned on for everyone", on),
            *labelled("Turned off", off),
            *labelled("Audience changed", changed),
            *labelled("Changed and changed back", back),
        ]
    elif not read:
        # Without the trail every week would look quiet, so say so instead.
        changes = ["Not shown, as the audit trail could not be read."]
    else:
        changes = [
            "Not shown, as the audit trail reaches back only to "
            f"{_day(reaches) if reaches else 'an unknown day'}, after the week began."
        ]
    blocks += section("Changes of audience", changes)
    if releases:
        when = ", as read now" if as_read_now else ""
        blocks += section(
            f"In {which} but not known to be on for everyone{when}",
            [
                "\n".join(
                    [
                        f"{plural(len(restricted), 'flag')}, {plural(len(prs_in_releases), 'PR')}",
                        *restricted[:1],
                    ]
                ),
                *restricted[1:],
            ],
        )
    counts = [
        f"Config changes: {config_changes if full else 'not counted'}",
        f"Not defined in PostHog, so on their code default: {len(undefined)}{_keys(undefined)}",
        f"Unknown: {len(unknown)}{_keys(sorted(set(unknown)))}",
        f"Defined in PostHog, no code reads it: {len(unread)}{_keys(unread)}",
    ]
    if full:
        counts.insert(
            0, f"Targeting edited without a class change: {len(edited)}{_keys(edited)}"
        )
    return blocks + section("Other flags", [bullet(line) for line in counts])


def _deleted_in(
    key: str,
    trail: Trail,
    start: datetime.datetime,
    end: datetime.datetime | None = None,
) -> datetime.datetime | None:
    """When a flag named *key* was last deleted from *start* on, and before
    *end* when given. A deleted flag leaves PostHog's list, but its entries
    keep the key."""
    return max(
        (
            entry.at
            for entry in trail.entries
            if entry.deleted
            and entry.name == key
            and start <= entry.at
            and (end is None or entry.at < end)
        ),
        default=None,
    )


def _release_prs(key: str, releases: list[dict]) -> list[int]:
    return sorted(
        {
            commit["pr"]
            for release in releases
            for commit in release["commits"]
            if key in commit["touched"] or key in commit["introduced"]
        }
    )


def _keys(keys: list[str]) -> str:
    return f" ({', '.join(f'`{key}`' for key in keys)})" if keys else ""


# --- Discord --------------------------------------------------------------------


def utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


@dataclasses.dataclass
class Row:
    """A line of a post, or a piece of one too long for a message."""

    text: str
    line: int  # its number in the whole post
    # The line its block starts at, or its own when no message holds the block.
    together: int
    need: int  # the room to ask for before starting it


def messages(blocks: list[str], title: str) -> list[str]:
    """The blocks as messages under Discord's cap. A block that fits one message
    is never parted: it moves to the next one whole, and past the last one it is
    cut whole. A longer one is cut at line ends, and inside a line only when
    that line is longer than a message."""
    whole = "\n".join(blocks)
    if utf16_len(whole) <= MESSAGE_BUDGET:
        return [whole]
    room = MESSAGE_BUDGET - utf16_len(_part(title, MAX_MESSAGES, MAX_MESSAGES))
    lines = sum(block.count("\n") + 1 for block in blocks)
    groups: list[list[Row]] = []
    current: list[Row] = []
    size = 0
    for row in _rows(blocks, room):
        if current and size + row.need > room:
            groups.append(current)
            current, size = [], 0
        current.append(row)
        size += utf16_len(row.text) + 1
        # The message being filled is past the cap: everything from here on is
        # cut, so stop splitting it.
        if len(groups) == MAX_MESSAGES:
            break
    if current:
        groups.append(current)
    bodies = ["\n".join(row.text for row in group) for group in groups]
    if len(groups) > MAX_MESSAGES:
        last = groups[MAX_MESSAGES - 1]
        first_cut = groups[MAX_MESSAGES][0].line
        while last and (
            sum(utf16_len(row.text) + 1 for row in last)
            + utf16_len(_cut_notice(lines - first_cut))
            + 1
            > room
        ):
            first_cut = last[-1].together
            last = [row for row in last if row.line < first_cut]
        kept = [row.text for row in last] + [_cut_notice(lines - first_cut)]
        bodies[MAX_MESSAGES - 1 :] = ["\n".join(kept)]
    return [
        _part(title, number, len(bodies)) + body
        for number, body in enumerate(bodies, 1)
    ]


def _part(title: str, number: int, total: int) -> str:
    """The small print over each message of a post that takes several."""
    return f"-# {title}, part {number} of {total}\n"


def _rows(blocks: list[str], room: int) -> Iterator[Row]:
    """Each line, in pieces that fit a message. The first line of a block that
    fits one asks for the whole block's room. A piece that fills a message alone
    is one unit over the room with its line end, so whatever comes next starts
    anew."""
    line = 0
    for block in blocks:
        start = line
        whole = utf16_len(block) + 1
        fits = whole <= room
        for text in block.split("\n"):
            for piece in _pieces(text, room):
                need = whole if fits and line == start else utf16_len(piece) + 1
                yield Row(piece, line, start if fits else line, need)
            line += 1


def _pieces(line: str, room: int) -> Iterator[str]:
    """*line* in pieces of at most *room* UTF-16 units, one at a time, measured
    in one pass and never cut inside a character, or between a backslash and
    what it escapes. The caller stops asking once the messages are full, so the
    rest of a long line is never cut up."""
    if utf16_len(line) <= room:
        yield line
        return
    start, size = 0, 0
    for index, char in enumerate(line):
        units = 2 if ord(char) > 0xFFFF else 1
        if size + units > room:
            piece = line[start:index]
            # After an odd number of backslashes, the last one escapes *char*.
            size = (len(piece) - len(piece.rstrip("\\"))) % 2
            yield line[start : index - size]
            start = index - size
        size += units
    yield line[start:]


def _cut_notice(lines: int) -> str:
    """How many lines, counting one shown only in part, didn't fit."""
    return f"Cut: {lines} more lines"


class Webhook:
    def __init__(self, url: str, transport: Transport, sleep):
        match = WEBHOOK_RE.fullmatch(url)
        if not match:
            raise RolloutError(
                "DISCORD_ROLLOUT_WEBHOOK_URL is not a Discord webhook URL."
            )
        self.token = match.group(2)
        self.url = f"{DISCORD_API}/webhooks/{match.group(1)}/{match.group(2)}?wait=true"
        self.transport = transport
        self.sleep = sleep

    def mask(self, out) -> None:
        out(f"::add-mask::{self.token}")

    def send(self, content: str) -> None:
        body = json.dumps(
            {
                "content": content,
                "allowed_mentions": {"parse": []},
                "flags": SUPPRESS_EMBEDS,
            }
        ).encode()
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        waited = 0.0
        for attempt in range(RATE_LIMIT_TRIES):
            try:
                response = self.transport("POST", self.url, headers, body)
            except TransportError:
                raise RolloutError("Discord did not answer.") from None
            if response.status == 200:
                return
            if response.status != 429:
                raise RolloutError(f"Discord answered {response.status}.")
            data = response.json()
            retry_after = data.get("retry_after") if isinstance(data, dict) else None
            if not isinstance(retry_after, (int, float)) or retry_after < 0:
                retry_after = 1.0
            if (
                attempt + 1 == RATE_LIMIT_TRIES
                or waited + retry_after > RATE_LIMIT_BUDGET
            ):
                break
            self.sleep(float(retry_after))
            waited += float(retry_after)
        raise RolloutError("Discord kept rate-limiting the post.")


def run_link(env: Mapping[str, str]) -> str:
    run_id = env.get("GITHUB_RUN_ID", "")
    if env.get("GITHUB_REPOSITORY") == REPOSITORY and RUN_ID_RE.fullmatch(run_id):
        return f"https://github.com/{REPOSITORY}/actions/runs/{run_id}"
    return "(no run link)"


def report(
    env: Mapping[str, str], transport: Transport, sleep, now: datetime.datetime, out
) -> int:
    environment = env.get("ROLLOUT_ENVIRONMENT", "")
    if environment not in ENVIRONMENTS:
        raise RolloutError(
            "ROLLOUT_ENVIRONMENT must be release-rollout or release-rollout-test."
        )
    facts = _load_facts(env.get("ROLLOUT_FACTS_PATH", ""))
    mode = facts["mode"]
    project_id, where = ENVIRONMENTS[environment]
    webhook_url = env.get("DISCORD_ROLLOUT_WEBHOOK_URL", "").strip()
    if not webhook_url:
        out(
            f"::notice::{environment} has no DISCORD_ROLLOUT_WEBHOOK_URL secret, so nothing was read or posted."
        )
        return 0
    webhook = Webhook(webhook_url, transport, sleep)
    webhook.mask(out)
    # The first read trades for the token, so a refusal is posted like any
    # other failure to read the flag list.
    token = WorkloadToken(env, project_id, environment, transport, sleep, out)
    posthog = PostHog(project_id, token, transport, sleep)
    try:
        flags = {flag.key: flag for flag in posthog.flags()}
    except RolloutError as error:
        out(f"::error::{error}")
        webhook.send(f"**The {mode} could not be built.** {error} Run: {run_link(env)}")
        return 1
    # A sheet reads back at least to its range's start, so a flag switched on
    # for everyone since then is never missed for lack of trail.
    horizon = (
        min(now - SHEET_HORIZON, _parse_time(facts["from_date"]))
        if mode == "sheet"
        else _parse_time(facts["window_start"])
    )
    try:
        trail = posthog.activity(horizon)
    except RolloutError as error:
        out(f"::warning::{error} {TRAIL_UNREAD}")
        trail = Trail([], None, read=False)
    ctx = Context(facts, flags, trail, where, EMPLOYEE_COHORTS[project_id], now)
    if mode == "sheet":
        posts = messages(sheet_blocks(ctx), "Rollout sheet")
    else:
        posts = messages(digest_blocks(ctx), "Weekly digest")
    for number, content in enumerate(posts, 1):
        try:
            webhook.send(content)
        except RolloutError as error:
            line = f"{error} The {mode} may be partly posted: {number - 1} of {len(posts)} messages went out."
            out(f"::error::{line}")
            _summary(env, line)
            return 1
    line = f"Posted the {mode} to {environment}: {len(posts)} messages, {len(flags)} flags read."
    out(line)
    _summary(env, line)
    return 0


def _summary(env: Mapping[str, str], line: str) -> None:
    path = env.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"### Rollout sheet and digest\n\n{line}\n")


def _load_facts(path: str) -> dict:
    try:
        facts = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise RolloutError(
            "The facts file from the collect step could not be read."
        ) from None
    if (
        not isinstance(facts, dict)
        or facts.get("version") != FACTS_VERSION
        or facts.get("mode") not in MODES
    ):
        raise RolloutError(
            "The facts file from the collect step is not the expected version."
        )
    return facts


# --- Dates and the entry point ----------------------------------------------------


def _parse_time(text: str) -> datetime.datetime:
    value = datetime.datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=datetime.timezone.utc)
    return value.astimezone(datetime.timezone.utc)


def _iso(value: datetime.datetime) -> str:
    return value.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _day(value: datetime.datetime) -> str:
    return value.strftime("%Y-%m-%d")


def _short(value: datetime.datetime) -> str:
    return f"{value.day} {value:%b}"


def _long(value: datetime.datetime) -> str:
    return f"{value:%a} {value.day} {value:%b}"


def run(
    env: Mapping[str, str],
    *,
    transport: Transport = urllib_transport,
    sleep: Callable[[float], None] = time.sleep,
    now: datetime.datetime | None = None,
    out: Callable[[str], None] = print,
) -> int:
    moment = now or datetime.datetime.now(datetime.timezone.utc)
    step = env.get("ROLLOUT_STEP", "")
    try:
        if step == "collect":
            return collect(env, transport, sleep, moment, out)
        if step == "report":
            return report(env, transport, sleep, moment, out)
        out("::error::ROLLOUT_STEP must be collect or report.")
        return 2
    except RolloutError as error:
        out(f"::error::{error}")
        return 1
    except Exception as error:
        # An unexpected error's message could quote PostHog or a pull request.
        out(f"::error::Unexpected {type(error).__name__}; no details are logged.")
        return 1


if __name__ == "__main__":
    sys.exit(run(os.environ))
