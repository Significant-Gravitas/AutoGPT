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
  everyone, and which pull requests in a release range touch each one. The
  release lead pastes it under GitHub's generated notes.
- The weekly digest (ROLLOUT_MODE=digest) says what shipped in the last seven
  days: what each release led with, and every flag whose audience changed.

Each is one short message, as people read it on a phone: names and numbers, and
no line that has nothing to say.

Python's standard library only. Nothing taken from PostHog, a pull request or
the release notes is printed to the log. Runbook: docs/engineering/release-rollout.md
"""

from __future__ import annotations

import ast
import dataclasses
import datetime
import itertools
import json
import os
import re
import subprocess
import sys
import textwrap
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Mapping

REPOSITORY = "Significant-Gravitas/AutoGPT"
RELEASES_URL = f"https://github.com/{REPOSITORY}/releases"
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
WEBHOOK_RE = re.compile(
    r"https://discord\.com/api/(?:v[0-9]{1,2}/)?webhooks/([0-9]{17,20})/([A-Za-z0-9_-]{20,100})"
)
RUN_ID_RE = re.compile(r"[0-9]{1,20}")
COMMIT_RE = re.compile(r"[0-9a-f]{7,40}")
# The bold start of a bullet in the release notes, which says what it is about.
LEAD_RE = re.compile(r"\s*[-*] +\*\*(.+?)\*\*")

STEPS = ("collect", "report")
# What each mode posts as. Discord starts a new block, with the time, for a new
# name, so two posts never run together.
MODES = {"sheet": "Rollout sheet", "digest": "Weekly digest"}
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
MESSAGE_BUDGET = 1900  # of Discord's 2,000, to leave room for the part number
# Discord's message flags: no preview under a link, and no notification for
# anyone: the channel only shows as unread.
SUPPRESS_EMBEDS = 1 << 2
SUPPRESS_NOTIFICATIONS = 1 << 12
PR_LIST_CAP = 15
MAX_TITLES = 5
TITLE_CHARS = 80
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
# Who a flag can be limited to, in the sheet's order.
LIMITED = ("percent", "beta", "employees", "off")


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
    """What a release leads with: the bold start of each bullet under its notes'
    Highlights or, when they have none, under "In this release". What follows a
    "Work in progress" line isn't for everyone yet, so it is left out."""
    for wanted in ("highlights", "in this release"):
        titles, reading = [], False
        for line in body.splitlines():
            if re.match(r"##\s", line) or line.strip() == "---":
                reading = wanted in line.lower()
            elif re.match(r"\W*work in progress", line, re.IGNORECASE):
                reading = False
            elif reading and (lead := LEAD_RE.match(line)):
                title = textwrap.shorten(
                    clean(lead[1]).rstrip(" .:"), TITLE_CHARS, placeholder=" …"
                )
                titles.append(title)
        if titles:
            return titles
    return []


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
    """The flags' audit trail, and whether it goes back as far as it was asked to."""

    entries: list[Entry]
    whole: bool = True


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
                return Trail(list(entries.values()))
            if not results or not data.get("next"):
                return Trail(list(entries.values()))
        return Trail(list(entries.values()), whole=False)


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
    return FlagDef(id=item["id"], key=item["key"], state=state)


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
        if self is UNDEFINED:
            return "not in PostHog"
        if self.kind == "percent":
            return f"{_percent_text(self.percent)} of users"
        return "internal" if self.kind == "employees" else self.kind


UNDEFINED = Audience(
    "unknown",
    reason="not in PostHog, so it runs on its code default",
)
CHANGED_DURING_READ = Audience(
    "unknown",
    reason="it changed while this was being read, so run it again",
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


def _has_variants(state: dict) -> bool:
    filters = state.get("filters")
    multivariate = filters.get("multivariate") if isinstance(filters, dict) else None
    return isinstance(multivariate, dict) and bool(multivariate.get("variants"))


def _carries_a_value(state: dict, filters: dict) -> bool:
    payloads = filters.get("payloads")
    return bool(
        _has_variants(state)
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
    """A flag's audience now, and when that last changed, if the trail says."""

    now: Audience
    at: datetime.datetime | None = None


def history(
    flag: FlagDef,
    trail: Trail,
    config_keys: set[str],
    cohorts: frozenset[int],
    read_at: datetime.datetime,
) -> Change:
    """When *flag* got its current audience, walking the trail back. *read_at* is
    when the flag list began to be read; a change after it may or may not be in
    the list, so the flag is unknown."""
    state = dict(flag.state)
    now = classify(flag.key, state, config_keys, cohorts)
    entries = _entries_for(flag, trail)
    if _changed_after(entries, read_at):
        return Change(CHANGED_DURING_READ)
    for entry in entries:
        # Before PostHog had the flag, the code ran on its default. Before an
        # entry that can't be undone, such as leaving an experiment, who had the
        # flag was unknown.
        if entry.activity == "created" or entry.opaque:
            return Change(now, entry.at)
        for field, before in entry.changes:
            state[field] = before
        if classify(flag.key, state, config_keys, cohorts) != now:
            return Change(now, entry.at)
    return Change(now)


def week(
    flag: FlagDef,
    trail: Trail,
    start: datetime.datetime,
    end: datetime.datetime,
    read_at: datetime.datetime,
    config_keys: set[str],
    cohorts: frozenset[int],
) -> list[Audience] | None:
    """Each audience a flag had from *start* to *end*, oldest first, or None when
    that can't be told. The week holds *start* and stops short of *end*, so the
    next week starts at the same moment without counting it twice. Entries from
    *end* to *read_at*, when the flag list began to be read, are undone without
    being counted. A change after *read_at* may or may not be in the list."""
    state = dict(flag.state)
    entries = _entries_for(flag, trail)
    if _changed_after(entries, read_at):
        return None
    stops = [classify(flag.key, state, config_keys, cohorts)]  # newest first
    for entry in entries:
        if entry.at < start:
            break
        created = entry.activity == "created"
        if entry.opaque and not created:
            return None
        for field, before in entry.changes:
            state[field] = before
        earlier = (
            UNDEFINED if created else classify(flag.key, state, config_keys, cohorts)
        )
        if entry.at >= end:
            stops = [earlier]
        elif created or earlier != stops[-1]:
            stops.append(earlier)
        elif entry.changes and earlier.kind == "unknown":
            return None  # edited, and the rules can't say who that reached
    return stops[::-1]


def _entries_for(flag: FlagDef, trail: Trail) -> list[Entry]:
    return sorted(
        (entry for entry in trail.entries if entry.item_id == str(flag.id)),
        key=lambda entry: entry.at,
        reverse=True,
    )


def _changed_after(entries: list[Entry], read_at: datetime.datetime) -> bool:
    return any(
        entry.at > read_at and (entry.edits_targeting or entry.deleted)
        for entry in entries
    )


# --- The text -----------------------------------------------------------------


# Each post is Discord Markdown: a line for each thing worth saying, and none for
# what isn't. PostHog and the release notes have the rest.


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
    """One clean line with Discord's Markdown switched off, so that a release's
    notes can't open a heading, a list, a link or bold text in the digest."""
    text = re.sub(r"([\\*_~|\[\]])", r"\\\1", text)
    # Discord links a bare address too, unless a zero-width space parts it.
    text = text.replace("://", ":\u200b//")
    # What opens a heading or a list, only at the start of a line.
    text = re.sub(r"^([#+-])", r"\\\1", text)
    return re.sub(r"^(\d+)(?=\.\s)", r"\1\\", text)


def pr_list(numbers: list[int]) -> str:
    """The pull requests in brackets, or nothing when there are none."""
    shown = [f"#{number}" for number in numbers[:PR_LIST_CAP]]
    if len(numbers) > PR_LIST_CAP:
        shown.append(f"+{len(numbers) - PR_LIST_CAP} more")
    return f" ({', '.join(shown)})" if shown else ""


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


def sheet_lines(ctx: Context) -> list[str]:
    facts = ctx.facts
    since_release = _parse_time(facts["from_date"])
    now_on, by_hand = [], []
    limited: dict[Audience, list[tuple[bool, str, str]]] = {}
    for key in ctx.declared:
        flag = ctx.flags.get(key)
        change = (
            history(flag, ctx.trail, ctx.config_keys, ctx.cohorts, ctx.now)
            if flag
            else Change(UNDEFINED)
        )
        audience = change.now
        prs = _prs(key, facts["commits"])
        if audience.kind == "unknown":
            by_hand.append(f"- `{key}`: {audience.reason}{pr_list(prs)}")
        elif audience.kind == "everyone":
            if change.at and change.at >= since_release:
                # The pull request that introduced it says what it is, even
                # when an earlier release carried it.
                first = facts["introduced"].get(key)
                now_on.append(f"`{key}`{pr_list(sorted({first, *prs} - {None}))}")
        elif audience.kind != "config":
            limited.setdefault(audience, []).append((not prs, key, pr_list(prs)))
        elif flag and prs and _has_variants(flag.state):
            # A feature can be in one variant and not in another, which these
            # rules can't tell, so a person looks up who gets which.
            by_hand.append(f"- `{key}`: it has variants{pr_list(prs)}")
    to = facts["to"] if facts["to"] in TO_REFS else _version(facts["to"])
    to_commit = facts.get("to_commit")
    at = (
        f", at {to_commit}"
        if isinstance(to_commit, str) and COMMIT_RE.fullmatch(to_commit)
        else ""
    )
    last = _version(facts["from_tag"])
    lines = [f"## {last} to {to}", f"-# {ctx.where}{at}"]
    if not ctx.trail.whole:
        lines.append(
            f"**PostHog's history couldn't be read in full, so flags turned on since {last} may be missing.**"
        )
    if now_on:
        lines.append(f"**Now on for everyone:** {', '.join(now_on)}")
    if by_hand:
        lines += ["**Check by hand:**", *by_hand]
    for audience in sorted(limited, key=lambda a: (LIMITED.index(a.kind), -a.percent)):
        # The flags this release's pull requests touch come first.
        flags = [f"`{key}`{prs}" for _, key, prs in sorted(limited[audience])]
        lines.append(f"**{audience.who().capitalize()}:** {', '.join(flags)}")
    if not by_hand and not limited:
        lines.append("Every feature flag is on for everyone.")
    return lines


def _route(stops: list[Audience]) -> str:
    """Each audience a flag had through the week, the last one in bold."""
    first, *rest = ("new" if stop is UNDEFINED else stop.who() for stop in stops)
    return " → ".join([first, *rest[:-1], f"**{rest[-1]}**"])


def digest_lines(ctx: Context) -> list[str]:
    facts = ctx.facts
    start = _parse_time(facts["window_start"])
    end = _parse_time(facts["window_end"])
    releases = facts["releases"]
    commits = [commit for release in releases for commit in release["commits"]]
    lines = [f"## Shipped {_short(start)} to {_short(end)}"]
    if releases:
        tag = releases[0]["tag"]
        what = (
            f"[{_version(tag)}]({RELEASES_URL}/tag/{tag})"
            if len(releases) == 1
            else f"[{len(releases)} releases]({RELEASES_URL})"
        )
        merged = len({commit["pr"] for commit in commits})
        lines.append(f"{what}, {merged} PR{'' if merged == 1 else 's'}")
    else:
        lines.append("No releases.")
    # Notes put what matters most first, so take each release's first title, the
    # newest release's before the others', then each one's second, and so on.
    led_with = itertools.zip_longest(*(r["highlights"] for r in reversed(releases)))
    titles = [title for row in led_with for title in row if title]
    lines += [f"- {inert(title)}" for title in titles[:MAX_TITLES]]
    if len(titles) > MAX_TITLES:
        lines.append(f"- and {len(titles) - MAX_TITLES} more")
    changed, unclear, waiting = [], [], []
    for key in ctx.declared:
        flag = ctx.flags.get(key)
        if flag:
            # history() says unknown for a flag that changed during the read.
            now = history(flag, ctx.trail, ctx.config_keys, ctx.cohorts, ctx.now).now
            stops = week(
                flag, ctx.trail, start, end, ctx.now, ctx.config_keys, ctx.cohorts
            )
            if stops is None:
                unclear.append(f"`{key}`")
            elif len(stops) > 1 and stops[-1].kind != "config":
                changed.append(f"- `{key}`: {_route(stops)}")
        else:
            now = UNDEFINED
            if _deleted_in(key, ctx.trail, end):
                # Deleted since the week ended: what it was then isn't recorded.
                unclear.append(f"`{key}`")
            elif _deleted_in(key, ctx.trail, start, end):
                changed.append(f"- `{key}`: deleted from PostHog")
        if now.kind not in ("everyone", "config") and _prs(key, commits):
            waiting.append(f"`{key}` ({now.who()})")
    if not ctx.trail.whole:
        # Without all of it a week would look quiet, or start from the wrong audience.
        lines.append("**Flag changes:** couldn't be read")
    elif changed or unclear:
        lines += ["**Flag changes:**", *changed]
        if unclear:
            lines.append(f"- can't tell: {', '.join(unclear)}")
    else:
        lines.append("**Flag changes:** none")
    if waiting:
        lines.append(f"**Not on for everyone yet:** {', '.join(waiting)}")
    return lines


def _deleted_in(
    key: str,
    trail: Trail,
    start: datetime.datetime,
    end: datetime.datetime | None = None,
) -> bool:
    """Whether a flag named *key* was deleted from *start* on, and before *end*
    when given. A deleted flag leaves PostHog's list, but its entries keep the
    key."""
    return any(
        entry.deleted
        and entry.name == key
        and start <= entry.at
        and (end is None or entry.at < end)
        for entry in trail.entries
    )


def _prs(key: str, commits: list[dict]) -> list[int]:
    """The pull requests among *commits* whose code names the flag."""
    return sorted(
        {
            commit["pr"]
            for commit in commits
            if key in commit["touched"] or key in commit["introduced"]
        }
    )


def _version(tag: str) -> str:
    return "v" + ".".join(str(part) for part in parse_tag(tag))


# --- Discord --------------------------------------------------------------------


def utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def messages(lines: list[str]) -> list[str]:
    """The lines as messages under Discord's cap, cut at line ends. A usual post
    fits in one with room to spare. When it doesn't, each says which part it is."""
    posts = [""]
    for line in lines:
        parts = [line]
        if utf16_len(line) > MESSAGE_BUDGET:
            # A list goes on under its label. Half the cap in characters fits
            # even if each one counts as two.
            label = re.match(r"(\*\*.+?:\*\* )?", line)[0]
            parts = textwrap.wrap(
                line,
                MESSAGE_BUDGET // 2,
                subsequent_indent=label,
                break_on_hyphens=False,
            )
        for part in parts:
            longer = f"{posts[-1]}\n{part}".strip("\n")
            if utf16_len(longer) <= MESSAGE_BUDGET:
                posts[-1] = longer
            else:
                posts.append(part)
    if len(posts) == 1:
        return posts
    return [f"{post}\n-# {n} of {len(posts)}" for n, post in enumerate(posts, 1)]


class Webhook:
    def __init__(self, url: str, name: str, transport: Transport, sleep):
        match = WEBHOOK_RE.fullmatch(url)
        if not match:
            raise RolloutError(
                "DISCORD_ROLLOUT_WEBHOOK_URL is not a Discord webhook URL."
            )
        self.token = match.group(2)
        self.url = f"{DISCORD_API}/webhooks/{match.group(1)}/{match.group(2)}?wait=true"
        self.name = name
        self.transport = transport
        self.sleep = sleep

    def mask(self, out) -> None:
        out(f"::add-mask::{self.token}")

    def send(self, content: str) -> None:
        body = json.dumps(
            {
                "username": self.name,
                "content": content,
                "allowed_mentions": {"parse": []},
                "flags": SUPPRESS_EMBEDS | SUPPRESS_NOTIFICATIONS,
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
    webhook = Webhook(webhook_url, MODES[mode], transport, sleep)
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
    since = facts["from_date"] if mode == "sheet" else facts["window_start"]
    try:
        trail = posthog.activity(_parse_time(since))
    except RolloutError as error:
        out(f"::warning::{error} The post says that flag changes couldn't be read.")
        trail = Trail([], whole=False)
    ctx = Context(facts, flags, trail, where, EMPLOYEE_COHORTS[project_id], now)
    posts = messages(sheet_lines(ctx) if mode == "sheet" else digest_lines(ctx))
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


def _short(value: datetime.datetime) -> str:
    return f"{value.day} {value:%b}"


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
