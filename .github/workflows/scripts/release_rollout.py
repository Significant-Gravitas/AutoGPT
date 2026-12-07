"""Write the rollout sheet and the weekly shipped digest, and post them to the team.

`.github/workflows/platform-release-rollout.yml` runs this on `master` in two
steps. With ROLLOUT_STEP=collect it reads only the repository and GitHub's
release list and writes a facts file; that step holds no secret. With
ROLLOUT_STEP=report it reads the facts file and PostHog's flags, builds the
text and posts it to a team Discord channel as code blocks; that step runs no
git command.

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
import urllib.request
from pathlib import Path
from typing import Callable, Mapping

REPOSITORY = "Significant-Gravitas/AutoGPT"
RELEASE_URL = f"https://github.com/{REPOSITORY}/releases/tag/"
GITHUB_API = "https://api.github.com"
POSTHOG_HOST = "https://eu.posthog.com"
DISCORD_API = "https://discord.com/api/v10"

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
ACCESS_FLAG = re.compile(r"^\s*access_flag\s*:\s*(.*?)\s*$")

FACTS_VERSION = 1
SHEET_HORIZON = datetime.timedelta(days=120)
DIGEST_WINDOW = datetime.timedelta(days=7)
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
MAX_MESSAGES = 12
DESCRIPTION_CHARS = 300
PR_LIST_CAP = 15
HIGHLIGHTS_CHARS = 1500
USER_AGENT = f"DiscordBot (https://github.com/{REPOSITORY}, 1)"
API_USER_AGENT = "autogpt-release-rollout"

# The definition fields whose earlier values the audit trail can restore.
RESTORED_FIELDS = ("active", "filters", "archived", "is_remote_configuration")
TRAIL_UNREAD = "The audit trail could not be read; dates and changes are not shown."


class RolloutError(Exception):
    """A failure whose message is fixed text, safe for the public log."""


class TransportError(Exception):
    """A request got no HTTP response."""


# --- HTTP ----------------------------------------------------------------------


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
            return Response(response.status, response.read(MAX_BYTES))
    except urllib.error.HTTPError as error:
        try:
            data = error.read(MAX_BYTES)
        except Exception:
            data = b""
        return Response(error.code, data)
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
            parts = [r"[\"'`]" + re.escape(key) + r"[\"'`]"]
            if members:
                parts.append(
                    r"(?<![A-Za-z0-9_])(?:Flag|FrontendFlag|Experiment)\.(?:"
                    + "|".join(re.escape(member) for member in members)
                    + r")\b"
                )
            result[key] = re.compile("|".join(parts))
        return result


def read_code(git: Git, ref: str) -> Code:
    """The keys declared at *ref*, and which of them carry a value, not a switch."""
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
        for line in git.show(ref, f"{CATALOG_EXPERTS}/{name}").splitlines():
            match = ACCESS_FLAG.match(line)
            if not match:
                continue
            value = match.group(1).split(" #", 1)[0].strip().strip("\"'")
            if value not in ("", "null", "~") and KEY_RE.fullmatch(value):
                keys.append(value)
    return keys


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
    """The commit that first added each key to the flag files, and its pull request."""
    found = {}
    for key in code.keys:
        log = git.run(
            "log",
            "--no-merges",
            f"-S{key}",
            "--format=%H%x00%s",
            head,
            "--",
            *INTRODUCED_PATHS,
        )
        lines = log.splitlines()
        if not lines:
            continue
        sha, _, subject = lines[-1].partition("\x00")
        match = PR_RE.search(subject)
        found[key] = {"sha": sha, "pr": int(match.group(1)) if match else None}
    return found


def commit_date(git: Git, ref: str) -> str:
    stamp = git.run("log", "-1", "--format=%cI", ref).strip()
    return _iso(_parse_time(stamp))


def previous_tag(git: Git, tag: str) -> str | None:
    version = parse_tag(tag)
    older = []
    for name in git.run("tag", "-l", "autogpt-platform-*").split():
        match = TAG_RE.fullmatch(name)
        if match:
            candidate = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
            if candidate < version:
                older.append((candidate, name))
    return max(older)[1] if older else None


def recent_releases(
    transport: Transport,
    sleep,
    token: str,
    start: datetime.datetime,
    end: datetime.datetime,
) -> list[dict]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": API_USER_AGENT,
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = get_json(
        transport,
        sleep,
        f"{GITHUB_API}/repos/{REPOSITORY}/releases?per_page=30",
        headers,
        "GitHub's release list",
    )
    if not isinstance(data, list):
        raise RolloutError("GitHub's release list was not a list.")
    releases = []
    for item in data:
        if not isinstance(item, dict) or item.get("draft") or item.get("prerelease"):
            continue
        tag = item.get("tag_name")
        published = item.get("published_at")
        if (
            not isinstance(tag, str)
            or not TAG_RE.fullmatch(tag)
            or not isinstance(published, str)
        ):
            continue
        when = _parse_time(published)
        if start <= when <= end:
            body = item.get("body") if isinstance(item.get("body"), str) else ""
            releases.append({"tag": tag, "published_at": _iso(when), "body": body})
    return sorted(releases, key=lambda release: release["published_at"])


def highlights(body: str) -> list[str]:
    """The release notes' Highlights section, as published, cut at a line end."""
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
        parse_tag(from_tag)
        base = f"refs/tags/{from_tag}"
        git.run("rev-parse", "--verify", "--quiet", f"{base}^{{commit}}")
        to = env.get("ROLLOUT_TO") or "dev"
        head = resolve_to(git, to)
        code = read_code(git, head)
        introduced = introduced_by(git, code, head)
        commits = range_commits(git, base, head, code, introduced)
        facts.update(
            from_tag=from_tag, from_date=commit_date(git, base), to=to, commits=commits
        )
        out(
            f"Collected {len(commits)} pull requests from {from_tag} to {to}, and {len(code.keys)} declared flags."
        )
    else:
        head = TO_REFS["dev"]
        code = read_code(git, head)
        introduced = introduced_by(git, code, head)
        start = now - DIGEST_WINDOW
        releases = []
        for release in recent_releases(
            transport, sleep, env.get("GH_TOKEN", ""), start, now
        ):
            tag = release["tag"]
            previous = previous_tag(git, tag)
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
        facts.update(window_start=_iso(start), window_end=_iso(now), releases=releases)
        out(
            f"Collected {len(releases)} releases from the last 7 days, and {len(code.keys)} declared flags."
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


@dataclasses.dataclass
class Trail:
    entries: list[Entry]
    reaches: datetime.datetime | None  # the oldest moment it is complete from
    read: bool = True
    complete: bool = True  # False when the page limit stopped it short of the horizon


class PostHog:
    def __init__(self, project_id: int, key: str, transport: Transport, sleep):
        self.base = f"{POSTHOG_HOST}/api/projects/{project_id}"
        self.headers = {
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "User-Agent": API_USER_AGENT,
        }
        self.transport = transport
        self.sleep = sleep

    def flags(self) -> list[FlagDef]:
        """Every flag the project defines. Pages go by offset on the fixed host;
        the ``next`` link only says whether there are more."""
        flags: list[FlagDef] = []
        offset = 0
        for _ in range(MAX_FLAG_PAGES):
            url = f"{self.base}/feature_flags/?limit={FLAG_PAGE_SIZE}&offset={offset}"
            data = get_json(
                self.transport, self.sleep, url, self.headers, "PostHog's flag list"
            )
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
            data = get_json(
                self.transport, self.sleep, url, self.headers, "PostHog's audit trail"
            )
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
        for name in (
            "active",
            "archived",
            "filters",
            "is_remote_configuration",
            "has_encrypted_payloads",
            "evaluation_runtime",
            "experiment_set",
            "features",
        )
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
    changes = []
    for change in detail.get("changes") or []:
        if isinstance(change, dict) and change.get("field") in RESTORED_FIELDS:
            changes.append((change["field"], change.get("before")))
    return Entry(
        id=str(item["id"]),
        item_id=str(item.get("item_id")),
        activity=str(item.get("activity") or ""),
        at=at,
        changes=changes,
    )


@dataclasses.dataclass(frozen=True)
class Audience:
    kind: str  # everyone, percent, beta, employees, off, config or unknown
    percent: int = 0
    reason: str = dataclasses.field(default="", compare=False)

    def who(self) -> str:
        return {
            "everyone": "everyone",
            "percent": f"gradual rollout: {self.percent}% of users",
            "beta": "beta: selected users only",
            "employees": "internal: employees only",
            "off": "off",
            "config": "config",
            "unknown": "unknown",
        }[self.kind]

    def rank(self) -> tuple[int, int] | None:
        order = {"off": 0, "employees": 1, "beta": 2, "percent": 3, "everyone": 4}
        return (order[self.kind], self.percent) if self.kind in order else None


UNDEFINED = Audience(
    "unknown",
    reason="the code reads it and this project doesn't define it, so it runs on its code default",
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
    reason = _unknown_reason(state, filters, groups)
    if reason:
        return Audience("unknown", reason=reason)
    live = [group for group in groups if _percent(group) > 0]
    if state.get("active") is not True or state.get("archived") is True or not live:
        return Audience("off")
    unfiltered = [_percent(group) for group in live if not group.get("properties")]
    if unfiltered and max(unfiltered) >= 100:
        return Audience("everyone")
    if unfiltered:
        return Audience("percent", percent=int(max(unfiltered)))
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
    flag: FlagDef, trail: Trail, config_keys: set[str], cohorts: frozenset[int]
) -> Change:
    """Since when *flag* has had its current audience, walking the trail back."""
    state = dict(flag.state)
    now = classify(flag.key, state, config_keys, cohorts)
    if not trail.read:
        return Change(now, "since unknown")
    for entry in _entries_for(flag, trail):
        if entry.activity == "created":
            return Change(now, f"since before {_day(entry.at)}")
        for field, before in entry.changes:
            if field == "filters" and not isinstance(before, dict):
                return Change(now, f"since before {_day(entry.at)}")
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
        entry.at >= since and (entry.changes or entry.activity == "created")
        for entry in _entries_for(flag, trail)
    )


@dataclasses.dataclass
class Week:
    start: Audience
    end: Audience
    changes: int
    last: datetime.datetime | None


def week(
    flag: FlagDef,
    trail: Trail,
    since: datetime.datetime,
    config_keys: set[str],
    cohorts: frozenset[int],
) -> Week:
    """A flag's audience at *since* and now, and how often it changed between."""
    state = dict(flag.state)
    end = classify(flag.key, state, config_keys, cohorts)
    start = end
    changes = 0
    last = None
    for entry in _entries_for(flag, trail):
        if entry.at < since:
            break
        if entry.activity == "created":
            changes += 1
            last = last or entry.at
            start = Audience("off")
            break
        if not entry.changes:
            continue
        changes += 1
        last = last or entry.at
        for field, before in entry.changes:
            state[field] = before
        start = classify(flag.key, state, config_keys, cohorts)
    return Week(start, end, changes, last)


def _entries_for(flag: FlagDef, trail: Trail) -> list[Entry]:
    return sorted(
        (entry for entry in trail.entries if entry.item_id == str(flag.id)),
        key=lambda entry: entry.at,
        reverse=True,
    )


# --- The text -----------------------------------------------------------------


def clean(text: str) -> str:
    """Outside-written text made inert for a code block: no control or format
    characters, no backticks, no mentions, no angle brackets."""
    text = "".join(
        ch
        for ch in text.replace("\t", " ")
        if ch == "\n" or unicodedata.category(ch) not in ("Cc", "Cf", "Co", "Cs")
    )
    return text.replace("`", "").replace("@", "(at)").replace("<", "").replace(">", "")


def one_line(text: str, limit: int) -> str:
    text = " ".join(clean(text).split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def describe(flag: FlagDef | None) -> str:
    text = TICKET_RE.sub("", flag.description if flag else "").strip()
    return one_line(text, DESCRIPTION_CHARS) if text else "(no description)"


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
        return sorted(key for key in self.flags if key not in declared)

    def head(self) -> list[str]:
        if not self.trail.read:
            return [TRAIL_UNREAD]
        if not self.trail.complete and self.trail.reaches is not None:
            return [
                f"The audit trail could be read back to {_day(self.trail.reaches)} only; earlier changes are not shown."
            ]
        return []


def sheet_text(ctx: Context) -> str:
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
    for key in ctx.declared:
        flag = ctx.flags.get(key)
        prs = sorted(set(touched.get(key, [])))
        if flag is None:
            unknown.append(f"- {key} | {describe(None)} | {UNDEFINED.reason}")
            continue
        change = history(flag, ctx.trail, ctx.config_keys, ctx.cohorts)
        audience = change.now
        if audience.kind == "config":
            config += 1
            config_changes += edited_since(flag, ctx.trail, since_release)
            continue
        if audience.kind == "unknown":
            unknown.append(f"- {key} | {describe(flag)} | {audience.reason}")
            continue
        if audience.kind == "everyone":
            if (
                change.changed_at
                and change.changed_at >= since_release
                and change.before
            ):
                turned_on.append(
                    f"- {key} | everyone {change.since}, was {change.before.who()} | {describe(flag)} | "
                    f"shipped in {pr_list(_shipped(key, prs, facts))}"
                )
            continue
        parts = [
            f"- {key}",
            audience.who(),
            change.since,
            describe(flag),
            "PRs in this release whose code mentions it: "
            + pr_list(
                prs,
                lambda number, key=key: (
                    " (introduced)"
                    if number in introduced_here.get(key, ())
                    else " (touched)"
                ),
            ),
        ]
        if facts["introduced"].get(key):
            parts.append(f"introduced by #{facts['introduced'][key]}")
        if cited(flag):
            parts.append(f"cited: {pr_list(cited(flag))}")
        restricted.append(" | ".join(parts))
    for key in ctx.unread_by_code():
        flag = ctx.flags[key]
        if classify(key, flag.state, ctx.config_keys, ctx.cohorts).kind == "config":
            config += 1
    lines = ctx.head() + [
        f"Rollout sheet: {facts['from_tag']} .. {facts['to']}, {ctx.where}, read {ctx.now:%Y-%m-%d %H:%M} UTC",
        f"The {ctx.where} feature flags that are not on for everyone, read from PostHog and the code. "
        "A change that matches none of them is live for everyone.",
        "",
        "Not on for everyone:",
        *(restricted or ["- none"]),
        f"Turned on for everyone since {facts['from_tag']} ({since_release:%Y-%m-%d}):",
        *(turned_on or ["- none"]),
        "Unknown, check by hand:",
        *(unknown or ["- none"]),
        f"Defined in PostHog, no code reads it: {', '.join(ctx.unread_by_code()) or 'none'}",
        f"Config flags: {config} (not listed). Config changes since {facts['from_tag']}: {config_changes}.",
    ]
    return "\n".join(lines)


def _shipped(key: str, prs: list[int], facts: dict) -> list[int]:
    first = facts["introduced"].get(key)
    return sorted(set(prs) | ({first} if first else set()))


def digest_text(ctx: Context) -> str:
    facts = ctx.facts
    start = _parse_time(facts["window_start"])
    end = _parse_time(facts["window_end"])
    lines = ctx.head() + [f"Shipped, {_short(start)} to {_short(end)}", ""]
    releases = facts["releases"]
    if not releases:
        lines.append("Released: nothing this week.")
    for release in releases:
        version = ".".join(str(part) for part in parse_tag(release["tag"]))
        when = _parse_time(release["published_at"])
        lines.append(
            f"Released: AutoGPT Platform v{version} on {_long(when)}, {len(release['commits'])} PRs. "
            f"Notes: {RELEASE_URL}{release['tag']}"
        )
        if release["highlights"]:
            lines.append("  Its Highlights, as published:")
            lines.extend(f"  {line}" for line in release["highlights"])
    on, opened, narrowed, edited = [], [], [], []
    config_changes = 0
    unknown = [key for key in ctx.declared if key not in ctx.flags]
    for key in ctx.declared:
        flag = ctx.flags.get(key)
        if flag is None:
            continue
        span = week(flag, ctx.trail, start, ctx.config_keys, ctx.cohorts)
        if span.end.kind == "unknown":
            unknown.append(key)
            continue
        if not span.changes:
            continue
        if span.end.kind == "config":
            config_changes += 1
            continue
        times = f", changed {span.changes} times" if span.changes > 1 else ""
        when = _long(span.last) if span.last else "this week"
        if span.start == span.end:
            edited.append(key)
        elif span.end.kind == "everyone":
            shipped = pr_list(_shipped(key, _release_prs(key, releases), facts))
            on.append(
                f"- {key} on {when} (was {span.start.who()}{times}). {describe(flag)} Shipped in {shipped}."
            )
        elif (
            span.start.rank() is not None
            and span.end.rank() is not None
            and span.end.rank() > span.start.rank()
        ):
            opened.append(
                f"- {key}: {span.start.who()} to {span.end.who()} on {when}{times}. {describe(flag)}"
            )
        else:
            narrowed.append(
                f"- {key}: {span.start.who()} to {span.end.who()} on {when}{times}. {describe(flag)}"
            )
    restricted = []
    prs_in_releases = set()
    for key in ctx.declared:
        flag = ctx.flags.get(key)
        prs = _release_prs(key, releases)
        if flag is None or not prs:
            continue
        audience = classify(key, flag.state, ctx.config_keys, ctx.cohorts)
        if audience.kind in ("everyone", "config", "unknown"):
            continue
        restricted.append(f"- {key} | {audience.who()} | {pr_list(prs)}")
        prs_in_releases.update(prs)
    which = "this release" if len(releases) == 1 else "these releases"
    unread = ctx.unread_by_code()
    lines += [
        "",
        "Turned on for everyone, with no release:",
        *(on or ["- none"]),
        "Opened to more people:",
        *(opened or ["- none"]),
        "Turned off or narrowed:",
        *(narrowed or ["- none"]),
        "",
        f"In {which} but not on for everyone: {len(restricted)} flags, {len(prs_in_releases)} PRs",
        *restricted,
        f"Targeting edited without a class change: {len(edited)}{_keys(edited)}",
        f"Config changes: {config_changes}. Unknown: {len(unknown)}{_keys(sorted(set(unknown)))}.",
        f"Defined in PostHog, no code reads it: {len(unread)}{_keys(unread)}",
    ]
    return "\n".join(lines)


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
    return f" ({', '.join(keys)})" if keys else ""


# --- Discord --------------------------------------------------------------------


def utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def messages(text: str, label: str) -> list[str]:
    """The text as code blocks under Discord's cap, cut only at line ends."""
    header_room = utf16_len(f"[{label} {MAX_MESSAGES}/{MAX_MESSAGES}]\n")
    room = MESSAGE_BUDGET - utf16_len("```\n") - utf16_len("\n```") - header_room
    groups: list[list[str]] = []
    current: list[str] = []
    size = 0
    for line in text.split("\n"):
        while utf16_len(line) > room:
            cut = len(line)
            while utf16_len(line[:cut]) > room:
                cut -= 1
            if current:
                groups.append(current)
            groups.append([line[:cut]])
            current, size, line = [], 0, line[cut:]
        add = utf16_len(line) + 1
        if current and size + add > room:
            groups.append(current)
            current, size = [], 0
        current.append(line)
        size += add
    if current:
        groups.append(current)
    if len(groups) > MAX_MESSAGES:
        kept = groups[:MAX_MESSAGES]
        cut_lines = sum(len(group) for group in groups[MAX_MESSAGES:])
        last = kept[-1]
        while (
            last
            and sum(utf16_len(line) + 1 for line in last)
            + utf16_len(f"Cut: {cut_lines + 1} more lines")
            + 1
            > room
        ):
            last.pop()
            cut_lines += 1
        last.append(f"Cut: {cut_lines} more lines")
        groups = kept
    total = len(groups)
    return [
        f"```\n[{label} {number}/{total}]\n" + "\n".join(group) + "\n```"
        for number, group in enumerate(groups, 1)
    ]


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
            {"content": content, "allowed_mentions": {"parse": []}}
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
    key = env.get("POSTHOG_FLAGS_READ_KEY", "").strip()
    if not webhook_url or not key:
        missing = (
            "DISCORD_ROLLOUT_WEBHOOK_URL"
            if not webhook_url
            else "POSTHOG_FLAGS_READ_KEY"
        )
        out(
            f"::notice::{environment} has no {missing} secret, so nothing was read or posted."
        )
        return 0
    webhook = Webhook(webhook_url, transport, sleep)
    webhook.mask(out)
    posthog = PostHog(project_id, key, transport, sleep)
    try:
        flags = {flag.key: flag for flag in posthog.flags()}
    except RolloutError as error:
        out(f"::error::{error}")
        webhook.send(
            f"```\nThe {mode} could not be built: {error} Run: {run_link(env)}\n```"
        )
        return 1
    horizon = (
        now - SHEET_HORIZON if mode == "sheet" else _parse_time(facts["window_start"])
    )
    try:
        trail = posthog.activity(horizon)
    except RolloutError as error:
        out(f"::warning::{error} {TRAIL_UNREAD}")
        trail = Trail([], None, read=False)
    ctx = Context(facts, flags, trail, where, EMPLOYEE_COHORTS[project_id], now)
    text = sheet_text(ctx) if mode == "sheet" else digest_text(ctx)
    posts = messages(text, mode)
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
