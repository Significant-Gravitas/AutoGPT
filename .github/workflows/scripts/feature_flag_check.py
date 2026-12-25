"""Check that PostHog defines every feature flag the platform's code declares.

A flag the code reads but a PostHog project doesn't define is never answered,
so the code quietly runs on its call-site default and nobody can change it.

`.github/workflows/platform-feature-flags-ci.yml` runs this on pull requests
and in the merge queue with FLAG_CHECK_MODE=check, holding no secret: it
compares the flags the code declares with the newest snapshot of the flags
PostHog defines. `.github/workflows/platform-feature-flags-snapshot.yml`
writes that snapshot on dev and master with FLAG_CHECK_MODE=snapshot, the only
mode that reads PostHog: once a day, by hand, or when a check asks for it.
A first check that the snapshot can't settle exits 3, and
`flag_snapshot_check.sh` then asks for a fresh read and checks again with
FLAG_CHECK_FINAL=1. No PostHog key is stored anywhere: the snapshot job
trades its GitHub OIDC token for a PostHog token that lasts minutes
(PostHog's workload identity). The snapshot holds SHA-256 digests of flag
keys and nothing else, because it is a public artifact.

Python's standard library only. Nothing PostHog returns is printed.
Runbook: docs/engineering/feature-flags.md, "Adding a flag".
"""

from __future__ import annotations

import ast
import dataclasses
import datetime
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Mapping

REPOSITORY = "Significant-Gravitas/AutoGPT"
POSTHOG_HOST = "https://eu.posthog.com"
# PostHog's workload identity: the job asks GitHub for an OIDC token whose
# audience is PostHog, and trades it here (RFC 8693) for a token that reads
# one project with the scopes of the trusted workload PostHog matched.
# release_rollout.py keeps the same constants; its tests keep them equal.
POSTHOG_TOKEN_URL = f"{POSTHOG_HOST}/oauth/token/"
TOKEN_EXCHANGE = "urn:ietf:params:oauth:grant-type:token-exchange"
ID_TOKEN = "urn:ietf:params:oauth:token-type:id_token"
WORKLOAD_ERROR_RE = re.compile(r"workload_[a-z_]{1,60}|temporarily_unavailable")
# PostHog answers these when no trusted workload matches the job yet.
NOT_TRUSTED = ("workload_no_matching_policy", "workload_policy_request_pending")
# A token is one line of URL-safe characters, so masking it hides all of it.
TOKEN_RE = re.compile(r"[A-Za-z0-9._~+/=-]{16,8192}")
SNAPSHOT_ENVIRONMENT = "feature-flag-check"
USER_AGENT = "autogpt-feature-flag-check"
# Key: (label, PostHog project id). Prod first: it is the project users meet.
PROJECTS = {"prod": ("Prod", 117338), "dev": ("Dev", 281733)}
SNAPSHOT_VERSION = 1
STAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# PostHog is read once a day; two days leaves room for a late or failed read.
SNAPSHOT_MAX_AGE = datetime.timedelta(hours=48)
# A final look that follows a first look comes after the wait for a fresh
# read, within the job's 10 minutes, so a snapshot the first look could use,
# the final look still can. The snapshot workflow's own check had no first
# look, so it gets none.
FINAL_LOOK_GRACE = datetime.timedelta(minutes=15)
# Runner clocks differ by seconds; a snapshot dated further ahead is bad.
CLOCK_SKEW = datetime.timedelta(minutes=5)
SNAPSHOT_WORKFLOW = "AutoGPT Platform - PostHog Flag Snapshot"
# The exit code of a first check (FLAG_CHECK_FINAL unset) that a fresh read
# might settle: the snapshot lacks a declared flag. With no usable snapshot
# the check warns and passes, so nothing waits on a read that writes nothing.
ASK_FOR_A_FRESH_READ = 3
PAGE_SIZE = 200
MAX_PAGES = 50
HTTP_TIMEOUT = 30
MAX_BYTES = 20 * 1024 * 1024

# PostHog's own rule for a flag key, which the roster's access flags share.
FLAG_KEY = re.compile(r"[A-Za-z0-9_-]{1,400}")
DIGEST = re.compile(r"[0-9a-f]{64}")

BACKEND = "autogpt_platform/backend/backend"
FLAG_ENUM = (f"{BACKEND}/util/feature_flag/__init__.py", "Flag")
FRONTEND_FLAG_ENUM = (f"{BACKEND}/util/feature_flag/frontend.py", "FrontendFlag")
EXPERIMENT_ENUM = (f"{BACKEND}/data/experiments.py", "Experiment")
CATALOG_EXPERTS = "autogpt_platform/catalog/experts"
# A key of the template's root mapping, quoted or not: the catalog reads
# access_flag there only. Nested keys and block-scalar text sit deeper.
ACCESS_FLAG = re.compile(r"""^( *)(["']?)access_flag\2\s*:\s*(.*?)\s*$""")

# Readers that take a flag key; a string literal there skips the enums.
FLAG_READERS = frozenset(
    {
        "feature_flag",
        "is_flag_key_enabled",
        "get_feature_flag_value",
        "is_feature_enabled",
        "evaluate_feature_flag",
        "get_flag_variant",
    }
)
EXPERIMENT_READERS = frozenset({"evaluate_experiment_variant"})
# Only a prefilter: the syntax tree decides what is a call.
READER_CALL = re.compile(
    r"\b(" + "|".join(sorted(FLAG_READERS | EXPERIMENT_READERS)) + r")\b"
)
# YAML block scalar headers, whose value starts on the next line.
BLOCK_SCALARS = frozenset({"|", ">", "|-", ">-", "|+", ">+"})


class SnapshotError(Exception):
    """A PostHog read failed; the message is fixed text with no response data."""


class NotTrusted(SnapshotError):
    """PostHog has no trusted workload for the snapshot job yet."""


@dataclasses.dataclass(frozen=True)
class Declared:
    key: str
    path: str
    line: int
    name: str


@dataclasses.dataclass
class Code:
    flags: list[Declared]
    errors: list[tuple[str, int, str]]
    unparsed: int = 0


# --- What the code declares --------------------------------------------------


def declared_flags(root: Path) -> Code:
    """Every flag key the code declares, and every way it reads one around them."""
    code = Code(flags=[], errors=[])
    flag_members = _enum_members(root, *FLAG_ENUM, {}, code)
    _enum_members(root, *FRONTEND_FLAG_ENUM, flag_members, code)
    _enum_members(root, *EXPERIMENT_ENUM, {}, code)
    _catalog_access_flags(root, code)
    _raw_key_reads(root, code)
    seen: set[str] = set()
    unique = []
    for flag in code.flags:
        if flag.key not in seen:
            seen.add(flag.key)
            unique.append(flag)
    code.flags = unique
    return code


def _enum_members(
    root: Path, path: str, class_name: str, known: dict[str, str], code: Code
) -> dict[str, str]:
    """``{member: key}`` for one enum, adding each to *code*.

    A member whose value isn't a string, or ``Flag.X.value`` for a known X,
    is an error: skipping it would let a flag through unchecked.
    """
    try:
        tree = ast.parse((root / path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        code.errors.append((path, 1, f"Could not read {path} to find {class_name}."))
        return {}
    body = next(
        (
            node.body
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        ),
        None,
    )
    if body is None:
        code.errors.append((path, 1, f"{class_name} is no longer defined in {path}."))
        return {}
    members: dict[str, str] = {}
    for node in body:
        if isinstance(node, ast.Assign) and not (
            len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
        ):
            code.errors.append(
                (
                    path,
                    node.lineno,
                    f"Can't read an assignment in {class_name}; declare one member per line.",
                )
            )
            continue
        target, value = _assignment(node)
        if target is None or target.startswith("_"):
            continue
        key = _member_value(value, known)
        name = f"{class_name}.{target}"
        if key is None:
            code.errors.append(
                (
                    path,
                    node.lineno,
                    f"Can't read the key of {name}; write it as a string.",
                )
            )
        elif not FLAG_KEY.fullmatch(key):
            code.errors.append(
                (path, node.lineno, f"{name} is not a valid PostHog flag key.")
            )
        else:
            members[target] = key
            code.flags.append(Declared(key, path, node.lineno, name))
    if not members:
        code.errors.append((path, 1, f"{class_name} in {path} has no members."))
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


def _member_value(value: ast.expr | None, known: dict[str, str]) -> str | None:
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return value.value
    # FrontendFlag reuses a backend key as `Flag.X.value`.
    if (
        isinstance(value, ast.Attribute)
        and value.attr == "value"
        and isinstance(value.value, ast.Attribute)
        and isinstance(value.value.value, ast.Name)
        and value.value.value.id == "Flag"
    ):
        return known.get(value.value.attr)
    return None


def _catalog_access_flags(root: Path, code: Code) -> None:
    folder = root / CATALOG_EXPERTS
    if not folder.is_dir():
        return
    for file in sorted(folder.glob("*.yml")):
        path = f"{CATALOG_EXPERTS}/{file.name}"
        lines = file.read_text(encoding="utf-8").splitlines()
        root_indent = _root_indent(lines)
        for number, line in enumerate(lines, 1):
            match = ACCESS_FLAG.match(line)
            if not match or len(match.group(1)) != root_indent:
                continue
            raw = match.group(3)
            raw = "" if raw.startswith("#") else raw.split(" #", 1)[0].strip()
            if raw in BLOCK_SCALARS or (not raw and _value_continues(lines, number)):
                code.errors.append(
                    (path, number, "Write access_flag's value on the same line.")
                )
                continue
            # Only a bare null gates nothing; a quoted "null" is a key.
            if raw in ("", "null", "~"):
                continue
            value = raw.strip("\"'")
            if not FLAG_KEY.fullmatch(value):
                code.errors.append(
                    (path, number, "access_flag is not a valid PostHog flag key.")
                )
                continue
            code.flags.append(Declared(value, path, number, "a roster access_flag"))


def _root_indent(lines: list[str]) -> int:
    """How far the root mapping's keys are indented: its first line with content."""
    for line in lines:
        content = line.strip()
        if content and not content.startswith(("#", "---", "%")):
            return len(line) - len(line.lstrip(" "))
    return 0


def _value_continues(lines: list[str], number: int) -> bool:
    """Whether the key on line *number* (1-based) takes its value from the
    lines below it: the next line with content is indented deeper."""
    indent = len(lines[number - 1]) - len(lines[number - 1].lstrip())
    for following in lines[number:]:
        content = following.strip()
        if not content or content.startswith("#"):
            continue
        return len(following) - len(following.lstrip()) > indent
    return False


def _raw_key_reads(root: Path, code: Code) -> None:
    """A string literal passed to a flag reader, which no enum lists."""
    for file in sorted((root / BACKEND).rglob("*.py")):
        relative = file.relative_to(root).as_posix()
        if _is_test_file(relative):
            continue
        try:
            text = file.read_text(encoding="utf-8")
        except (OSError, ValueError):
            code.unparsed += 1
            continue
        if not READER_CALL.search(text):
            continue
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            code.unparsed += 1
            continue
        for node in ast.walk(tree):
            reader = _literal_key_reader(node)
            if reader is not None:
                enum = "Experiment" if reader in EXPERIMENT_READERS else "Flag"
                code.errors.append(
                    (
                        relative,
                        node.lineno,
                        f"{reader}() reads a flag by a string literal. Declare the "
                        f"key in {enum} and pass {enum}.<NAME>, so this check sees it.",
                    )
                )


def _is_test_file(path: str) -> bool:
    parts = path.split("/")
    name = parts[-1]
    return (
        name.endswith("_test.py")
        or name.startswith("test_")
        or name == "conftest.py"
        or any(part in ("test", "tests") for part in parts[:-1])
    )


def _literal_key_reader(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Name):
        name = func.id
    elif isinstance(func, ast.Attribute):
        name = func.attr
    else:
        return None
    if name not in FLAG_READERS | EXPERIMENT_READERS:
        return None
    candidates = list(node.args[:1]) + [
        keyword.value for keyword in node.keywords if keyword.arg == "flag_key"
    ]
    for value in candidates:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return name
    return None


# --- What PostHog defines -----------------------------------------------------


@dataclasses.dataclass
class Response:
    status: int
    body: bytes

    def json(self):
        try:
            return json.loads(self.body or b"null")
        except ValueError:
            return None


# (url, headers, body): a GET when the body is None, else a POST of it.
Transport = Callable[[str, Mapping[str, str], "bytes | None"], Response]


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise SnapshotError("A request was redirected; nothing followed.")


def urllib_transport(
    url: str, headers: Mapping[str, str], body: bytes | None = None
) -> Response:
    # No proxies, no redirects, nothing inherited from the environment.
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _NoRedirects()
    )
    request = urllib.request.Request(
        url,
        data=body,
        method="GET" if body is None else "POST",
        headers=dict(headers),
    )
    try:
        with opener.open(request, timeout=HTTP_TIMEOUT) as response:
            return Response(response.status, response.read(MAX_BYTES))
    except SnapshotError:
        raise
    except urllib.error.HTTPError as error:
        # Only the token exchange keeps an error's body, to read PostHog's
        # error code from it; a flag list's error keeps only its status.
        data = b""
        if body is not None:
            try:
                data = error.read(MAX_BYTES)
            except Exception:
                data = b""
        return Response(error.code, data)
    except Exception:
        # The exception's text could name the request; only fixed text leaves.
        raise SnapshotError("Could not reach PostHog.") from None


def workload_token(
    env: Mapping[str, str],
    project_id: int,
    label: str,
    transport: Transport,
    out: Callable[[str], None],
) -> str:
    """A PostHog token for one project, traded for the job's GitHub OIDC token.

    PostHog gives it the scopes of the trusted workload that matches this
    repository in the feature-flag-check environment, and it lasts minutes:
    enough for a project's few pages, so it is never renewed. Both tokens are
    masked in the log the moment they arrive.
    """
    oidc_token = _oidc_token(env, transport)
    out(f"::add-mask::{oidc_token}")
    body = urllib.parse.urlencode(
        {
            "grant_type": TOKEN_EXCHANGE,
            "subject_token_type": ID_TOKEN,
            "subject_token": oidc_token,
            "resource": f"{POSTHOG_HOST}/api/projects/{project_id}",
        }
    ).encode()
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
    }
    response = transport(POSTHOG_TOKEN_URL, headers, body)
    data = response.json()
    if response.status == 200:
        token = data.get("access_token") if isinstance(data, dict) else None
        if not isinstance(token, str) or not TOKEN_RE.fullmatch(token):
            raise SnapshotError(
                f"PostHog's token exchange for the {label} project held no usable token."
            )
        out(f"::add-mask::{token}")
        return token
    # Only PostHog's error code is kept, and only when it has the expected
    # form: the rest of the answer can echo the job's claims.
    code = data.get("error_code") if isinstance(data, dict) else None
    if not isinstance(code, str) or not WORKLOAD_ERROR_RE.fullmatch(code):
        raise SnapshotError(
            f"PostHog answered {response.status} to the {label} token exchange."
        )
    if code in NOT_TRUSTED:
        raise NotTrusted(
            f"PostHog doesn't trust this job for the {label} project ({code}): "
            f"add a trusted workload to project {project_id} for {REPOSITORY} "
            f"in the {SNAPSHOT_ENVIRONMENT} environment."
        )
    raise SnapshotError(
        f"PostHog refused the job's OIDC token for the {label} project ({code})."
    )


def _oidc_token(env: Mapping[str, str], transport: Transport) -> str:
    # GitHub sets both for a job with the id-token: write permission.
    url = env.get("ACTIONS_ID_TOKEN_REQUEST_URL", "")
    request_token = env.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "")
    if not url.startswith("https://") or not request_token:
        raise SnapshotError(
            "The job can't ask GitHub for an OIDC token: it needs the id-token: write permission."
        )
    separator = "&" if "?" in url else "?"
    headers = {
        "Authorization": f"Bearer {request_token}",
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
    }
    try:
        response = transport(
            url + separator + urllib.parse.urlencode({"audience": POSTHOG_HOST}),
            headers,
            None,
        )
    except SnapshotError:
        raise SnapshotError("Could not reach GitHub for an OIDC token.") from None
    if response.status != 200:
        raise SnapshotError(
            f"GitHub answered {response.status} to the OIDC token request."
        )
    data = response.json()
    token = data.get("value") if isinstance(data, dict) else None
    if not isinstance(token, str) or not TOKEN_RE.fullmatch(token):
        raise SnapshotError("GitHub's OIDC token answer held no usable token.")
    return token


def read_project(
    project_id: int, label: str, token: str, transport: Transport
) -> list[tuple[str, bool]]:
    """``(key, evaluable in memory)`` for each flag the project defines.

    Pages are requested by offset on the fixed host; PostHog's own ``next``
    link is only read as "more pages exist", so no request goes anywhere else.
    """
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
    }
    flags: list[tuple[str, bool]] = []
    offset = 0
    for _ in range(MAX_PAGES):
        url = (
            f"{POSTHOG_HOST}/api/projects/{project_id}/feature_flags/"
            f"?limit={PAGE_SIZE}&offset={offset}"
        )
        response = transport(url, headers, None)
        if response.status != 200:
            raise SnapshotError(
                f"PostHog answered {response.status} for the {label} flag list."
            )
        data = response.json()
        results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(results, list):
            raise SnapshotError(
                f"PostHog's {label} flag list was not the expected JSON."
            )
        for item in results:
            if not isinstance(item, dict) or not isinstance(item.get("key"), str):
                raise SnapshotError(
                    f"PostHog's {label} flag list held an entry without a key."
                )
            if item.get("deleted") is True:
                continue
            flags.append((item["key"], _evaluable_in_memory(item)))
        if not results or not data.get("next"):
            return flags
        offset += len(results)
    raise SnapshotError(f"PostHog's {label} flag list had more than {MAX_PAGES} pages.")


def _evaluable_in_memory(flag: dict) -> bool:
    """Whether the backend's local evaluation holds this flag.

    Its definitions leave out encrypted-payload flags and the newer rules
    format, and a client-only flag never reaches a server SDK; the backend
    would then answer the flag through a network call per read, and the
    browser's flags and experiments never.
    """
    filters = flag.get("filters")
    return (
        flag.get("has_encrypted_payloads") is not True
        and not (isinstance(filters, dict) and filters.get("version") == 2)
        and flag.get("evaluation_runtime") != "client"
    )


def digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def snapshot(
    env: Mapping[str, str],
    transport: Transport,
    now: datetime.datetime,
    out: Callable[[str], None],
) -> int:
    path = env.get("FLAG_SNAPSHOT_PATH", "")
    if not path:
        out("::error::FLAG_SNAPSHOT_PATH is not set.")
        return 2
    projects = {}
    try:
        tokens: dict[str, str] = {}
        # Project name -> why PostHog refused it. Nothing logged below is
        # taken from `tokens`, which holds the PostHog tokens themselves.
        untrusted: dict[str, str] = {}
        for name, (label, project_id) in PROJECTS.items():
            try:
                tokens[name] = workload_token(env, project_id, label, transport, out)
            except NotTrusted as error:
                untrusted[name] = str(error)
        if len(untrusted) == len(PROJECTS):
            # Trusted in neither project: not set up yet, or switched off. A
            # warning, not a failure: nothing is written, and checks warn and
            # pass once the last snapshot is two days old.
            for line in untrusted.values():
                out(f"::warning::{line}")
            out("No snapshot was written.")
            return 0
        if untrusted:
            # Trusted in one project only: a setup left half done, or one
            # workload removed. That fails, so it never passes for a check
            # that still compares.
            for line in untrusted.values():
                out(f"::error::{line}")
            # Not named for trust: CodeQL reads a name holding "trusted" as a
            # secret, and these are only the project labels.
            answered = _join(
                [
                    label
                    for name, (label, _) in PROJECTS.items()
                    if name not in untrusted
                ]
            )
            out(
                f"::error::PostHog trusts this job for {answered} only, so no "
                "snapshot was written: trust it in both projects, or in neither."
            )
            return 1
        for name, (label, project_id) in PROJECTS.items():
            flags = read_project(project_id, label, tokens[name], transport)
            projects[name] = {
                "defined": {digest(k) for k, _ in flags},
                "not_local": {digest(k) for k, local in flags if not local},
            }
    except SnapshotError as error:
        out(f"::error::{error}")
        return 1
    except Exception as error:
        out(
            f"::error::Unexpected {type(error).__name__} while reading PostHog; no details are logged."
        )
        return 1
    _write_snapshot(env, path, now, projects, out)
    return 0


def _write_snapshot(
    env: Mapping[str, str],
    path: str,
    read_at: datetime.datetime,
    projects: dict,
    out: Callable[[str], None],
) -> None:
    for name, (label, _) in PROJECTS.items():
        out(
            f"{label}: {len(projects[name]['defined'])} flags defined, "
            f"{len(projects[name]['not_local'])} outside local evaluation."
        )
    document = {
        "version": SNAPSHOT_VERSION,
        "read_at": _stamp(read_at),
        "projects": {
            name: {
                "defined": sorted(projects[name]["defined"]),
                "not_local": sorted(projects[name]["not_local"]),
            }
            for name in PROJECTS
        },
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    _set_output(env, "written", "true")
    out("Snapshot written.")


def _stamp(moment: datetime.datetime) -> str:
    return moment.strftime(STAMP_FORMAT)


def _set_output(env: Mapping[str, str], name: str, value: str) -> None:
    output = env.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"{name}={value}\n")


# --- The comparison -----------------------------------------------------------


def load_snapshot(
    path: str,
    now: datetime.datetime,
    max_age: datetime.timedelta = SNAPSHOT_MAX_AGE,
) -> tuple[dict | None, str]:
    """The snapshot's projects, or None and why it can't be used."""
    if not path or not Path(path).is_file():
        return None, (
            "No PostHog flag snapshot was found, so this check compared nothing. "
            "PostHog may not trust the snapshot job yet."
        )
    try:
        read_at, projects = _parse_snapshot(path)
    except ValueError:
        return (
            None,
            "The PostHog flag snapshot is unreadable, so this check compared nothing.",
        )
    if now - read_at > max_age:
        return None, (
            "The newest PostHog flag snapshot is more than "
            f"{int(SNAPSHOT_MAX_AGE.total_seconds()) // 3600} hours old, so this "
            "check compared nothing."
        )
    if read_at - now > CLOCK_SKEW:
        return None, (
            "The newest PostHog flag snapshot is dated in the future, so this "
            "check compared nothing."
        )
    return projects, ""


def _parse_snapshot(path: str) -> tuple[datetime.datetime, dict]:
    """When PostHog was read for the snapshot, and its projects' digests.
    ValueError when it isn't a snapshot this script wrote."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        read_at = datetime.datetime.strptime(document["read_at"], STAMP_FORMAT).replace(
            tzinfo=datetime.timezone.utc
        )
        projects = {
            name: {
                "defined": _digests(document["projects"][name]["defined"]),
                "not_local": _digests(document["projects"][name]["not_local"]),
            }
            for name in PROJECTS
        }
        if document["version"] != SNAPSHOT_VERSION:
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError("not a flag snapshot") from None
    return read_at, projects


def _digests(values) -> frozenset[str]:
    if not isinstance(values, list) or not all(
        isinstance(value, str) and DIGEST.fullmatch(value) for value in values
    ):
        raise ValueError
    return frozenset(values)


def check(
    env: Mapping[str, str],
    root: Path,
    now: datetime.datetime,
    out: Callable[[str], None],
) -> int:
    code = declared_flags(root)
    final = env.get("FLAG_CHECK_FINAL") == "1"
    # What became of the fresh read flag_snapshot_check.sh asked for; a value
    # this doesn't know says only that a read may not have arrived. Anything
    # but "own" means this final look follows a first look.
    read = env.get("FLAG_CHECK_READ", "own")
    if read not in READ_OUTCOMES:
        read = "pending"
    after_first_look = final and read != "own"
    max_age = SNAPSHOT_MAX_AGE + (
        FINAL_LOOK_GRACE if after_first_look else datetime.timedelta()
    )
    projects, why = load_snapshot(env.get("FLAG_SNAPSHOT_PATH", ""), now, max_age)
    if not final and not code.errors and projects:
        # A first look. When a fresh read might settle it, say so and stop
        # before any annotation, so a check the fresh read settles leaves none
        # behind. Errors in the code itself stand whatever PostHog says.
        missing, not_local = _compare(code.flags, projects)
        if missing or not_local:
            count = len({flag.key for flag, _ in missing + not_local})
            noun = "flag" if count == 1 else "flags"
            out(
                f"The newest snapshot doesn't hold {count} declared {noun} in a form "
                "the backend can use, so PostHog is asked for a fresh read before "
                "this check decides."
            )
            return ASK_FOR_A_FRESH_READ
    for path, line, message in code.errors:
        out(_annotation("error", path, line, message))
    if code.unparsed:
        out(
            f"::notice::{code.unparsed} backend files could not be parsed and were not scanned."
        )
    if projects is None:
        out(f"::warning::{why}")
        return 1 if code.errors else 0
    missing, not_local = _compare(code.flags, projects)
    for flag, labels in missing:
        out(
            _annotation(
                "error",
                flag.path,
                flag.line,
                f"PostHog does not define {flag.key} ({flag.name}) in {_join(labels)}.",
            )
        )
    for flag, labels in not_local:
        out(
            _annotation(
                "error",
                flag.path,
                flag.line,
                f"{flag.key} exists in {_join(labels)} as an encrypted-payload, newer-format "
                "or client-only flag; recreate it as a standard flag the server can evaluate.",
            )
        )
    if missing:
        for line in _missing_message(missing, read):
            out(line)
    elif not_local:
        # The steps for missing flags hold this line; flags only in the wrong
        # form need it as much.
        out(READ_OUTCOMES[read])
    _report_unread(code.flags, projects, out)
    if missing or not_local or code.errors:
        return 1
    out(
        f"PostHog defines all {len(code.flags)} flags the code declares, in Prod and Dev."
    )
    return 0


def _compare(flags: list[Declared], projects: dict) -> tuple[list, list]:
    missing, not_local = [], []
    for flag in flags:
        hashed = digest(flag.key)
        absent = [
            label
            for name, (label, _) in PROJECTS.items()
            if hashed not in projects[name]["defined"]
        ]
        remote = [
            label
            for name, (label, _) in PROJECTS.items()
            if hashed in projects[name]["not_local"]
        ]
        if absent:
            missing.append((flag, absent))
        if remote:
            not_local.append((flag, remote))
    return missing, not_local


# What the last line of a failure says, by FLAG_CHECK_READ: what became of the
# fresh read flag_snapshot_check.sh asked for, or "own" for the snapshot
# workflow's check of the snapshot its own run read. Unset means "own": the
# check used the snapshot it was given and claims nothing fresher.
READ_OUTCOMES = {
    "own": (
        "This check used the snapshot its own run read. Re-running only this job "
        "reuses that snapshot; run the whole workflow for a fresh read."
    ),
    "fresh": (
        "PostHog was read again before this check failed, at most once every 10 "
        "minutes. Created the flag just now? Re-run this check in 10 minutes."
    ),
    "pending": (
        "A fresh read was asked for, but none newer than the snapshot arrived in "
        "time. Re-run this check in a few minutes."
    ),
    "unavailable": (
        "This check couldn't ask PostHog for a fresh read, so the newest snapshot "
        f'decided. A maintainer can run "{SNAPSHOT_WORKFLOW}", then re-run this check.'
    ),
}


def _missing_message(missing: list, read: str = "own") -> list[str]:
    labels = {label for _, absent in missing for label in absent}
    lines = ["Feature flags the code declares but PostHog does not define:"]
    for flag, absent in missing:
        lines.append(
            f"  {flag.key}  missing in: {_join(absent, ', ')}  [{flag.path}:{flag.line} {flag.name}]"
        )
    lines += [
        "Until it exists the code runs on its call-site default and nobody can change it.",
        "Create it with exactly this key in each project listed:",
    ]
    lines += [
        f"  {POSTHOG_HOST}/project/{project_id}/feature_flags"
        for label, project_id in PROJECTS.values()
        if label in labels
    ]
    lines += [
        "State: default off or a payload flag -> disabled, 0% rollout, no payload. "
        "Default on -> enabled, 100%, saved in one step.",
        "No PostHog access? Ask a maintainer on the PR. Not your flag? It was removed "
        "from PostHog; tell the team.",
        READ_OUTCOMES[read],
        "See docs/engineering/feature-flags.md#adding-a-flag",
    ]
    return lines


def _report_unread(
    flags: list[Declared], projects: dict, out: Callable[[str], None]
) -> None:
    declared = {digest(flag.key) for flag in flags}
    counts = [
        f"{label} {len(projects[name]['defined'] - declared)}"
        for name, (label, _) in PROJECTS.items()
    ]
    out(
        f"PostHog flags the code doesn't declare: {', '.join(counts)}. Not a failure; "
        "the flag audit decides what to retire."
    )


def _join(labels: list[str], separator: str = " and ") -> str:
    return separator.join(
        f"{label} ({dict(PROJECTS.values())[label]})" for label in labels
    )


def _annotation(level: str, path: str, line: int, message: str) -> str:
    """A workflow command; every value is escaped so none can start another."""
    safe_path = re.sub(r"[^A-Za-z0-9_./-]", "_", path)
    text = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return f"::{level} file={safe_path},line={int(line)}::{text}"


def run(
    env: Mapping[str, str],
    *,
    transport: Transport = urllib_transport,
    now: datetime.datetime | None = None,
    out: Callable[[str], None] = print,
) -> int:
    moment = now or datetime.datetime.now(datetime.timezone.utc)
    mode = env.get("FLAG_CHECK_MODE", "")
    if mode == "snapshot":
        return snapshot(env, transport, moment, out)
    if mode == "check":
        return check(env, Path(env.get("FLAG_CHECK_ROOT") or os.getcwd()), moment, out)
    out("::error::FLAG_CHECK_MODE must be snapshot or check.")
    return 2


if __name__ == "__main__":
    sys.exit(run(os.environ))
