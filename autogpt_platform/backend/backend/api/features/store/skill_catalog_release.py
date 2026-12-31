"""Read one commit of the skills catalog into validated packages and experts.

``autogpt_platform/catalog`` holds ``catalog.yml`` (each package's
categories and required integrations), ``skills/<slug>/`` (the package),
``experts/<key>.yml`` (each roster template) and ``release.json``, which lists
the executable files and what is retired. :func:`load_release` verifies all of
it: every package passes the checks an upload gets, every expert file parses,
and a schema 2 manifest's hashes match. Nothing here touches the database;
:mod:`backend.api.features.store.skill_catalog` publishes what this returns.

Environment, none of it needed to publish the bundled catalog:

``SKILLS_CATALOG_PATH``
    A local checkout to use instead. A publish refuses one with uncommitted
    changes.
``SKILLS_CATALOG_REPO`` / ``SKILLS_CATALOG_REF``
    A repo (``owner/name``) to download instead, at a branch, tag or commit
    (default ``main``). A ref without a repo is refused: another commit of the
    bundled catalog is published from a checkout of it.
``SKILLS_CATALOG_TOKEN``
    A GitHub token, optional for the public catalog; ``GITHUB_TOKEN`` is the
    fallback. Required for a private fork: with one, the download goes
    through GitHub's REST API; without one, it skips that API and its rate
    limit (:func:`fetch_catalog`).
"""

import io
import json
import logging
import os
import re
import subprocess
import tarfile
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict
from typing_extensions import TypedDict

from backend.api.features.experts.roster import (
    EXPERT_FILE_SUFFIX,
    EXPERTS_DIR,
    RosterError,
    expert_file,
    load_roster,
    parse_expert,
)
from backend.api.features.experts.roster_types import RosterEntry
from backend.copilot.service import strip_server_injected_tags
from backend.copilot.tools.skills import (
    ParsedSkill,
    SkillFile,
    SkillPackage,
    SkillPackageError,
    _validate_name,
    parse_skill_markdown,
    validate_package,
    validate_skill_content,
)
from backend.data.skill_package import SKILL_MD, file_sha256, package_tree_sha256

from .categories import validate_canonical_categories
from .skill_catalog_github import github_get

logger = logging.getLogger(__name__)

DEFAULT_CATALOG_REF = "main"
# autogpt_platform/catalog, beside this backend in the repository and its image.
BUNDLED_CATALOG = Path(__file__).resolve().parents[5] / "catalog"
# Where that folder sits in a download of this repository or a fork of it.
CATALOG_SUBPATH = Path("autogpt_platform") / "catalog"
BUNDLED_REPOSITORY = "Significant-Gravitas/AutoGPT"
CATALOG_FILE = "catalog.yml"
RELEASE_FILE = "release.json"
SKILLS_DIR = "skills"
RELEASE_SCHEMA_VERSION = 2
UNHASHED_SCHEMA_VERSION = 3

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
# A commit as a build names it, in full or abbreviated.
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
_HEX256_RE = re.compile(r"^[0-9a-f]{64}$")


class CatalogError(ValueError):
    """The checkout is inconsistent with its manifest, or a package would
    fail the checks an install applies."""


class CatalogEntry(TypedDict):
    slug: str
    categories: list[str]
    required_providers: list[str]
    # `platform`, or `owner/repo/path` for a vendored skill.
    source: str | None
    license: str | None


class LoadedPackage(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    slug: str
    entry: CatalogEntry
    parsed: ParsedSkill
    # The SKILL.md exactly as the catalog holds it; installed verbatim.
    skill_markdown: str
    # Everything beside SKILL.md.
    files: list[SkillFile]
    # The catalog's tree_sha256, recomputed here from the bytes.
    package_sha256: str


class LoadedRelease(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    release_key: str
    manifest_sha256: str
    packages: list[LoadedPackage]
    retirements: list[str]
    experts: list[RosterEntry]
    retired_experts: list[str]

    @property
    def slugs(self) -> set[str]:
        return {package.slug for package in self.packages}


class CatalogSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    repository: str
    revision: str
    root: Path


# ---------------------------------------------------------------------------
# Loading a checkout
# ---------------------------------------------------------------------------


def load_release(root: Path) -> LoadedRelease:
    manifest_bytes = _read_bytes(root / RELEASE_FILE)
    manifest = _parse_manifest(manifest_bytes)
    if manifest["schema_version"] == UNHASHED_SCHEMA_VERSION:
        manifest = _with_hashes(root, manifest)
        manifest_bytes = json.dumps(manifest, sort_keys=True).encode()
    release_key = _require_str(manifest, "release_key")

    catalog_bytes = _read_bytes(root / CATALOG_FILE)
    if manifest.get("catalog_sha256") != file_sha256(catalog_bytes):
        raise CatalogError(f"{CATALOG_FILE} does not match its hash in {RELEASE_FILE}")
    entries = {entry["slug"]: entry for entry in load_catalog(root)}

    raw_packages = manifest.get("packages")
    if not isinstance(raw_packages, list) or not raw_packages:
        raise CatalogError(f"{RELEASE_FILE}: packages must be a non-empty list")
    manifest_slugs = [_require_str(raw, "slug") for raw in raw_packages]
    if len(set(manifest_slugs)) != len(manifest_slugs):
        raise CatalogError(f"{RELEASE_FILE}: a package is listed twice")
    if set(manifest_slugs) != set(entries):
        missing = sorted(set(entries) - set(manifest_slugs))
        extra = sorted(set(manifest_slugs) - set(entries))
        raise CatalogError(
            f"{RELEASE_FILE} and {CATALOG_FILE} disagree: "
            f"not in manifest {missing}, not in catalog {extra}"
        )
    packages = [_load_package(root, entries[raw["slug"]], raw) for raw in raw_packages]

    retirements = _require_slug_list(manifest, "retirements")
    if overlap := sorted(set(retirements) & set(entries)):
        raise CatalogError(f"retired but still in the catalog: {overlap}")
    experts = _load_experts(root, manifest, set(entries))
    retired_experts = _require_slug_list(manifest, "retired_experts")
    if overlap := sorted(set(retired_experts) & {e["key"] for e in experts}):
        raise CatalogError(f"retired but still in the roster: {overlap}")

    return LoadedRelease(
        release_key=release_key,
        manifest_sha256=file_sha256(manifest_bytes),
        packages=packages,
        retirements=retirements,
        experts=experts,
        retired_experts=retired_experts,
    )


def _parse_manifest(manifest_bytes: bytes) -> dict:
    try:
        manifest = json.loads(manifest_bytes)
    except json.JSONDecodeError as exc:
        raise CatalogError(f"{RELEASE_FILE}: not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise CatalogError(f"{RELEASE_FILE} must contain an object")
    supported = (RELEASE_SCHEMA_VERSION, UNHASHED_SCHEMA_VERSION)
    if manifest.get("schema_version") not in supported:
        raise CatalogError(
            f"{RELEASE_FILE}: schema_version {manifest.get('schema_version')!r} "
            f"is not one this backend publishes: {supported}"
        )
    if manifest.get("system_packages"):
        raise CatalogError("system_packages are not supported")
    return manifest


def _with_hashes(root: Path, manifest: dict) -> dict:
    """*manifest* with the schema 2 fields it leaves out, computed from the
    files. ``executable_files`` lists each executable as ``<slug>/<path>``:
    file modes are lost on Windows and in images built there."""
    if "executable_files" not in manifest:
        raise CatalogError(f"{RELEASE_FILE}: 'executable_files' is missing")
    executable = set(_require_slug_list(manifest, "executable_files"))
    if (root / SKILLS_DIR).is_symlink():
        raise CatalogError(f"{SKILLS_DIR}/ is missing")
    packages = []
    for slug in sorted(entry["slug"] for entry in load_catalog(root)):
        directory = root / SKILLS_DIR / slug
        if directory.is_symlink() or not directory.is_dir():
            raise CatalogError(f"{SKILLS_DIR}/{slug}/ is missing")
        files = [
            (path, file_sha256(content), f"{slug}/{path}" in executable)
            for path, content in _walk_package(directory, slug).items()
        ]
        executable -= {f"{slug}/{path}" for path, _, _ in files}
        packages.append(
            {
                "slug": slug,
                "tree_sha256": package_tree_sha256(files),
                "files": [
                    {"path": path, "sha256": digest, "executable": flag}
                    for path, digest, flag in files
                ],
            }
        )
    if executable:
        raise CatalogError(f"executable_files not found: {sorted(executable)}")
    experts_dir = root / EXPERTS_DIR
    if experts_dir.is_symlink():
        raise CatalogError(f"{EXPERTS_DIR}/ is missing")
    for path in experts_dir.glob(f"*{EXPERT_FILE_SUFFIX}"):
        if path.is_symlink() or not path.is_file():
            raise CatalogError(f"{EXPERTS_DIR}/{path.name} is missing")
    try:
        roster = load_roster(root) if experts_dir.is_dir() else []
    except (RosterError, UnicodeDecodeError) as exc:
        raise CatalogError(str(exc)) from exc
    return {
        **manifest,
        "catalog_sha256": file_sha256(_read_bytes(root / CATALOG_FILE)),
        "packages": packages,
        "experts": [
            {
                "key": entry["key"],
                "sha256": file_sha256(_read_bytes(expert_file(root, entry["key"]))),
                "skills": entry["bundled_skills"],
            }
            for entry in roster
        ],
    }


def load_catalog(root: Path) -> list[CatalogEntry]:
    """The catalog's entries, each with a canonical category set."""
    raw = yaml.safe_load(_read_bytes(root / CATALOG_FILE).decode("utf-8")) or {}
    if not isinstance(raw, dict):
        raise CatalogError(f"{CATALOG_FILE} must contain a mapping")
    skills = raw.get("skills") or []
    if not isinstance(skills, list):
        raise CatalogError(f"{CATALOG_FILE}: skills must be a list")
    entries: list[CatalogEntry] = []
    seen: set[str] = set()
    for item in skills:
        entry = _catalog_entry(item)
        if entry["slug"] in seen:
            raise CatalogError(f"{CATALOG_FILE}: '{entry['slug']}' is listed twice")
        seen.add(entry["slug"])
        entries.append(entry)
    if not entries:
        raise CatalogError(f"{CATALOG_FILE} lists no skills")
    return entries


def _catalog_entry(item: object) -> CatalogEntry:
    if not isinstance(item, dict):
        raise CatalogError(f"{CATALOG_FILE}: every skill must be a mapping")
    slug = str(item.get("slug") or "").strip()
    if not slug:
        raise CatalogError(f"{CATALOG_FILE}: an entry has no slug")
    if error := _validate_name(slug):
        raise CatalogError(f"{CATALOG_FILE}: '{slug}' {error}")
    categories = item.get("categories") or []
    providers = item.get("required_providers") or []
    for label, value in (("categories", categories), ("required_providers", providers)):
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise CatalogError(
                f"{CATALOG_FILE}: '{slug}' {label} must be a list of strings"
            )
    try:
        canonical = validate_canonical_categories(categories)
    except ValueError as exc:
        raise CatalogError(f"{CATALOG_FILE}: '{slug}': {exc}") from exc
    return CatalogEntry(
        slug=slug,
        categories=canonical,
        required_providers=providers,
        source=_optional_str(item.get("source")),
        license=_optional_str(item.get("license")),
    )


def _load_package(root: Path, entry: CatalogEntry, raw: dict) -> LoadedPackage:
    slug = entry["slug"]
    directory = root / SKILLS_DIR / slug
    if directory.is_symlink() or not directory.is_dir():
        raise CatalogError(f"{SKILLS_DIR}/{slug}/ is missing")
    expected = _manifest_files(slug, raw)
    on_disk = _walk_package(directory, slug)
    if set(on_disk) != set(expected):
        missing = sorted(set(expected) - set(on_disk))
        extra = sorted(set(on_disk) - set(expected))
        raise CatalogError(
            f"{slug}: checkout and manifest disagree: missing {missing}, unlisted {extra}"
        )
    hashed: list[tuple[str, str, bool]] = []
    for path, content in on_disk.items():
        digest, executable = expected[path]
        if file_sha256(content) != digest:
            raise CatalogError(f"{slug}: '{path}' does not match its hash")
        hashed.append((path, digest, executable))
    package_sha256 = package_tree_sha256(hashed)
    if raw.get("tree_sha256") != package_sha256:
        raise CatalogError(f"{slug}: tree_sha256 does not match the files")
    text, parsed = _parse_skill_md(slug, on_disk[SKILL_MD])
    files = [
        SkillFile(relative_path=path, content=content, is_executable=expected[path][1])
        for path, content in sorted(on_disk.items())
        if path != SKILL_MD
    ]
    try:
        validate_skill_content(parsed.description, parsed.body, list(parsed.triggers))
        validate_package(SkillPackage(skill_md=text, files=files))
    except (ValueError, SkillPackageError) as exc:
        raise CatalogError(f"{slug}: {exc}") from exc
    return LoadedPackage(
        slug=slug,
        entry=entry,
        parsed=parsed,
        skill_markdown=text,
        files=files,
        package_sha256=package_sha256,
    )


def _manifest_files(slug: str, raw: dict) -> dict[str, tuple[str, bool]]:
    raw_files = raw.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise CatalogError(f"{slug}: files must be a non-empty list")
    expected: dict[str, tuple[str, bool]] = {}
    for item in raw_files:
        path = _require_str(item, "path")
        if path in expected:
            raise CatalogError(f"{slug}: file '{path}' is listed twice")
        digest = _require_str(item, "sha256")
        if not _HEX256_RE.fullmatch(digest):
            raise CatalogError(f"{slug}: '{path}' has a malformed sha256")
        if not isinstance(item.get("executable"), bool):
            raise CatalogError(f"{slug}: '{path}' executable must be a boolean")
        expected[path] = (digest, item["executable"])
    if SKILL_MD not in expected:
        raise CatalogError(f"{slug}: manifest lists no {SKILL_MD}")
    return expected


def _parse_skill_md(slug: str, content: bytes) -> tuple[str, ParsedSkill]:
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CatalogError(f"{slug}: {SKILL_MD} is not UTF-8") from exc
    if strip_server_injected_tags(text) != text:
        raise CatalogError(f"{slug}: {SKILL_MD} carries reserved server tags")
    parsed = parse_skill_markdown(text)
    if parsed is None:
        raise CatalogError(f"{slug}: {SKILL_MD} is not a valid SKILL.md")
    if parsed.name != slug:
        raise CatalogError(
            f"{slug}: {SKILL_MD} declares name '{parsed.name}'; the frontmatter "
            "name is the installed skill's name and must match the slug"
        )
    return text, parsed


def _walk_package(directory: Path, slug: str) -> dict[str, bytes]:
    """Every regular file under the package folder by relative posix path."""
    files: dict[str, bytes] = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory).as_posix()
        if path.is_symlink():
            raise CatalogError(f"{slug}: '{relative}' is a symlink")
        if path.is_file():
            files[relative] = path.read_bytes()
    return files


def _load_experts(
    root: Path, manifest: dict, active_slugs: set[str]
) -> list[RosterEntry]:
    raw_experts = manifest.get("experts")
    if not isinstance(raw_experts, list):
        raise CatalogError(f"{RELEASE_FILE}: experts must be a list")
    experts: list[RosterEntry] = []
    keys: set[str] = set()
    for raw in raw_experts:
        key = _require_str(raw, "key")
        if key in keys:
            raise CatalogError(f"{RELEASE_FILE}: expert '{key}' is listed twice")
        keys.add(key)
        experts.append(_load_expert(root, key, raw, active_slugs))
    directory = root / EXPERTS_DIR
    if directory.is_dir():
        unlisted = sorted(
            path.name[: -len(EXPERT_FILE_SUFFIX)]
            for path in directory.glob(f"*{EXPERT_FILE_SUFFIX}")
            if path.name[: -len(EXPERT_FILE_SUFFIX)] not in keys
        )
        if unlisted:
            raise CatalogError(f"experts not in {RELEASE_FILE}: {unlisted}")
    names = [entry["name"].lower() for entry in experts]
    if len(set(names)) != len(names):
        raise CatalogError("two experts share a display name")
    return experts


def _load_expert(
    root: Path, key: str, raw: dict, active_slugs: set[str]
) -> RosterEntry:
    named = f"{EXPERTS_DIR}/{key}{EXPERT_FILE_SUFFIX}"
    content = _read_bytes(expert_file(root, key))
    if raw.get("sha256") != file_sha256(content):
        raise CatalogError(f"{named} does not match its hash")
    try:
        entry = parse_expert(content.decode("utf-8"), expected_key=key)
    except (RosterError, UnicodeDecodeError) as exc:
        raise CatalogError(f"{named}: {exc}") from exc
    if raw.get("skills") != entry["bundled_skills"]:
        raise CatalogError(
            f"{RELEASE_FILE}: expert '{key}' skills differ from its file"
        )
    if unknown := [s for s in entry["bundled_skills"] if s not in active_slugs]:
        raise CatalogError(
            f"expert '{key}' bundles skills not in the catalog: {unknown}"
        )
    return entry


def _read_bytes(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise CatalogError(f"{path.name} is missing")
    return path.read_bytes()


def _require_str(mapping: object, key: str) -> str:
    if not isinstance(mapping, dict) or not isinstance(mapping.get(key), str):
        raise CatalogError(f"{RELEASE_FILE}: '{key}' must be a string")
    value = mapping[key].strip()
    if not value:
        raise CatalogError(f"{RELEASE_FILE}: '{key}' is empty")
    return value


def _require_slug_list(manifest: dict, key: str) -> list[str]:
    value = manifest.get(key, [])
    if not isinstance(value, list) or not all(isinstance(s, str) for s in value):
        raise CatalogError(f"{RELEASE_FILE}: '{key}' must be a list of strings")
    if len(set(value)) != len(value):
        raise CatalogError(f"{RELEASE_FILE}: '{key}' has a duplicate")
    return sorted(value)


def _optional_str(value: object) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text or None


# ---------------------------------------------------------------------------
# Fetching a commit onto disk
# ---------------------------------------------------------------------------


def resolve_catalog(into: Path) -> CatalogSource:
    """The checkout to publish: ``SKILLS_CATALOG_PATH`` if set; else, when a
    repo is configured, that download under *into*; else the bundled
    catalog."""
    local = os.environ.get("SKILLS_CATALOG_PATH")
    if local:
        return local_catalog(Path(local))
    target = download_target(
        os.environ.get("SKILLS_CATALOG_REPO"), os.environ.get("SKILLS_CATALOG_REF")
    )
    if target is not None:
        return fetch_catalog(into, repo=target[0], ref=target[1])
    return bundled_catalog()


def download_target(repo: str | None, ref: str | None) -> tuple[str, str] | None:
    """The repo and ref to download, or ``None`` for no download. A ref
    without a repo is refused rather than guessed at."""
    if not repo:
        if ref:
            raise CatalogError(
                f"catalog ref {ref!r} names no repo: set SKILLS_CATALOG_REPO "
                "(--repo), or publish a checkout of that commit with "
                "SKILLS_CATALOG_PATH (--path)"
            )
        return None
    return repo, ref or DEFAULT_CATALOG_REF


def bundled_catalog() -> CatalogSource:
    """``autogpt_platform/catalog`` at the commit checked out. An image has
    no checkout to ask, so it names the commit it was built from
    (``SENTRY_RELEASE``), or ``bundled`` when its build named none."""
    return CatalogSource(
        repository=BUNDLED_REPOSITORY,
        revision=_git_head(BUNDLED_CATALOG) or _build_commit() or "bundled",
        root=BUNDLED_CATALOG,
    )


def _build_commit() -> str | None:
    commit = os.environ.get("SENTRY_RELEASE", "").strip()
    return commit if _COMMIT_RE.fullmatch(commit) else None


def fetch_catalog(into: Path, *, repo: str, ref: str) -> CatalogSource:
    """Download *repo* at *ref* into *into*. The source names the exact
    commit the ref resolved to, so a release log entry is reproducible even
    when the ref was a branch. Each request rides out a GitHub blip
    (:mod:`skill_catalog_github`).

    With a token, which a private fork needs, the ref is resolved and that
    commit downloaded through GitHub's REST API. Without one, that API allows
    60 requests an hour per IP address, which CI runners and NATs share, so
    the archive comes from codeload instead, which that limit doesn't cover,
    and the commit is read from the archive itself."""
    headers = github_headers()
    if "Authorization" in headers:
        revision = ref if _SHA_RE.fullmatch(ref) else resolve_ref(repo, ref, headers)
        url = f"https://api.github.com/repos/{repo}/tarball/{revision}"
    else:
        revision = None
        url = f"https://codeload.github.com/{repo}/tar.gz/{ref}"
    logger.info(f"Downloading {url}")
    response = github_get(url, headers=headers, timeout=120)
    with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as tar:
        _extract_catalog_archive(tar, into)
        revision = revision or _archived_commit(tar, f"{repo}@{ref}")
    # GitHub wraps the tree in one directory: "<owner>-<repo>-<sha>" from the
    # API, "<repo>-<ref>" from codeload.
    roots = [p for p in into.iterdir() if p.is_dir()]
    if len(roots) != 1:
        raise CatalogError(f"unexpected tarball layout for {repo}: {roots}")
    return CatalogSource(
        repository=repo, revision=revision, root=catalog_root(roots[0])
    )


def catalog_root(tree: Path) -> Path:
    """Where the catalog sits in a downloaded tree: at the top of a catalog
    repo, or under ``autogpt_platform/catalog`` in this one and its forks."""
    nested = tree / CATALOG_SUBPATH
    return nested if (nested / RELEASE_FILE).is_file() else tree


def _archived_commit(archive: tarfile.TarFile, named: str) -> str:
    """The commit *archive* was built from. GitHub builds archives with
    ``git archive``, which writes the commit into the pax global header."""
    commit = archive.pax_headers.get("comment", "")
    if not _SHA_RE.fullmatch(commit):
        raise CatalogError(f"the archive of {named} names no commit")
    return commit


def github_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "autogpt-platform-skills-catalog",
    }
    token = os.environ.get("SKILLS_CATALOG_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def resolve_ref(repo: str, ref: str, headers: dict[str, str]) -> str:
    """The commit *ref* points at now. A 40-hex ref is returned as is."""
    if _SHA_RE.fullmatch(ref):
        return ref
    response = github_get(
        f"https://api.github.com/repos/{repo}/commits/{ref}",
        headers={**headers, "Accept": "application/vnd.github.sha"},
        timeout=30,
    )
    sha = response.text.strip()
    if not _SHA_RE.fullmatch(sha):
        raise CatalogError(f"could not resolve {repo}@{ref} to a commit: {sha!r}")
    return sha


def local_catalog(root: Path) -> CatalogSource:
    """The checkout at *root*, to publish: refused when its commit, which the
    release log records, isn't what the folder holds."""
    revision = local_revision(root)
    resolved = root.resolve()
    if revision == "local" and any(
        (folder / ".git").exists() for folder in (resolved, *resolved.parents)
    ):
        raise CatalogError(f"git could not read the commit checked out at {root}")
    if revision != "local" and (changes := _uncommitted(root)):
        raise CatalogError(f"commit or remove these catalog changes first:\n{changes}")
    return CatalogSource(repository=f"file:{root}", revision=revision, root=root)


def local_revision(root: Path) -> str:
    """The commit checked out at *root*, a folder anywhere in a git checkout,
    else a marker."""
    return _git_head(root) or "local"


def _git_head(path: Path) -> str | None:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            env=_git_env(),
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return head if _SHA_RE.fullmatch(head) else None


def _uncommitted(root: Path) -> str:
    """Git's list of changes under *root*. Ignored files count, because a
    package is published with every file in its folder; only the bytecode that
    running the catalog's tools leaves is let through."""
    try:
        return subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal", "--ignored"]
            + ["--", ".", ":(exclude)tools/__pycache__"],
            cwd=root,
            env=_git_env(),
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout.rstrip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise CatalogError("could not check the catalog for changes") from exc


def _git_env() -> dict[str, str]:
    """This process's environment without git's own variables, which could
    point a command at another repository than the folder it runs in."""
    return {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }


def _extract_catalog_archive(archive: tarfile.TarFile, into: Path) -> None:
    """Extract with the data filter, including on Python versions before its backport."""
    if hasattr(tarfile, "data_filter"):
        archive.extractall(into, filter="data")
        return
    root = into.resolve()
    members = archive.getmembers()
    for member in members:
        target = (into / member.name).resolve()
        if not (member.isfile() or member.isdir()) or (
            target != root and root not in target.parents
        ):
            raise CatalogError(f"unsafe catalog archive member: {member.name}")
    archive.extractall(into, members=members)
