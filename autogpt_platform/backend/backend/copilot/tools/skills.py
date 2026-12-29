"""Self-distilled skill registry for CoPilot.

Skills follow the Anthropic Agent Skills protocol — each skill is a
folder under ``workspace://skills/{slug}/`` containing a ``SKILL.md``
file with YAML frontmatter (``name``, ``description``, optional
``triggers`` / ``version``) plus a markdown body. Optional sibling
``references/``, ``scripts/``, and ``assets/`` files live in the same
folder and are reachable via :tool:`read_workspace_file`.

The model discovers skills via the ``<available_skills>`` block that
:mod:`backend.copilot.service` injects into the first user message
(see ``inject_user_context``). It loads body + sibling list with
``read_skill`` and writes new skills via ``store_skill`` whenever a
procedure is worth re-using.

Default seeded skills (the agent-building guide and the MCP-tool guide)
ship as on-disk markdown under ``copilot/sdk/`` and are surfaced through
the same registry so the model uses one mechanism for both built-in
and user-distilled knowledge.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import posixpath
import re
import uuid
from asyncio import sleep
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn, TypeVar, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field

from backend.api.features.store.exceptions import VirusDetectedError, VirusScanError
from backend.copilot.context_blocks import ContextBlock
from backend.copilot.learning.content_approvals import current_content_approvals
from backend.copilot.learning.content_checks import (
    ContentCheckFailure,
    check_skill_bundle,
    collect_content_approvals,
)
from backend.copilot.learning.fingerprint import (
    behavior_fingerprint,
    behavior_tokens,
    evidence_fingerprint,
)
from backend.copilot.learning.history import record_registry_write
from backend.copilot.learning.retrieval import (
    mark_index_revision_seen,
    origin_label,
    paused_skill_names,
    read_seen_index_revision,
    record_skill_loaded,
    resolve_current_version,
)
from backend.copilot.model import ChatSession
from backend.copilot.service import (
    SKILLS_CONTEXT_TAG,
    SKILLS_UPDATE_TAG,
    strip_server_injected_tags,
)
from backend.data.db_accessors import (
    experts_db,
    skill_db,
    skill_deletion_db,
    skill_learning_db,
    skill_versions_db,
    workspace_db,
    workspace_skill_db,
)
from backend.data.redis_client import get_redis_async
from backend.data.skill_capacity import MAX_SKILLS_PER_EXPERT
from backend.data.skill_capacity import SKILL_ORIGIN_LABELS as _ORIGIN_LABELS
from backend.data.skill_capacity import SKILL_ORIGIN_MARKETPLACE
from backend.data.skill_capacity import SKILL_ORIGIN_METADATA_KEY as _META_SKILL_ORIGIN
from backend.data.skill_capacity import SKILL_ORIGIN_USER
from backend.data.skill_capacity import SKILL_ORIGINS as _SKILL_ORIGINS
from backend.data.skill_capacity import SkillLimitError, SkillOwnedError
from backend.data.skill_capacity import normalize_skill_origin as _normalize_origin
from backend.data.skill_capacity import skill_name_key
from backend.data.skill_content_approvals import SkillContentApproval
from backend.data.skill_deletion import DeletedBehavior
from backend.data.skill_learning import owner_key_for
from backend.data.skill_package import (
    SKILL_MD,
    MergeBudget,
    MergedPackage,
    PackageFile,
    merge_packages,
    package_tree_sha256,
)
from backend.data.skill_version_files import SkillVersionFile
from backend.data.skill_versions import (
    SkillHeadRecord,
    SkillVersionRecord,
    content_hash,
)
from backend.data.workspace_scope import (
    EXPERT_SKILL_SCOPE_DENIED,
    WorkspaceAccessDeniedError,
    WorkspaceScope,
    expert_skills_folder,
)
from backend.executor.cluster_lock import AsyncClusterLock
from backend.integrations.credential_scope import acting_team_expert
from backend.util.dropped_cancel import raise_a_dropped_cancel
from backend.util.exceptions import ConflictError
from backend.util.settings import Config
from backend.util.workspace import SkillPackageFile, WorkspaceManager
from backend.util.workspace_storage import compute_file_checksum

if TYPE_CHECKING:
    # skill_model imports this module; the reconcile only names its types.
    from backend.api.features.store.skill_model import (
        ActiveSkillVersion,
        SkillVersionPackage,
    )

from .base import BaseTool
from .models import ErrorResponse, ResponseType, ToolResponseBase
from .skill_frontmatter import (
    SkillFrontmatterError,
    dump_skill_frontmatter,
    load_skill_frontmatter,
)
from .skill_merge import merge_skill_markdown
from .workdir import (
    read_workdir_bytes,
    remove_from_workdir,
    save_to_workdir,
    set_executable,
    workdir_root,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Limits — keep the per-turn <available_skills> index small enough that it
# does not strain Anthropic prompt caches and does not crowd out the user's
# turn budget.  A typical user skill line lands around 150-200 chars
# (~50 tok), so 150 entries ≈ 7.5k tokens.  Filling every description and
# trigger display to the index caps below is roughly 66k tokens under the same
# estimate; actual token cost varies by content and tokenizer.
# The cap is per owner folder and per origin: what the owner saves and what
# the platform installs (a hire's bundle, a marketplace install) each get
# MAX_SKILLS_PER_EXPERT, so a template's size never eats the owner's own room.
# Built-in seeded skills are tiny so first-touch users see well under
# 200 tokens of overhead.
# ---------------------------------------------------------------------------
MAX_NAME_CHARS = 64
MAX_DESCRIPTION_CHARS = 1024
# Loaded only on activation, so it costs nothing per turn; 50k clears
# skill-creator's 33 KB SKILL.md, the package authors are told to copy.
MAX_BODY_CHARS = 50_000
# Triggers appear inline in the per-turn ``<available_skills>`` index,
# so rendering bounds the combined hint separately from the saved phrases.
MAX_TRIGGERS = 10
MAX_TRIGGER_CHARS = 512
MAX_INDEX_TRIGGER_CHARS = 640
# Files a skill may carry beside its SKILL.md.  The largest package in the
# public ``anthropics/skills`` set is 83 files, so 100 clears the ecosystem
# with room to spare while keeping one activation's copy into the sandbox
# bounded.  Enumeration fetches one more than this so a folder that exceeds
# it is reported rather than silently truncated.
MAX_PACKAGE_FILES = 100
# Largest public package file is 237 KB and package 5.4 MB, so these leave
# room for a font while keeping a hire-time install bounded.
MAX_PACKAGE_FILE_BYTES = 2 * 1024 * 1024
MAX_PACKAGE_BYTES = 20 * 1024 * 1024
# The spec keeps references one level deep; 8 stops a path of directories.
MAX_PACKAGE_PATH_DEPTH = 8
# An E2B write is a 200 ms round trip and a workspace read a blob fetch, so
# 60 of either in series is seconds of a turn.  Bounded, not unlimited.
_COPY_CONCURRENCY = 16
# Attempts at reading a package whose tree keeps moving under the read.
_PACKAGE_READ_ATTEMPTS = 3
# Passes delete_user_skill will make over a folder, each one page deep.
# Bounded so a file that cannot be deleted can never spin the loop.
_DELETE_PASSES = 20
SKILL_FOLDER = "/skills"
# Files several of one owner's skills point at instead of each carrying a copy.
# They live in ``<skill folder>/_shared/`` beside the skills: a skill slug
# starts with a letter or digit, so no skill can ever be called ``_shared``.
SHARED_DIR = "_shared"
# One owner's shared library is bounded like one package: an activation reads
# it whole to resolve the references.
MAX_SHARED_FILES = 500


def skill_folder(expert_id: str | None) -> str:
    """Owner folder. Personal Otto's skills live under ``/skills``; each
    expert's own skills under ``/experts/<id>/skills``. Ownership is the
    folder — there is no separate assignment record."""
    return SKILL_FOLDER if expert_id is None else expert_skills_folder(expert_id)


def shared_folder(expert_id: str | None) -> str:
    """Where an owner's shared files live. Scoped exactly like the skills:
    personal Otto's under ``/skills/_shared``, an expert's under its own
    skill folder, so one owner's files are never resolvable by another."""
    return f"{skill_folder(expert_id)}/{SHARED_DIR}"


def is_shared_file_path(path: str | None) -> bool:
    """Whether a workspace path is inside any owner's shared library.

    The generic workspace file routes take a bare file id, so they use this
    to refuse paths that only the shared-file routes may change (those check
    which skills still list the file).
    """
    if not path:
        return False
    parts = [p for p in path.split("/") if p]
    skills = SKILL_FOLDER.strip("/")
    if len(parts) > 2 and parts[:2] == [skills, SHARED_DIR]:
        return True
    return (
        len(parts) > 4 and parts[0] == "experts" and parts[2:4] == [skills, SHARED_DIR]
    )


# Writes that change an owner's folder drop the entry best-effort, so the TTL
# mainly bounds marketplace publishes reaching the owner's copies.
SKILLS_INDEX_CACHE_TTL_S = 15 * 60
# A rebuild claims its entry with this marker before it reads the folder and
# writes its result only while the marker is still there. A write that lands
# meanwhile drops the marker with the entry, so the rebuild cannot put back
# the older view it read. The marker is not JSON, so every reader, this
# version's or the one before, takes it for a miss. A rebuild that fails
# releases it; it expires on its own if the process dies.
_REBUILDING_MARKER = "rebuilding:"
_REBUILD_CLAIM_TTL_S = 60
# KEYS: index. ARGV: claim, index, TTL.
_WRITE_IF_CLAIMED = (
    'if redis.call("get", KEYS[1]) == ARGV[1] then '
    'return redis.call("set", KEYS[1], ARGV[2], "EX", ARGV[3]) else return 0 end'
)
# KEYS: index. ARGV: claim.
_RELEASE_IF_CLAIMED = (
    'if redis.call("get", KEYS[1]) == ARGV[1] then '
    'return redis.call("del", KEYS[1]) else return 0 end'
)
# Versioned: an entry cached before origins were recorded would count every
# installed skill as the owner's for a TTL after deploy.
SKILLS_INDEX_CACHE_KEY = "copilot:skills_index:v3:{user_id}:{organization_id}"

# A skill name on an expert's row that resolves to no folder in Otto's
# library — a marketplace attachment, or a skill deleted after assignment —
# can never be copied, so the heal below remembers it and stops re-scanning.
# The TTL bounds how long a name that becomes copyable waits for its backfill.
SKILLS_HEAL_BACKOFF_TTL_S = 600
SKILLS_HEAL_BACKOFF_KEY = (
    "copilot:skills_heal_backoff:v2:{user_id}:{organization_id}:expert:{expert_id}"
)

# WorkspaceFile.metadata keys for the skill index fast path — avoids the
# storage read when the metadata was written at store time (anything
# pre-dating this change falls back to read+parse, see
# ``_list_user_skills_from_workspace``).
_META_KIND = "kind"
_META_KIND_VALUE = "copilot_skill"
_META_DESCRIPTION = "description"
_META_TRIGGERS = "triggers"
_META_VERSION = "version"
# The workspace has no mode bits, so a script's executable bit survives
# store → copy → sandbox as this flag.
_META_EXECUTABLE = "executable"
# Where a marketplace copy came from: the listing, the exact version and the
# package hash as installed. Comparing the copy's own files to the hash says
# whether the owner edited it; comparing the version to the listing's active
# one says whether it is behind. Together they let a publish reach the copy:
# an unedited copy is replaced, an edited one merged.
_META_LISTING_ID = "listing_id"
_META_LISTING_VERSION_ID = "listing_version_id"
_META_PACKAGE_SHA256 = "package_sha256"
# Set by a merge: the version the copy was on before it, and the paths where
# both sides had changed and the owner's side was kept.
_META_MERGED_FROM = "merged_from"
_META_MERGE_CONFLICTS = "merge_conflicts"
# The slash-command frontmatter the chat's "/" picker lists: see
# :data:`INVOCATION_FRONTMATTER_KEYS`.
_META_INVOCATION = "invocation"
_META_ALIASES = "aliases"
# The shared files a skill points at, kept on its root row so "which skills use
# this file" is one listing rather than a read of every SKILL.md.
_META_SHARED = "shared"

# What the index says about a marketplace copy relative to the marketplace.
UPDATE_AVAILABLE = "available"
UPDATE_MERGED = "merged"
UPDATE_RETIRED = "retired"

# Slugs a reconcile rewrote since the owner's last turn, so the next turn can
# tell the model the bodies it may have read are stale.
SKILLS_UPDATED_KEY = "copilot:skills_updated:v2:{user_id}:{organization_id}:{owner}"
SKILLS_UPDATED_TTL_S = 7 * 24 * 3600
# Names one notice carries; the rest wait for the next. More than the
# owner's skill cap, so in practice one pop takes them all.
_UPDATED_NOTICE_MAX = 500
# Copies one reconcile will try. A cold turn right after a publish could
# otherwise spend seconds fast-forwarding a whole bundle; the rest go next time.
_RECONCILE_WRITE_BUDGET = 5
# Copies that could not take the version they were last tried against, so a
# cold turn does not fetch the same package and fail on it again: slug → the
# version id it failed to take. A newer publish retries at once.
SKILLS_UPDATE_BACKOFF_KEY = (
    "copilot:skills_update_backoff:v2:{user_id}:{organization_id}:{owner}"
)
SKILLS_UPDATE_BACKOFF_TTL_S = 6 * 3600


class SkillChangedError(RuntimeError):
    """A reconcile's write found the copy changed since it decided what to
    write. The write is refused; the next cold turn compares again."""


# Where a skill in an owner's folder came from.  Kept in the row's metadata
# (server-written; the frontmatter is the author's to edit) so the per-owner
# cap counts what the owner saved apart from what the platform installed.
# The built-in defaults: never stored, never counted, so not a storable origin.
SKILL_ORIGIN_PLATFORM = "platform"

# Skill names are slug-like — lowercase letters, digits, dashes, underscores.
# Must start and end with [a-z0-9] (no trailing/leading punctuation) so the
# folder name is clean and the on-screen index never has dangling dashes.
# Length cap matches MAX_NAME_CHARS via the {0,62} interior + 1 anchor at
# each end.
_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$")


# ---------------------------------------------------------------------------
# Default skills — migrated from the legacy ``get_agent_building_guide``
# tool so users get a uniform discovery surface.  These
# are *read-only* — store_skill / delete_skill refuse to touch them.  Body
# is loaded from disk lazily so adding more defaults is a drop-in.
# ---------------------------------------------------------------------------
_SDK_DIR = Path(__file__).parent.parent / "sdk"


@dataclass(frozen=True)
class _DefaultSkill:
    name: str
    description: str
    body_path: Path
    triggers: tuple[str, ...] = ()


DEFAULT_SKILLS: tuple[_DefaultSkill, ...] = (
    _DefaultSkill(
        name="agent_building_guide",
        description=(
            "Agent JSON building protocol — block IDs, link semantics, "
            "AgentExecutorBlock + MCPToolBlock usage, and the iterative "
            "create → dry-run → fix loop."
        ),
        body_path=_SDK_DIR / "agent_generation_guide.md",
        triggers=(
            "create_agent",
            "edit_agent",
            "validate_agent_graph",
            "fix_agent_graph",
        ),
    ),
)

_DEFAULT_SKILLS_BY_NAME: dict[str, _DefaultSkill] = {s.name: s for s in DEFAULT_SKILLS}


# ---------------------------------------------------------------------------
# Frontmatter + on-the-wire format helpers
# ---------------------------------------------------------------------------

_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n?(.*)$", re.DOTALL)


# Frontmatter outside the core skill fields. Dropping it rewrites the author's
# SKILL.md on every store, so it rides through parse and render.
_CARRIED_FRONTMATTER_KEYS = (
    "license",
    "compatibility",
    "allowed-tools",
    "metadata",
    "source",
    "source_url",
    "arguments",
    "argument-hint",
    "user-invocable",
    "disable-model-invocation",
    # Shared files this skill points at, by path under the owner's ``_shared``
    # folder. Resolved on every load; see :func:`shared_refs`.
    "shared",
)

# The frontmatter a skill index entry keeps so the chat can list slash
# commands without reading every SKILL.md: the argument hint the "/" picker
# shows, and whether the skill may be run as a command at all.
INVOCATION_FRONTMATTER_KEYS = ("argument-hint", "user-invocable")


def invocation_frontmatter(extra: Mapping[str, Any]) -> dict[str, Any]:
    """The slash-command subset of a skill's frontmatter, normalised.

    An unquoted ``argument-hint: [issue-number]`` parses as a YAML list, so a
    list is rendered back into the bracketed form the author wrote.
    """
    subset: dict[str, Any] = {}
    hint = extra.get("argument-hint")
    if isinstance(hint, (list, tuple)):
        hint = " ".join(f"[{item}]" for item in hint if str(item).strip())
    if isinstance(hint, str) and hint.strip():
        subset["argument-hint"] = hint.strip()
    if extra.get("user-invocable") is False:
        subset["user-invocable"] = False
    return subset


class SkillBaseline(NamedTuple):
    """What a marketplace copy was installed from. Recorded on the SKILL.md
    row, never in the file. ``package_sha256`` is the installed package's
    content hash (the catalog's ``tree_sha256``); a copy whose files still
    hash to it was never edited."""

    listing_id: str
    version_id: str
    package_sha256: str | None
    # The version the copy was on before a merge advanced it, and the paths
    # where the owner's side won a conflict. Cleared by a fast-forward.
    merged_from: str | None = None
    merge_conflicts: tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedSkill:
    """A SKILL.md decoded into its frontmatter metadata + markdown body."""

    name: str
    description: str
    body: str
    triggers: tuple[str, ...] = ()
    version: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)
    # Recorded on the row at store time, never parsed from the file.  ``None``
    # is a row stored before origins were recorded: it counts against the
    # owner's budget (see :func:`budget_origin`) but is nobody's to defend,
    # so a platform install may claim it.
    origin: str | None = None
    # A marketplace copy's install record. None on the owner's own skills and
    # on copies made before baselines were recorded.
    baseline: SkillBaseline | None = None
    # Derived at index time, never stored: one of the ``UPDATE_*`` states, or
    # None when the copy is current or is not a marketplace copy.
    update: str | None = None
    aliases: tuple[str, ...] = ()


def skill_aliases(skill: ParsedSkill) -> set[str]:
    """Other names a vendored skill answers to, from its ``metadata``.

    A skill packaged from a Claude Code plugin keeps the name its own text
    uses, e.g. ``original-name: incident-response``, and the plugin it came
    from, e.g. ``source: .../commercial-legal/skills/amendment-history``. So
    ``/incident-response`` and ``/commercial-legal:amendment-history`` reach
    it without editing the published skill.
    """
    metadata = skill.extra.get("metadata")
    if not isinstance(metadata, Mapping):
        return set()
    original = metadata.get("original-name")
    if not isinstance(original, str) or not original.strip():
        return set()
    original = original.strip().lower()
    aliases = {original}
    source = metadata.get("source")
    if isinstance(source, str):
        parts = [part for part in source.strip("/").lower().split("/") if part]
        if "skills" in parts:
            skills_at = len(parts) - 1 - parts[::-1].index("skills")
            if skills_at >= 1:
                aliases.add(f"{parts[skills_at - 1]}:{original}")
    return aliases


def budget_origin(skill: ParsedSkill) -> str:
    """The budget a stored skill fills: its recorded origin, or the owner's
    for a row that has none."""
    return skill.origin or SKILL_ORIGIN_USER


def _keeps_install(origin: str | None, baseline: SkillBaseline | None) -> bool:
    """An installed copy that records its install stays installed when its
    owner edits it: the write keeps its marketplace origin and the baseline a
    later update merges into. :func:`_write_skill` and
    :func:`saved_skill_limit_reached` both decide by this."""
    return origin == SKILL_ORIGIN_MARKETPLACE and baseline is not None


def parse_skill_markdown(text: str, fallback_name: str = "") -> ParsedSkill | None:
    """Parse a ``SKILL.md`` blob (YAML frontmatter + markdown body).

    Returns ``None`` if the file does not match the canonical shape —
    callers treat that as "this isn't a real skill, skip it" so a stray
    file in ``skills/`` cannot break the index.
    """
    match = _FRONTMATTER_RE.match(text.replace("\r\n", "\n").replace("\r", "\n"))
    if not match:
        return None
    raw_meta, body = match.group(1), match.group(2)
    try:
        meta = load_skill_frontmatter(raw_meta) or {}
    except (yaml.YAMLError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    name = str(meta.get("name") or fallback_name).strip()
    description = str(meta.get("description") or "").strip()
    if not name or not description:
        return None
    raw_triggers = meta.get("triggers") or ()
    if isinstance(raw_triggers, str):
        raw_triggers = [t.strip() for t in raw_triggers.split(",") if t.strip()]
    elif not isinstance(raw_triggers, list):
        raw_triggers = []
    triggers = tuple(str(t).strip() for t in raw_triggers if str(t).strip())
    version = meta.get("version")
    return ParsedSkill(
        name=name,
        description=description,
        body=body.lstrip("\n"),
        triggers=triggers,
        version=str(version) if version is not None else None,
        extra={k: meta[k] for k in _CARRIED_FRONTMATTER_KEYS if k in meta},
    )


def skill_markdown_error(text: str) -> str | None:
    """Why :func:`parse_skill_markdown` refused ``text`` when its frontmatter
    broke a parsing limit, or None when it was refused for any other reason."""
    match = _FRONTMATTER_RE.match(text.replace("\r\n", "\n").replace("\r", "\n"))
    if not match:
        return None
    try:
        load_skill_frontmatter(match.group(1))
    except SkillFrontmatterError as exc:
        return str(exc)
    except (yaml.YAMLError, ValueError):
        return None
    return None


def render_skill_markdown(skill: ParsedSkill) -> str:
    """Render a :class:`ParsedSkill` to canonical ``SKILL.md`` text.

    Kept symmetric with :func:`parse_skill_markdown` so a round-trip via
    ``store_skill`` → workspace → ``read_skill`` produces the same
    metadata the model wrote.
    """
    meta: dict[str, Any] = {"name": skill.name, "description": skill.description}
    for key in _CARRIED_FRONTMATTER_KEYS:
        if key in skill.extra:
            meta[key] = skill.extra[key]
    if skill.triggers:
        meta["triggers"] = list(skill.triggers)
    if skill.version:
        meta["version"] = skill.version
    frontmatter = dump_skill_frontmatter(meta)
    return f"---\n{frontmatter}\n---\n\n{skill.body.rstrip()}\n"


def shared_refs(extra: Mapping[str, Any]) -> tuple[str, ...]:
    """The shared files a skill's frontmatter points at, in order, once each.

    Anything that is not a list of strings reads as no references; what a
    write accepts is stricter, see :func:`shared_refs_error`.
    """
    raw = extra.get("shared")
    if not isinstance(raw, list):
        return ()
    return tuple(dict.fromkeys(r for r in raw if isinstance(r, str)))


# Skills kept side by side on disk name what they share as ``../_shared/...``.
# A body doing that gets its owner's whole shared folder at that place, with
# nothing to list in frontmatter.
_SIBLING_SHARED_RE = re.compile(r"(?<![\w.])\.\./_shared/([\w.\-/]*)")


def uses_shared_folder(body: str) -> bool:
    return _SIBLING_SHARED_RE.search(body) is not None


def _sibling_mentions(body: str) -> list[str]:
    """The paths a body names under ``../_shared/``, files and folders alike."""
    found = (_normalize_mention(m) for m in _SIBLING_SHARED_RE.findall(body))
    return list(dict.fromkeys(m for m in found if m))


def _normalize_mention(mention: str) -> str | None:
    """*mention* as a stored path, or ``None`` when it names no file or folder
    inside the shared folder."""
    head, _, last = mention.strip("/").rpartition("/")
    if last.strip("."):  # a name, so trailing dots end the sentence
        last = last.rstrip(".")
    path = posixpath.normpath(posixpath.join(head, last))
    if path in (".", "..") or path.startswith("../"):
        return None
    return path


def used_shared(skill: ParsedSkill) -> tuple[str, ...]:
    """Everything *skill* names in the shared folder, listed or mentioned: what
    a delete must not take away from under it."""
    return tuple(
        dict.fromkeys((*shared_refs(skill.extra), *_sibling_mentions(skill.body)))
    )


def shared_refs_error(extra: Mapping[str, Any]) -> str | None:
    """Why a skill's ``shared`` frontmatter cannot be stored, or ``None``.

    Checks the shape and every path, never that the files exist: a skill may
    be written before its shared files, and a missing one fails at load.
    """
    if "shared" not in extra:
        return None
    raw = extra["shared"]
    if not isinstance(raw, list) or not all(isinstance(r, str) for r in raw):
        return "'shared' must be a list of file paths under the shared folder"
    if len(set(raw)) > MAX_SHARED_FILES:
        return f"'shared' lists {len(set(raw))} files; the limit is {MAX_SHARED_FILES}"
    for ref in raw:
        error = _package_file_path_error(ref)
        if error:
            return f"'shared': {error}"
    return None


def is_skill_slug(name: str) -> bool:
    return bool(_NAME_RE.fullmatch(name))


def canonicalize_skill(skill: ParsedSkill) -> ParsedSkill:
    """The one normalisation every write path applies before rendering.

    ``store_user_skill`` strips server-injected tags and surrounding
    whitespace and lower-cases the slug; the learning engine renders a
    version's content with the same function so the bytes it hashes are
    exactly the bytes the registry writes. The authored ``version``
    frontmatter is preserved verbatim — internal version numbers never
    change a file's content.
    """
    triggers = tuple(
        t
        for t in (strip_server_injected_tags(str(x).strip()) for x in skill.triggers)
        if t
    )
    return replace(
        skill,
        name=skill.name.strip().lower(),
        description=strip_server_injected_tags(skill.description.strip()),
        body=strip_server_injected_tags(skill.body.strip()),
        triggers=triggers,
        version=skill.version,
    )


def _validate_name(name: str) -> str | None:
    if not _NAME_RE.match(name):
        return (
            "name must be a slug (lowercase a-z, 0-9, _ or -; "
            f"1-{MAX_NAME_CHARS} chars; must start with a letter or digit)"
        )
    if name in _DEFAULT_SKILLS_BY_NAME:
        return f"'{name}' is a built-in skill and cannot be overwritten"
    return None


def validate_skill_content(
    description: str,
    body: str,
    triggers: Iterable[str],
    *,
    name: str | None = None,
    user_id: str | None = None,
) -> None:
    if name is not None:
        name_error = _validate_name(name)
        if name_error:
            raise ValueError(name_error)
    trigger_list = list(triggers)
    if not description:
        raise ValueError("description is required")
    if len(description) > MAX_DESCRIPTION_CHARS:
        _refuse_oversized(
            "description_chars",
            len(description),
            MAX_DESCRIPTION_CHARS,
            f"description is {len(description)}/{MAX_DESCRIPTION_CHARS} chars "
            f"— trim {len(description) - MAX_DESCRIPTION_CHARS} "
            "(it appears in every turn's skills index)",
            user_id=user_id,
        )
    if not body:
        raise ValueError("body is required")
    if len(body) > MAX_BODY_CHARS:
        _refuse_oversized(
            "body_chars",
            len(body),
            MAX_BODY_CHARS,
            f"body must be ≤{MAX_BODY_CHARS} chars",
            user_id=user_id,
        )
    if len(trigger_list) > MAX_TRIGGERS:
        _refuse_oversized(
            "triggers",
            len(trigger_list),
            MAX_TRIGGERS,
            f"triggers must be ≤{MAX_TRIGGERS} entries "
            "(they are inlined in <available_skills> every turn)",
            user_id=user_id,
        )
    oversized_trigger = next(
        (trigger for trigger in trigger_list if len(trigger) > MAX_TRIGGER_CHARS),
        None,
    )
    if oversized_trigger is not None:
        _refuse_oversized(
            "trigger_chars",
            len(oversized_trigger),
            MAX_TRIGGER_CHARS,
            f"trigger '{oversized_trigger[:32]}…' exceeds {MAX_TRIGGER_CHARS} chars",
            user_id=user_id,
        )


def _refuse_oversized(
    limit: str, measured: int, cap: int, message: str, *, user_id: str | None
) -> NoReturn:
    """A user hitting a cap must not go unnoticed: ERROR is the only level the
    backend's Sentry LoggingIntegration turns into an event."""
    logger.error(
        "Skill content limit reached",
        extra={"user_id": user_id, "limit": limit, "measured": measured, "cap": cap},
    )
    raise ValueError(message)


# ---------------------------------------------------------------------------
# Workspace registry — read/write/delete user skills as folders under
# ``/skills/{slug}/SKILL.md``.  We construct a *session-less*
# :class:`WorkspaceManager` so the skill folder is shared across every
# session for the user (the default per-session prefix would silo each
# skill to one chat).
# ---------------------------------------------------------------------------


async def _get_user_skill_manager(
    user_id: str,
    scope: WorkspaceScope | None = None,
    *,
    organization_id: str | None = None,
) -> WorkspaceManager:
    registry = await skill_learning_db().resolve_skill_registry_scope(
        user_id, scope.expert_id if scope else None, organization_id
    )
    workspace = await workspace_db().get_or_create_workspace(user_id)
    return WorkspaceManager(
        user_id,
        workspace.id,
        session_id=None,
        organization_id=registry.organization_id,
        team_id=registry.team_id,
        scope=scope,
    )


async def resolve_skill_scope(
    user_id: str | None, expert_id: str | None, *, organization_id: str | None = None
) -> WorkspaceScope | None:
    """Workspace grants for an expert session's skill folder.

    ``None`` means unrestricted — personal Otto, REST callers, and
    anonymous default-skill reads. The scope comes from the persisted expert
    attribution on the session, never from a tool argument.
    """
    if not user_id or expert_id is None:
        return None
    return await workspace_db().resolve_expert_workspace_scope(user_id, expert_id)


class SkillOwner(BaseModel):
    """Whose skill folder a tool call operates on, plus the workspace scope
    that call must run under."""

    expert_id: str | None
    scope: WorkspaceScope | None


async def resolve_skill_owner(
    user_id: str,
    session: ChatSession,
    requested_expert_id: str | None,
    *,
    organization_id: str | None = None,
) -> SkillOwner | str:
    """Decide the skill owner for a tool call, or return a denial message.

    An expert session always operates on its own folder; naming any other
    owner is refused. Personal Otto operates on its own folder by
    default and may name one of the owner's active experts to manage that
    expert's skills.
    """
    registry = await skill_learning_db().resolve_skill_registry_scope(
        user_id, session.expert_id, session.organization_id
    )
    if session.expert_id is not None:
        if requested_expert_id and requested_expert_id != session.expert_id:
            return EXPERT_SKILL_SCOPE_DENIED
        return SkillOwner(
            expert_id=session.expert_id,
            scope=await resolve_skill_scope(
                user_id, session.expert_id, organization_id=session.organization_id
            ),
        )
    if not requested_expert_id:
        return SkillOwner(expert_id=None, scope=None)
    expert = await experts_db().get_expert(
        user_id, requested_expert_id, include_workflows=False
    )
    if expert is None or expert.organization_id != registry.organization_id:
        return f"Expert '{requested_expert_id}' was not found on this account."
    return SkillOwner(expert_id=expert.id, scope=None)


# Best-effort package-write coordination. Root publication enforces capacity
# in PostgreSQL independently of this lease or the cached skill index.
_SKILL_WRITE_LOCK_KEY_PREFIX = "copilot:skill_write:"
_SKILL_WRITE_LOCK_TTL_SECONDS = 30


def _skill_md_path(name: str, expert_id: str | None = None) -> str:
    return f"{skill_folder(expert_id)}/{name}/SKILL.md"


def _load_default_body(skill: _DefaultSkill) -> str:
    """Read a default skill's body from disk (cached at module level
    via :func:`functools.lru_cache` would re-read on test reloads, so
    we hit the disk each call — these files are small)."""
    return skill.body_path.read_text(encoding="utf-8")


def get_default_skill_with_body(name: str) -> ParsedSkill | None:
    """Return a built-in default skill — name, description, triggers,
    and body — or ``None`` if *name* is not a registered default.

    Public counterpart to :func:`read_user_skill_with_body` so the REST
    layer can resolve a skill slug (default or user-distilled) without
    reaching into private helpers.  Raises ``OSError`` only when the
    body file is unreadable, which the REST layer translates into a
    500 response with a sanitised detail.
    """
    default = _DEFAULT_SKILLS_BY_NAME.get(name)
    if default is None:
        return None
    body = _load_default_body(default)
    return ParsedSkill(
        name=default.name,
        description=default.description,
        body=body,
        triggers=default.triggers,
        origin=SKILL_ORIGIN_PLATFORM,
    )


# ---------------------------------------------------------------------------
# The package boundary — a skill as its whole directory.  Everything that
# writes a package (``store_user_skill``, the copy to an expert, and the
# upload/install paths above this layer) goes through these types, so the
# caps and the path rules are stated once.
# ---------------------------------------------------------------------------

_PACKAGE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]*$")
_ROOT_SKILL_MD = "SKILL.md"


class SkillPackageError(ValueError):
    """A package that breaks a cap or a path rule.

    ``over_limit`` separates a size or count refusal — 413 at the REST edge —
    from a malformed one, which is 400.  A ``ValueError`` subclass so the
    handlers that already map validation failures keep working.
    """

    def __init__(self, message: str, *, over_limit: bool = False):
        super().__init__(message)
        self.over_limit = over_limit


class SkillFile(BaseModel):
    """One file beside a package's ``SKILL.md``, by its path relative to the
    skill folder (``scripts/with_server.py``, ``references/REFERENCE.md``)."""

    relative_path: str
    # pydantic encodes a ``str`` here as utf-8, so a caller may pass either.
    content: bytes
    is_executable: bool = False

    @property
    def size_bytes(self) -> int:
        """Derived, never stored: a size that could disagree with the content
        would make every cap below lie."""
        return len(self.content)


class SkillPackage(BaseModel):
    """A whole skill: its ``SKILL.md`` text plus every sibling file."""

    skill_md: str
    files: list[SkillFile] = []

    @property
    def size_bytes(self) -> int:
        return len(self.skill_md.encode("utf-8")) + sum(
            f.size_bytes for f in self.files
        )


def validate_package(package: SkillPackage) -> None:
    """Refuse a package that breaks a cap or carries an unsafe path.

    Runs over the whole package so a caller can write nothing on failure;
    every message names the field and the number it broke.
    """
    if len(package.files) > MAX_PACKAGE_FILES:
        raise SkillPackageError(
            f"package has {len(package.files)} files; the limit is {MAX_PACKAGE_FILES}",
            over_limit=True,
        )
    seen: set[str] = set()
    for entry in package.files:
        path_error = _package_file_path_error(entry.relative_path)
        if path_error:
            raise SkillPackageError(path_error)
        if entry.relative_path in seen:
            raise SkillPackageError(
                f"file '{entry.relative_path}' appears twice in the package"
            )
        seen.add(entry.relative_path)
        if entry.size_bytes > MAX_PACKAGE_FILE_BYTES:
            raise SkillPackageError(
                f"file '{entry.relative_path}' is {entry.size_bytes} bytes; "
                f"the limit is {MAX_PACKAGE_FILE_BYTES}",
                over_limit=True,
            )
    if package.size_bytes > MAX_PACKAGE_BYTES:
        raise SkillPackageError(
            f"package is {package.size_bytes} bytes; the limit is {MAX_PACKAGE_BYTES}",
            over_limit=True,
        )


def _package_path_error(path: str) -> str | None:
    """Why *path* may not be written into a skill folder, or ``None``.

    Rejects what a zip member or an API caller can smuggle in: an escape out
    of the folder, a hidden file, a backslash or NUL a later consumer would
    read as a separator or a terminator.
    """
    named = f"file path '{path[:120]}'"
    if not path or path != path.strip():
        return f"{named} is empty or padded with whitespace"
    if path.startswith("/"):
        return f"{named} must be relative to the skill folder"
    if "\\" in path or "\x00" in path:
        return f"{named} may not contain a backslash or a NUL byte"
    if posixpath.normpath(path) != path:
        return f"{named} is not normalised (no '.', '..' or repeated '/')"
    if path == _ROOT_SKILL_MD:
        return f"{named} is the package root; pass it as skill_md, not a file"
    segments = path.split("/")
    if len(segments) > MAX_PACKAGE_PATH_DEPTH:
        return (
            f"{named} is {len(segments)} segments deep; the limit is "
            f"{MAX_PACKAGE_PATH_DEPTH}"
        )
    for segment in segments:
        if not _PACKAGE_SEGMENT_RE.match(segment):
            return (
                f"{named} has an unusable segment '{segment[:40]}' — use "
                "letters, digits, '.', '_' or '-', not starting with '.'"
            )
    return None


def _package_file_path_error(path: str) -> str | None:
    """:func:`_package_path_error` plus the one name a skill's own files may
    not use: ``_shared/`` is where its shared files appear when it loads, so a
    file of its own there would be overwritten by them."""
    error = _package_path_error(path)
    if error is None and path.split("/")[0] == SHARED_DIR:
        return (
            f"file path '{path[:120]}' is under '{SHARED_DIR}/', which is "
            "reserved for shared files; store it with the shared files and "
            "list it under 'shared' in SKILL.md instead"
        )
    return error


class SkillNotFoundError(Exception):
    """Raised by :func:`delete_user_skill` when the skill is missing."""


class BuiltInSkillError(Exception):
    """Raised by :func:`delete_user_skill` for default seeded skills."""


async def delete_user_skill(
    user_id: str,
    name: str,
    *,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    organization_id: str | None = None,
) -> str:
    """Delete a user-distilled skill folder by slug from *expert_id*'s folder
    (personal Otto's when ``None``).

    The whole tree goes, however many files it holds — a package written
    before the cap existed still has to be removable.  Before any file goes,
    and under the per-owner write lock, the skill's version history is ended
    and the deleted behaviour suppressed (:func:`_record_deletion`), so
    neither a source revocation nor overnight learning brings it back.
    Returns the normalised slug on success so callers can echo it back.
    Raises :class:`BuiltInSkillError` for default skills,
    :class:`SkillNotFoundError` if the skill does not exist, ``ValueError``
    if ``name`` is blank, and :class:`SkillWriteLockError` or
    :class:`SkillVersionConflictError` when the delete could not be ordered
    with other writes to the owner's skills; nothing was deleted then.
    Sibling-file cleanup is best-effort — a transient delete failure on a
    non-SKILL.md file logs but does not abort the overall delete (the
    SKILL.md removal is what makes the skill disappear from
    ``<available_skills>``).
    """
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    slug = name.strip().lower()
    if not slug:
        raise ValueError("name is required")
    if slug in _DEFAULT_SKILLS_BY_NAME:
        raise BuiltInSkillError(f"'{slug}' is a built-in skill and cannot be deleted")

    manager = await _get_user_skill_manager(
        user_id, scope, organization_id=organization_id
    )
    lock = await _acquire_skill_write_lock(
        user_id, expert_id, organization_id=organization_id
    )
    if lock is None:
        raise SkillWriteLockError(
            "could not order the delete with other changes to these skills; try again"
        )
    try:
        await _delete_skill_files(
            user_id, slug, expert_id, manager, lock, organization_id=organization_id
        )
        if expert_id is not None:
            await experts_db().remove_expert_skill_name(user_id, expert_id, slug)
        return slug
    finally:
        try:
            await invalidate_skills_index_cache(
                user_id, expert_id, organization_id=organization_id
            )
        finally:
            await _release_skill_write_lock(lock, user_id)


async def _delete_skill_files(
    user_id: str,
    slug: str,
    expert_id: str | None,
    manager: WorkspaceManager,
    lock: AsyncClusterLock,
    *,
    organization_id: str | None = None,
) -> None:
    """The delete itself; the caller holds the write lock."""
    info = await manager.get_file_info_by_path(_skill_md_path(slug, expert_id))
    if info is None:
        if expert_id is not None:
            # A stale name from an earlier failed delete: drop it so the row
            # never lists a skill the expert cannot read.
            await experts_db().remove_expert_skill_name(user_id, expert_id, slug)
        raise SkillNotFoundError(f"Skill '{slug}' not found")

    # Audit-log the delete BEFORE the workspace mutation runs so the
    # log row is present even if the delete itself raises mid-cleanup.
    # The description is best-effort — the slug + truncated description is
    # what an operator needs to correlate later support requests.
    parsed = await _read_deleted_skill(manager, slug, expert_id)
    logger.info(
        "[skills] user %s… deleting skill %s: %s",
        user_id[:8],
        slug,
        (parsed.description if parsed else "")[:60],
    )
    await _record_deletion(
        user_id,
        expert_id,
        slug,
        await _package_behavior(manager, expert_id, slug, parsed),
        organization_id=organization_id,
    )

    await manager.delete_file(info.id)
    # One page is capped at MAX_PACKAGE_FILES, so a larger folder needs more
    # than one pass; anything left behind keeps consuming the user's quota and
    # is inherited by the next skill stored under this slug.  A pass that
    # deletes nothing new ends the loop, so a file that cannot be deleted stops
    # it rather than spinning it.
    attempted: set[str] = set()
    while True:
        if not await lock.refresh():
            # A writer that took the lock over may have just stored a package
            # in this folder; leftover files are the lesser harm.
            logger.warning(
                "[skills] lost the write lock deleting %s for user %s — "
                "leaving any remaining files",
                slug,
                user_id[:8],
            )
            break
        try:
            siblings = await _list_package_files(manager, skill_folder(expert_id), slug)
        except Exception:
            break
        fresh = [s for s in siblings if s.file_id not in attempted]
        if not fresh:
            break
        for sibling in fresh:
            attempted.add(sibling.file_id)
            try:
                await manager.delete_file(sibling.file_id)
            except Exception:
                logger.warning(
                    "[skills] failed to delete sibling %s",
                    sibling.path,
                    exc_info=True,
                )


async def _read_deleted_skill(
    manager: WorkspaceManager, slug: str, expert_id: str | None
) -> ParsedSkill | None:
    try:
        raw = await manager.read_file(_skill_md_path(slug, expert_id))
        return parse_skill_markdown(raw.decode("utf-8"), fallback_name=slug)
    except Exception:
        # Reading is best-effort; failure must not block the delete the
        # user requested.
        return None


async def _record_deletion(
    user_id: str,
    expert_id: str | None,
    slug: str,
    deleted: DeletedBehavior | None,
    *,
    organization_id: str | None = None,
) -> None:
    """End *slug*'s version history and suppress what is being deleted.

    Both the package as it stands and the version the head names are
    suppressed: learning never reapplies either, a near copy becomes a
    decision for the owner, and a different skill may still be learned
    under the name. Phase 1 of a publication takes no write lock, so the
    head can move between this read and the transaction; it is read again
    a few times before the delete gives up.
    """
    versions = skill_versions_db()
    current_id: str | None = None
    for _ in range(3):
        head = await versions.get_head(
            user_id, owner_key_for(expert_id, organization_id=organization_id), slug
        )
        current_id = head.current_version_id if head is not None else None
        current = (
            await versions.get_version(user_id, current_id) if current_id else None
        )
        behaviors = {
            b.behavior_fingerprint: b
            for b in (deleted, _version_behavior(current))
            if b is not None
        }
        result = await skill_deletion_db().record_skill_deletion(
            user_id,
            expert_id=expert_id,
            skill_name=slug,
            expected_current_version_id=current_id,
            behaviors=list(behaviors.values()),
            actor_user_id=user_id,
            organization_id=organization_id,
        )
        if result.committed:
            return
    raise SkillVersionConflictError(current_id, None)


async def _package_behavior(
    manager: WorkspaceManager,
    expert_id: str | None,
    slug: str,
    parsed: ParsedSkill | None,
) -> DeletedBehavior | None:
    """The behaviour of the package being deleted, as learning would
    fingerprint a proposal of it."""
    if parsed is None:
        return None
    try:
        files = await _read_package_files(
            manager, skill_folder(expert_id), slug, complete=True
        )
    except Exception:
        # Over the files cap, or a file that cannot be read. The body alone
        # still catches the procedure: an exact copy then becomes a decision
        # for the owner instead of being suppressed outright. Refusing the
        # delete instead would leave a package with a lost file undeletable.
        logger.warning(
            "[skills] could not read the files of %s to record its deletion",
            slug,
            exc_info=True,
        )
        files = []
    return _deleted_behavior(
        slug,
        parsed.body,
        [
            SkillVersionFile.from_content(f.relative_path, f.content, f.is_executable)
            for f in files
        ],
    )


def _version_behavior(version: SkillVersionRecord | None) -> DeletedBehavior | None:
    if version is None or not version.content:
        return None
    parsed = parse_skill_markdown(version.content, fallback_name=version.skill_name)
    if parsed is None:
        return None
    return _deleted_behavior(
        version.skill_name,
        parsed.body,
        version.files,
        [str(e.get("ref", "")) for e in version.evidence],
    )


def _deleted_behavior(
    skill_name: str,
    body: str,
    files: list[SkillVersionFile] | None,
    evidence_refs: list[str] | None = None,
) -> DeletedBehavior:
    return DeletedBehavior(
        behavior_fingerprint=behavior_fingerprint(skill_name, body, files),
        behavior_tokens=behavior_tokens(body),
        evidence_fingerprints=(
            [evidence_fingerprint(evidence_refs)] if evidence_refs else []
        ),
    )


class SkillContentBlockedError(ValueError):
    """Raised by :func:`store_user_skill` when a content check fails.

    Carries the pattern class and ordinal location only — never the
    matched value — so the message is safe to show and to persist.
    """

    def __init__(self, failure: ContentCheckFailure) -> None:
        super().__init__(failure.describe())
        self.failure = failure


class SkillUsePausedError(Exception):
    """Raised when a skill the owner stopped using is loaded."""


class ExpectedHead(BaseModel):
    """The tracked version a versioned write expects to still be current.

    ``version_id`` is ``None`` for a skill that has no tracked current
    version yet (never written since history began). The check runs inside
    the per-owner write lock, after the lock is held, so a writer that was
    delayed past a newer write (an overnight publication resumed after a
    human correction, or an editor submitting a stale base) can never put
    older bytes on top of a newer version.
    """

    model_config = ConfigDict(frozen=True)

    version_id: str | None


class SkillVersionConflictError(Exception):
    """Raised by :func:`store_user_skill` when ``expected_head`` no longer
    matches the skill's current version. Nothing was written."""

    def __init__(self, expected: str | None, actual: str | None) -> None:
        super().__init__("the skill changed since this write was prepared")
        self.expected = expected
        self.actual = actual


class SkillWriteLockError(Exception):
    """Raised when a versioned write cannot take the per-owner write lock.

    An ordinary ``store_skill`` falls back to a best-effort unlocked write;
    a write that carries ``expected_head`` must not, because only the lock
    makes the version check and the write one step.
    """


class SkillWritePolicy(BaseModel):
    model_config = ConfigDict(frozen=True)

    version_origin: str | None = "saved_during_work"
    actor_user_id: str | None = None
    summary: str = ""
    keep_auto_improve: bool | None = None
    allowed_pattern_classes: list[str] = Field(default_factory=list)
    content_approvals: list[SkillContentApproval] = Field(default_factory=list)
    seeded_secret_values: list[str] = Field(default_factory=list)
    expected_head: ExpectedHead | None = None


async def store_user_skill(
    user_id: str,
    *,
    name: str,
    description: str,
    body: str,
    triggers: list[str] | None = None,
    version: str | None = None,
    extra: Mapping[str, Any] | None = None,
    files: list[SkillFile] | None = None,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    origin: str = SKILL_ORIGIN_USER,
    skill_markdown: str | None = None,
    baseline: SkillBaseline | None = None,
    version_origin: str | None = "saved_during_work",
    actor_user_id: str | None = None,
    summary: str = "",
    keep_auto_improve: bool | None = None,
    allowed_pattern_classes: list[str] | None = None,
    content_approvals: list[SkillContentApproval] | None = None,
    seeded_secret_values: list[str] | None = None,
    expected_head: ExpectedHead | None = None,
    organization_id: str | None = None,
) -> ParsedSkill:
    """Validate + persist a user-distilled skill, returning the stored skill.

    The skill lands in *expert_id*'s folder (personal Otto's when
    ``None``) and becomes that owner's skill. Shared by the ``store_skill``
    copilot tool and the REST ``POST /skills`` upload endpoint so both honour
    the same validation, per-owner cap, and write-lock semantics.  Raises :class:`ValueError` for any validation
    failure, :class:`SkillLimitError` when the owner's cap for skills of
    *origin* is reached, and propagates ``VirusDetectedError`` /
    ``VirusScanError`` (and any other workspace write error) to the caller.

    *origin* says who put the skill there — the owner
    (``SKILL_ORIGIN_USER``, the default) or the platform
    (``SKILL_ORIGIN_MARKETPLACE``: a hire's bundle, a marketplace install).
    Each origin has a cap of its own, so a template's bundle never takes a
    slot from the skills the owner saves to that expert.

    *files* is the whole package: it replaces the folder's contents, so a
    file the caller leaves out is deleted.  ``None`` — every single-file
    caller — leaves the existing siblings alone, which is what keeps the
    model's own ``store_skill`` from wiping a package it only rewrote the
    body of.
    """
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    [outcome] = await store_user_skills(
        user_id,
        [
            SkillWrite(
                name=name,
                description=description,
                body=body,
                triggers=triggers,
                version=version,
                extra=extra,
                files=files,
                skill_markdown=skill_markdown,
                baseline=baseline,
                learning=SkillWritePolicy(
                    version_origin=version_origin,
                    actor_user_id=actor_user_id,
                    summary=summary,
                    keep_auto_improve=keep_auto_improve,
                    allowed_pattern_classes=allowed_pattern_classes or [],
                    content_approvals=content_approvals or [],
                    seeded_secret_values=seeded_secret_values or [],
                    expected_head=expected_head,
                ),
            )
        ],
        expert_id=expert_id,
        scope=scope,
        origin=origin,
        organization_id=organization_id,
    )
    if isinstance(outcome, Exception):
        raise outcome
    return outcome.skill


class SkillWrite(NamedTuple):
    """One skill for :func:`store_user_skills`; fields as ``store_user_skill``."""

    name: str
    description: str
    body: str
    triggers: list[str] | None = None
    version: str | None = None
    extra: Mapping[str, Any] | None = None
    files: list[SkillFile] | None = None
    # Server-recorded SHA-256s of bytes already scanned clean (never a
    # client's); a file hashing to one skips the virus scan.
    scanned_checksums: frozenset[str] = frozenset()
    # Exact published package text, including frontmatter unknown to the runtime.
    skill_markdown: str | None = None
    # For a marketplace install: what the copy is being installed from.
    baseline: SkillBaseline | None = None
    # For a reconcile: the hash the folder had when this write was decided.
    # The write is refused if the folder has moved since (an edit landed).
    expected_package_sha256: str | None = None
    learning: SkillWritePolicy = SkillWritePolicy()


class StoredSkill(NamedTuple):
    skill: ParsedSkill
    # False when the write replaced a copy the owner already had.
    is_new: bool
    # SHA-256 of every file written, each of which passed the scan or matched.
    checksums: frozenset[str] = frozenset()


async def store_user_skills(
    user_id: str,
    writes: list[SkillWrite],
    *,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    origin: str = SKILL_ORIGIN_USER,
    notify_updates: bool = True,
    organization_id: str | None = None,
) -> list[StoredSkill | Exception]:
    """:func:`store_user_skill` for several skills under one write lock and
    one listing of the owner's folder; returns each write's outcome in order,
    so one bad skill fails alone. File/storage configuration is read once
    per batch; each package still checks the current storage quota."""
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    outcomes: list[StoredSkill | Exception | None] = []
    prepared: list[tuple[int, _PreparedSkill]] = []
    for write in writes:
        try:
            prepared.append(
                (len(outcomes), _prepare_skill(write, origin, user_id=user_id))
            )
            outcomes.append(None)
        except Exception as e:
            outcomes.append(e)
    if not prepared:
        return cast(list[StoredSkill | Exception], outcomes)

    # Coordinate ordinary package writes; the database owns the hard cap.
    # Without the lock they fall back to a best-effort unlocked write.
    lock = await _acquire_skill_write_lock(
        user_id, expert_id, organization_id=organization_id
    )
    lock_held = lock is not None
    index_changed = False

    def mark_index_changed() -> None:
        nonlocal index_changed
        index_changed = True

    try:
        manager = await _get_user_skill_manager(
            user_id, scope, organization_id=organization_id
        )
        existing = await _list_user_skills_from_workspace(
            user_id, expert_id, scope, organization_id=organization_id
        )
        same_origin = {s.name for s in existing if budget_origin(s) == origin}
        owners = {s.name for s in existing if s.origin == SKILL_ORIGIN_USER}
        copies = {s.name: s for s in existing if _keeps_install(s.origin, s.baseline)}
        stored: list[tuple[int, str]] = []
        config: Config | None = None
        for index, skill in prepared:
            # A batch outlasts one lease, so renew it before each skill. Once
            # it is lost another writer may hold the key: finish best-effort,
            # as when it could not be acquired, and never release it.
            if lock is not None and lock_held and not await lock.refresh():
                lock_held = False
                logger.warning(
                    "[skills] lost the write lock for user %s mid-batch — "
                    "continuing as an unlocked best-effort write",
                    user_id,
                )
            try:
                # A shared-file delete checks usage under this lock, so a save
                # that adds a reference cannot fall back to an unlocked write.
                if not lock_held and used_shared(skill.parsed):
                    raise SkillWriteLockError(
                        "could not order the write with changes to the shared "
                        "files; try again"
                    )
                if skill.learning.expected_head is not None:
                    if not lock_held:
                        raise SkillWriteLockError(
                            "could not serialize the versioned write; try again"
                        )
                    await _require_current_head(
                        user_id,
                        expert_id,
                        skill.parsed.name,
                        skill.learning.expected_head,
                        organization_id=organization_id,
                    )
                if origin == SKILL_ORIGIN_USER:
                    approvals = await _check_prepared_content(
                        user_id,
                        expert_id,
                        scope,
                        manager,
                        skill,
                        organization_id=organization_id,
                    )
                    skill = skill._replace(
                        learning=skill.learning.model_copy(
                            update={"content_approvals": approvals}
                        )
                    )
                is_new = skill.parsed.name not in same_origin
                if config is None:
                    config = Config()
                checksums = await _write_skill(
                    manager,
                    skill,
                    expert_id,
                    origin,
                    same_origin,
                    owners,
                    copies,
                    config,
                    on_change=mark_index_changed,
                )
            except Exception as e:
                outcomes[index] = e
                continue
            if skill.learning.version_origin is not None:
                await _record_package_history(
                    user_id,
                    expert_id,
                    manager,
                    skill,
                    origin,
                    organization_id=organization_id,
                )
            same_origin.add(skill.parsed.name)
            stored.append((index, skill.parsed.name))
            outcomes[index] = StoredSkill(skill.parsed, is_new, checksums)
        if stored:
            if notify_updates:
                await _remember_updated(
                    user_id,
                    expert_id,
                    [name for _, name in stored],
                    organization_id=organization_id,
                )
        if expert_id is not None and stored:
            await _record_skill_names(user_id, expert_id, stored, outcomes)
        return cast(list[StoredSkill | Exception], outcomes)
    finally:
        try:
            if index_changed:
                await invalidate_skills_index_cache(
                    user_id, expert_id, organization_id=organization_id
                )
        finally:
            if lock is not None and lock_held:
                await _release_skill_write_lock(lock, user_id)


async def _acquire_skill_write_lock(
    user_id: str, expert_id: str | None, *, organization_id: str | None = None
) -> AsyncClusterLock | None:
    """Take the owner's skill write lock, or ``None`` when it stays held
    elsewhere for about a second or Redis cannot be reached."""
    try:
        lock = AsyncClusterLock(
            redis=await get_redis_async(),
            key=f"{_SKILL_WRITE_LOCK_KEY_PREFIX}{user_id}:{organization_id}:{expert_id or 'autopilot'}",
            owner_id=uuid.uuid4().hex,
            timeout=_SKILL_WRITE_LOCK_TTL_SECONDS,
        )
        for _ in range(10):
            if (await lock.try_acquire()) == lock.owner_id:
                return lock
            await sleep(0.1)
    except Exception:
        logger.warning(
            "[skills] failed to acquire write lock for user %s",
            user_id,
            exc_info=True,
        )
    return None


async def _release_skill_write_lock(lock: AsyncClusterLock, user_id: str) -> None:
    try:
        await lock.release()
    except Exception:
        logger.warning(
            "[skills] failed to release write lock for user %s",
            user_id,
            exc_info=True,
        )


async def _require_current_head(
    user_id: str,
    expert_id: str | None,
    name: str,
    expected: ExpectedHead,
    *,
    organization_id: str | None = None,
) -> None:
    """The version check of a versioned write. Runs with the write lock held
    so no other registry write (which records its version inside the same
    lock) can land between this read and the file write."""
    head = await skill_versions_db().get_head(
        user_id, owner_key_for(expert_id, organization_id=organization_id), name
    )
    actual = head.current_version_id if head is not None else None
    if actual != expected.version_id:
        raise SkillVersionConflictError(expected.version_id, actual)


async def _record_skill_names(
    user_id: str,
    expert_id: str,
    stored: list[tuple[int, str]],
    outcomes: list[StoredSkill | Exception | None],
) -> None:
    """Record the stored skills' names on the expert's row in one write.

    When a batch's write fails, retry name by name, so a skill is reported as
    failed only when its own name cannot be recorded. Its files are written
    either way, and a re-install records the name again.
    """
    try:
        await experts_db().add_expert_skill_names(
            user_id, expert_id, [name for _, name in stored]
        )
        return
    except Exception as e:
        if len(stored) == 1:
            outcomes[stored[0][0]] = e
            return
        logger.warning(
            "[skills] recording %d skill names on expert %s failed (%s); "
            "retrying one at a time",
            len(stored),
            expert_id,
            e,
        )
    for index, name in stored:
        try:
            await experts_db().add_expert_skill_name(user_id, expert_id, name)
        except Exception as e:
            outcomes[index] = e


class _PreparedSkill(NamedTuple):
    parsed: ParsedSkill
    rendered: str
    files: list[SkillFile] | None
    scanned_checksums: frozenset[str]
    baseline: SkillBaseline | None = None
    expected_package_sha256: str | None = None
    learning: SkillWritePolicy = SkillWritePolicy()


async def _record_package_history(
    user_id: str,
    expert_id: str | None,
    manager: WorkspaceManager,
    skill: _PreparedSkill,
    origin: str,
    *,
    organization_id: str | None = None,
) -> None:
    try:
        files = await _read_package_files(
            manager, skill_folder(expert_id), skill.parsed.name, complete=True
        )
        bundle = {
            f.relative_path: f.content.decode("utf-8", errors="replace") for f in files
        }
        bundle["SKILL.md"] = skill.rendered
        failure = await asyncio.to_thread(
            check_skill_bundle,
            bundle,
            approved_matches=skill.learning.content_approvals,
            seeded_values=skill.learning.seeded_secret_values,
        )
        if failure is not None:
            raise SkillContentBlockedError(failure)
        await record_registry_write(
            user_id,
            expert_id=expert_id,
            skill_name=skill.parsed.name,
            rendered=skill.rendered,
            description=skill.parsed.description,
            triggers=list(skill.parsed.triggers),
            origin=(
                "imported"
                if origin == SKILL_ORIGIN_MARKETPLACE
                else skill.learning.version_origin or "saved_during_work"
            ),
            actor_user_id=skill.learning.actor_user_id,
            summary=skill.learning.summary,
            keep_auto_improve=skill.learning.keep_auto_improve,
            content_approvals=skill.learning.content_approvals,
            files=[
                SkillVersionFile.from_content(
                    f.relative_path, f.content, f.is_executable
                )
                for f in files
            ],
            organization_id=organization_id,
        )
    except Exception:
        logger.warning("[skills] package history could not be recorded", exc_info=True)


def _prepare_skill(
    write: SkillWrite, origin: str, *, user_id: str | None = None
) -> _PreparedSkill:
    """Normalise and validate one write before anything is locked or stored."""
    if write.skill_markdown is not None:
        return _prepare_exact_package(write, origin, user_id=user_id)
    name = write.name.strip().lower()
    description = write.description.strip()
    body = write.body.strip()
    triggers = [t.strip() for t in (write.triggers or []) if str(t).strip()]

    name_err = _validate_name(name)
    if name_err:
        raise ValueError(name_err)
    if origin not in _SKILL_ORIGINS:
        raise ValueError(f"origin must be one of {', '.join(sorted(_SKILL_ORIGINS))}")
    # The caps first: the strip below costs time in proportion to its input.
    validate_skill_content(description, body, triggers, user_id=user_id)

    # Strip any server-injected XML tags (``<available_skills>``,
    # ``<env_context>``, etc.) from the persisted fields *before* storage —
    # when the skill is later loaded that text lands in conversation history
    # and could otherwise appear alongside the real server-injected versions.
    description = strip_server_injected_tags(description)
    body = strip_server_injected_tags(body)
    triggers = [t for t in (strip_server_injected_tags(t) for t in triggers) if t]
    validate_skill_content(description, body, triggers, user_id=user_id)

    parsed = ParsedSkill(
        name=name,
        description=description,
        body=body,
        triggers=tuple(triggers),
        version=write.version,
        extra=dict(write.extra or {}),
        origin=origin,
    )
    shared_error = shared_refs_error(parsed.extra)
    if shared_error:
        raise ValueError(shared_error)
    rendered = render_skill_markdown(parsed)
    if parse_skill_markdown(rendered) is None:
        raise ValueError(
            skill_markdown_error(rendered)
            or "The skill could not be written as a valid SKILL.md."
        )
    if write.files is not None:
        # Whole-package validation before the first write, so a package that
        # breaks a cap leaves the stored skill exactly as it was.
        validate_package(SkillPackage(skill_md=rendered, files=write.files))
    return _PreparedSkill(
        parsed,
        rendered,
        write.files,
        write.scanned_checksums,
        write.baseline,
        write.expected_package_sha256,
        write.learning,
    )


def _prepare_exact_package(
    write: SkillWrite, origin: str, *, user_id: str | None = None
) -> _PreparedSkill:
    """A marketplace package written byte-for-byte: the published SKILL.md
    text is stored as is (frontmatter the runtime does not know included),
    so the copy's checksum equals the catalog's and a later publish can tell
    an unedited copy from an edited one."""
    if origin != SKILL_ORIGIN_MARKETPLACE:
        raise ValueError("Exact package writes are restricted to marketplace installs")
    text = write.skill_markdown
    assert text is not None
    parsed = parse_skill_markdown(text)
    if parsed is None or parsed.name != write.name:
        raise ValueError("Published package name does not match its listing")
    name_error = _validate_name(parsed.name)
    if name_error:
        raise ValueError(name_error)
    validate_skill_content(
        parsed.description, parsed.body, list(parsed.triggers), user_id=user_id
    )
    if strip_server_injected_tags(text) != text:
        raise ValueError("Published package contains reserved server tags")
    shared_error = shared_refs_error(parsed.extra)
    if shared_error:
        raise ValueError(shared_error)
    validate_package(SkillPackage(skill_md=text, files=write.files or []))
    return _PreparedSkill(
        replace(parsed, origin=origin, baseline=write.baseline),
        text,
        write.files or [],
        write.scanned_checksums,
        write.baseline,
        write.expected_package_sha256,
        write.learning,
    )


async def _check_prepared_content(
    user_id: str,
    expert_id: str | None,
    scope: WorkspaceScope | None,
    manager: WorkspaceManager,
    skill: _PreparedSkill,
    *,
    organization_id: str | None = None,
) -> list[SkillContentApproval]:
    bundle = (
        await read_skill_bundle_files(
            user_id,
            skill.parsed.name,
            expert_id=expert_id,
            scope=scope,
            manager=manager,
            organization_id=organization_id,
        )
        if skill.files is None
        else {}
    )
    for entry in skill.files or []:
        try:
            bundle[entry.relative_path] = entry.content.decode("utf-8")
        except UnicodeDecodeError:
            continue
    bundle["SKILL.md"] = skill.rendered
    approvals = skill.learning.content_approvals
    # Up to 20 MB of text, so the CPU-bound checks run off the event loop.
    failure = await asyncio.to_thread(
        check_skill_bundle,
        bundle,
        seeded_values=skill.learning.seeded_secret_values,
        allowed_pattern_classes=skill.learning.allowed_pattern_classes,
        approved_matches=approvals,
    )
    if failure is not None and not approvals:
        approvals = await current_content_approvals(
            user_id, expert_id, skill.parsed.name, organization_id=organization_id
        )
        failure = await asyncio.to_thread(
            check_skill_bundle,
            bundle,
            seeded_values=skill.learning.seeded_secret_values,
            allowed_pattern_classes=skill.learning.allowed_pattern_classes,
            approved_matches=approvals,
        )
    if failure is not None:
        raise SkillContentBlockedError(failure)
    return await asyncio.to_thread(
        collect_content_approvals,
        bundle,
        approved_by_user_id=user_id,
        allowed_pattern_classes=skill.learning.allowed_pattern_classes,
        approved_matches=approvals,
    )


async def _write_skill(
    manager: WorkspaceManager,
    skill: _PreparedSkill,
    expert_id: str | None,
    origin: str,
    same_origin: set[str],
    owners: set[str],
    copies: Mapping[str, ParsedSkill],
    config: Config,
    *,
    on_change: Callable[[], None] | None = None,
) -> frozenset[str]:
    """Write one prepared package; return the SHA-256 of every file written.

    *copies* are the owner's marketplace copies that carry a baseline. An
    owner's edit of one stays a marketplace copy and keeps that baseline:
    origin never flips, so the next publish can still merge into it.
    """
    name = skill.parsed.name
    if origin == SKILL_ORIGIN_MARKETPLACE and name in owners:
        raise SkillOwnedError(
            f"'{name}' is one of the owner's own skills; rename or delete "
            "it before installing a skill by that name."
        )
    baseline = skill.baseline
    edited_copy = copies.get(name) if origin == SKILL_ORIGIN_USER else None
    if edited_copy is not None and baseline is None:
        origin = SKILL_ORIGIN_MARKETPLACE
        baseline = edited_copy.baseline
    elif len(same_origin) >= MAX_SKILLS_PER_EXPERT and name not in same_origin:
        raise SkillLimitError(
            f"Skill limit reached ({MAX_SKILLS_PER_EXPERT} {_ORIGIN_LABELS[origin]} "
            "skills). Delete an unused skill first."
        )

    metadata: dict[str, Any] = {
        _META_KIND: _META_KIND_VALUE,
        _META_DESCRIPTION: skill.parsed.description,
        _META_TRIGGERS: list(skill.parsed.triggers),
        _META_SKILL_ORIGIN: origin,
    }
    if skill.parsed.version:
        metadata[_META_VERSION] = skill.parsed.version
    metadata[_META_INVOCATION] = invocation_frontmatter(skill.parsed.extra)
    # Recorded even when empty: a root without it was not written with it, and
    # has to be read to learn what it uses.
    metadata[_META_SHARED] = list(used_shared(skill.parsed))
    metadata[_META_ALIASES] = sorted(skill_aliases(skill.parsed))
    if baseline is not None:
        metadata.update(_baseline_metadata(baseline))
    folder = skill_folder(expert_id)
    stale = await _stale_files(manager, folder, name, skill)
    current = {f.path: f for f in stale}
    written: set[str] = set()
    checksums: set[str] = set()
    changed: list[SkillPackageFile] = []
    for entry in skill.files or []:
        path = f"{folder}/{name}/{entry.relative_path}"
        written.add(path)
        digest = compute_file_checksum(entry.content)
        checksums.add(digest)
        kept = current.get(path)
        if (
            kept is not None
            and kept.checksum == digest
            and kept.is_executable == entry.is_executable
        ):
            # Same bytes already there: a delta write leaves it alone.
            continue
        changed.append(
            SkillPackageFile(
                path=path,
                content=entry.content,
                metadata={_META_EXECUTABLE: True} if entry.is_executable else None,
            )
        )
    skill_md = skill.rendered.encode("utf-8")
    # One change for the whole package: a failure leaves the previous
    # package as it was, never new files beside an old SKILL.md.
    await manager.write_skill_package(
        root=SkillPackageFile(
            path=_skill_md_path(name, expert_id),
            content=skill_md,
            mime_type="text/markdown",
            metadata=metadata,
        ),
        files=changed,
        removed_paths=sorted(f.path for f in stale if f.path not in written),
        scanned_checksums=skill.scanned_checksums,
        config=config,
        on_change=on_change,
    )
    checksums.add(compute_file_checksum(skill_md))
    return frozenset(checksums)


async def _stale_files(
    manager: WorkspaceManager, folder: str, name: str, skill: _PreparedSkill
) -> list[SkillFileInfo]:
    """The folder's files a whole-package write replaces, listed under the
    lock. A reconcile also names the hash it decided on: the folder having
    moved since means an edit landed in between, and the write would put it
    back or prune a file the owner just added, so it is refused instead."""
    if skill.files is None:
        return []
    if skill.expected_package_sha256 is None:
        return await _list_package_files(manager, folder, name, cap=None)
    listed = await _working_files(manager, folder, name)
    if listed is None:
        raise SkillChangedError(f"'{name}' was deleted while its update was prepared")
    found = package_tree_sha256(
        (path, info.checksum or "", info.is_executable) for path, info in listed.items()
    )
    if found != skill.expected_package_sha256:
        raise SkillChangedError(
            f"'{name}' changed while its update was prepared; it is compared again"
        )
    return [info for path, info in listed.items() if path != SKILL_MD]


async def _parse_skill_from_workspace(
    manager: WorkspaceManager, file_path: str
) -> ParsedSkill | None:
    """Read + parse a single SKILL.md.  Returns ``None`` on read failure,
    decode failure, or malformed frontmatter — callers treat that as
    "skip this file", matching the old serial loop's contract.
    """
    slug = file_path.rsplit("/", 2)[-2] if "/" in file_path else ""
    try:
        raw = await manager.read_file(file_path)
    except Exception:
        logger.warning("[skills] failed to read %s", file_path, exc_info=True)
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        logger.warning("[skills] non-UTF-8 contents at %s — skipping", file_path)
        return None
    return parse_skill_markdown(text, fallback_name=slug)


def _index_entry_from_metadata(slug: str, meta: dict) -> ParsedSkill | None:
    """Build a body-less entry from skill metadata.

    Return None when the skill kind or description is missing/invalid, or
    invocation is absent or not a dict, or aliases is absent/invalid. The
    caller then reads SKILL.md for legacy aliases and user-invocable: false.
    """
    if meta.get(_META_KIND) != _META_KIND_VALUE:
        return None
    description = meta.get(_META_DESCRIPTION)
    if not isinstance(description, str) or not description:
        return None
    raw_triggers = meta.get(_META_TRIGGERS) or ()
    if not isinstance(raw_triggers, (list, tuple)):
        raw_triggers = ()
    triggers = tuple(str(t) for t in raw_triggers if isinstance(t, str) and t)
    version = meta.get(_META_VERSION)
    invocation = meta.get(_META_INVOCATION)
    aliases = meta.get(_META_ALIASES)
    if (
        not isinstance(invocation, dict)
        or not isinstance(aliases, list)
        or any(not isinstance(alias, str) for alias in aliases)
    ):
        return None
    return ParsedSkill(
        name=slug,
        description=description,
        body="",
        triggers=triggers,
        version=str(version) if version else None,
        extra=invocation_frontmatter(invocation),
        aliases=tuple(aliases),
        origin=_skill_origin(meta),
        baseline=_baseline_from_metadata(meta),
    )


def _skill_origin(meta: Mapping[str, Any]) -> str | None:
    """The origin recorded on a row, or ``None`` when none was."""
    return _normalize_origin(meta.get(_META_SKILL_ORIGIN))


def _baseline_from_metadata(meta: Mapping[str, Any]) -> SkillBaseline | None:
    listing_id = meta.get(_META_LISTING_ID)
    version_id = meta.get(_META_LISTING_VERSION_ID)
    if not isinstance(listing_id, str) or not isinstance(version_id, str):
        return None
    package_sha256 = meta.get(_META_PACKAGE_SHA256)
    merged_from = meta.get(_META_MERGED_FROM)
    conflicts = meta.get(_META_MERGE_CONFLICTS)
    return SkillBaseline(
        listing_id=listing_id,
        version_id=version_id,
        package_sha256=package_sha256 if isinstance(package_sha256, str) else None,
        merged_from=merged_from if isinstance(merged_from, str) else None,
        merge_conflicts=tuple(
            path
            for path in (conflicts if isinstance(conflicts, list) else [])
            if isinstance(path, str)
        ),
    )


_UPDATE_STATES = frozenset({UPDATE_AVAILABLE, UPDATE_MERGED, UPDATE_RETIRED})


def _normalize_update(value: object) -> str | None:
    return value if isinstance(value, str) and value in _UPDATE_STATES else None


def _baseline_metadata(baseline: SkillBaseline) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        _META_LISTING_ID: baseline.listing_id,
        _META_LISTING_VERSION_ID: baseline.version_id,
        _META_PACKAGE_SHA256: baseline.package_sha256,
    }
    if baseline.merged_from is not None:
        metadata[_META_MERGED_FROM] = baseline.merged_from
        metadata[_META_MERGE_CONFLICTS] = list(baseline.merge_conflicts)
    return metadata


async def _list_user_skills_from_workspace(
    user_id: str,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    *,
    organization_id: str | None = None,
) -> list[ParsedSkill]:
    """Workspace-side listing — no caching.  Body fields are always empty
    because the index never needs them; :func:`read_user_skill_with_body`
    is the path for retrieving full content.

    Uses ``WorkspaceFile.metadata`` (written at store time) for the fast
    path and falls back to a parallelised read of the SKILL.md body for
    any file missing the metadata (older skills, or skills written by a
    deployment before the metadata-cache change shipped).

    The SKILL.md filter is applied in the query, not after it: the listing
    is ordered newest-first and capped, so filtering client-side let one
    package's files push older skills out of the index entirely.
    """
    manager = await _get_user_skill_manager(
        user_id, scope, organization_id=organization_id
    )
    folder = skill_folder(expert_id)

    skills: list[ParsedSkill] = []
    needs_read: list[tuple[Any, dict[str, Any]]] = []
    for f, slug in await _list_skill_roots(manager, folder):
        meta = f.metadata if isinstance(f.metadata, dict) else {}
        entry = _index_entry_from_metadata(slug, meta)
        if entry is not None:
            skills.append(entry)
        else:
            needs_read.append((f, meta))

    if needs_read:
        parsed = await asyncio.gather(
            *(_parse_skill_from_workspace(manager, f.path) for f, _ in needs_read),
        )
        for (file, meta), p in zip(needs_read, parsed):
            if p is None:
                continue
            # Index never needs the body — drop it so the cache payload
            # stays small (defaults are already body-less, fast-path
            # entries are body-less, keep the contract uniform).  The
            # origin is the row's, whatever the file says.
            invocation = invocation_frontmatter(p.extra)
            aliases = sorted(skill_aliases(p))
            entry = _index_entry_from_metadata(
                file.path.rsplit("/", 2)[-2],
                {**meta, _META_INVOCATION: invocation, _META_ALIASES: aliases},
            )
            skills.append(
                entry
                or ParsedSkill(
                    name=p.name,
                    description=p.description,
                    body="",
                    triggers=p.triggers,
                    version=p.version,
                    extra=invocation,
                    aliases=tuple(aliases),
                    origin=_skill_origin(meta),
                    baseline=_baseline_from_metadata(meta),
                )
            )

    skills.sort(key=lambda s: s.name)
    return skills


def _skills_cache_key(
    user_id: str, expert_id: str | None = None, *, organization_id: str | None = None
) -> str:
    base = SKILLS_INDEX_CACHE_KEY.format(
        user_id=user_id, organization_id=organization_id
    )
    return base if expert_id is None else f"{base}:expert:{expert_id}"


async def _read_skills_cache(
    user_id: str, expert_id: str | None = None, *, organization_id: str | None = None
) -> list[ParsedSkill] | None:
    try:
        redis = await get_redis_async()
        raw = await redis.get(
            _skills_cache_key(user_id, expert_id, organization_id=organization_id)
        )
    except Exception:
        # Cache is best-effort — a redis blip must not break the turn.
        return None
    if not raw:
        return None
    try:
        payload = json.loads(raw)
        if not isinstance(payload, list) or any(
            not isinstance(item, dict)
            or not isinstance(item.get("aliases"), list)
            or any(not isinstance(alias, str) for alias in item["aliases"])
            for item in payload
        ):
            return None
        return [
            ParsedSkill(
                name=str(item["name"]),
                description=str(item["description"]),
                body="",
                triggers=tuple(str(t) for t in item.get("triggers", [])),
                version=item.get("version"),
                extra=invocation_frontmatter(item.get("invocation") or {}),
                aliases=tuple(item["aliases"]),
                origin=_normalize_origin(item.get("origin")),
                baseline=_baseline_from_metadata(item.get("baseline") or {}),
                update=_normalize_update(item.get("update")),
            )
            for item in payload
            if isinstance(item, dict) and "name" in item and "description" in item
        ]
    except Exception:
        # Malformed cache entry → ignore and rebuild.
        return None


async def _claim_skills_cache(
    user_id: str, expert_id: str | None = None, *, organization_id: str | None = None
) -> str | None:
    """Mark the owner's entry as being rebuilt, if nothing holds it. Returns the
    claim to write the result under, or None when nothing will be written:
    the entry holds an index another rebuild finished, or that rebuild's
    claim, and both stay; or Redis can't take it."""
    claim = f"{_REBUILDING_MARKER}{uuid.uuid4().hex}"
    try:
        redis = await get_redis_async()
        claimed = await redis.set(
            _skills_cache_key(user_id, expert_id, organization_id=organization_id),
            claim,
            ex=_REBUILD_CLAIM_TTL_S,
            nx=True,
        )
    except Exception:
        return None
    return claim if claimed else None


async def _release_skills_cache_claim(
    user_id: str,
    expert_id: str | None,
    claim: str,
    *,
    organization_id: str | None = None,
) -> None:
    """Drop *claim* if the owner's entry still holds it; an index or another
    rebuild's claim stays."""
    try:
        redis = await get_redis_async()
        await redis.eval(
            _RELEASE_IF_CLAIMED,
            1,
            _skills_cache_key(user_id, expert_id, organization_id=organization_id),
            claim,
        )
    except Exception:
        # Best-effort: an unreleased claim expires on its own.
        pass


async def _write_skills_cache(
    user_id: str,
    skills: list[ParsedSkill],
    expert_id: str | None = None,
    *,
    claim: str,
    organization_id: str | None = None,
) -> None:
    """Store a rebuilt index, unless a write has dropped *claim* since the
    rebuild took it: the folder has changed under it, and the next turn reads
    it afresh."""
    try:
        redis = await get_redis_async()
        payload = json.dumps(
            [
                {
                    "name": s.name,
                    "description": s.description,
                    "triggers": list(s.triggers),
                    "version": s.version,
                    "invocation": invocation_frontmatter(s.extra),
                    "aliases": list(s.aliases),
                    "origin": s.origin,
                    "baseline": (
                        _baseline_metadata(s.baseline) if s.baseline else None
                    ),
                    "update": s.update,
                }
                for s in skills
            ]
        )
        await redis.eval(
            _WRITE_IF_CLAIMED,
            1,
            _skills_cache_key(user_id, expert_id, organization_id=organization_id),
            claim,
            payload,
            SKILLS_INDEX_CACHE_TTL_S,
        )
    except Exception:
        # Cache write is best-effort.
        pass


async def invalidate_skills_index_cache(
    user_id: str, expert_id: str | None = None, *, organization_id: str | None = None
) -> None:
    """Drop the cached per-user skill index so the next turn rebuilds it.
    Called by every write that changes an owner's folder or the skill names
    an expert's row lists, so the change shows on the next turn rather than
    after the TTL; a rebuild in flight loses its claim with the entry.

    Also drops the expert's heal backoff: the folder just changed, so a name
    that resolved to nothing before may resolve now.
    """
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    keys = [_skills_cache_key(user_id, expert_id, organization_id=organization_id)]
    if expert_id is not None:
        keys.append(
            _heal_backoff_key(user_id, expert_id, organization_id=organization_id)
        )
    try:
        redis = await get_redis_async()
        await redis.delete(*keys)
    except Exception:
        # Cache invalidate is best-effort — at worst the user sees stale
        # state for up to ``SKILLS_INDEX_CACHE_TTL_S`` seconds.
        pass


async def invalidate_skills_index_for_path(
    user_id: str, path: str, *, organization_id: str | None = None
) -> None:
    """Drop the index of the owner whose skill folder *path* lies in, if it
    lies in one. For writes that reach a skill folder as plain files, such as
    the workspace routes' rename and delete."""
    match = _OWNER_FOLDER.match(path)
    if match is not None:
        await invalidate_skills_index_cache(
            user_id, match.group(1), organization_id=organization_id
        )


_OWNER_FOLDER = re.compile(r"^/(?:experts/([^/]+)/)?skills/")


async def saved_skill_limit_reached(
    user_id: str,
    expert_id: str | None,
    name: str,
    *,
    organization_id: str | None = None,
) -> bool:
    """Whether saving ``name`` as the owner's skill would need a saved-skill
    slot the owner no longer has, by the same count of live roots the
    workspace enforces. A marketplace copy that records its install stays
    installed when edited (:func:`_keeps_install`) and needs no saved slot;
    any other root moves into, or already fills, the saved budget."""
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    workspace = await workspace_db().get_or_create_workspace(user_id)
    registry = await skill_learning_db().resolve_skill_registry_scope(
        user_id, expert_id, organization_id
    )
    path = _skill_md_path(name, expert_id)
    root = await workspace_db().get_workspace_file_by_path(
        workspace.id,
        path,
        organization_id=registry.organization_id,
        team_id=registry.team_id,
    )
    meta = root.metadata if root is not None and root.metadata else {}
    origin = (
        SKILL_ORIGIN_MARKETPLACE
        if _keeps_install(_skill_origin(meta), _baseline_from_metadata(meta))
        else SKILL_ORIGIN_USER
    )
    return not await workspace_skill_db().skill_root_has_room(
        workspace.id,
        path,
        origin,
        organization_id=registry.organization_id,
        team_id=registry.team_id,
    )


async def list_user_skills(
    user_id: str,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    *,
    heal_missing: bool = True,
    organization_id: str | None = None,
) -> list[ParsedSkill]:
    """Return the skills owned by *expert_id* (personal Otto when ``None``).

    Two-level fast path: a Redis cache covers warm turns, the
    ``WorkspaceFile.metadata`` index covers cold turns without any storage
    reads, and a parallelised body parse covers any skills written before
    the metadata-cache change shipped.  Skips files whose contents do not
    parse as valid SKILL.md so a stray file in ``/skills/`` cannot break
    the index.
    """
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    cached = await _read_skills_cache(
        user_id, expert_id, organization_id=organization_id
    )
    if cached is not None:
        return cached
    # Before the folder is read, so a write landing from here on drops it.
    claim = await _claim_skills_cache(
        user_id, expert_id, organization_id=organization_id
    )
    try:
        skills = await _list_user_skills_from_workspace(
            user_id, expert_id, scope, organization_id=organization_id
        )
        if (
            heal_missing
            and expert_id is not None
            and await _copy_assigned_skills_not_yet_owned(
                user_id, expert_id, skills, organization_id=organization_id
            )
        ):
            skills = await _list_user_skills_from_workspace(
                user_id, expert_id, scope, organization_id=organization_id
            )
        skills = await _reconcile_marketplace_copies(
            user_id, expert_id, skills, scope, organization_id=organization_id
        )
    except BaseException:
        if claim is not None:
            # Free the entry for the next turn's rebuild, which could otherwise
            # neither read nor cache an index until the claim expired.
            await _release_skills_cache_claim(
                user_id, expert_id, claim, organization_id=organization_id
            )
        raise
    if claim is not None:
        # A heal or reconcile that wrote dropped the claim itself, so the next
        # turn reads again and a large bundle keeps catching up turn by turn.
        await _write_skills_cache(
            user_id, skills, expert_id, claim=claim, organization_id=organization_id
        )
    return skills


async def _copy_assigned_skills_not_yet_owned(
    user_id: str,
    expert_id: str,
    owned: list[ParsedSkill],
    *,
    organization_id: str | None = None,
) -> bool:
    """Give the expert a copy of every skill its row lists but its folder
    lacks, and report whether anything landed.

    Assignments made before skills were owned per expert point at Otto's
    library and have no copy anywhere, so without this an existing expert
    silently drops to the built-in defaults. Runs only on a cache miss, and
    only while something is actually missing. A name that resolves to nothing
    is left on the row: a marketplace attachment has no folder to copy by
    design, and a storage blip must not delete an assignment — but it is
    remembered, so the next cold turn skips a scan that cannot succeed.
    """
    expert = await experts_db().get_expert(user_id, expert_id, include_workflows=False)
    if expert is None:
        return False
    have = {skill_name_key(s.name) for s in owned}
    missing = [
        name
        for name in expert.skills or []
        if name.strip()
        and skill_name_key(name) not in have
        and name.strip().lower() not in _DEFAULT_SKILLS_BY_NAME
    ]
    if not missing or await _heal_backoff_covers(
        user_id, expert_id, missing, organization_id=organization_id
    ):
        return False
    folders = await find_user_skill_slugs(
        user_id, missing, organization_id=organization_id
    )
    copied = False
    unresolved: list[str] = []
    for name in missing:
        folder = folders.get(name.strip().lower())
        if folder is None:
            unresolved.append(name.strip().lower())
            continue
        try:
            if await copy_skill_to_expert(
                user_id, expert_id, folder, organization_id=organization_id
            ):
                copied = True
        except Exception:
            logger.exception(
                "[skills] failed to copy assigned skill %r to expert #%s",
                name,
                expert_id,
            )
    # After the copies, so a copy's own cache invalidation cannot drop it.
    await _set_heal_backoff(
        user_id, expert_id, unresolved, organization_id=organization_id
    )
    return copied


def _heal_backoff_key(
    user_id: str, expert_id: str, *, organization_id: str | None = None
) -> str:
    return SKILLS_HEAL_BACKOFF_KEY.format(
        user_id=user_id, expert_id=expert_id, organization_id=organization_id
    )


async def _heal_backoff_covers(
    user_id: str,
    expert_id: str,
    missing: list[str],
    *,
    organization_id: str | None = None,
) -> bool:
    """True when every still-missing name was already proved uncopyable, so
    the scan can be skipped. A name outside the marker retries immediately —
    including one whose copy failed transiently."""
    try:
        redis = await get_redis_async()
        raw = await redis.get(
            _heal_backoff_key(user_id, expert_id, organization_id=organization_id)
        )
        known = set(json.loads(raw)) if raw else set()
    except Exception:
        # Losing the marker costs one repeat scan, never correctness.
        return False
    return all(name.strip().lower() in known for name in missing)


async def _set_heal_backoff(
    user_id: str,
    expert_id: str,
    names: list[str],
    *,
    organization_id: str | None = None,
) -> None:
    """Record the names that resolved to nothing, or clear the marker when
    none did."""
    key = _heal_backoff_key(user_id, expert_id, organization_id=organization_id)
    try:
        redis = await get_redis_async()
        if not names:
            await redis.delete(key)
            return
        await redis.set(
            key, json.dumps(sorted(set(names))), ex=SKILLS_HEAL_BACKOFF_TTL_S
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Keeping marketplace copies current
# ---------------------------------------------------------------------------


async def _reconcile_marketplace_copies(
    user_id: str,
    expert_id: str | None,
    skills: list[ParsedSkill],
    scope: WorkspaceScope | None,
    *,
    organization_id: str | None = None,
) -> list[ParsedSkill]:
    """Bring the owner's marketplace copies up to the listings' active
    versions, and flag the ones that could not be brought up.

    Runs on a cold turn only. An unedited copy behind the marketplace is
    fast-forwarded; an edited one is merged, the owner's side winning any
    conflict; a copy with no baseline is stamped if it still matches the
    active version and flagged otherwise. Bounded per call, so a publish
    reaches a large bundle over a few turns rather than stalling one.
    """
    copies = [s for s in skills if s.origin == SKILL_ORIGIN_MARKETPLACE]
    if not copies:
        return skills
    try:
        active = await skill_db().get_active_versions([s.name for s in copies])
    except Exception:
        logger.warning(
            "[skills] could not read active marketplace versions", exc_info=True
        )
        return skills
    backoff = await _read_update_backoff(
        user_id, expert_id, organization_id=organization_id
    )
    # Looked up for the first copy that is actually updated: on most cold
    # turns every copy is current, and the lookup is a database round trip.
    manager: WorkspaceManager | None = None
    flags: dict[str, str] = {}
    rewritten: list[str] = []
    failed: dict[str, str] = {}
    relist = False
    budget = _RECONCILE_WRITE_BUDGET
    for skill in copies:
        current = active.get(skill.name)
        if current is None:
            # No listing by that slug at all: nothing to compare against.
            continue
        if current.retired:
            flags[skill.name] = UPDATE_RETIRED
            continue
        baseline = skill.baseline
        if baseline is not None and baseline.version_id == current.version_id:
            if baseline.merged_from is not None:
                flags[skill.name] = UPDATE_MERGED
            continue
        if backoff.get(skill.name) == current.version_id or budget <= 0:
            # Already shown not to take this version, or this turn's share
            # of attempts is spent: the copy waits, and the index says so.
            flags[skill.name] = UPDATE_AVAILABLE
            continue
        if manager is None:
            manager = await _get_user_skill_manager(user_id, scope)
        updating = (user_id, expert_id, skill.name)
        if updating in _UPDATING:
            # Another request of this process is updating it: the copy waits.
            flags[skill.name] = UPDATE_AVAILABLE
            continue
        # An attempt spends budget whether or not it lands, so copies that
        # cannot be updated bound the turn like the ones that can.
        budget -= 1
        if manager is None:
            manager = await _get_user_skill_manager(
                user_id, scope, organization_id=organization_id
            )
        _UPDATING.add(updating)
        try:
            outcome = await _update_copy(
                manager,
                user_id,
                expert_id,
                scope,
                skill,
                current,
                organization_id=organization_id,
            )
        except SkillChangedError:
            # Written under the update; the next cold turn compares again.
            flags[skill.name] = UPDATE_AVAILABLE
            continue
        except Exception:
            logger.exception("[skills] could not update copy %r", skill.name)
            flags[skill.name] = UPDATE_AVAILABLE
            continue
        finally:
            _UPDATING.discard(updating)
        if outcome is None:
            failed[skill.name] = current.version_id
            flags[skill.name] = UPDATE_AVAILABLE
            continue
        relist = True
        if outcome != _STAMPED:
            rewritten.append(skill.name)
        if outcome == UPDATE_MERGED:
            flags[skill.name] = UPDATE_MERGED
    if failed:
        await _set_update_backoff(
            user_id, expert_id, {**backoff, **failed}, organization_id=organization_id
        )
    if rewritten:
        await _remember_updated(
            user_id, expert_id, rewritten, organization_id=organization_id
        )
    if relist:
        skills = await _list_user_skills_from_workspace(
            user_id, expert_id, scope, organization_id=organization_id
        )
    return [replace(s, update=flags[s.name]) if s.name in flags else s for s in skills]


_FAST_FORWARDED = "fast-forwarded"
_STAMPED = "stamped"
# Copies this process is updating now, as (user, expert, slug): until the write
# lands every cold turn finds the copy behind and would merge it again.
_UPDATING: set[tuple[str, str | None, str]] = set()


async def _update_copy(
    manager: WorkspaceManager,
    user_id: str,
    expert_id: str | None,
    scope: WorkspaceScope | None,
    skill: ParsedSkill,
    current: "ActiveSkillVersion",
    *,
    organization_id: str | None = None,
) -> str | None:
    """Move one copy to the listing's active version. Returns what happened,
    or None when the copy has to be left alone: edited with no version to
    merge against, over the files cap, or its package could not be fetched."""
    folder = skill_folder(expert_id)
    listed = await _working_files(manager, folder, skill.name)
    if listed is None:
        return None
    if len(listed) - 1 > MAX_PACKAGE_FILES:
        # Written before the cap, or by hand. A merge reads the copy through
        # the capped reader, so the files past the cap would look deleted
        # and the write would prune them: leave the whole copy alone.
        logger.warning(
            "[skills] copy %r has more than %s files; not updating it",
            skill.name,
            MAX_PACKAGE_FILES,
        )
        return None
    working_hash = package_tree_sha256(
        (path, info.checksum or "", info.is_executable) for path, info in listed.items()
    )
    baseline = skill.baseline
    if baseline is None:
        baseline = await _prove_baseline(working_hash, current)
        if baseline is None:
            return None
        if baseline.version_id == current.version_id:
            ours = await _read_working_package(manager, folder, skill.name)
            await _write_copy(
                user_id,
                expert_id,
                scope,
                skill.name,
                ours,
                baseline,
                working_hash,
                organization_id=organization_id,
            )
            return _STAMPED
    wanted = [current.version_id]
    edited = working_hash != baseline.package_sha256
    if edited:
        wanted.append(baseline.version_id)
    packages = await skill_db().get_version_packages(wanted)
    target = packages.get(current.version_id)
    if target is None:
        return None
    theirs = _as_package(target)
    fresh = SkillBaseline(target.listing_id, target.version_id, target.package_sha256)
    if not edited:
        await _write_copy(
            user_id,
            expert_id,
            scope,
            skill.name,
            theirs,
            fresh,
            working_hash,
            target.scanned_checksums,
            organization_id=organization_id,
        )
        return _FAST_FORWARDED
    base = packages.get(baseline.version_id)
    if base is None:
        return None
    ours = await _read_working_package(manager, folder, skill.name)
    # Line alignment is CPU work, and this loop serves every chat session on
    # the process: off the loop, so a long file stalls one update, not all.
    merged = await asyncio.to_thread(_merge_copy, _as_package(base), ours, theirs)
    stamped = fresh._replace(
        merged_from=baseline.version_id, merge_conflicts=tuple(merged.conflicts)
    )
    await _write_copy(
        user_id,
        expert_id,
        scope,
        skill.name,
        merged.files,
        stamped,
        working_hash,
        target.scanned_checksums,
        organization_id=organization_id,
    )
    return UPDATE_MERGED


async def _prove_baseline(
    working_hash: str, current: "ActiveSkillVersion"
) -> SkillBaseline | None:
    """The baseline of a copy installed before baselines were recorded.

    Its files still hash to the version it came from if nobody edited it:
    the active version, or an older one, which the publisher hashed after
    the fact (a pre-catalog install rendered its SKILL.md from the row's
    fields, so the catalog's bytes never match it). A match proves the copy
    unedited and names what to fast-forward from. No match is an edit that
    nothing can tell from an old version, so the copy stays as it is.
    """
    if working_hash == current.package_sha256:
        return SkillBaseline(
            current.listing_id, current.version_id, current.package_sha256
        )
    version_id = await skill_db().find_version_by_hash(current.listing_id, working_hash)
    if version_id is None:
        return None
    return SkillBaseline(current.listing_id, version_id, working_hash)


def _merge_copy(
    base: Mapping[str, PackageFile],
    ours: Mapping[str, PackageFile],
    theirs: Mapping[str, PackageFile],
) -> MergedPackage:
    """The siblings merge file by file; the SKILL.md merges frontmatter by
    field and body by line (:mod:`skill_merge`), so a frontmatter the runtime
    re-rendered on an edit never masks a catalog change to a field. All of
    them share one :class:`MergeBudget`."""
    budget = MergeBudget()
    merged = merge_packages(_siblings(base), _siblings(ours), _siblings(theirs), budget)
    root = merge_skill_markdown(
        _root_text(base), _root_text(ours), _root_text(theirs), budget
    )
    merged.files[SKILL_MD] = PackageFile(content=root.text.encode("utf-8"))
    if root.conflicted:
        merged.conflicts = sorted([*merged.conflicts, SKILL_MD])
    return merged


def _siblings(package: Mapping[str, PackageFile]) -> dict[str, PackageFile]:
    return {path: entry for path, entry in package.items() if path != SKILL_MD}


def _root_text(package: Mapping[str, PackageFile]) -> str:
    return package[SKILL_MD].content.decode("utf-8")


async def _working_files(
    manager: WorkspaceManager, folder: str, slug: str
) -> dict[str, SkillFileInfo] | None:
    """The copy's files by path relative to the skill folder, SKILL.md
    included, with the checksums the workspace recorded. No blob reads."""
    root_path = f"{folder}/{slug}/{SKILL_MD}"
    root = await manager.get_file_info_by_path(root_path)
    if root is None:
        return None
    prefix = f"{folder}/{slug}/"
    files = {
        SKILL_MD: SkillFileInfo(path=root_path, file_id=root.id, checksum=root.checksum)
    }
    for info in await _list_package_files(manager, folder, slug, cap=None):
        files[info.path[len(prefix) :]] = info
    return files


async def _read_working_package(
    manager: WorkspaceManager, folder: str, slug: str
) -> dict[str, PackageFile]:
    """The copy's files with their bytes, for a merge or a stamp. Whole or
    not at all: a truncated read would merge as if the rest were deleted."""
    root = await manager.read_file(f"{folder}/{slug}/{SKILL_MD}")
    package = {SKILL_MD: PackageFile(content=root)}
    for entry in await _read_package_files(manager, folder, slug, complete=True):
        package[entry.relative_path] = PackageFile(
            content=entry.content, executable=entry.is_executable
        )
    return package


def _as_package(version: "SkillVersionPackage") -> dict[str, PackageFile]:
    package = {SKILL_MD: PackageFile(content=version.skill_markdown.encode("utf-8"))}
    for entry in version.files:
        package[entry.relative_path] = PackageFile(
            content=entry.content, executable=entry.is_executable
        )
    return package


async def _write_copy(
    user_id: str,
    expert_id: str | None,
    scope: WorkspaceScope | None,
    slug: str,
    package: Mapping[str, PackageFile],
    baseline: SkillBaseline,
    expected_package_sha256: str,
    scanned_checksums: list[str] | None = None,
    *,
    organization_id: str | None = None,
) -> None:
    """Write a whole package over the copy through the ordinary install path,
    so it is validated, capped, locked and delta-written like any install,
    and only if the copy still hashes to what the decision was made on.
    Reconciliation owns change notices so baseline-only stamps stay silent."""
    [outcome] = await store_user_skills(
        user_id,
        [
            SkillWrite(
                name=slug,
                description="",
                body="",
                skill_markdown=package[SKILL_MD].content.decode("utf-8"),
                files=[
                    SkillFile(
                        relative_path=path,
                        content=entry.content,
                        is_executable=entry.executable,
                    )
                    for path, entry in sorted(package.items())
                    if path != SKILL_MD
                ],
                scanned_checksums=frozenset(scanned_checksums or ()),
                baseline=baseline,
                expected_package_sha256=expected_package_sha256,
            )
        ],
        expert_id=expert_id,
        scope=scope,
        origin=SKILL_ORIGIN_MARKETPLACE,
        notify_updates=False,
        organization_id=organization_id,
    )
    if isinstance(outcome, Exception):
        raise outcome


def _updated_key(
    user_id: str, expert_id: str | None, *, organization_id: str | None = None
) -> str:
    return SKILLS_UPDATED_KEY.format(
        user_id=user_id, owner=expert_id or "autopilot", organization_id=organization_id
    )


async def _remember_updated(
    user_id: str,
    expert_id: str | None,
    names: list[str],
    *,
    organization_id: str | None = None,
) -> None:
    """Note the copies a reconcile rewrote, for the next turn's notice."""
    try:
        redis = await get_redis_async()
        key = _updated_key(user_id, expert_id, organization_id=organization_id)
        await redis.sadd(key, *names)
        await redis.expire(key, SKILLS_UPDATED_TTL_S)
    except Exception:
        # Losing the note costs one reminder, never the update itself.
        pass


async def _consume_updated(
    user_id: str, expert_id: str | None, *, organization_id: str | None = None
) -> list[str]:
    try:
        redis = await get_redis_async()
        key = _updated_key(user_id, expert_id, organization_id=organization_id)
        # One atomic pop, so a name noted between a read and a delete is
        # never lost; anything past the count is picked up next turn.
        names = await redis.spop(key, _UPDATED_NOTICE_MAX) or []
        return sorted(
            n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in names
        )
    except Exception:
        return []


def _update_backoff_key(
    user_id: str, expert_id: str | None, *, organization_id: str | None = None
) -> str:
    return SKILLS_UPDATE_BACKOFF_KEY.format(
        user_id=user_id, owner=expert_id or "autopilot", organization_id=organization_id
    )


async def _read_update_backoff(
    user_id: str, expert_id: str | None, *, organization_id: str | None = None
) -> dict[str, str]:
    """Copies that could not take the version they were last tried against,
    slug → version id. Empty when Redis is away: the cost is a retry."""
    try:
        redis = await get_redis_async()
        raw = await redis.get(
            _update_backoff_key(user_id, expert_id, organization_id=organization_id)
        )
        loaded = json.loads(raw) if raw else {}
    except Exception:
        return {}
    if not isinstance(loaded, dict):
        return {}
    return {
        slug: version_id
        for slug, version_id in loaded.items()
        if isinstance(slug, str) and isinstance(version_id, str)
    }


async def _set_update_backoff(
    user_id: str,
    expert_id: str | None,
    entries: dict[str, str],
    *,
    organization_id: str | None = None,
) -> None:
    try:
        redis = await get_redis_async()
        await redis.set(
            _update_backoff_key(user_id, expert_id, organization_id=organization_id),
            json.dumps(entries),
            ex=SKILLS_UPDATE_BACKOFF_TTL_S,
        )
    except Exception:
        pass


async def read_user_skill_with_body(
    user_id: str,
    name: str,
    *,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    organization_id: str | None = None,
) -> ParsedSkill | None:
    """Return a single skill owned by *expert_id* (personal Otto when
    ``None``) with its body populated.

    Used by the ``read_skill`` MCP tool and the REST GET ``/skills/{name}``
    endpoint that powers the library UI's expand-to-view dialog.  Returns
    ``None`` when no SKILL.md exists at the slug — callers translate that
    into a 404 / structured error response.
    """
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    slug = name.strip().lower()
    if not slug:
        return None
    manager = await _get_user_skill_manager(
        user_id, scope, organization_id=organization_id
    )
    return await _parse_skill_from_workspace(manager, _skill_md_path(slug, expert_id))


async def read_user_skill_markdown(
    user_id: str,
    name: str,
    *,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    strict: bool = False,
    organization_id: str | None = None,
) -> str | None:
    """Raw ``SKILL.md`` text as stored — the bytes a version hash refers to."""
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    slug = name.strip().lower()
    if not slug:
        return None
    manager = await _get_user_skill_manager(
        user_id, scope, organization_id=organization_id
    )
    try:
        raw = await manager.read_file(_skill_md_path(slug, expert_id))
        return raw.decode("utf-8")
    except FileNotFoundError:
        return None
    except UnicodeDecodeError:
        if strict:
            raise
        return None


async def read_user_skill_package(
    user_id: str,
    name: str,
    *,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    organization_id: str | None = None,
) -> SkillPackage | None:
    """The whole stored skill — the ``SKILL.md`` exactly as stored plus every
    sibling — or ``None`` when the slug has no ``SKILL.md``.

    What the zip download hands out, so a downloaded package re-uploads to a
    byte-identical tree. :func:`read_user_skill_with_body` is the root alone.

    Only a missing skill answers ``None``: a storage failure or an undecodable
    file raises, because a download that quietly omits part of the tree is worse
    than one that fails.

    The read is bracketed by a fingerprint of the tree and retried when it
    moves, because ``store_user_skill`` writes the siblings before the root: a
    concurrent store caught mid-write would otherwise hand back one version's
    ``SKILL.md`` with another's files. Exhausting the attempts raises rather
    than serving a package that may be mixed.
    """
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    slug = name.strip().lower()
    if not slug:
        return None
    manager = await _get_user_skill_manager(
        user_id, scope, organization_id=organization_id
    )
    folder = skill_folder(expert_id)
    root_path = _skill_md_path(slug, expert_id)
    for _ in range(_PACKAGE_READ_ATTEMPTS):
        before = await _package_fingerprint(manager, folder, slug, root_path)
        if before is None:
            return None
        try:
            raw = await manager.read_file(root_path)
        except FileNotFoundError:
            return None
        # Only a moved fingerprint retries; any other failure in here is this
        # caller's answer, not a concurrent write.
        files = await _read_package_files(manager, folder, slug, complete=True)
        if await _package_fingerprint(manager, folder, slug, root_path) == before:
            return SkillPackage(skill_md=raw.decode("utf-8"), files=files)
    raise ConflictError(
        f"Skill '{slug}' was being changed while it was read. Try again."
    )


async def _package_fingerprint(
    manager: WorkspaceManager, folder: str, slug: str, root_path: str
) -> tuple[str, tuple[tuple[str, str], ...]] | None:
    """Row ids of a package's ``SKILL.md`` and every sibling, ``None`` when the
    skill is not there.

    Sound only because ``write_file`` mints a fresh id per write and overwrites
    by deleting and recreating rather than updating in place, so no write to
    this tree can leave the ids untouched.
    """
    root = await manager.get_file_info_by_path(root_path)
    if root is None:
        return None
    files = await _list_package_files(manager, folder, slug, cap=None)
    return root.id, tuple(sorted((f.path, f.file_id) for f in files))


async def list_user_skill_files(
    user_id: str,
    name: str,
    *,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    organization_id: str | None = None,
) -> list[SkillFileInfo]:
    """Every file beside a stored skill's ``SKILL.md`` — ``references/``,
    ``scripts/``, ``assets/``, or anything the model stashed there — with the
    size and executable bit the library UI's file tree shows.

    Returns ``[]`` on any error: listing decorates the read it accompanies and
    must not fail it.
    """
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    slug = name.strip().lower()
    if not slug:
        return []
    try:
        manager = await _get_user_skill_manager(
            user_id, scope, organization_id=organization_id
        )
        return await _list_package_files(manager, skill_folder(expert_id), slug)
    except Exception:
        logger.warning(
            "[skills] failed to list package files for %s", slug, exc_info=True
        )
        return []


MAX_BUNDLE_FILE_BYTES = 256 * 1024


async def read_user_skill_files(
    user_id: str,
    name: str,
    *,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    manager: WorkspaceManager | None = None,
    organization_id: str | None = None,
) -> list[SkillFile]:
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    manager = manager or await _get_user_skill_manager(
        user_id, scope, organization_id=organization_id
    )
    return await _read_package_files(
        manager, skill_folder(expert_id), name, complete=True
    )


async def read_skill_bundle_files(
    user_id: str,
    name: str,
    *,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    manager: WorkspaceManager | None = None,
    organization_id: str | None = None,
) -> dict[str, str]:
    """Text of every sibling file in a skill folder, keyed by relative path.

    Used by the content checks so references and snippets are validated
    with the main body. Binary or oversized files are skipped; a listing
    failure yields ``{}`` (the SKILL.md itself is always checked).
    """
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    slug = name.strip().lower()
    if not slug:
        return {}
    try:
        manager = manager or await _get_user_skill_manager(
            user_id, scope, organization_id=organization_id
        )
        files = await _list_package_files(
            manager, skill_folder(expert_id), slug, cap=None
        )
    except Exception:
        logger.warning("[skills] failed to list bundle for %s", slug, exc_info=True)
        return {}
    prefix = f"{skill_folder(expert_id)}/{slug}/"
    out: dict[str, str] = {}
    for f in files:
        if f.path.endswith("/SKILL.md") or f.size_bytes > MAX_BUNDLE_FILE_BYTES:
            continue
        try:
            raw = await manager.read_file(f.path)
            out[f.path[len(prefix) :]] = raw.decode("utf-8")
        except (UnicodeDecodeError, Exception):
            continue
    return out


async def find_user_skill_slugs(
    user_id: str, names: list[str], *, organization_id: str | None = None
) -> dict[str, str]:
    """Folder slug per requested name, keyed by the lowercased name.

    Matches the folder first, then the frontmatter name — a skill written by
    hand may be listed under a name that differs from its folder. One listing
    covers the whole batch, and a folder carrying store-time metadata is
    matched without reading it, so only hand-written skills cost a fetch.
    """
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, None, organization_id
            )
        ).organization_id
    wanted = {n.strip().lower() for n in names if n.strip()}
    if not wanted:
        return {}
    manager = await _get_user_skill_manager(user_id, organization_id=organization_id)
    found: dict[str, str] = {}
    unnamed: list[Any] = []
    for f, slug in await _list_skill_roots(manager, SKILL_FOLDER):
        if slug.strip().lower() in wanted:
            found[slug.strip().lower()] = slug
            continue
        meta = f.metadata if isinstance(f.metadata, dict) else {}
        if meta.get(_META_KIND) != _META_KIND_VALUE:
            unnamed.append((f, slug))
    missing = wanted - set(found)
    if not missing or not unnamed:
        return found
    parsed = await asyncio.gather(
        *(_parse_skill_from_workspace(manager, f.path) for f, _ in unnamed)
    )
    for (_, slug), entry in zip(unnamed, parsed):
        if entry is None:
            continue
        name = entry.name.strip().lower()
        if name in missing:
            found.setdefault(name, slug)
    return found


async def copy_skill_to_expert(
    user_id: str, expert_id: str, name: str, *, organization_id: str | None = None
) -> str | None:
    """Give *expert_id* its own copy of one of personal Otto's skills.

    Returns the stored slug, or ``None`` when Otto has no such skill, and
    raises when the source package cannot be read whole — a partial copy would
    be permanent, since the next call sees the root and returns early.
    Idempotent: an expert that already owns the slug keeps its copy. The
    whole package goes through :func:`store_user_skill`, so the copy is
    validated, capped and written siblings-first exactly like any other.
    """
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    slug = name.strip().lower()
    if not slug:
        return None
    manager = await _get_user_skill_manager(user_id, organization_id=organization_id)
    if await manager.get_file_info_by_path(_skill_md_path(slug, expert_id)):
        # Reconcile a copy whose row update failed earlier; idempotent.
        await experts_db().add_expert_skill_name(user_id, expert_id, slug)
        return slug
    source = await read_user_skill_with_body(
        user_id, slug, organization_id=organization_id
    )
    if source is None:
        return None
    # The origin lives on the row, not in the file the parse above read; a
    # bundled skill copied into an expert stays a bundled one there, bytes
    # and baseline included, so the expert's copy updates like the original.
    root = await manager.get_file_info_by_path(_skill_md_path(slug))
    meta = root.metadata if root is not None and isinstance(root.metadata, dict) else {}
    origin = _skill_origin(meta) or SKILL_ORIGIN_USER
    verbatim: str | None = None
    if origin == SKILL_ORIGIN_MARKETPLACE:
        verbatim = (await manager.read_file(_skill_md_path(slug))).decode("utf-8")
    refs = await _refs_to_carry(manager, source.extra, source.body)
    added: dict[str, str] = {}
    try:
        await _copy_shared_files(
            user_id,
            expert_id,
            manager,
            refs,
            added=added,
            organization_id=organization_id,
        )
        stored = await store_user_skill(
            user_id,
            name=slug,
            description=source.description,
            body=source.body,
            triggers=list(source.triggers),
            version=source.version,
            extra=source.extra,
            files=await _read_package_files(manager, SKILL_FOLDER, slug),
            expert_id=expert_id,
            origin=origin,
            skill_markdown=verbatim,
            baseline=_baseline_from_metadata(meta),
            version_origin="imported",
            actor_user_id=user_id,
            summary="Copied from the personal skill library",
            organization_id=organization_id,
        )
    except Exception:
        # A skill that did land keeps everything carried for it, including the
        # unnamed files of a ``../_shared/`` folder.
        if not await manager.get_file_info_by_path(_skill_md_path(slug, expert_id)):
            await _remove_carried_files(
                user_id, expert_id, added, organization_id=organization_id
            )
        raise
    return stored.name


async def _refs_to_carry(
    manager: WorkspaceManager, extra: Mapping[str, Any], body: str
) -> tuple[str, ...]:
    """The user's shared files a skill needs beside it under another owner."""
    refs = shared_refs(extra)
    if not uses_shared_folder(body):
        return refs
    prefix = f"{shared_folder(None)}/"
    stored = await _list_shared_folder(manager, None)
    return tuple(dict.fromkeys((*refs, *(f.path[len(prefix) :] for f in stored))))


async def _copy_shared_files(
    user_id: str,
    expert_id: str,
    manager: WorkspaceManager,
    refs: Sequence[str],
    *,
    added: dict[str, str],
    organization_id: str | None,
) -> None:
    """Give *expert_id* the shared files a skill being copied to it points at.

    A file the expert already has with the same content is kept. One with
    different content is never overwritten, since other skills of that expert
    may use it: the copy is refused instead of binding the skill to it.

    Each file written is recorded in *added* as path to checksum, so a copy
    refused later can take it away again.
    """
    if not refs:
        return
    try:
        sources = await _resolve_shared_refs(manager, None, refs)
    except SharedFilesMissingError as exc:
        raise SkillPackageError(
            "the skill uses shared file(s) that do not exist: "
            f"{', '.join(exc.paths)}; add them to the shared files first"
        ) from exc
    prefix = f"{shared_folder(None)}/"
    missing: list[tuple[str, SkillFileInfo]] = []
    for source in sources:
        relative = source.path[len(prefix) :]
        target = await manager.get_file_info_by_path(
            f"{shared_folder(expert_id)}/{relative}"
        )
        if target is None:
            missing.append((relative, source))
        elif await manager.read_file(target.path) != await manager.read_file(
            source.path
        ):
            raise _different_shared_file(relative)
    for relative, source in missing:
        content = await manager.read_file(source.path)
        await store_shared_file(
            user_id,
            relative,
            content,
            is_executable=source.is_executable,
            expert_id=expert_id,
            organization_id=organization_id,
            # An upload can land after the check above; this one is ordered
            # with it, so it cannot overwrite what that upload stored.
            keep_existing=True,
        )
        added[relative] = compute_file_checksum(content)


async def _remove_carried_files(
    user_id: str,
    expert_id: str,
    added: Mapping[str, str],
    *,
    organization_id: str | None,
) -> None:
    """Best-effort removal of the files a refused skill copy wrote. One that
    another skill now uses, or that has been replaced since, stays.

    One lock and one look at usage for the whole batch, since that look can
    read every skill the expert has.
    """
    if not added:
        return
    try:
        manager, organization_id = await _shared_registry(
            user_id, expert_id, None, organization_id
        )
        lock = await _acquire_skill_write_lock(
            user_id, expert_id, organization_id=organization_id
        )
        if lock is None:
            raise SkillWriteLockError("could not order the delete with skill writes")
        try:
            async with _keeping_lease(lock):
                usage = await _shared_usage(manager, expert_id)
                for relative, checksum in added.items():
                    info = await manager.get_file_info_by_path(
                        f"{shared_folder(expert_id)}/{relative}"
                    )
                    if (
                        info is not None
                        and info.checksum == checksum
                        and not _skills_using(usage, relative)
                    ):
                        await manager.delete_file(info.id)
        finally:
            await _release_skill_write_lock(lock, user_id)
    except Exception:
        logger.warning(
            "[skills] left shared files %s after a refused copy",
            ", ".join(added),
            exc_info=True,
        )


def _different_shared_file(path: str) -> SkillPackageError:
    return SkillPackageError(f"the expert already has a different shared file '{path}'")


async def _read_package_files(
    manager: WorkspaceManager, folder: str, slug: str, *, complete: bool = False
) -> list[SkillFile]:
    """Load a stored package's siblings into memory, ready to be written
    somewhere else.  Reads run concurrently — each is a blob fetch, and a
    60-file package read one at a time is a hire the user waits through.

    A file that cannot be read raises, because the caller's copy is idempotent
    on the root alone: a package written without it would never be repaired.
    ``complete`` additionally refuses a tree that is over the files cap, which
    a download owes its caller; the copy path truncates instead, so a legacy
    oversized folder can still be hired rather than blocking the hire outright.
    """
    prefix = f"{folder}/{slug}/"
    infos = await _list_package_files(manager, folder, slug)
    if len(infos) > MAX_PACKAGE_FILES:
        # Written before the cap existed, or by hand.
        # Keep both branches: raising repairs a failed read, but not a documented
        # cap — so the download refuses and the copy truncates.
        if complete:
            raise SkillPackageError(
                f"stored package has more than {MAX_PACKAGE_FILES} files and "
                "cannot be served whole",
                over_limit=True,
            )
        # Validating it whole would fail and take the hire down, so truncate
        # as read_skill does.
        logger.warning(
            "[skills] package %s has more than %s files; copying the first %s",
            slug,
            MAX_PACKAGE_FILES,
            MAX_PACKAGE_FILES,
        )
        infos = infos[:MAX_PACKAGE_FILES]
    limit = asyncio.Semaphore(_COPY_CONCURRENCY)

    async def load(info: SkillFileInfo) -> SkillFile:
        async with limit:
            content = await manager.read_file(info.path)
        return SkillFile(
            relative_path=info.path[len(prefix) :],
            content=content,
            is_executable=info.is_executable,
        )

    # ``return_exceptions`` so one failure does not leave its siblings' reads
    # unawaited; the first is re-raised once they have all settled.
    loaded = await asyncio.gather(
        *(load(info) for info in infos), return_exceptions=True
    )
    failure = next((r for r in loaded if isinstance(r, BaseException)), None)
    if failure is not None:
        raise failure
    return [f for f in loaded if isinstance(f, SkillFile)]


def get_default_skills_for_index() -> list[ParsedSkill]:
    """Return the default seeded skills with **empty bodies** — suitable
    for rendering the per-turn ``<available_skills>`` index, which only
    uses ``name`` / ``description`` / ``triggers``.  Skips the per-turn
    disk read of the (~20KB) default-skill bodies.
    """
    return [
        ParsedSkill(
            name=default.name,
            description=default.description,
            body="",
            triggers=default.triggers,
            origin=SKILL_ORIGIN_PLATFORM,
        )
        for default in DEFAULT_SKILLS
    ]


def get_default_skills() -> list[ParsedSkill]:
    """Return the default seeded skills with bodies populated from disk.

    Used by callers that actually need the body text (e.g. :tool:`read_skill`
    on a default skill).  Index-only callers should use
    :func:`get_default_skills_for_index` instead so the per-turn skill
    index build does not incur a body-sized disk read for every default.
    """
    result: list[ParsedSkill] = []
    for default in DEFAULT_SKILLS:
        try:
            body = _load_default_body(default)
        except OSError:
            logger.warning(
                "[skills] default body missing for %s at %s",
                default.name,
                default.body_path,
            )
            continue
        result.append(
            ParsedSkill(
                name=default.name,
                description=default.description,
                body=body,
                triggers=default.triggers,
                origin=SKILL_ORIGIN_PLATFORM,
            )
        )
    return result


async def list_all_skills(
    user_id: str | None,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    *,
    require_complete: bool = False,
    organization_id: str | None = None,
) -> list[ParsedSkill]:
    """Default seeded skills first, then the owner's own skills.

    Defaults always lead so the model sees the built-in agent-building
    guide before any user customisation.  Index-only — default bodies
    are NOT loaded; :tool:`read_skill` re-reads them on demand via
    :func:`get_default_skills`.

    *expert_id* selects whose skills follow the defaults: an expert's own
    folder, or personal Otto's when ``None``. Neither ever sees the
    other's skills.

    ``require_complete`` rejects an unavailable registry so callers cannot
    mistake a partial index for a confirmed removal of owner skills.
    """
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    skills = get_default_skills_for_index()
    if user_id:
        owned = await list_user_skills(
            user_id, expert_id, scope, organization_id=organization_id
        )
        paused = await paused_skill_names(
            user_id, expert_id, organization_id=organization_id
        )
        if paused is None and require_complete:
            raise RuntimeError("Skill registry availability could not be verified")
        if paused is not None:
            skills.extend(s for s in owned if s.name not in paused)
    return skills


def render_skills_index(skills: list[ParsedSkill]) -> str:
    """Render skills as a compact one-line-each index for the
    ``<available_skills>`` injection block.

    Format: ``- name: <slug> — <description> — triggers: t1, t2``
    The ``name:`` prefix anchors the slug visually so the model picks
    the right slug to pass into ``read_skill(name=...)``; the ``triggers:``
    suffix surfaces the matchable hints inline (no parenthetical) so a
    plain substring scan of the directive line covers both the slug and
    its triggers.
    """
    return "\n".join(skills_index_entries(skills))


def skills_index_entries(skills: list[ParsedSkill]) -> list[str]:
    """The index lines of :func:`render_skills_index`, one per skill."""
    lines = []
    for s in skills:
        trigger_text = ", ".join(s.triggers)
        if len(trigger_text) > MAX_INDEX_TRIGGER_CHARS:
            trigger_text = trigger_text[:MAX_INDEX_TRIGGER_CHARS].rstrip() + "…"
        trigger_hint = f" — triggers: {trigger_text}" if trigger_text else ""
        update_hint = (
            f" — note: {_UPDATE_HINTS[s.update]}" if s.update in _UPDATE_HINTS else ""
        )
        lines.append(f"- name: {s.name} — {s.description}{trigger_hint}{update_hint}")
    return lines


_UPDATE_HINTS = {
    UPDATE_AVAILABLE: (
        "a newer marketplace version exists; this copy was customized, so it "
        "was left as is"
    ),
    UPDATE_MERGED: "a marketplace update was merged into this customized copy",
    UPDATE_RETIRED: "no longer offered on the marketplace; this copy still works",
}


async def skills_context_block(
    user_id: str | None,
    expert_id: str | None = None,
    *,
    organization_id: str | None = None,
) -> ContextBlock | None:
    """The ``<available_skills>`` block for the first user message, one
    item per skill.  ``None`` when there are no skills to show, so
    sessions with no skill state don't pay the tag overhead.

    ``expert_id`` is the session's persisted expert attribution; the index
    then holds platform defaults plus that expert's own skills. None for a
    team's expert: a skill is kept in one person's files.
    """
    if acting_team_expert() is not None:
        return None
    if user_id:
        organization_id = (
            await skill_learning_db().resolve_skill_registry_scope(
                user_id, expert_id, organization_id
            )
        ).organization_id
    entries = skills_index_entries(
        await list_all_skills(user_id, expert_id, organization_id=organization_id)
    )
    if not entries:
        return None
    return ContextBlock(
        tag=SKILLS_CONTEXT_TAG,
        head=(
            "Skills are reusable procedures loaded with "
            '`run_capability(id="tool:read_skill", input={"name": ...})`. '
            "Match the user's request to a skill's triggers (substring or "
            "close paraphrase) and load the "
            "full body before acting; distill a new one with `tool:store_skill` "
            "after you complete a non-trivial procedure worth reusing."
        ),
        items=tuple(entries),
    )


async def build_skills_context(
    user_id: str | None,
    expert_id: str | None = None,
    *,
    organization_id: str | None = None,
) -> str:
    """The body of :func:`skills_context_block`, ``""`` without one: the
    baseline engine wraps it in the tags itself."""
    block = await skills_context_block(
        user_id, expert_id, organization_id=organization_id
    )
    return block.body if block is not None else ""


# Non-greedy: history holds at most one ``<available_skills>`` block (the
# first-turn injection), but a greedy match across two blocks would swallow
# the user text between them.
_SKILLS_BLOCK_RE = re.compile(r"<available_skills>(.*?)</available_skills>", re.DOTALL)
# One index line per skill: ``- name: <slug> — <description> …``.
_SKILLS_INDEX_LINE_RE = re.compile(r"^- name:\s*(\S+)", re.MULTILINE)

# How many added/removed slugs to name inline before falling back to a
# count — the notice is a nudge to call ``list_skills``, not the index.
_MAX_UPDATE_NAMES = 10


def previously_seen_skill_slugs(contents: Iterable[str]) -> set[str]:
    """Slugs from every ``<available_skills>`` block in *contents*.

    Pure parser over already-persisted session text — what the model saw at
    session start. ``Iterable`` (not ``ChatMessage``) so callers pass plain
    message contents without importing the chat model here.
    """
    seen: set[str] = set()
    for content in contents:
        if not content:
            continue
        for block in _SKILLS_BLOCK_RE.findall(content):
            seen.update(_SKILLS_INDEX_LINE_RE.findall(block))
    return seen


async def build_skills_update_notice(
    user_id: str | None,
    expert_id: str | None = None,
    prior_contents: Iterable[str] = (),
    *,
    session_id: str | None = None,
    organization_id: str | None = None,
) -> str:
    """Per-turn ``<skills_update>`` notice, or ``""`` when nothing drifted.

    Compares the registry now (``list_all_skills``: defaults plus the
    session owner's own skills) against the ``<available_skills>`` index
    baked into the session history at session start. Same set → ``""`` so
    steady-state turns pay nothing. Any add or removal renders a small
    notice naming the delta and pointing at ``list_skills`` — query-only
    context the engines prepend to the current turn's model input without
    persisting, mirroring the builder-context pattern.

    Never raises: a registry lookup failure degrades to ``""`` so a skills
    hiccup can't block the turn.
    """
    if not user_id or acting_team_expert() is not None:
        return ""
    organization_id = (
        await skill_learning_db().resolve_skill_registry_scope(
            user_id, expert_id, organization_id
        )
    ).organization_id
    try:
        current = await list_all_skills(
            user_id, expert_id, require_complete=True, organization_id=organization_id
        )
    except Exception:
        logger.exception("[skills] failed to diff skills for update notice")
        return ""
    current_slugs = {s.name for s in current}
    seen = previously_seen_skill_slugs(prior_contents)
    added = sorted(slug for slug in current_slugs if slug not in seen)
    removed = sorted(slug for slug in seen if slug not in current_slugs)
    # Both wait for the registry read: a cold one can update a marketplace
    # copy, which queues its name and records its new version.
    queued, session_versions = await _side_by_side(
        _consume_updated(user_id, expert_id, organization_id=organization_id),
        _session_skill_versions(
            user_id, expert_id, session_id, organization_id=organization_id
        ),
    )
    updated = [slug for slug in queued if slug in current_slugs and slug not in added]
    if session_id and session_versions is not None:
        heads, previous = session_versions
        try:
            current_versions = {
                h.skill_name: h.current_version_id
                for h in heads
                if h.skill_name in current_slugs
            }
            try:
                previous_versions = json.loads(previous) if previous else {}
            except ValueError:
                previous_versions = {}
            if isinstance(previous_versions, dict):
                updated = sorted(
                    set(updated)
                    | {
                        name
                        for name, version in current_versions.items()
                        if name in seen
                        and name in previous_versions
                        and previous_versions[name] != version
                    }
                )
            await mark_index_revision_seen(session_id, json.dumps(current_versions))
        except Exception:
            logger.warning(
                "[skills] could not check session skill versions", exc_info=True
            )
    if not added and not removed and not updated:
        return ""

    def _names(slugs: list[str]) -> str:
        if len(slugs) > _MAX_UPDATE_NAMES:
            head = ", ".join(slugs[:_MAX_UPDATE_NAMES])
            return f"{head}, and {len(slugs) - _MAX_UPDATE_NAMES} more"
        return ", ".join(slugs)

    lines = [
        "Your available skills changed since this conversation started, "
        "so the <available_skills> index in the first message is stale."
    ]
    if added:
        lines.append(f"New skills: {_names(added)}.")
    if removed:
        lines.append(f"Removed skills: {_names(removed)}.")
    if updated:
        lines.append(
            f"Updated skills: {_names(updated)}. Their bodies changed since you "
            "last read them."
        )
    lines.append(
        "Call `tool:list_skills` to see the current list, then "
        "`tool:read_skill` to load a new or updated skill's body before using it."
    )
    return (
        f"<{SKILLS_UPDATE_TAG}>\n" + "\n".join(lines) + f"\n</{SKILLS_UPDATE_TAG}>\n\n"
    )


async def _session_skill_versions(
    user_id: str,
    expert_id: str | None,
    session_id: str | None,
    *,
    organization_id: str | None = None,
) -> tuple[list[SkillHeadRecord], str | None] | None:
    """The owner's skill heads and the versions this chat last saw, or
    ``None`` without a session or when either can't be read.

    Only after the registry read: heads read while it updates a copy would
    mark the old version seen, and the next turn would repeat the update.
    """
    if not session_id:
        return None
    try:
        return await _side_by_side(
            skill_versions_db().list_heads(
                user_id, owner_key_for(expert_id, organization_id=organization_id)
            ),
            read_seen_index_revision(session_id),
        )
    except Exception:
        logger.warning("[skills] could not check session skill versions", exc_info=True)
        return None


_First = TypeVar("_First")
_Second = TypeVar("_Second")


async def _side_by_side(
    first: Awaitable[_First], second: Awaitable[_Second]
) -> tuple[_First, _Second]:
    """Await both at once and return only once both have ended (a cancelled
    caller cancels both and waits for them too), so neither runs on behind
    the caller. Then the first one's failure is raised, else the second's:
    the error the caller got when they ran one after another."""
    one, two = await asyncio.gather(first, second, return_exceptions=True)
    if isinstance(one, BaseException):
        raise one
    if isinstance(two, BaseException):
        raise two
    return one, two


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


_EXPERT_ID_PARAM = {
    "type": "string",
    "description": "Manage this expert's skills (Otto only).",
    "entity": "expert",
}


class StoreSkillResponse(ToolResponseBase):
    type: ResponseType = ResponseType.SKILL_STORED
    name: str
    description: str
    triggers: list[str] = []
    expert_id: str | None = None


class SkillFileInfo(BaseModel):
    """One file of a skill package, by its workspace path."""

    path: str
    file_id: str
    size_bytes: int = 0
    is_executable: bool = False
    # The workspace hashes every write with the same sha256 the manifest
    # records, so a match means the copy is current without reading the blob.
    checksum: str | None = None


class ReadSkillResponse(ToolResponseBase):
    version: int | None = None
    version_id: str | None = None
    origin: str | None = None
    origin_label: str | None = None

    type: ResponseType = ResponseType.SKILL_LOADED
    name: str
    description: str
    body: str
    triggers: list[str] = []
    sibling_files: list[str] = []
    files: list[SkillFileInfo] = []
    # Where the package was copied; ``None`` for a single-file skill or when
    # the copy failed, in which case ``files`` still names the workspace paths.
    package_dir: str | None = None
    is_default: bool = False
    expert_id: str | None = None


class DeleteSkillResponse(ToolResponseBase):
    type: ResponseType = ResponseType.SKILL_DELETED
    name: str
    expert_id: str | None = None


class ListSkillsResponse(ToolResponseBase):
    type: ResponseType = ResponseType.SKILL_LIST
    skills: list[dict[str, Any]]
    expert_id: str | None = None


class StoreSkillTool(BaseTool):
    """Persist a self-distilled procedure as a reusable skill.

    Call this after completing a non-trivial multi-step task that is
    likely to recur (e.g. a stable integration pattern, a debugging
    recipe).  Skills follow the canonical SKILL.md frontmatter format
    (name, description, optional triggers) plus a markdown body.
    """

    # Updates the skill index, which ``list_skills`` reads back.  Run on its own
    # so a ``list_skills`` call in the same message sees the update.
    writes_files = True

    @property
    def name(self) -> str:
        return "store_skill"

    @property
    def description(self) -> str:
        return (
            "Save a reusable procedure as a skill. Surfaces in "
            "<available_skills> next turn; loads via tool:read_skill."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Slug id (a-z, 0-9, _, -).",
                },
                "description": {
                    "type": "string",
                    "description": f"One-line hook (≤{MAX_DESCRIPTION_CHARS} chars).",
                },
                "body": {
                    "type": "string",
                    "description": (
                        "Markdown body. Sections: Why / Trigger / Steps / Notes. "
                        "Must be non-empty after trim — empty bodies are rejected."
                    ),
                },
                "triggers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional tool/keyword triggers.",
                },
                "expert_id": _EXPERT_ID_PARAM,
            },
            "required": ["name", "description", "body"],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        name: str = "",
        description: str = "",
        body: str = "",
        triggers: list[str] | None = None,
        expert_id: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id
        if not user_id:
            return ErrorResponse(
                message="Authentication required", session_id=session_id
            )
        owner = await resolve_skill_owner(
            user_id, session, expert_id, organization_id=session.organization_id
        )
        if isinstance(owner, str):
            return ErrorResponse(
                message=owner, error="access_denied", session_id=session_id
            )

        try:
            parsed = await store_user_skill(
                user_id,
                name=name,
                description=description,
                body=body,
                triggers=triggers,
                expert_id=owner.expert_id,
                scope=owner.scope,
                organization_id=session.organization_id,
            )
        except (VirusDetectedError, VirusScanError) as exc:
            logger.warning("[skills] virus scan failed for %s: %s", name, exc)
            return ErrorResponse(
                message="Skill content rejected by virus scan",
                error=str(exc),
                session_id=session_id,
            )
        except (ValueError, SkillLimitError, SkillOwnedError, ConflictError) as exc:
            return ErrorResponse(message=str(exc), session_id=session_id)
        except Exception as exc:
            logger.exception("[skills] failed to store skill %s", name)
            return ErrorResponse(
                message=f"Failed to store skill: {exc}",
                error=str(exc),
                session_id=session_id,
            )

        return StoreSkillResponse(
            name=parsed.name,
            description=parsed.description,
            triggers=list(parsed.triggers),
            expert_id=owner.expert_id,
            message=(
                f"Skill '{parsed.name}' stored for "
                f"{_owner_label(owner.expert_id)}. It will appear in "
                "<available_skills> on the next turn."
            ),
            session_id=session_id,
        )


def _owner_label(expert_id: str | None) -> str:
    return "personal Otto" if expert_id is None else f"expert {expert_id}"


class LoadedSkillVersion(BaseModel):
    """Which learned version a ``read_skill`` call handed to the model."""

    version: int | None = None
    version_id: str | None = None
    origin: str | None = None
    origin_label: str | None = None
    files: list[SkillVersionFile] | None = None

    def message(self, name: str) -> str:
        if self.version is None:
            return f"Loaded skill '{name}'."
        return (
            f"Loaded skill '{name}' v{self.version} ({self.origin_label}). "
            "Loading is not a success record; report the real outcome."
        )


async def resolve_loaded_skill_version(
    user_id: str,
    expert_id: str | None,
    name: str,
    text: str,
    *,
    manager: WorkspaceManager | None = None,
    organization_id: str | None = None,
) -> LoadedSkillVersion:
    """Pin the loaded content to its exact version, refusing paused skills.

    Raises :class:`SkillUsePausedError` when the owner stopped this skill
    and propagates registry errors so the caller fails closed. A body whose
    hash differs from the head's ready version (a write that bypassed
    version tracking) is reported unversioned. Unsettled versions are refused.
    """
    resolved = await resolve_current_version(
        user_id, expert_id, name, organization_id=organization_id
    )
    if resolved is None:
        return LoadedSkillVersion()
    head, current = resolved
    if head.use_paused_at is not None:
        raise SkillUsePausedError(name)
    if head.current_version_id is not None and (
        current is None or current.state != "ready"
    ):
        raise SkillWriteLockError("the skill version is not ready to load")
    if current is None or current.content_hash != content_hash(text):
        return LoadedSkillVersion()
    if current.files is not None:
        manager = manager or await _get_user_skill_manager(
            user_id, organization_id=organization_id
        )
        listed = await _list_package_files(manager, skill_folder(expert_id), name)
        if not _matches_version_files(
            listed, current.files, f"{skill_folder(expert_id)}/{name}/"
        ):
            return LoadedSkillVersion()
    return LoadedSkillVersion(
        version=current.version,
        version_id=current.id,
        origin=current.origin,
        origin_label=origin_label(current.origin),
        files=current.files,
    )


async def read_skill_for_load(
    user_id: str,
    expert_id: str | None,
    name: str,
    scope: WorkspaceScope | None,
    *,
    organization_id: str | None = None,
) -> tuple[WorkspaceManager, bytes]:
    from backend.copilot.learning.publish import reconcile_skill_for_read

    manager = await _get_user_skill_manager(
        user_id, scope, organization_id=organization_id
    )
    await reconcile_skill_for_read(
        user_id, expert_id, name, organization_id=organization_id
    )
    return manager, await manager.read_file(_skill_md_path(name, expert_id))


class LoadedSkillPackage(BaseModel):
    """A user skill's package files, as one load copied them into the turn's
    working directory."""

    files: list[SkillFileInfo]
    # Where the copies are; None when the skill has no files or none copied.
    package_dir: str | None
    # What the model is told about the copy, ending with where the files are.
    notes: list[str]


class SkillPackageLoadError(Exception):
    """The package cannot go with this load: ``error`` is the tool's error
    code and ``message`` what the model is told."""

    def __init__(self, error: str, message: str) -> None:
        super().__init__(message)
        self.error = error
        self.message = message


class SharedFilesMissingError(SkillPackageLoadError):
    """Shared files a skill lists that are not in the shared folder."""

    def __init__(self, paths: list[str]) -> None:
        super().__init__(
            "skill_shared_missing",
            "This skill uses shared file(s) that do not exist: "
            f"{', '.join(paths)}. The skill was not loaded. Add the file(s) back "
            "to the shared files, or remove them from the skill's 'shared' list.",
        )
        self.paths = paths


async def materialise_skill_package(
    manager: WorkspaceManager,
    *,
    expert_id: str | None,
    name: str,
    session_id: str,
    version_files: list[SkillVersionFile] | None,
    shared: Sequence[str] = (),
    body: str = "",
) -> LoadedSkillPackage:
    """List a user skill's package, check it against the loaded version and
    copy it into the turn's working directory: what ``read_skill`` and a
    ``/name`` command both hand the model along with the skill's body.

    *shared* are the files the skill points at in its owner's shared folder.
    They are copied beside the package under ``_shared/``, at their current
    content (a version pins the skill's own files, not these), and a skill
    whose reference no longer resolves is refused rather than loaded without
    the file.
    """
    folder = skill_folder(expert_id)
    shared_files = await _resolve_shared_refs(manager, expert_id, shared)
    shared_bytes = sum(f.size_bytes for f in shared_files)
    if shared_bytes > MAX_PACKAGE_BYTES:
        raise SkillPackageLoadError(
            "skill_shared_too_large",
            f"The shared files this skill uses are {shared_bytes} bytes; "
            f"the limit is {MAX_PACKAGE_BYTES}. The skill was not loaded.",
        )
    listed = True
    try:
        package_files = await _list_package_files(manager, folder, name)
    except Exception:
        logger.warning(
            "[skills] failed to list package files for %s", name, exc_info=True
        )
        if version_files is not None:
            raise SkillPackageLoadError(
                "skill_package_unavailable",
                "The skill package is unavailable; retry tool:read_skill.",
            )
        package_files = []
        listed = False

    if version_files is not None and not _matches_version_files(
        package_files, version_files, f"{folder}/{name}/"
    ):
        raise SkillPackageLoadError(
            "skill_changed",
            "The skill package changed while loading; retry tool:read_skill.",
        )

    notes: list[str] = []
    # A listing that failed is not an empty package: treating it as one
    # would prune every file the last activation wrote.
    complete = listed and len(package_files) <= MAX_PACKAGE_FILES
    if listed and not complete:
        package_files = package_files[:MAX_PACKAGE_FILES]
        notes.append(f"Only the first {MAX_PACKAGE_FILES} package files are listed.")
    package_bytes = sum(f.size_bytes for f in package_files) + shared_bytes
    # A skill that lists no shared files is held to what it was stored under,
    # not to this combined cap (its own folder may predate the save-time cap).
    if shared_files and package_bytes > MAX_PACKAGE_BYTES:
        raise SkillPackageLoadError(
            "skill_package_too_large",
            f"This skill and the shared files it uses are {package_bytes} bytes; "
            f"the limit is {MAX_PACKAGE_BYTES}. The skill was not loaded.",
        )

    # Runs even for a skill with no files: a package deleted and re-stored
    # under the same slug leaves its old files in the working directory.
    package_dir, warning = await _sync_skill_package(
        manager,
        package_files,
        folder=folder,
        slug=name,
        session_id=session_id,
        complete=complete,
        version_files=version_files,
        shared=shared_files,
    )
    if warning:
        notes.append(warning)
    if package_dir:
        notes.append(
            f"Package files are at {package_dir}; relative paths in the "
            "body resolve there. Run scripts with bash_exec from that "
            "directory."
        )
        if shared_files:
            notes.append(
                f"Shared files this skill uses are under {package_dir}/"
                f"{SHARED_DIR}/ (one copy, kept up to date for every skill "
                "that uses it)."
            )
    if uses_shared_folder(body):
        notes.extend(
            await _sync_shared_folder(
                manager,
                expert_id,
                session_id,
                body=body,
                skill_bytes=package_bytes - shared_bytes,
            )
        )
    return LoadedSkillPackage(files=package_files, package_dir=package_dir, notes=notes)


async def _sync_shared_folder(
    manager: WorkspaceManager,
    expert_id: str | None,
    session_id: str,
    *,
    body: str,
    skill_bytes: int,
) -> list[str]:
    """Copy the owner's whole shared folder beside the skills' directories,
    where ``../_shared/`` in a body points, and return the notes for the model.

    The whole folder, because shared scripts import and read each other.
    """
    unavailable = SkillPackageLoadError(
        "skill_shared_unavailable",
        "The shared files this skill uses are unavailable; retry tool:read_skill.",
    )
    try:
        files = await _list_shared_folder(manager, expert_id)
    except Exception:
        logger.warning("[skills] failed to list shared files", exc_info=True)
        raise unavailable
    total = skill_bytes + sum(f.size_bytes for f in files)
    if total > MAX_PACKAGE_BYTES:
        raise SkillPackageLoadError(
            "skill_package_too_large",
            f"This skill and the shared files are {total} bytes; the limit is "
            f"{MAX_PACKAGE_BYTES}. The skill was not loaded.",
        )
    directory, warning = await _sync_skill_package(
        manager,
        files[:MAX_SHARED_FILES],
        folder=skill_folder(expert_id),
        slug=SHARED_DIR,
        session_id=session_id,
        complete=len(files) <= MAX_SHARED_FILES,
        version_files=None,
    )
    # With no files the sync only prunes what an earlier load copied.
    if files and (warning or not directory):
        raise unavailable
    notes = [
        (
            f"`../_shared/` in this skill is {directory}/. Use that full path if a "
            "relative one does not resolve."
            if files
            else "This skill uses ../_shared/ and there are no shared files. Tell "
            "the user if the task needs them."
        )
    ]
    prefix = f"{shared_folder(expert_id)}/"
    stored = [f.path[len(prefix) :] for f in files]
    absent = [
        m
        for m in _sibling_mentions(body)
        if not any(p == m or p.startswith(f"{m}/") for p in stored)
    ]
    if absent:
        notes.append(
            "Named by the skill but not in the shared files: "
            f"{', '.join(absent)}. Tell the user if the task needs them."
        )
    return notes


async def _list_shared_folder(
    manager: WorkspaceManager, expert_id: str | None
) -> list[SkillFileInfo]:
    return await _list_package_files(
        manager, skill_folder(expert_id), SHARED_DIR, cap=MAX_SHARED_FILES
    )


class ReadSkillTool(BaseTool):
    """Load a skill by name: its body, its package listing, and a copy of
    that package in the working directory the model's shell runs in."""

    writes_files = True

    @property
    def name(self) -> str:
        return "read_skill"

    @property
    def description(self) -> str:
        return (
            "Read a skill's body + sibling-file list by name, and copy any "
            "package files into the working directory. Call when a task "
            "matches an <available_skills> entry."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Skill name."},
                "expert_id": _EXPERT_ID_PARAM,
            },
            "required": ["name"],
        }

    @property
    def requires_auth(self) -> bool:
        # Default skills are usable anonymously (mirrors the legacy
        # get_agent_building_guide tool which set requires_auth=False).
        return False

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        name: str = "",
        expert_id: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id
        name = name.strip().lower()
        if not name:
            return ErrorResponse(message="name is required", session_id=session_id)

        default = _DEFAULT_SKILLS_BY_NAME.get(name)
        if default is not None:
            try:
                body = _load_default_body(default)
            except OSError as exc:
                logger.exception("[skills] failed to read default skill %s", name)
                return ErrorResponse(
                    message=f"Failed to load default skill: {exc}",
                    session_id=session_id,
                )
            return ReadSkillResponse(
                name=default.name,
                description=default.description,
                body=body,
                triggers=list(default.triggers),
                sibling_files=[],
                is_default=True,
                message=f"Loaded default skill '{name}'.",
                session_id=session_id,
            )

        if not user_id:
            return ErrorResponse(
                message="Authentication required to read user skills",
                session_id=session_id,
            )

        owner = await resolve_skill_owner(
            user_id, session, expert_id, organization_id=session.organization_id
        )
        if isinstance(owner, str):
            return ErrorResponse(
                message=owner, error="access_denied", session_id=session_id
            )

        try:
            manager, raw = await read_skill_for_load(
                user_id,
                owner.expert_id,
                name,
                owner.scope,
                organization_id=session.organization_id,
            )
        except WorkspaceAccessDeniedError:
            return ErrorResponse(
                message=EXPERT_SKILL_SCOPE_DENIED,
                error="access_denied",
                session_id=session_id,
            )
        except FileNotFoundError:
            return ErrorResponse(
                message=(
                    f"Skill '{name}' not found. "
                    "Check <available_skills> for valid names."
                ),
                session_id=session_id,
            )
        except Exception as exc:
            logger.exception("[skills] failed to read user skill %s", name)
            return ErrorResponse(
                message=f"Failed to read skill: {exc}",
                error=str(exc),
                session_id=session_id,
            )

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return ErrorResponse(
                message=(
                    f"Skill '{name}' is malformed (non-UTF-8 contents). "
                    "Re-create it with tool:store_skill."
                ),
                session_id=session_id,
            )
        parsed = parse_skill_markdown(text, fallback_name=name)
        if parsed is None:
            return ErrorResponse(
                message=(
                    f"Skill '{name}' is malformed (missing/invalid "
                    "frontmatter). Re-create it with tool:store_skill."
                ),
                session_id=session_id,
            )

        try:
            loaded = await resolve_loaded_skill_version(
                user_id,
                owner.expert_id,
                name,
                text,
                manager=manager,
                organization_id=session.organization_id,
            )
        except SkillUsePausedError:
            return ErrorResponse(
                message=(
                    f"Skill '{name}' was stopped by its owner and is not "
                    "available. Continue with your normal tools."
                ),
                error="skill_use_paused",
                session_id=session_id,
            )
        except Exception:
            return ErrorResponse(
                message=(
                    f"Skill '{name}' cannot be checked against the skill "
                    "registry right now; continue with your normal tools."
                ),
                error="skill_registry_unavailable",
                session_id=session_id,
            )
        # The package files (references/, scripts/, assets/, ...) go to the
        # model as a listing and as copies in its working directory.
        try:
            package = await materialise_skill_package(
                manager,
                expert_id=owner.expert_id,
                name=name,
                session_id=session_id,
                version_files=loaded.files,
                shared=shared_refs(parsed.extra),
                body=parsed.body,
            )
        except SkillPackageLoadError as exc:
            return ErrorResponse(
                message=exc.message, error=exc.error, session_id=session_id
            )

        await record_skill_loaded(
            user_id,
            owner.expert_id,
            name,
            version_id=loaded.version_id,
            session_id=session_id,
            organization_id=session.organization_id,
        )
        return ReadSkillResponse(
            name=parsed.name,
            description=parsed.description,
            body=parsed.body,
            triggers=list(parsed.triggers),
            sibling_files=[f.path for f in package.files],
            files=package.files,
            package_dir=package.package_dir,
            is_default=False,
            expert_id=owner.expert_id,
            version=loaded.version,
            version_id=loaded.version_id,
            origin=loaded.origin,
            origin_label=loaded.origin_label,
            message=" ".join([loaded.message(name), *package.notes]),
            session_id=session_id,
        )


class DeleteSkillTool(BaseTool):
    """Remove a user-created skill (cannot delete built-in defaults)."""

    # Removes from the skill index, which ``list_skills`` reads back.  Run on its
    # own so a ``list_skills`` call in the same message sees the removal.
    writes_files = True

    @property
    def name(self) -> str:
        return "delete_skill"

    @property
    def description(self) -> str:
        return "Delete a user-created skill (defaults cannot be removed)."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Skill name."},
                "expert_id": _EXPERT_ID_PARAM,
            },
            "required": ["name"],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        name: str = "",
        expert_id: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id
        if not user_id:
            return ErrorResponse(
                message="Authentication required", session_id=session_id
            )
        owner = await resolve_skill_owner(
            user_id, session, expert_id, organization_id=session.organization_id
        )
        if isinstance(owner, str):
            return ErrorResponse(
                message=owner, error="access_denied", session_id=session_id
            )
        try:
            slug = await delete_user_skill(
                user_id,
                name,
                expert_id=owner.expert_id,
                scope=owner.scope,
                organization_id=session.organization_id,
            )
        except WorkspaceAccessDeniedError:
            return ErrorResponse(
                message=EXPERT_SKILL_SCOPE_DENIED,
                error="access_denied",
                session_id=session_id,
            )
        except ValueError as exc:
            return ErrorResponse(message=str(exc), session_id=session_id)
        except BuiltInSkillError as exc:
            return ErrorResponse(message=str(exc), session_id=session_id)
        except SkillNotFoundError as exc:
            return ErrorResponse(message=str(exc), session_id=session_id)
        except (ConflictError, SkillWriteLockError, SkillVersionConflictError) as exc:
            return ErrorResponse(message=str(exc), session_id=session_id)
        except Exception as exc:
            logger.exception("[skills] delete failed for %s", name)
            return ErrorResponse(
                message=f"Failed to delete skill: {exc}", session_id=session_id
            )

        return DeleteSkillResponse(
            name=slug,
            expert_id=owner.expert_id,
            message=f"Skill '{slug}' deleted for {_owner_label(owner.expert_id)}.",
            session_id=session_id,
        )


class ListSkillsTool(BaseTool):
    """Return the current skill index — the same content the model sees
    auto-injected in ``<available_skills>``.  Useful for the model to
    re-check after a ``store_skill`` / ``delete_skill`` call without
    waiting for the next turn's index refresh.
    """

    @property
    def name(self) -> str:
        return "list_skills"

    @property
    def description(self) -> str:
        return "List the skills available here (platform defaults + your own)."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"expert_id": _EXPERT_ID_PARAM},
            "required": [],
        }

    @property
    def requires_auth(self) -> bool:
        return False

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        expert_id: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        owner_id: str | None = None
        owner_scope: WorkspaceScope | None = None
        if user_id:
            owner = await resolve_skill_owner(
                user_id, session, expert_id, organization_id=session.organization_id
            )
            if isinstance(owner, str):
                return ErrorResponse(
                    message=owner, error="access_denied", session_id=session.session_id
                )
            owner_id = owner.expert_id
            owner_scope = owner.scope
        skills = await list_all_skills(
            user_id, owner_id, owner_scope, organization_id=session.organization_id
        )
        payload = [
            {
                "name": s.name,
                "description": s.description,
                "triggers": list(s.triggers),
                "is_default": s.name in _DEFAULT_SKILLS_BY_NAME,
                "origin": budget_origin(s),
            }
            for s in skills
        ]
        return ListSkillsResponse(
            skills=payload,
            expert_id=owner_id,
            message=f"{len(payload)} skill(s) available for {_owner_label(owner_id)}.",
            session_id=session.session_id,
        )


# ---------------------------------------------------------------------------
# Package files — enumerating a skill's folder, and keeping the model's
# working directory in step with it.
# ---------------------------------------------------------------------------


# Rows a listing will scan before giving up. The SKILL.md name filter runs in
# the query but depth cannot, so a page of newest-first rows can be entirely
# nested SKILL.md files and yield no roots at all; the bound is the most a
# compliant folder can hold, every allowed skill carrying a full package.
# Roots one folder can hold: a full budget for every origin.
_MAX_ROOTS_PER_FOLDER = MAX_SKILLS_PER_EXPERT * len(_SKILL_ORIGINS)
_MAX_ROOT_SCAN = _MAX_ROOTS_PER_FOLDER * (MAX_PACKAGE_FILES + 1)


async def _list_skill_roots(
    manager: WorkspaceManager, folder: str
) -> list[tuple[Any, str]]:
    """``(file, slug)`` for every package root directly under *folder*.

    Pages until the roots run out rather than filtering one capped page: a
    package shipping its own example ``SKILL.md`` files would otherwise fill
    the page and hide older skills, which is the defect this listing exists
    to avoid.
    """
    page = _MAX_ROOTS_PER_FOLDER * 4  # over-fetch in case of strays
    roots: list[tuple[Any, str]] = []
    offset = 0
    while offset < _MAX_ROOT_SCAN and len(roots) <= _MAX_ROOTS_PER_FOLDER:
        rows = await manager.list_files(
            path=f"{folder}/",
            limit=page,
            offset=offset,
            include_all_sessions=True,
            name_contains="SKILL.md",
        )
        for row in rows:
            slug = _root_skill_slug(row.path, folder)
            if slug is not None:
                roots.append((row, slug))
        if len(rows) < page:
            break
        offset += page
    return roots


def _root_skill_slug(path: str, folder: str) -> str | None:
    """Folder slug when *path* is a package root, ``<folder>/<slug>/SKILL.md``.

    ``None`` for a SKILL.md nested deeper: a package may ship one as an
    example, and indexing it would invent a skill nobody stored.
    """
    prefix = f"{folder}/"
    suffix = "/SKILL.md"
    if not path.startswith(prefix) or not path.endswith(suffix):
        return None
    slug = path[len(prefix) : -len(suffix)]
    if not slug or "/" in slug or slug.startswith("_"):
        return None
    return slug


async def _list_package_files(
    manager: WorkspaceManager,
    folder: str,
    slug: str,
    *,
    cap: int | None = MAX_PACKAGE_FILES,
) -> list[SkillFileInfo]:
    """Every file in a skill's folder except its own SKILL.md, stopping at
    ``cap`` + 1 so a caller can tell a full package from an oversized one.
    ``cap=None`` drains the folder in one read, which the orphan prune needs:
    a file it cannot see is one it would leave behind.

    Nested paths are kept: a package's ``scripts/`` and ``references/`` are
    what make it more than one file.
    """
    prefix = f"{folder}/{slug}/"
    root = f"{prefix}SKILL.md"
    page = (cap or MAX_PACKAGE_FILES) + 1
    files: list[SkillFileInfo] = []
    offset = 0
    while cap is None or len(files) <= cap:
        rows = await manager.list_files(
            path=prefix, limit=page, offset=offset, include_all_sessions=True
        )
        for row in rows:
            if row.path == root:
                continue
            meta = row.metadata if isinstance(row.metadata, dict) else {}
            files.append(
                SkillFileInfo(
                    path=row.path,
                    file_id=row.id,
                    size_bytes=row.size_bytes or 0,
                    is_executable=bool(meta.get(_META_EXECUTABLE)),
                    checksum=getattr(row, "checksum", None),
                )
            )
            if cap is not None and len(files) > cap:
                break
        if len(rows) < page:
            break
        offset += page
    return files


# A skill's body references its resources by relative path ("run
# scripts/extract.py"), so the files have to exist where the model's shell
# runs before any of that is actionable: the E2B box in production, the
# bubblewrap directory locally.  The manifest records what each file hashed
# to, so re-activating a skill in a later turn copies only what changed.
# Bookkeeping, not part of the package, so it is kept OUT of the directory the
# package is copied into: a skill shipping its own ``.package.json`` would
# otherwise be overwritten by it, and the digest would then match forever.
_MANIFEST_DIR = ".skill-packages"
_MANIFEST_SHA = "sha256"
_MANIFEST_EXEC = "executable"
# A package with no bits to give still gets ``scripts/`` marked, because that
# is where the spec puts its runnables.
_EXECUTABLE_PREFIX = "scripts/"


class _CopiedFile(NamedTuple):
    """One file settled in the working directory. ``target`` is its path there
    when this pass wrote it, and ``None`` when the manifest already matched."""

    relative: str
    digest: str
    executable: bool
    target: str | None


# One E2B ``files.write`` is an HTTP round trip and measured 200 ms, so a
# 60-file package copied serially would cost 12 s of the turn (0.35 s
# concurrent).  Bounded, because each copy also reads a blob.
_COPY_CONCURRENCY = 16


def _matches_version_files(
    files: list[SkillFileInfo], snapshot: list[SkillVersionFile], prefix: str
) -> bool:
    actual = {f.path: (f.checksum, f.is_executable) for f in files}
    expected = {
        prefix
        + f.relative_path: (
            hashlib.sha256(f.content).hexdigest(),
            f.is_executable,
        )
        for f in snapshot
    }
    return actual == expected


async def _sync_skill_package(
    manager: WorkspaceManager,
    files: list[SkillFileInfo],
    *,
    folder: str,
    slug: str,
    session_id: str,
    complete: bool,
    version_files: list[SkillVersionFile] | None = None,
    shared: Sequence[SkillFileInfo] = (),
) -> tuple[str | None, str | None]:
    """Make the turn's working directory match the skill's package.

    *shared* are the owner's shared files the skill uses. They are copied to
    ``_shared/<path>`` in the package directory by the same manifest as the
    package's own files, so one changed file is re-copied and one the skill no
    longer lists is pruned.

    Returns ``(package_dir, warning)``, the directory being ``None`` when the
    skill carries no files.  A skill's body is worth having without its own
    optional files, so a failure copying those is a warning. A shared file
    the skill lists is required: a read or copy failure raises
    :class:`SkillPackageLoadError` instead of loading without it.

    *complete* says whether *files* is the whole package: a truncated listing
    cannot tell a removed file from an unlisted one, so it prunes nothing.
    """
    workdir = workdir_root(session_id)
    # One chat can load skills of several owners, and each owner's ``_shared/``
    # sits beside its skills, so an expert's go under their own directory.
    owner = "" if folder == SKILL_FOLDER else f"-{folder.split('/')[-2]}"
    package_dir = f"{workdir}/skills{owner}/{slug}"
    manifest_path = f"{workdir}/{_MANIFEST_DIR}{owner}/{slug}.json"
    prefix = f"{folder}/{slug}/"
    shared_prefix = f"{folder}/{SHARED_DIR}/"
    frozen = (
        {f.relative_path: f.content for f in version_files}
        if version_files is not None
        else None
    )
    manifest = await _read_package_manifest(manifest_path, session_id)
    limit = asyncio.Semaphore(_COPY_CONCURRENCY)

    # Each file with the path it takes in the package directory. A file of the
    # skill's own under ``_shared/`` (stored before the name was reserved)
    # gives way to the shared file that is taking its place.
    entries: list[tuple[SkillFileInfo, str, bool]] = []
    for info in files:
        relative = info.path[len(prefix) :] if info.path.startswith(prefix) else ""
        if shared and relative.split("/")[0] == SHARED_DIR:
            continue
        entries.append((info, relative, False))
    for info in shared:
        if info.path.startswith(shared_prefix):
            entries.append(
                (info, f"{SHARED_DIR}/{info.path[len(shared_prefix) :]}", True)
            )

    async def copy(
        info: SkillFileInfo, relative: str, from_shared: bool
    ) -> _CopiedFile | None:
        """The file's manifest entry once it is in place, or ``None`` when it
        could not be put there."""
        if not _is_safe_relative(relative):
            logger.warning("[skills] skipping odd package path %s", info.path)
            return None
        executable = (
            info.is_executable
            or relative.startswith(_EXECUTABLE_PREFIX)
            or relative.startswith(f"{SHARED_DIR}/{_EXECUTABLE_PREFIX}")
        )
        settled = {_MANIFEST_SHA: info.checksum, _MANIFEST_EXEC: executable}
        # The row's checksum is recomputed on every write, so it describes the
        # bytes as stored; matching it means the copy on disk is current and the
        # blob does not have to be fetched to find that out.
        if info.checksum and manifest.get(relative) == settled:
            return _CopiedFile(relative, info.checksum, executable, None)
        async with limit:
            try:
                # A version pins the skill's own files; a shared file is always
                # read as it is now.
                content = (
                    frozen[relative]
                    if frozen is not None and not from_shared
                    else await manager.read_file(info.path)
                )
            except Exception:
                logger.warning("[skills] failed to read %s", info.path, exc_info=True)
                return None
            digest = hashlib.sha256(content).hexdigest()
            # The mode is part of what was materialised: a file whose bit flips
            # without its bytes changing still has to be re-chmodded.
            if manifest.get(relative) == {
                _MANIFEST_SHA: digest,
                _MANIFEST_EXEC: executable,
            }:
                return _CopiedFile(relative, digest, executable, None)
            target = await save_to_workdir(
                f"{package_dir}/{relative}", content, session_id
            )
        if isinstance(target, ErrorResponse):
            logger.warning(
                "[skills] failed to materialise %s: %s", info.path, target.message
            )
            return None
        return _CopiedFile(relative, digest, executable, target)

    results = await asyncio.gather(
        *(copy(info, relative, from_shared) for info, relative, from_shared in entries)
    )
    shared_failed = [
        relative
        for (_, relative, from_shared), result in zip(entries, results)
        if from_shared and result is None
    ]
    if shared_failed:
        # Files this pass already rewrote are recorded with no digest: a later
        # load cannot skip them as current, and can still prune them.
        rewritten = {
            c.relative: {_MANIFEST_SHA: "", _MANIFEST_EXEC: c.executable}
            for c in results
            if c is not None and c.target
        }
        if rewritten:
            await _write_package_manifest(
                manifest_path, {**manifest, **rewritten}, session_id
            )
        raise SkillPackageLoadError(
            "skill_shared_unavailable",
            "This skill uses shared file(s) that could not be loaded: "
            f"{', '.join(shared_failed)}. The skill was not loaded.",
        )
    copied = [c for c in results if c]
    written = {
        c.relative: {_MANIFEST_SHA: c.digest, _MANIFEST_EXEC: c.executable}
        for c in copied
    }

    # A later activation trusts this instead of re-doing the work, so it records
    # only what happened — committing a failure would make it permanent.
    settled = dict(written)

    # Only files this pass wrote carry a ``target``; a manifest hit needs no
    # chmod, because its recorded mode already matches.
    unset = await set_executable(
        [c.target for c in copied if c.target and c.executable], True, session_id
    ) + await set_executable(
        [c.target for c in copied if c.target and not c.executable], False, session_id
    )
    for c in copied:
        if c.target in unset:
            settled.pop(c.relative, None)
    # A file the skill no longer has must not stay where bash_exec can run it,
    # and delete_skill followed by store_skill on the same slug is exactly that
    # case.  Prune by what the package HOLDS, not by what was copied: a copy
    # that failed leaves a current file whose earlier copy is still wanted.
    removed: set[str] = set()
    if complete:
        # The root is not a sibling and is never written here, so it can only
        # reach the manifest by a hand edit; excluding it keeps the prune from
        # acting on a name that does not belong to it.
        current = {relative for _, relative, _ in entries} | {"SKILL.md"}
        stale = sorted(set(manifest) - current)
        left = set(
            await remove_from_workdir(
                [f"{package_dir}/{relative}" for relative in stale], session_id
            )
        )
        removed = {r for r in stale if f"{package_dir}/{r}" not in left}

    # THE INVARIANT, and why this statement keeps collecting edits: the manifest
    # may only lose an entry for a file we KNOW is gone — one we removed, or one
    # a listing we know was complete did not contain. Every branch that touches
    # it narrows `removed` or `settled` for its own way of not knowing: a delete
    # that failed, a chmod that did not apply, a listing that was truncated.
    # Narrow further if you must; never widen by taking one side of the diff.
    next_manifest = {
        relative: entry
        for relative, entry in manifest.items()
        if relative not in settled and relative not in removed
    }
    next_manifest.update(settled)
    # A single-file skill must not leave an empty package directory behind, so
    # the manifest is written only when there is, or was, something to track.
    if next_manifest or manifest:
        await _write_package_manifest(manifest_path, next_manifest, session_id)

    if not entries:
        return None, None
    missing = len(entries) - len(written)
    if not written:
        return None, (
            f"Could not copy {missing} package file(s) into the working "
            "directory; read them with read_workspace_file at the workspace "
            "paths listed in files."
        )
    if missing:
        return (
            package_dir,
            f"{missing} of {len(entries)} package file(s) failed to copy.",
        )
    return package_dir, None


def _is_safe_relative(path: str) -> bool:
    """A package path must stay inside the package directory.

    ``normpath`` alone does not settle it: it collapses ``ok/../../out`` to
    ``../out``, but an already-normal ``../escape`` comes back unchanged and
    compares equal. The parent segment is therefore rejected on its own.
    """
    return (
        bool(path)
        and not path.startswith("/")
        and ".." not in path.split("/")
        and posixpath.normpath(path) == path
    )


async def _read_package_manifest(
    manifest_path: str, session_id: str
) -> dict[str, dict[str, Any]]:
    """What the last activation wrote, per path — empty on a first run or any
    unreadable manifest, because a re-copy is cheap and a stale skip is not.

    A bare digest string is the pre-executable-tracking format; reading it as
    non-executable is the safe direction, since the worst it costs is one
    redundant chmod.

    The manifest lives in the model's own working directory, so its keys are
    untrusted input to a later rm: only paths we would have written survive.
    """
    raw = await read_workdir_bytes(manifest_path, session_id)
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
    except ValueError:
        return {}
    if not isinstance(loaded, dict):
        return {}
    entries: dict[str, dict[str, Any]] = {}
    for path, value in loaded.items():
        if not isinstance(path, str) or not _is_safe_relative(path):
            continue
        if isinstance(value, str):
            entries[path] = {_MANIFEST_SHA: value, _MANIFEST_EXEC: False}
        elif isinstance(value, dict) and isinstance(value.get(_MANIFEST_SHA), str):
            entries[path] = {
                _MANIFEST_SHA: value[_MANIFEST_SHA],
                _MANIFEST_EXEC: bool(value.get(_MANIFEST_EXEC)),
            }
    return entries


async def _write_package_manifest(
    manifest_path: str, hashes: dict[str, dict[str, Any]], session_id: str
) -> None:
    result = await save_to_workdir(
        manifest_path, json.dumps(hashes).encode(), session_id
    )
    if isinstance(result, ErrorResponse):
        logger.warning("[skills] failed to write package manifest: %s", result.message)


# ---------------------------------------------------------------------------
# Shared files: one copy in the owner's ``_shared/`` folder that any of the
# owner's skills point at, by listing files with ``shared:`` in frontmatter or
# naming them as ``../_shared/...`` in the body, instead of each carrying (and
# drifting from) a copy of its own.
#
# Scope is the owner, exactly as for skills: personal Otto's files serve Otto's
# skills and an expert's serve that expert's, so no skill can resolve, list or
# change another owner's file. Content is always the latest; a skill reviewed
# against older text is not pinned to it.
# ---------------------------------------------------------------------------


class SharedFileInUseError(Exception):
    """A shared file cannot be deleted while skills still point at it."""

    def __init__(self, path: str, skills: list[str]) -> None:
        super().__init__(
            f"'{path}' is used by {', '.join(skills)}; remove the references to "
            "it from those skills first"
        )
        self.path = path
        self.skills = skills


class StoredSharedFile(BaseModel):
    """A shared file as written: its path under the shared folder (the path a
    skill lists it by) and its size."""

    path: str
    size_bytes: int
    is_executable: bool = False


class SharedFile(StoredSharedFile):
    """A shared file as the library lists it, with the skills that use it."""

    used_by: list[str] = []


async def _resolve_shared_refs(
    manager: WorkspaceManager, expert_id: str | None, refs: Sequence[str]
) -> list[SkillFileInfo]:
    """The stored file for every reference, or a :class:`SkillPackageLoadError`.

    A skill that names a file which is gone is refused outright: running it
    without the file would produce a result that looks right and is not.
    """
    wanted = list(dict.fromkeys(refs))
    if not wanted:
        return []
    prefix = f"{shared_folder(expert_id)}/"
    try:
        listed = await _list_package_files(
            manager, skill_folder(expert_id), SHARED_DIR, cap=MAX_SHARED_FILES
        )
    except Exception:
        logger.warning("[skills] failed to list shared files", exc_info=True)
        raise SkillPackageLoadError(
            "skill_shared_unavailable",
            "The shared files this skill uses are unavailable; retry tool:read_skill.",
        )
    by_path = {f.path[len(prefix) :]: f for f in listed if f.path.startswith(prefix)}
    missing = [ref for ref in wanted if ref not in by_path]
    if missing:
        raise SharedFilesMissingError(missing)
    return [by_path[ref] for ref in wanted]


class SharedUsageUnavailableError(Exception):
    """Which skills use the shared files could not be worked out, so a delete
    cannot tell an unused file from one a skill still needs."""


async def _refs_for_skill_root(
    manager: WorkspaceManager,
    row: Any,
    meta: Mapping[str, Any],
    slug: str,
    *,
    strict: bool = True,
) -> Sequence[str]:
    """Cached ``shared`` metadata, or the SKILL.md frontmatter when it is missing.

    A root stored before shared files existed, or a package sibling renamed
    into SKILL.md, has no ``_META_SHARED``. Loading reads the file, so delete
    must too (one blob each, until the skill is next saved).

    When the read fails, a strict caller gets
    :class:`SharedUsageUnavailableError`: treating the root as unused would let
    a delete remove a file it needs. A root whose text is not a skill lists
    nothing, as loading would fail on it anyway.
    """
    refs = meta.get(_META_SHARED)
    if isinstance(refs, list):
        return [ref for ref in refs if isinstance(ref, str)]
    try:
        raw = await manager.read_file(row.path)
        parsed = parse_skill_markdown(raw.decode("utf-8"), fallback_name=slug)
    except UnicodeDecodeError:
        return ()  # not a skill, and retrying would never change that
    except Exception as exc:
        logger.warning(
            "[skills] failed to read shared refs from %s", row.path, exc_info=True
        )
        if strict:
            raise SharedUsageUnavailableError(
                f"Could not check whether skill '{slug}' uses shared files; try again"
            ) from exc
        return ()
    if parsed is None:
        return ()
    return used_shared(parsed)


async def _shared_usage(
    manager: WorkspaceManager, expert_id: str | None, *, strict: bool = True
) -> dict[str, list[str]]:
    """Shared path to the slugs of the owner's skills that list it.

    *strict* raises :class:`SharedUsageUnavailableError` when a skill's
    references cannot be read; without it that skill counts as using nothing,
    which is fine for showing usage but not for deciding a delete.
    """
    usage: dict[str, list[str]] = {}
    for row, slug in await _list_skill_roots(manager, skill_folder(expert_id)):
        meta = row.metadata if isinstance(row.metadata, dict) else {}
        for ref in await _refs_for_skill_root(manager, row, meta, slug, strict=strict):
            usage.setdefault(ref, []).append(slug)
    return {ref: sorted(set(slugs)) for ref, slugs in usage.items()}


def _skills_using(usage: Mapping[str, list[str]], path: str) -> list[str]:
    """The skills using the file at *path*, by naming it or a folder above it."""
    return sorted(
        {
            slug
            for ref, slugs in usage.items()
            if path == ref or path.startswith(f"{ref}/")
            for slug in slugs
        }
    )


async def _shared_registry(
    user_id: str,
    expert_id: str | None,
    scope: WorkspaceScope | None,
    organization_id: str | None,
) -> tuple[WorkspaceManager, str | None]:
    """The manager and lock organization for an owner's shared files: the ones
    skill saves use, so both see the same files and order against each other."""
    organization_id = (
        await skill_learning_db().resolve_skill_registry_scope(
            user_id, expert_id, organization_id
        )
    ).organization_id
    manager = await _get_user_skill_manager(
        user_id, scope, organization_id=organization_id
    )
    return manager, organization_id


@asynccontextmanager
async def _keeping_lease(lock: AsyncClusterLock) -> AsyncIterator[None]:
    """Renew *lock* for as long as the block runs: a virus scan can outlast
    one lease, and another writer must not get in part way through."""

    async def renew() -> None:
        while True:
            held = await lock.refresh()
            # On Python 3.11 a Redis command can drop the cancel that ends this.
            raise_a_dropped_cancel()
            if not held:
                return
            await asyncio.sleep(_SKILL_WRITE_LOCK_TTL_SECONDS / 3)

    task = asyncio.create_task(renew())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def list_shared_files(
    user_id: str,
    *,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    organization_id: str | None = None,
) -> list[SharedFile]:
    """Every shared file of one owner, with the skills that use each."""
    manager, _ = await _shared_registry(user_id, expert_id, scope, organization_id)
    prefix = f"{shared_folder(expert_id)}/"
    listed = await _list_package_files(
        manager, skill_folder(expert_id), SHARED_DIR, cap=MAX_SHARED_FILES
    )
    # Usage can mean reading skills, so it is skipped with nothing to report on.
    usage = await _shared_usage(manager, expert_id, strict=False) if listed else {}
    files = [
        SharedFile(
            path=f.path[len(prefix) :],
            size_bytes=f.size_bytes,
            is_executable=f.is_executable,
            used_by=_skills_using(usage, f.path[len(prefix) :]),
        )
        for f in listed
        if f.path.startswith(prefix)
    ]
    return sorted(files, key=lambda f: f.path)


async def store_shared_file(
    user_id: str,
    path: str,
    content: bytes,
    *,
    is_executable: bool = False,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    organization_id: str | None = None,
    keep_existing: bool = False,
) -> StoredSharedFile:
    """Create or replace one shared file; every skill that lists it sees the new
    content on its next load.

    Who uses it is not worked out here: that can read every skill, and a batch
    of writes would pay it once per file. :func:`list_shared_files` reports it.

    With *keep_existing* nothing is replaced: a file already there with the same
    content is left alone, and one with other content raises
    :class:`SkillPackageError`.

    Raises :class:`SkillPackageError` for a bad path or a size or count over the
    limits (``over_limit`` for the latter), ``ValueError`` when the content
    carries a secret the skill content checks refuse, and
    :class:`SkillWriteLockError` when the write could not be ordered with other
    changes to the owner's skills. Virus-scan errors propagate.
    """
    error = _package_file_path_error(path)
    if error:
        raise SkillPackageError(error)
    if len(content) > MAX_PACKAGE_FILE_BYTES:
        raise SkillPackageError(
            f"file '{path}' is {len(content)} bytes; the limit is "
            f"{MAX_PACKAGE_FILE_BYTES}",
            over_limit=True,
        )
    try:
        text: str | None = content.decode("utf-8")
    except UnicodeDecodeError:
        text = None  # a binary asset has no text to check
    if text is not None:
        failure = await asyncio.to_thread(check_skill_bundle, {path: text})
        if failure is not None:
            raise ValueError(failure.describe())

    manager, organization_id = await _shared_registry(
        user_id, expert_id, scope, organization_id
    )
    lock = await _acquire_skill_write_lock(
        user_id, expert_id, organization_id=organization_id
    )
    if lock is None:
        raise SkillWriteLockError(
            "could not order the write with other changes to these skills; try again"
        )
    try:
        async with _keeping_lease(lock):
            folder = shared_folder(expert_id)
            existing = await _list_package_files(
                manager, skill_folder(expert_id), SHARED_DIR, cap=None
            )
            full = f"{folder}/{path}"
            replacing = next((f for f in existing if f.path == full), None)
            if replacing is not None and keep_existing:
                if await manager.read_file(full) != content:
                    raise _different_shared_file(path)
                return StoredSharedFile(
                    path=path,
                    size_bytes=replacing.size_bytes,
                    is_executable=replacing.is_executable,
                )
            if replacing is None and len(existing) >= MAX_SHARED_FILES:
                raise SkillPackageError(
                    f"the shared files are full ({MAX_SHARED_FILES} files); delete "
                    "one first",
                    over_limit=True,
                )
            previous: bytes | None = None
            if replacing is not None:
                # The copy is only for rolling an overflow back. A blob that cannot
                # be read must not stop the owner replacing it, which is how a
                # broken shared file gets fixed.
                try:
                    previous = await manager.read_file(full)
                except Exception:
                    logger.warning(
                        "[skills] could not back up %s before replacing it",
                        full,
                        exc_info=True,
                    )
            total = (
                sum(f.size_bytes for f in existing)
                - (replacing.size_bytes if replacing is not None else 0)
                + len(content)
            )
            if total > MAX_PACKAGE_BYTES:
                raise SkillPackageError(
                    f"the shared files would be {total} bytes; the limit is "
                    f"{MAX_PACKAGE_BYTES}",
                    over_limit=True,
                )
            row = await manager.write_file(
                content=content,
                filename=posixpath.basename(path),
                path=full,
                mime_type=None,
                overwrite=not keep_existing,
                metadata={_META_EXECUTABLE: True} if is_executable else None,
            )
            await _rollback_shared_overflow(
                manager,
                expert_id,
                lock,
                full=full,
                created=replacing is None,
                previous=previous,
                previous_meta=(
                    {_META_EXECUTABLE: True}
                    if replacing and replacing.is_executable
                    else None
                ),
                written_checksum=getattr(row, "checksum", None),
            )
    finally:
        await _release_skill_write_lock(lock, user_id)
    return StoredSharedFile(
        path=path,
        size_bytes=getattr(row, "size_bytes", None) or len(content),
        is_executable=is_executable,
    )


async def _rollback_shared_overflow(
    manager: WorkspaceManager,
    expert_id: str | None,
    lock: AsyncClusterLock,
    *,
    full: str,
    created: bool,
    previous: bytes | None,
    previous_meta: dict[str, Any] | None,
    written_checksum: str | None = None,
) -> None:
    """Undo a write that left the shared folder over its count or size cap.

    The lease can still be lost (Redis unreachable) during the virus scan
    inside ``write_file``, so a second upload can pass the same pre-write
    count. Recounting after the write and rolling this file back keeps the
    folder within the limits.

    A replaced file is only ever restored, never deleted: skills point at it.
    When it cannot be restored safely (its old bytes were unreadable, or the
    lease is gone and a later upload could be overwritten) the new write stays.

    When *written_checksum* is given and the file no longer has it, a later
    upload has replaced this write: that upload checks the limits itself, so
    nothing is deleted or restored here.
    """
    listed = await _list_package_files(
        manager, skill_folder(expert_id), SHARED_DIR, cap=None
    )
    total = sum(f.size_bytes for f in listed)
    if len(listed) <= MAX_SHARED_FILES and total <= MAX_PACKAGE_BYTES:
        return
    info = await manager.get_file_info_by_path(full)
    replaced = (
        isinstance(written_checksum, str)
        and info is not None
        and isinstance(getattr(info, "checksum", None), str)
        and info.checksum != written_checksum
    )
    if replaced:
        pass
    elif created:
        # By id, so a later upload's new row is never the one removed.
        if info is not None:
            await manager.delete_file(info.id)
    elif previous is None or not await lock.refresh():
        logger.warning("[skills] kept %s over the shared-file limit", full)
        return
    else:
        await manager.write_file(
            content=previous,
            filename=posixpath.basename(full),
            path=full,
            mime_type=None,
            overwrite=True,
            metadata=previous_meta,
        )
    raise SkillPackageError(
        "the shared files are over their count or size limit; try again",
        over_limit=True,
    )


async def delete_shared_file(
    user_id: str,
    path: str,
    *,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    organization_id: str | None = None,
) -> str:
    """Delete one shared file, unless a skill still lists it.

    Blocked rather than left dangling: a skill pointing at a deleted file
    would refuse to load. Raises :class:`SharedFileInUseError` naming the
    skills, :class:`SkillNotFoundError` for a file that is not there, and
    :class:`SkillWriteLockError` when the delete could not be ordered with
    skill writes (which is what keeps a skill from being saved against the
    file while it goes), and :class:`SharedUsageUnavailableError` when a
    skill's references could not be read, so use cannot be ruled out.
    """
    error = _package_path_error(path)
    if error:
        raise SkillPackageError(error)
    manager, organization_id = await _shared_registry(
        user_id, expert_id, scope, organization_id
    )
    lock = await _acquire_skill_write_lock(
        user_id, expert_id, organization_id=organization_id
    )
    if lock is None:
        raise SkillWriteLockError(
            "could not order the delete with other changes to these skills; try again"
        )
    try:
        # Working out usage can read one blob per skill, so the lease is renewed.
        async with _keeping_lease(lock):
            info = await manager.get_file_info_by_path(
                f"{shared_folder(expert_id)}/{path}"
            )
            if info is None:
                raise SkillNotFoundError(f"Shared file '{path}' not found")
            users = _skills_using(await _shared_usage(manager, expert_id), path)
            if users:
                raise SharedFileInUseError(path, users)
            await manager.delete_file(info.id)
        return path
    finally:
        await _release_skill_write_lock(lock, user_id)
