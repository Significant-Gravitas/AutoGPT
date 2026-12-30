"""JSONL transcript management for stateless multi-turn resume.

The Claude Code CLI persists conversations as JSONL files (one JSON object per
line).  When the SDK's ``Stop`` hook fires the caller reads this file, strips
bloat (compacted history, progress entries, metadata), and uploads the result
to bucket storage.
On the next turn the caller downloads the bytes and writes them to disk before
passing ``--resume`` so the CLI can reconstruct the full conversation.

Storage is handled via ``WorkspaceStorageBackend`` (GCS in prod, local
filesystem for self-hosted) — no DB column needed.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import re
import shutil
import time
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeGuard
from uuid import UUID, uuid4

from backend.data.db_accessors import chat_db
from backend.util import json
from backend.util.clients import get_openai_client
from backend.util.prompt import CompressResult, compress_context
from backend.util.workspace_storage import GCSWorkspaceStorage, get_workspace_storage

from .hidden_rows import visible_to_model
from .host_fs import open_no_follow
from .legacy_first_turn_memory import without_stored_first_turn_memory
from .legacy_session_file import restore_session_file
from .model import ChatMessage
from .sandbox_status_transcript import rewrite_sandbox_status_entry
from .session_hints import SessionHintsError, without_stale_send_hints

logger = logging.getLogger(__name__)

# UUIDs are hex + hyphens; strip everything else to prevent path injection.
_SAFE_ID_RE = re.compile(r"[^0-9a-fA-F-]")

# Entry types that can be safely removed from the transcript without breaking
# the parentUuid conversation tree that ``--resume`` relies on.
# - progress: UI progress ticks, no message content (avg 97KB for agent_progress)
# - file-history-snapshot: undo tracking metadata
# - queue-operation: internal queue bookkeeping
# - summary: session summaries
# - pr-link: PR link metadata
# - api-request-blob: a copy of an API request as sent, written by newer CLIs,
#   so it holds whatever the CLI attached to the prompt; ``--resume`` does not
#   send it again
STRIPPABLE_TYPES = frozenset(
    {
        "progress",
        "file-history-snapshot",
        "queue-operation",
        "summary",
        "pr-link",
        "api-request-blob",
    }
)

# ``attachment`` entries the CLI writes for a file, directory, image, agent or
# MCP resource named in the prompt text: the first attachment, the
# re-attachment after a compaction, and its later reports on such a file.
# Prompts sent with ``verbatim_prompts`` produce none of them, so sessions
# written before that are stored and restored without them.
MENTION_ATTACHMENT_TYPES = frozenset(
    {
        "file",
        "already_read_file",
        "compact_file_reference",
        "pdf_reference",
        "directory",
        "agent_mention",
        "mcp_resource",
        "peer_mention",
        "at_mention_reference",
        "edited_text_file",
        "edited_image_file",
    }
)

# Fields that point at another entry's ``uuid``.
_UUID_REFERENCE_FIELDS = ("parentUuid", "logicalParentUuid", "leafUuid")
# Parts of a compact boundary's ``compactMetadata`` that name entries by uuid.
_PRESERVED_SECTIONS = ("preservedSegment", "preservedMessages")
# Uuid-less rows the CLI treats as last-wins, keyed by type and sessionId.
# Accumulate types (content-replacement, memory-mode, fork-context-ref,
# frame-link, artifact-comment-monitor) and any type not listed here stay.
_LAST_WINS_STATE_TYPES = frozenset(
    {
        "agent-color",
        "agent-name",
        "agent-setting",
        "ai-title",
        "atis-latch",
        "attribution-snapshot",
        "bridge-session",
        "continued-in",
        "cost-state",
        "custom-title",
        "ended-by-model",
        "file-history-delta",
        "file-history-snapshot",
        "isolation-latch",
        "last-prompt",
        "mode",
        "observer-ref",
        "permission-mode",
        "pr-link",
        "queue-operation",
        "relocated",
        "session-owner",
        "summary",
        "tag",
        "worktree-state",
    }
)


TranscriptMode = Literal["sdk", "baseline"]


@dataclass
class TranscriptDownload:
    content: bytes | str
    message_count: int = 0
    # "sdk" = Claude CLI native, "baseline" = TranscriptBuilder
    mode: TranscriptMode = "sdk"


# Storage prefix for the CLI's native session JSONL files (for cross-pod --resume).
# The daily sweep of deleted chats' files (`session_file_sweep.py`) lists it.
CLI_SESSION_STORAGE_PREFIX = "cli-sessions"


# ---------------------------------------------------------------------------
# Progress stripping
# ---------------------------------------------------------------------------


def strip_progress_entries(content: str) -> str:
    """Remove progress/metadata entries from a JSONL transcript.

    Removes entries whose ``type`` is in ``STRIPPABLE_TYPES`` and reparents
    any remaining child entries so the ``parentUuid`` chain stays intact.
    Typically reduces transcript size by ~30%.

    Entries that are not stripped or reparented are kept as their original
    raw JSON line to avoid unnecessary re-serialization that changes
    whitespace or key ordering.
    """
    lines = content.strip().split("\n")

    # Parse entries, keeping the original line alongside the parsed dict.
    parsed: list[tuple[str, dict | None]] = []
    for line in lines:
        parsed.append((line, json.loads(line, fallback=None)))

    # First pass: identify stripped UUIDs and build parent map.
    stripped_uuids: set[str] = set()
    uuid_to_parent: dict[str, str] = {}

    for _line, entry in parsed:
        if not isinstance(entry, dict):
            continue
        uid = entry.get("uuid", "")
        parent = entry.get("parentUuid", "")
        if uid:
            uuid_to_parent[uid] = parent
        if (
            entry.get("type", "") in STRIPPABLE_TYPES
            and uid
            and not entry.get("isCompactSummary")
        ):
            stripped_uuids.add(uid)

    # Second pass: keep non-stripped entries, reparenting where needed.
    # Preserve original line when no reparenting is required.
    reparented: set[str] = set()
    for _line, entry in parsed:
        if not isinstance(entry, dict):
            continue
        parent = entry.get("parentUuid", "")
        original_parent = parent
        # seen_parents is local per-entry (not shared across iterations) so
        # it can only detect cycles within a single ancestry walk, not across
        # entries.  This is intentional: each entry's parent chain is
        # independent, and reusing a global set would incorrectly short-circuit
        # valid re-use of the same UUID as a parent in different subtrees.
        seen_parents: set[str] = set()
        while parent in stripped_uuids and parent not in seen_parents:
            seen_parents.add(parent)
            parent = uuid_to_parent.get(parent, "")
        if parent != original_parent:
            entry["parentUuid"] = parent
            uid = entry.get("uuid", "")
            if uid:
                reparented.add(uid)

    result_lines: list[str] = []
    for line, entry in parsed:
        if not isinstance(entry, dict):
            result_lines.append(line)
            continue
        if entry.get("type", "") in STRIPPABLE_TYPES and not entry.get(
            "isCompactSummary"
        ):
            continue
        uid = entry.get("uuid", "")
        if uid in reparented:
            # Re-serialize only entries whose parentUuid was changed.
            result_lines.append(json.dumps(entry, separators=(",", ":")))
        else:
            result_lines.append(line)

    return "\n".join(result_lines) + "\n"


def strip_stale_thinking_blocks(content: str) -> str:
    """Remove thinking/redacted_thinking blocks from non-last assistant entries.

    The Anthropic API only requires thinking blocks in the **last** assistant
    message to be value-identical to the original response.  Older assistant
    entries carry stale thinking blocks that consume significant tokens
    (often 10-50K each) without providing useful context for ``--resume``.

    Stripping them before upload prevents the CLI from triggering compaction
    every turn just to compress away the stale thinking bloat.
    """
    lines = content.strip().split("\n")
    if not lines:
        return content

    parsed: list[tuple[str, dict | None]] = []
    for line in lines:
        parsed.append((line, json.loads(line, fallback=None)))

    # Reverse scan to find the last assistant message ID and index.
    last_asst_msg_id: str | None = None
    last_asst_idx: int | None = None
    for i in range(len(parsed) - 1, -1, -1):
        _line, entry = parsed[i]
        if not isinstance(entry, dict):
            continue
        msg = entry.get("message", {})
        if msg.get("role") == "assistant":
            last_asst_msg_id = msg.get("id")
            last_asst_idx = i
            break

    if last_asst_idx is None:
        return content

    result_lines: list[str] = []
    stripped_count = 0
    for i, (line, entry) in enumerate(parsed):
        if not isinstance(entry, dict):
            result_lines.append(line)
            continue

        msg = entry.get("message", {})
        # Only strip from assistant entries that are NOT the last turn.
        # Use msg_id matching when available; fall back to index for entries
        # without an id field.
        is_last_turn = (
            last_asst_msg_id is not None and msg.get("id") == last_asst_msg_id
        ) or (last_asst_msg_id is None and i == last_asst_idx)
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), list):
            content_blocks = msg["content"]
            producing_model = msg.get("model") if isinstance(msg, dict) else None
            filtered = [
                b
                for b in content_blocks
                if not _should_strip_thinking_block(
                    b,
                    is_last_turn=is_last_turn,
                    producing_model=producing_model,
                )
            ]
            if len(filtered) < len(content_blocks):
                stripped_count += len(content_blocks) - len(filtered)
                entry = {**entry, "message": {**msg, "content": filtered}}
                result_lines.append(json.dumps(entry, separators=(",", ":")))
                continue

        result_lines.append(line)

    if stripped_count:
        logger.info(
            "[Transcript] Stripped %d stale thinking block(s) from non-last entries",
            stripped_count,
        )

    return "\n".join(result_lines) + "\n"


def strip_for_upload(content: str) -> str:
    """Strip compacted history, progress, mention attachments, stale thinking and
    sandbox replacement notices in a single parse.

    Like ``strip_stale_thinking_blocks(strip_progress_entries(content))``, but
    it also drops ``MENTION_ATTACHMENT_TYPES`` attachments and what the last
    compaction replaced (``_compacted_history``), and parses the JSONL only
    once. The parent, logical-parent and leaf references to a dropped
    entry move to its nearest kept ancestor, and a compact boundary's
    preserved-message references are repaired too, so no kept entry names a
    dropped one and the conversation tree ``--resume`` walks stays intact.

    Raises ``ValueError`` when a non-blank line is not a JSON object: such a
    line could be an entry that must be dropped, so nothing is returned.
    """
    lines = content.strip().split("\n")
    if not lines:
        return content

    parsed: list[tuple[str, dict | None]] = []
    for line in lines:
        entry = json.loads(line, fallback=None)
        if line.strip() and not isinstance(entry, dict):
            raise ValueError("A CLI session line is not a JSON object")
        parsed.append((line, entry))

    # --- Phase 1: drop entries, reconnect what pointed at them ---
    dropped = _compacted_history([entry for _line, entry in parsed])
    stripped_uuids: set[str] = set()
    uuid_to_parent: dict[str, str] = {}

    for i, (_line, entry) in enumerate(parsed):
        if not isinstance(entry, dict):
            continue
        if _is_dropped_entry(entry):
            dropped.add(i)
        uid = entry.get("uuid", "")
        parent = entry.get("parentUuid", "")
        if uid:
            uuid_to_parent[uid] = parent
        if uid and i in dropped:
            stripped_uuids.add(uid)

    reconnected: set[int] = set()
    for i, (_line, entry) in enumerate(parsed):
        if not isinstance(entry, dict) or i in dropped:
            continue
        if reconnect_entry(entry, stripped_uuids, uuid_to_parent):
            reconnected.add(i)

    # --- Phase 2: identify last assistant for thinking-block stripping ---
    last_asst_msg_id: str | None = None
    last_asst_idx: int | None = None
    for i in range(len(parsed) - 1, -1, -1):
        _line, entry = parsed[i]
        if not isinstance(entry, dict):
            continue
        if i in dropped:
            continue
        msg = entry.get("message", {})
        if msg.get("role") == "assistant":
            last_asst_msg_id = msg.get("id")
            last_asst_idx = i
            break

    # --- Phase 3: single output pass ---
    result_lines: list[str] = []
    thinking_stripped = 0
    for i, (line, entry) in enumerate(parsed):
        if not isinstance(entry, dict):
            result_lines.append(line)
            continue

        if i in dropped:
            continue

        # Entries whose references moved need re-serialization
        needs_reserialize = i in reconnected

        # Strip stale thinking blocks from non-last assistant entries.
        # Also strip *signature-less* thinking blocks from the last entry —
        # those come from non-Anthropic providers (e.g. Kimi K2.6 via
        # OpenRouter) and are rejected with ``Invalid `signature` in
        # `thinking` block`` if a subsequent turn is dispatched to an
        # Anthropic model that re-validates them.  Anthropic-emitted
        # thinking blocks always carry a non-empty ``signature`` field, so
        # this filter is a no-op on Sonnet/Opus turns and only kicks in
        # when the prior turn ran on a non-Anthropic vendor.
        if last_asst_idx is not None:
            msg = entry.get("message", {})
            is_last_turn = (
                last_asst_msg_id is not None and msg.get("id") == last_asst_msg_id
            ) or (last_asst_msg_id is None and i == last_asst_idx)
            if msg.get("role") == "assistant" and isinstance(msg.get("content"), list):
                content_blocks = msg["content"]
                producing_model = msg.get("model") if isinstance(msg, dict) else None
                filtered = [
                    b
                    for b in content_blocks
                    if not _should_strip_thinking_block(
                        b,
                        is_last_turn=is_last_turn,
                        producing_model=producing_model,
                    )
                ]
                if len(filtered) < len(content_blocks):
                    thinking_stripped += len(content_blocks) - len(filtered)
                    entry = {**entry, "message": {**msg, "content": filtered}}
                    needs_reserialize = True

        rewritten = rewrite_sandbox_status_entry(entry, line)
        if rewritten is not None:
            entry = rewritten
            needs_reserialize = True

        if needs_reserialize:
            result_lines.append(json.dumps(entry, separators=(",", ":")))
        else:
            result_lines.append(line)

    if thinking_stripped:
        logger.info(
            "[Transcript] Stripped %d stale thinking block(s) from non-last entries",
            thinking_stripped,
        )

    return "\n".join(result_lines) + "\n"


def _compacted_history(entries: list[dict | None]) -> set[int]:
    """Indexes of the entries ``--resume`` no longer uses because the CLI's
    last compaction replaced them with a summary.

    From before the boundary it spares the messages the boundary preserves and
    the latest of each last-wins state row, which have no ``uuid`` (the CLI
    counts a session's cost on from its last ``cost-state``). Rows the CLI
    accumulates, and any other uuid-less type, stay. Empty when the session
    was never compacted, when its references don't fit that picture, or when
    no assistant entry would remain.
    """
    boundary_idx = next(
        (
            i
            for i in range(len(entries) - 1, -1, -1)
            if (entries[i] or {}).get("subtype") == "compact_boundary"
        ),
        None,
    )
    if boundary_idx is None:
        return set()
    active = [entry for entry in entries[boundary_idx:] if entry]
    if not any(
        entry.get("isCompactSummary") and not _is_dropped_entry(entry)
        for entry in active
    ):
        return set()

    parents = {
        entry["uuid"]: entry.get("parentUuid")
        for entry in entries
        if entry and entry.get("uuid")
    }
    links = [entry.get("parentUuid") for entry in entries if entry]
    if not all(link is None or isinstance(link, str) for link in links):
        return set()
    preserved = _preserved_uuids(active[0], parents)
    if preserved is None:
        return set()

    replaced: set[int] = set()
    replaced_uuids: set[str] = set()
    latest_state_rows: dict[tuple[str | None, str | None], int] = {}
    for i, entry in enumerate(entries):
        if not entry or entry.get("uuid"):
            continue
        kind = entry.get("type")
        session = entry.get("sessionId")
        if not _is_state_key(kind) or not _is_state_key(session):
            return set()
        if isinstance(kind, str) and kind in _LAST_WINS_STATE_TYPES:
            latest_state_rows[(kind, session if isinstance(session, str) else None)] = i
    for i, entry in enumerate(entries[:boundary_idx]):
        if not entry:
            continue
        uid = entry.get("uuid")
        if not uid:
            key = (entry.get("type"), entry.get("sessionId"))
            latest = latest_state_rows.get(key)
            if latest is not None and latest != i:
                replaced.add(i)
        elif uid not in preserved:
            replaced.add(i)
            replaced_uuids.add(uid)

    # A later message that hangs off the old history still needs it.
    if any(entry.get("parentUuid") in replaced_uuids for entry in active):
        return set()
    # ``validate_transcript`` needs an assistant entry; a turn stopped right
    # after compaction can leave none among the rows the trim would keep.
    if not any(
        entry and i not in replaced and entry.get("type") == "assistant"
        for i, entry in enumerate(entries)
    ):
        return set()
    return replaced


def _is_state_key(value: object) -> TypeGuard[str | None]:
    """Whether *value* can key a last-wins state row: a string or missing."""
    return value is None or isinstance(value, str)


def _preserved_uuids(boundary: dict, parents: dict[str, str | None]) -> set[str] | None:
    """The messages a compact boundary carries over, or None when one it names
    is missing or its segment's tail does not lead back to its head."""
    metadata = boundary.get("compactMetadata")
    if metadata is None:
        return set()
    if not isinstance(metadata, dict):
        return None
    preserved: set[str] = set()
    for section_key in _PRESERVED_SECTIONS:
        section = metadata.get(section_key)
        if section is None:
            continue
        if not isinstance(section, dict):
            return None
        anchor = section.get("anchorUuid")
        head = section.get("headUuid")
        current = section.get("tailUuid")
        listed = [section.get(field) or [] for field in ("uuids", "allUuids")]
        if not all(isinstance(uuids, list) for uuids in listed):
            return None
        named = [uid for uuids in listed for uid in uuids]
        ends = [uid for uid in (anchor, head, current) if uid is not None]
        if not all(isinstance(uid, str) for uid in named + ends):
            return None
        preserved.update(named)
        if anchor and anchor not in parents:
            return None
        if head is None and current is None:
            continue
        if head is None or current is None:
            return None
        segment: set[str] = set()
        while current != head:
            if current not in parents or current in segment:
                return None
            segment.add(current)
            current = parents[current]
        preserved |= segment | {head}
    return preserved if preserved <= parents.keys() else None


def _is_dropped_entry(entry: dict) -> bool:
    """Whether *entry*'s type alone makes ``strip_for_upload`` leave it out. Of
    the strippable types, only a summary is kept for being a compact summary."""
    entry_type = entry.get("type", "")
    if entry_type in STRIPPABLE_TYPES:
        return not (entry_type == "summary" and entry.get("isCompactSummary"))
    attachment = entry.get("attachment")
    return (
        entry_type == "attachment"
        and isinstance(attachment, dict)
        and attachment.get("type") in MENTION_ATTACHMENT_TYPES
    )


def reconnect_entry(
    entry: dict, stripped_uuids: set[str], uuid_to_parent: dict[str, str]
) -> bool:
    """Point *entry*'s references past dropped entries; True if any moved.

    *uuid_to_parent* maps every entry's ``uuid`` to its ``parentUuid``, the
    dropped entries' included, so a reference can move to the nearest kept
    ancestor.
    """
    moved = False
    for field in _UUID_REFERENCE_FIELDS:
        if _reconnect_field(entry, field, stripped_uuids, uuid_to_parent):
            moved = True
    if _reconnect_compact_metadata(entry, stripped_uuids, uuid_to_parent):
        moved = True
    return moved


def _reconnect_field(
    holder: dict, field: str, stripped_uuids: set[str], uuid_to_parent: dict[str, str]
) -> bool:
    """Move one uuid field to the nearest kept ancestor; True if it moved."""
    target = holder.get(field)
    seen: set[str] = set()
    while isinstance(target, str) and target in stripped_uuids and target not in seen:
        seen.add(target)
        target = uuid_to_parent.get(target, "")
    if target != holder.get(field):
        holder[field] = target
        return True
    return False


def _reconnect_compact_metadata(
    entry: dict, stripped_uuids: set[str], uuid_to_parent: dict[str, str]
) -> bool:
    """Repair a compact boundary's ``compactMetadata`` so no reference in it
    names a dropped entry. The preserved messages are a chain from
    ``headUuid`` to ``tailUuid``: the uuid lists lose the dropped ids, a
    dropped head moves to the first kept member, and the tail and anchors move
    to their nearest kept ancestor. A segment with no kept member is removed."""
    metadata = entry.get("compactMetadata")
    if not isinstance(metadata, dict):
        return False
    moved = False
    for section_key in _PRESERVED_SECTIONS:
        section = metadata.get(section_key)
        if not isinstance(section, dict):
            continue
        for field in ("uuids", "allUuids"):
            values = section.get(field)
            if isinstance(values, list):
                kept = [
                    uid
                    for uid in values
                    if not (isinstance(uid, str) and uid in stripped_uuids)
                ]
                if kept != values:
                    section[field] = kept
                    moved = True
        head = section.get("headUuid")
        if isinstance(head, str) and head in stripped_uuids:
            moved = True
            new_head = _first_kept_member(
                head, section.get("tailUuid"), stripped_uuids, uuid_to_parent
            )
            if new_head is None:
                del metadata[section_key]
                continue
            section["headUuid"] = new_head
        for field in ("anchorUuid", "tailUuid"):
            if _reconnect_field(section, field, stripped_uuids, uuid_to_parent):
                moved = True
    return moved


def _first_kept_member(
    head: str, tail: object, stripped_uuids: set[str], uuid_to_parent: dict[str, str]
) -> str | None:
    """The kept entry nearest *head* on the parent chain from *tail* back to
    *head*, or None when none is kept or the chain does not reach *head*."""
    found: str | None = None
    current = tail
    seen: set[str] = set()
    while isinstance(current, str) and current not in seen:
        seen.add(current)
        if current not in stripped_uuids:
            found = current
        if current == head:
            return found
        current = uuid_to_parent.get(current)
    return None


# ---------------------------------------------------------------------------
# Local file I/O (write temp file for --resume)
# ---------------------------------------------------------------------------


def _sanitize_id(raw_id: str, max_len: int = 36) -> str:
    """Sanitize an ID for safe use in file paths.

    Session/user IDs are expected to be UUIDs (hex + hyphens).  Strip
    everything else and truncate to *max_len* so the result cannot introduce
    path separators or other special characters.
    """
    cleaned = _SAFE_ID_RE.sub("", raw_id or "")[:max_len]
    return cleaned or "unknown"


_SAFE_CWD_PREFIX = os.path.realpath(
    os.environ.get("COPILOT_WORKSPACE_PREFIX") or "/tmp/copilot-"
)


def projects_base() -> str:
    """Return the resolved path to the CLI's projects directory."""
    config_dir = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.expanduser("~/.claude")
    return os.path.realpath(os.path.join(config_dir, "projects"))


_STALE_PROJECT_DIR_SECONDS = 12 * 3600  # 12 hours — matches max session lifetime
_MAX_PROJECT_DIRS_TO_SWEEP = 50  # limit per sweep to avoid long pauses
# The CLI never puts a dot in a project directory's name, so no chat has one
# with this in it.
_CLEARED_MARK = ".cleared-"


def clear_project_dir(encoded_cwd: str, whose: str) -> str | None:
    """Empty a chat's CLI project directory at once, by renaming it.

    Returns the renamed one, for the caller to delete. That takes longer and can
    outlive the turn, but under this name it can't reach what the chat writes
    next. ``None`` if there was none, or it couldn't be renamed. *whose* is for
    the log.
    """
    if not _is_copilot_project(encoded_cwd):
        logger.warning("[Transcript] Refusing to clear non-copilot dir")
        return None
    target = os.path.join(projects_base(), encoded_cwd)
    cleared = f"{target}{_CLEARED_MARK}{uuid4().hex}"
    try:
        os.rename(target, cleared)
    except FileNotFoundError:
        return None
    except OSError:
        logger.warning(
            f"[Transcript] Could not clear CLI project dir {encoded_cwd}",
            exc_info=True,
        )
        return None
    logger.info(f"[Transcript] Cleared CLI project dir {encoded_cwd} {whose}")
    return cleared


def remove_cleared_project_dirs() -> None:
    """Delete what ``clear_project_dir`` renamed and a server that stopped didn't
    get to delete. Nothing uses it any more, whosever it was."""
    for entry in Path(projects_base()).glob(f"*{_CLEARED_MARK}*"):
        if chat_of_project_dir(entry.name.partition(_CLEARED_MARK)[0]):
            shutil.rmtree(entry, ignore_errors=True)


def chat_of_project_dir(name: str) -> str | None:
    """The chat whose CLI project directory has this *name*. ``None`` for any
    other directory, such as one of a backend whose prefix starts like ours."""
    prefix = encoded_workspace_prefix()
    chat_id = name.removeprefix(prefix)
    try:
        is_chats = name.startswith(prefix) and str(UUID(chat_id)) == chat_id
    except ValueError:
        return None
    return chat_id if is_chats else None


def _is_copilot_project(encoded_cwd: str) -> bool:
    return bool(re.fullmatch(r"[a-zA-Z0-9-]+", encoded_cwd)) and encoded_cwd.startswith(
        encoded_workspace_prefix()
    )


def encoded_workspace_prefix() -> str:
    return re.sub(r"[^a-zA-Z0-9]", "-", _SAFE_CWD_PREFIX)


def cleanup_stale_project_dirs(encoded_cwd: str | None = None) -> int:
    """Remove CLI project directories older than ``_STALE_PROJECT_DIR_SECONDS``.

    Each CoPilot SDK turn creates a unique ``~/.claude/projects/<encoded-cwd>/``
    directory.  These are intentionally kept across turns so the model can read
    tool-result files via ``--resume``.  However, after a session ends they
    become stale.  This function sweeps old ones to prevent unbounded disk
    growth.

    When *encoded_cwd* is provided the sweep is scoped to that single
    directory, making the operation safe in multi-tenant environments where
    multiple copilot sessions share the same host.  Without it the function
    falls back to sweeping directories matching the configured workspace prefix,
    which is only safe for single-tenant deployments.

    Returns the number of directories removed.
    """
    _pbase = projects_base()
    if not os.path.isdir(_pbase):
        return 0

    now = time.time()
    removed = 0
    encoded_prefix = encoded_workspace_prefix()

    # Scoped mode: only clean up the one directory for the current session.
    if encoded_cwd:
        if not _is_copilot_project(encoded_cwd):
            logger.warning("[Transcript] Refusing to sweep non-copilot dir")
            return 0
        target = Path(_pbase) / encoded_cwd
        if not target.is_dir():
            return 0
        try:
            # st_mtime is used as a proxy for session activity. Claude CLI writes
            # its JSONL transcript into this directory during each turn, so mtime
            # advances on every turn. A directory whose mtime is older than
            # _STALE_PROJECT_DIR_SECONDS has not had an active turn in that window
            # and is safe to remove (the session cannot --resume after cleanup).
            age = now - target.stat().st_mtime
        except OSError:
            return 0
        if age < _STALE_PROJECT_DIR_SECONDS:
            return 0
        try:
            shutil.rmtree(target, ignore_errors=True)
            removed = 1
        except OSError:
            pass
        if removed:
            logger.info(
                "[Transcript] Swept stale CLI project dir %s (age %ds > %ds)",
                target.name,
                int(age),
                _STALE_PROJECT_DIR_SECONDS,
            )
        return removed

    # Unscoped fallback: sweep all copilot dirs across the projects base.
    # Only safe for single-tenant deployments; callers should prefer the
    # scoped variant by passing encoded_cwd.
    try:
        entries = Path(_pbase).iterdir()
    except OSError as e:
        logger.warning("[Transcript] Failed to list projects dir: %s", e)
        return 0

    for entry in entries:
        if removed >= _MAX_PROJECT_DIRS_TO_SWEEP:
            break
        if not entry.name.startswith(encoded_prefix):
            continue
        if not entry.is_dir():
            continue
        try:
            # See the scoped-mode comment above: st_mtime advances on every turn,
            # so a stale mtime reliably indicates an inactive session.
            age = now - entry.stat().st_mtime
        except OSError:
            continue
        if age < _STALE_PROJECT_DIR_SECONDS:
            continue

        try:
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
        except OSError:
            pass

    if removed:
        logger.info(
            "[Transcript] Swept %d stale CLI project dirs (older than %ds)",
            removed,
            _STALE_PROJECT_DIR_SECONDS,
        )
    return removed


def read_compacted_entries(transcript_path: str) -> list[dict] | None:
    """Read compacted entries from the CLI session file after compaction.

    Parses the JSONL file line-by-line, finds the ``isCompactSummary: true``
    entry, and returns it plus all entries after it.

    The CLI writes the compaction summary BEFORE sending the next message,
    so the file is guaranteed to be flushed by the time we read it.

    Returns a list of parsed dicts, or ``None`` if the file cannot be read
    or no compaction summary is found.
    """
    if not transcript_path:
        return None

    _pbase = projects_base()
    real_path = os.path.realpath(transcript_path)
    if not real_path.startswith(_pbase + os.sep):
        logger.warning(
            "[Transcript] transcript_path outside projects base: %s", transcript_path
        )
        return None

    try:
        content = Path(real_path).read_text()
    except OSError as e:
        logger.warning(
            "[Transcript] Failed to read session file %s: %s", transcript_path, e
        )
        return None

    lines = content.strip().split("\n")
    compact_idx: int | None = None

    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        entry = json.loads(line, fallback=None)
        if not isinstance(entry, dict):
            continue
        if entry.get("isCompactSummary"):
            compact_idx = idx  # don't break — find the LAST summary

    if compact_idx is None:
        logger.debug("[Transcript] No compaction summary found in %s", transcript_path)
        return None

    entries: list[dict] = []
    for line in lines[compact_idx:]:
        if not line.strip():
            continue
        entry = json.loads(line, fallback=None)
        if isinstance(entry, dict):
            entries.append(entry)

    logger.info(
        "[Transcript] Read %d compacted entries from %s (summary at line %d)",
        len(entries),
        transcript_path,
        compact_idx + 1,
    )
    return entries


def write_transcript_to_tempfile(
    transcript_content: str,
    session_id: str,
    cwd: str,
) -> str | None:
    """Write JSONL transcript to a temp file inside *cwd* for ``--resume``.

    The file lives in the session working directory so it is cleaned up
    automatically when the session ends.

    Returns the absolute path to the file, or ``None`` on failure.
    """
    # Validate cwd is under the expected sandbox prefix (CodeQL sanitizer).
    real_cwd = os.path.realpath(cwd)
    if not real_cwd.startswith(_SAFE_CWD_PREFIX):
        logger.warning("[Transcript] cwd outside sandbox: %s", cwd)
        return None

    try:
        safe_id = _sanitize_id(session_id, max_len=8)
        jsonl_path = os.path.realpath(
            os.path.join(real_cwd, f"transcript-{safe_id}.jsonl")
        )
        if not jsonl_path.startswith(real_cwd):
            logger.warning("[Transcript] Path escaped cwd: %s", jsonl_path)
            return None

        with open(
            jsonl_path, "w", opener=functools.partial(open_no_follow, make_parents=True)
        ) as f:
            f.write(transcript_content)

        logger.info("[Transcript] Wrote resume file: %s", jsonl_path)
        return jsonl_path

    except OSError as e:
        logger.warning("[Transcript] Failed to write resume file: %s", e)
        return None


def validate_transcript(content: str | None) -> bool:
    """Check that a transcript has actual conversation messages.

    A valid transcript needs at least one assistant message (not just
    queue-operation / file-history-snapshot metadata).  We do NOT require
    a ``type: "user"`` entry because with ``--resume`` the user's message
    is passed as a CLI query parameter and does not appear in the
    transcript file.
    """
    if not content or not content.strip():
        return False

    lines = content.strip().split("\n")

    has_assistant = False

    for line in lines:
        if not line.strip():
            continue
        entry = json.loads(line, fallback=None)
        if not isinstance(entry, dict):
            return False
        if entry.get("type") == "assistant":
            has_assistant = True

    return has_assistant


# ---------------------------------------------------------------------------
# Bucket storage (GCS / local via WorkspaceStorageBackend)
# ---------------------------------------------------------------------------


def _build_path_from_parts(parts: tuple[str, str, str], backend: object) -> str:
    """Build a full storage path from (workspace_id, file_id, filename) parts."""
    wid, fid, fname = parts
    if isinstance(backend, GCSWorkspaceStorage):
        blob = f"workspaces/{wid}/{fid}/{fname}"
        return f"gcs://{backend.bucket_name}/{blob}"
    return f"local://{wid}/{fid}/{fname}"


# ---------------------------------------------------------------------------
# CLI native session file — cross-pod --resume support
# ---------------------------------------------------------------------------


def cli_session_path(sdk_cwd: str, session_id: str) -> str:
    """Expected path of the CLI's native session JSONL file.

    The CLI resolves the working directory via ``os.path.realpath``, then
    encodes it by replacing every non-alphanumeric character with ``-``,
    placing its session file at::

        {projects_base}/{encoded_cwd}/{session_id}.jsonl

    We must mirror the CLI's realpath + regex encoding exactly.  On macOS
    ``/tmp`` is a symlink to ``/private/tmp``, so a naive ``str.replace("/",
    "-")`` would produce the wrong directory name and the file would never be
    found.
    """
    encoded_cwd = re.sub(r"[^a-zA-Z0-9]", "-", os.path.realpath(sdk_cwd))
    safe_id = _sanitize_id(session_id)
    return os.path.join(projects_base(), encoded_cwd, f"{safe_id}.jsonl")


def cli_session_cost_usd(content: str, session_id: str) -> float:
    """The running cost the CLI restores on ``--resume`` from this session file.

    The CLI resumes from the last ``cost-state`` row whose ``sessionId`` matches,
    so its ``total_cost_usd`` counts on from this figure (0 with no such row).
    """
    entry = cli_session_cost_state(content, session_id)
    return float(entry["totalCostUSD"]) if entry else 0.0


def cli_session_cost_state(content: str, session_id: str) -> dict[str, Any] | None:
    """Return the last matching native CLI cost snapshot, including model usage."""
    for line in reversed(content.splitlines()):
        if "cost-state" not in line:
            continue
        entry = json.loads(line, fallback=None)
        if (
            isinstance(entry, dict)
            and entry.get("type") == "cost-state"
            and entry.get("sessionId") == session_id
            and isinstance(entry.get("totalCostUSD"), (int, float))
        ):
            return entry
    return None


def _cli_session_storage_path_parts(
    user_id: str, session_id: str
) -> tuple[str, str, str]:
    """Return (workspace_id, file_id, filename) for a CLI session file in storage."""
    return (
        CLI_SESSION_STORAGE_PREFIX,
        _sanitize_id(user_id),
        f"{_sanitize_id(session_id)}.jsonl",
    )


def _cli_session_meta_path_parts(user_id: str, session_id: str) -> tuple[str, str, str]:
    """Return (workspace_id, file_id, filename) for the CLI session meta file."""
    return (
        CLI_SESSION_STORAGE_PREFIX,
        _sanitize_id(user_id),
        f"{_sanitize_id(session_id)}.meta.json",
    )


async def upload_transcript(
    user_id: str,
    session_id: str,
    content: bytes,
    message_count: int = 0,
    mode: TranscriptMode = "sdk",
    log_prefix: str = "[Transcript]",
) -> None:
    """Upload CLI session content to GCS with companion meta.json.

    Pure GCS operation — no disk I/O.  The caller is responsible for reading
    the session file from disk before calling this function.

    Also uploads a companion .meta.json with the message_count watermark so
    download_transcript can return it without a separate fetch.

    Called after each turn so the next turn can restore the file on any pod
    (eliminating the pod-affinity requirement for --resume).
    """
    storage = await get_workspace_storage()
    wid, fid, fname = _cli_session_storage_path_parts(user_id, session_id)
    mwid, mfid, mfname = _cli_session_meta_path_parts(user_id, session_id)
    meta = {"message_count": message_count, "mode": mode, "uploaded_at": time.time()}
    meta_encoded = json.dumps(meta).encode("utf-8")

    # Write JSONL first, meta second — sequential so a crash between the two
    # leaves an orphaned JSONL (no meta) rather than an orphaned meta (wrong
    # watermark / mode paired with stale or absent content).
    # On any failure we roll back the other file so the pair is always absent
    # together; download_transcript returns None when either file is missing.
    try:
        await storage.store(
            workspace_id=wid, file_id=fid, filename=fname, content=content
        )
    except Exception as session_err:
        logger.warning(
            "%s Failed to upload CLI session file: %s", log_prefix, session_err
        )
        return

    try:
        await storage.store(
            workspace_id=mwid, file_id=mfid, filename=mfname, content=meta_encoded
        )
    except Exception as meta_err:
        logger.warning("%s Failed to upload CLI session meta: %s", log_prefix, meta_err)
        # Roll back the JSONL so neither file exists — avoids orphaned JSONL being
        # used with wrong mode/watermark defaults on the next restore.
        try:
            session_path = _build_path_from_parts(
                _cli_session_storage_path_parts(user_id, session_id), storage
            )
            await storage.delete(session_path)
        except Exception as rollback_err:
            logger.debug(
                "%s Session rollback failed (harmless — download will return None): %s",
                log_prefix,
                rollback_err,
            )
        return

    logger.info(
        "%s Uploaded CLI session (%dB, msg_count=%d, mode=%s)",
        log_prefix,
        len(content),
        message_count,
        mode,
    )


async def download_transcript(
    user_id: str,
    session_id: str,
    log_prefix: str = "[Transcript]",
    *,
    keep_cached_hints: bool = False,
) -> TranscriptDownload | None:
    """Download CLI session from GCS. Returns content + message_count + mode, or None if not found.

    Pure GCS operation — no disk I/O.  The caller is responsible for writing
    content to disk if --resume is needed.

    Returns a TranscriptDownload with the content as stored, message_count
    watermark, and mode on success, or None if not available (first turn or
    upload failed). Every restore, on either engine, comes through here, and
    a file an older session uploaded is restored without the first-turn
    memory block the old code stored in it (``legacy_session_file.py``): the
    block is taken out of the first user entry, or, when the file holds a
    copy that cannot be taken out, None is returned as if there were no
    file, so the turn rebuilds from the database and its upload replaces it.
    It also drops the memory blocks and skill hints earlier queries were sent
    with, except, with ``keep_cached_hints``, those the prompt cache still
    holds (``session_hints.py``).
    """
    storage = await get_workspace_storage()
    path = _build_path_from_parts(
        _cli_session_storage_path_parts(user_id, session_id), storage
    )
    meta_path = _build_path_from_parts(
        _cli_session_meta_path_parts(user_id, session_id), storage
    )

    content_result, meta_result = await asyncio.gather(
        storage.retrieve(path),
        storage.retrieve(meta_path),
        return_exceptions=True,
    )

    if isinstance(content_result, FileNotFoundError):
        logger.debug("%s No CLI session in storage (first turn or missing)", log_prefix)
        return None
    if isinstance(content_result, BaseException):
        logger.warning(
            "%s Failed to download CLI session: %s", log_prefix, content_result
        )
        return None

    content: bytes = content_result

    # Parse message_count and mode from companion meta — best-effort, defaults.
    message_count = 0
    mode: TranscriptMode = "sdk"
    if isinstance(meta_result, FileNotFoundError):
        pass  # No meta — old upload; default to "sdk"
    elif isinstance(meta_result, BaseException):
        logger.debug("%s Failed to load CLI session meta: %s", log_prefix, meta_result)
    else:
        try:
            meta_str = meta_result.decode("utf-8")
        except UnicodeDecodeError:
            logger.debug("%s CLI session meta is not valid UTF-8, ignoring", log_prefix)
            meta_str = None
        if meta_str is not None:
            meta = json.loads(meta_str, fallback={})
            if isinstance(meta, dict):
                raw_count = meta.get("message_count", 0)
                message_count = (
                    raw_count if isinstance(raw_count, int) and raw_count >= 0 else 0
                )
                raw_mode = meta.get("mode", "sdk")
                mode = raw_mode if raw_mode in ("sdk", "baseline") else "sdk"

    logger.info(
        "%s Downloaded CLI session (%dB, msg_count=%d, mode=%s)",
        log_prefix,
        len(content),
        message_count,
        mode,
    )
    restored = restore_session_file(content)
    if restored.content is None:
        logger.warning(
            "%s Not resuming from the stored CLI session: %s",
            log_prefix,
            restored.reason,
        )
        return None
    if restored.stripped:
        logger.info(
            "%s Removed the first-turn memory block the session stored", log_prefix
        )
    try:
        content = await without_stale_send_hints(
            restored.content, user_id, keep_cached=keep_cached_hints
        )
    except SessionHintsError as exc:
        logger.warning(f"{log_prefix} Not resuming from the stored CLI session: {exc}")
        return None
    return TranscriptDownload(content=content, message_count=message_count, mode=mode)


def next_uncovered_sequence(session_messages: list[ChatMessage]) -> int:
    """Return the watermark to upload alongside this transcript.

    Equals ``max(sequence) + 1`` over non-reasoning rows in the loaded
    window, or ``0`` when there are no eligible rows.  The window always
    contains the most-recent rows (paginated tail-load), so this is correct
    even when the eager-load cap engaged on a long session — the max in the
    window is still the absolute max in DB.

    Reasoning rows are excluded because they live only in the DB for
    frontend replay; they never appear in the JSONL transcript.
    """
    seqs = [
        m.sequence
        for m in session_messages
        if m.role != "reasoning" and m.sequence is not None
    ]
    return max(seqs) + 1 if seqs else 0


def _gap_by_index(
    session_messages: list[ChatMessage], watermark: int
) -> list[ChatMessage]:
    """Index-based gap fallback: ``session_messages`` is treated as the full
    history (list-index == absolute sequence).  Used when no message in the
    candidate set carries a sequence — only test fixtures and the post-DB-
    failure cache state hit this in practice.
    """
    total = len(session_messages)
    if watermark >= total - 1:
        return []
    if session_messages[watermark - 1].role != "assistant":
        return []
    return list(session_messages[watermark : total - 1])


def _gap_by_sequence(
    candidates: list[tuple[int, ChatMessage]],
    watermark: int,
) -> list[ChatMessage]:
    """Sequence-based gap with role-shape sanity check.

    ``watermark`` is the "next uncovered DB sequence" — the value persisted in
    the transcript's ``message_count`` field.  Gap = candidates whose sequence
    is at or above the watermark.

    Returns [] when:
    - No post-watermark candidates (transcript is current).
    - The pre-watermark message immediately before the gap isn't an assistant
      turn (data shift / deletion).
    - The window starts above the watermark and the first gap message is a
      tool row that boundary expansion failed to pair with its owner
      (malformed window — would emit an orphan tool_result).
    """
    gap = [m for seq, m in candidates if seq >= watermark]
    pre_gap = [(seq, m) for seq, m in candidates if seq < watermark]
    if not gap:
        return []

    if pre_gap:
        _, prev = max(pre_gap, key=lambda item: item[0])
        if prev.role != "assistant":
            return []
        return gap

    # Window starts above the watermark — can't see the pre-gap row to verify
    # its role. ``get_chat_messages_paginated`` already does tool-pair boundary
    # expansion so ``gap[0]`` is normally user (fresh turn) or assistant (turn
    # that began before the cap).  Reject only when it's still a tool row
    # (boundary expansion couldn't find the owner) — leaving that in would
    # emit an unmatched tool_result.  The DB-side hole-fill prepends the
    # missing user turn that bridges the transcript and ``gap[0]``.
    if gap[0].role == "tool":
        return []
    window_start = min(seq for seq, _ in candidates if seq >= watermark)
    if window_start > watermark:
        logger.warning(
            "detect_gap: window starts at seq=%d but watermark is %d — "
            "DB-side hole-fill required",
            window_start,
            watermark,
        )
    return gap


def detect_gap(
    download: TranscriptDownload,
    session_messages: list[ChatMessage],
) -> list[ChatMessage]:
    """Return chat-db messages at or after the transcript watermark
    (excluding the current user turn).

    ``download.message_count`` is the *next uncovered DB sequence* — the
    sequence the next message will receive.  The gap is candidates with
    ``sequence >= watermark`` after dropping reasoning rows (those are
    persisted for frontend replay only and never sent to the model).

    Two paths:
    - **Sequence-based** (production): every prior message has a ``sequence``
      (NOT NULL in schema). Filter by ``sequence >= watermark`` with a
      role-shape sanity check at the boundary.
    - **Index fallback**: triggered when no prior message has a sequence —
      only test fixtures and the post-DB-failure cache state. Treats the list
      as the full history and slices by index.

    Hole-fill (sequences in DB but neither in transcript nor window) is
    performed by ``extract_context_messages``, not here — this function stays
    pure / sync.
    """
    if download.message_count == 0:
        return []
    session_messages = [m for m in session_messages if m.role != "reasoning"]
    if len(session_messages) < 2:
        return []

    candidates: list[tuple[int, ChatMessage]] = [
        (m.sequence, m) for m in session_messages[:-1] if m.sequence is not None
    ]
    if not candidates:
        return _gap_by_index(session_messages, download.message_count)
    return _gap_by_sequence(candidates, download.message_count)


def _decode_transcript_content(content: bytes | str) -> str | None:
    """Return decoded transcript content, or ``None`` on UTF-8 errors."""
    if isinstance(content, str):
        return content
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _parse_transcript_to_messages(
    download: TranscriptDownload,
) -> list[ChatMessage] | None:
    """Decode + parse a transcript download into ``ChatMessage`` rows, or
    ``None`` if the download is empty / malformed."""
    if not download.content:
        return None
    content_str = _decode_transcript_content(download.content)
    if content_str is None:
        return None
    raw = _transcript_to_messages(content_str)
    if not raw:
        return None
    return [ChatMessage(role=m["role"], content=m.get("content") or "") for m in raw]


async def fill_hole_between_transcript_and_gap(
    session_id: str,
    watermark: int,
    gap: list[ChatMessage],
) -> list[ChatMessage]:
    """Fetch DB rows in the range ``[watermark, gap[0].sequence)``.

    When the cap engaged and the transcript is stale, the windowed view
    starts above the watermark — sequences in between live in DB but
    neither in transcript nor in the loaded gap.  Returns [] when there is
    no hole or the fetch fails (best-effort — partial context beats crash).
    Reasoning rows in the range are filtered.
    """
    if not gap or gap[0].sequence is None:
        return []
    hole_end = gap[0].sequence
    if watermark >= hole_end:
        return []
    try:
        page = await chat_db().get_chat_messages_paginated(
            session_id,
            limit=hole_end - watermark,
            after_sequence=watermark,
            before_sequence=hole_end,
        )
        if page is None:
            return []
        return [m for m in page.messages if m.role != "reasoning"]
    except Exception as e:
        logger.error(
            "fill_hole_between_transcript_and_gap: fetch failed for "
            "session=%s range=[%d,%d): %s",
            session_id,
            watermark,
            hole_end,
            e,
        )
        return []


async def extract_context_messages(
    download: TranscriptDownload | None,
    session_messages: "list[ChatMessage]",
    *,
    session_id: str | None = None,
) -> "list[ChatMessage]":
    """Return context messages for the current turn: transcript + (hole-fill) + gap.

    Shared primitive used by both SDK (``use_resume=False`` →
    ``<conversation_history>`` injection) and baseline (OpenAI messages array)
    paths.

    Layered structure:
    - **Transcript**: GCS-cached compaction (preserves ``isCompactSummary=True``).
      Tool-use blocks are flattened to text via ``_flatten_assistant_content``.
    - **Hole-fill** (only when cap-engaged + stale-transcript): sequences
      ``[watermark, window_start)`` fetched directly from DB so the LLM never
      sees a mid-conversation hole.  Requires ``session_id``.
    - **Gap**: DB messages from the loaded window with ``sequence >= watermark``,
      preserving structured ``tool_calls``.

    Falls back to full prior messages (``session_messages[:-1]``) when no
    transcript is available.  Excludes ``role="reasoning"`` rows, and rows
    posted for the user only (``hidden_rows``).  The current user turn at
    ``session_messages[-1]`` is excluded — callers append it themselves.
    Database messages are stripped of legacy first-turn memory blocks.
    """
    # Drop reasoning rows — their content lives in transcript paths,
    # not the public turn list.  Queue lifecycle is tracked on the
    # owning ChatSession, not per message, so no per-row filtering
    # for queued/running rows is needed here.
    session_messages = without_stored_first_turn_memory(
        [m for m in session_messages if m.role != "reasoning"]
    )
    prior = session_messages[:-1]

    if download is None:
        return visible_to_model(prior)
    transcript_msgs = _parse_transcript_to_messages(download)
    if transcript_msgs is None:
        return visible_to_model(prior)

    gap = detect_gap(download, session_messages)
    hole: list[ChatMessage] = []
    if session_id and download.message_count > 0:
        hole = await fill_hole_between_transcript_and_gap(
            session_id, download.message_count, gap
        )
    # After the watermark slicing above, which counts hidden rows too.
    return transcript_msgs + visible_to_model(hole + gap)


async def delete_transcript(user_id: str, session_id: str) -> None:
    """Delete CLI session JSONL, then its companion .meta.json, from bucket storage.

    Raises when the JSONL cannot be deleted, and leaves the meta in place: a
    JSONL without its meta reads as an old upload that covers the whole chat
    (``download_transcript``), which a later turn would resume with no gap. A
    meta left without its JSONL is never restored, so failing to delete it is
    only logged.
    """
    storage = await get_workspace_storage()
    cli_path = _build_path_from_parts(
        _cli_session_storage_path_parts(user_id, session_id), storage
    )
    await storage.delete(cli_path)
    logger.info("[Transcript] Deleted CLI session for session %s", session_id[:12])

    try:
        cli_meta_path = _build_path_from_parts(
            _cli_session_meta_path_parts(user_id, session_id), storage
        )
        await storage.delete(cli_meta_path)
        logger.info(
            "[Transcript] Deleted CLI session meta for session %s", session_id[:12]
        )
    except Exception as e:
        # The type only: a storage error's text carries the file's name.
        logger.warning(
            f"[Transcript] Failed to delete CLI session meta: {type(e).__name__}"
        )


# ---------------------------------------------------------------------------
# Transcript compaction — LLM summarization for prompt-too-long recovery
# ---------------------------------------------------------------------------

# JSONL protocol values used in transcript serialization.
STOP_REASON_END_TURN = "end_turn"
STOP_REASON_TOOL_USE = "tool_use"
COMPACT_MSG_ID_PREFIX = "msg_compact_"
ENTRY_TYPE_MESSAGE = "message"


_THINKING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})


def _is_anthropic_model(model: str | None) -> bool:
    """True when *model* is an Anthropic-issued slug.

    Used to decide whether a thinking block's signature is
    cryptographically valid for Anthropic replay.  Non-Anthropic vendors
    routed through OpenRouter's Anthropic-compat shim (Kimi K2.6,
    DeepSeek, GPT-OSS) sometimes emit thinking blocks with a
    placeholder signature — it passes a non-empty string check but
    fails Anthropic's cryptographic validation, producing the opaque
    ``Invalid signature in thinking block`` 400 on the next turn
    whenever the model toggle switches to Sonnet/Opus.
    """
    return isinstance(model, str) and model.startswith("anthropic/")


def _should_strip_thinking_block(
    block: object,
    *,
    is_last_turn: bool,
    producing_model: str | None = None,
) -> bool:
    """Return True when *block* is a thinking block that should be removed
    from a transcript entry before upload.

    Strip only when the block CAN'T be replayed safely.  Never strip a
    valid Anthropic-issued thinking block — it carries real reasoning
    state that preserves context continuity on ``--resume``.

    Strip rules (first match wins):

    1. **Non-Anthropic producer (any position)** — thinking blocks from
       Kimi / DeepSeek / GPT-OSS via OpenRouter's Anthropic-compat shim
       carry either no signature or a placeholder string that passes a
       non-empty check but fails Anthropic's cryptographic validation.
       Strip unconditionally; they also add low-value tokens to the
       replay context.
    2. **Malformed ``thinking`` (any position, Anthropic producer,
       empty signature)** — shouldn't happen in practice, but if the
       signature is missing / empty the block can't be validated.
       Safer to drop than to 400 the next turn.
    3. **Stale non-last entry with unknown producer** — when the
       caller doesn't wire ``producing_model`` through (legacy paths /
       older tests) we can't tell if the block is safe to keep; fall
       back to the old behaviour of dropping non-last thinking blocks
       to avoid replaying an unverifiable block to Anthropic.

    Preserved:

    * Anthropic ``thinking`` with non-empty signature — at any
      position, last OR non-last.  Keeping prior-turn reasoning
      chains helps continuity on multi-round SDK resumes without any
      risk of signature rejection.
    * Anthropic ``redacted_thinking`` — carries an encrypted ``data``
      payload instead of a ``signature``; by design signature-less,
      but Anthropic-issued and safely replayable.
    """
    if not isinstance(block, dict):
        return False
    btype = block.get("type")
    if btype not in _THINKING_BLOCK_TYPES:
        return False
    # Legacy call sites pass producing_model=None — preserve the old
    # "strip-all-non-last-thinking" heuristic for those so we don't
    # regress callers that haven't been updated.
    if producing_model is None:
        if not is_last_turn:
            return True
        if btype != "thinking":
            return False
        signature = block.get("signature")
        return not (isinstance(signature, str) and signature)
    # Non-Anthropic producer — strip at any position.  These blocks
    # CAN'T be cryptographically validated by Anthropic on replay.
    if not _is_anthropic_model(producing_model):
        return True
    # Anthropic producer, redacted_thinking: always preserve — the
    # ``data`` field is the signature analog.
    if btype == "redacted_thinking":
        return False
    # Anthropic producer, ``thinking``: keep iff it has a real
    # (non-empty) signature.  Empty-signature Anthropic thinking
    # shouldn't happen but guard against it anyway.
    signature = block.get("signature")
    return not (isinstance(signature, str) and signature)


def _flatten_assistant_content(blocks: list) -> str:
    """Flatten assistant content blocks into a single plain-text string.

    Structured ``tool_use`` blocks are converted to ``[tool_use: name]``
    placeholders.  ``thinking`` and ``redacted_thinking`` blocks are
    silently dropped — they carry no useful context for compression
    summaries and must not leak into compacted transcripts (the Anthropic
    API requires thinking blocks in the last assistant message to be
    value-identical to the original response; including stale thinking
    text would violate that constraint).

    This is intentional: ``compress_context`` requires plain text for
    token counting and LLM summarization.  The structural loss is
    acceptable because compaction only runs when the original transcript
    was already too large for the model.
    """
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, dict):
            btype = block.get("type", "")
            if btype in _THINKING_BLOCK_TYPES:
                continue
            if btype == "text":
                parts.append(block.get("text", ""))
            elif btype == "tool_use":
                # Drop tool_use entirely — any text representation gets
                # mimicked by the model as plain text instead of actual
                # structured tool calls. The tool results (in the
                # following user/tool_result entry) provide sufficient
                # context about what happened.
                continue
            else:
                continue
        elif isinstance(block, str):
            parts.append(block)
    return "\n".join(parts) if parts else ""


def _flatten_tool_result_content(blocks: list) -> str:
    """Flatten tool_result and other content blocks into plain text.

    Handles nested tool_result structures, text blocks, and raw strings.
    Uses ``json.dumps`` as fallback for dict blocks without a ``text`` key
    or where ``text`` is ``None``.

    Like ``_flatten_assistant_content``, structured blocks (images, nested
    tool results) are reduced to text representations for compression.
    """
    str_parts: list[str] = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "tool_result":
            inner = block.get("content") or ""
            if isinstance(inner, list):
                for sub in inner:
                    if isinstance(sub, dict):
                        sub_type = sub.get("type")
                        if sub_type in ("image", "document"):
                            # Avoid serializing base64 binary data into
                            # the compaction input — use a placeholder.
                            str_parts.append(f"[__{sub_type}__]")
                        elif sub_type == "text" or sub.get("text") is not None:
                            str_parts.append(str(sub.get("text", "")))
                        else:
                            str_parts.append(json.dumps(sub))
                    else:
                        str_parts.append(str(sub))
            else:
                str_parts.append(str(inner))
        elif isinstance(block, dict) and block.get("type") == "text":
            str_parts.append(str(block.get("text", "")))
        elif isinstance(block, dict):
            # Preserve non-text/non-tool_result blocks (e.g. image) as placeholders.
            # Use __prefix__ to distinguish from literal user text.
            btype = block.get("type", "unknown")
            str_parts.append(f"[__{btype}__]")
        elif isinstance(block, str):
            str_parts.append(block)
    return "\n".join(str_parts) if str_parts else ""


def _transcript_to_messages(content: str) -> list[dict]:
    """Convert JSONL transcript entries to plain message dicts for compression.

    Parses each line of the JSONL *content*, skips strippable metadata entries
    (progress, file-history-snapshot, etc.), and extracts the ``role`` and
    flattened ``content`` from the ``message`` field of each remaining entry.

    Structured content blocks (``tool_use``, ``tool_result``, images) are
    flattened to plain text via ``_flatten_assistant_content`` and
    ``_flatten_tool_result_content`` so that ``compress_context`` can
    perform token counting and LLM summarization on uniform strings.

    Returns:
        A list of ``{"role": str, "content": str}`` dicts suitable for
        ``compress_context``.
    """
    messages: list[dict] = []
    for line in content.strip().split("\n"):
        if not line.strip():
            continue
        entry = json.loads(line, fallback=None)
        if not isinstance(entry, dict):
            continue
        if entry.get("type", "") in STRIPPABLE_TYPES and not entry.get(
            "isCompactSummary"
        ):
            continue
        msg = entry.get("message", {})
        role = msg.get("role", "")
        if not role:
            continue
        msg_dict: dict = {"role": role}
        raw_content = msg.get("content")
        if role == "assistant" and isinstance(raw_content, list):
            msg_dict["content"] = _flatten_assistant_content(raw_content)
        elif isinstance(raw_content, list):
            msg_dict["content"] = _flatten_tool_result_content(raw_content)
        else:
            msg_dict["content"] = raw_content or ""
        messages.append(msg_dict)
    return messages


def _messages_to_transcript(messages: list[dict]) -> str:
    """Convert compressed message dicts back to JSONL transcript format.

    Rebuilds a minimal JSONL transcript from the ``{"role", "content"}``
    dicts returned by ``compress_context``.  Each message becomes one JSONL
    line with a fresh ``uuid`` / ``parentUuid`` chain so the CLI's
    ``--resume`` flag can reconstruct a valid conversation tree.

    Assistant messages are wrapped in the full ``message`` envelope
    (``id``, ``model``, ``stop_reason``, structured ``content`` blocks)
    that the CLI expects.  User messages use the simpler ``{role, content}``
    form.

    Returns:
        A newline-terminated JSONL string, or an empty string if *messages*
        is empty.
    """
    lines: list[str] = []
    last_uuid: str = ""  # root entry uses empty string, not null
    for msg in messages:
        role = msg.get("role", "user")
        entry_type = "assistant" if role == "assistant" else "user"
        uid = str(uuid4())
        content = msg.get("content", "")
        if role == "assistant":
            message: dict = {
                "role": "assistant",
                "model": "",
                "id": f"{COMPACT_MSG_ID_PREFIX}{uuid4().hex[:24]}",
                "type": ENTRY_TYPE_MESSAGE,
                "content": [{"type": "text", "text": content}] if content else [],
                "stop_reason": STOP_REASON_END_TURN,
                "stop_sequence": None,
            }
        else:
            message = {"role": role, "content": content}
        entry = {
            "type": entry_type,
            "uuid": uid,
            "parentUuid": last_uuid,
            "message": message,
        }
        lines.append(json.dumps(entry, separators=(",", ":")))
        last_uuid = uid
    return "\n".join(lines) + "\n" if lines else ""


_COMPACTION_TIMEOUT_SECONDS = 60
_TRUNCATION_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class CompactionOverride:
    """Where a turn's own context reduction runs, when the turn is on an
    operator-registered endpoint: that endpoint's client and model, sized to
    its probed window, rather than the deployment's summarising model."""

    client: Any
    model: str
    target_tokens: int


_compaction_override: ContextVar[CompactionOverride | None] = ContextVar(
    "compaction_override", default=None
)


def set_compaction_override(override: CompactionOverride | None) -> None:
    """Set for the rest of the turn's task. Not token-reset on purpose: the
    turn is an async generator, whose steps may run in different contexts."""
    _compaction_override.set(override)


def get_compaction_override() -> CompactionOverride | None:
    return _compaction_override.get()


async def _run_compression(
    messages: list[dict],
    model: str,
    log_prefix: str,
    target_tokens: int | None = None,
) -> CompressResult:
    """Run LLM-based compression with truncation fallback.

    Uses the shared OpenAI client from ``get_openai_client()``.
    If no client is configured or the LLM call fails, falls back to
    truncation-based compression which drops older messages without
    summarization.

    ``target_tokens`` sets a hard token ceiling for the compressed output.
    When ``None``, ``compress_context`` derives the limit from the model's
    context window.  Pass a smaller value on retries to force more aggressive
    compression — the compressor will LLM-summarize, content-truncate,
    middle-out delete, and first/last trim until the result fits.

    A 60-second timeout prevents a hung LLM call from blocking the
    retry path indefinitely.  The truncation fallback also has a
    30-second timeout to guard against slow tokenization on very large
    transcripts.
    """
    override = _compaction_override.get()
    if override is not None:
        # The chat's text stays on its endpoint, and the window is its own.
        client = override.client
        model = override.model
        target_tokens = (
            override.target_tokens
            if target_tokens is None
            else min(target_tokens, override.target_tokens)
        )
    else:
        client = get_openai_client()
    if client is None:
        logger.warning("%s No OpenAI client configured, using truncation", log_prefix)
        return await asyncio.wait_for(
            compress_context(
                messages=messages, model=model, client=None, target_tokens=target_tokens
            ),
            timeout=_TRUNCATION_TIMEOUT_SECONDS,
        )
    try:
        return await asyncio.wait_for(
            compress_context(
                messages=messages,
                model=model,
                client=client,
                target_tokens=target_tokens,
            ),
            timeout=_COMPACTION_TIMEOUT_SECONDS,
        )
    except Exception as e:
        logger.warning("%s LLM compaction failed, using truncation: %s", log_prefix, e)
        return await asyncio.wait_for(
            compress_context(
                messages=messages, model=model, client=None, target_tokens=target_tokens
            ),
            timeout=_TRUNCATION_TIMEOUT_SECONDS,
        )


def _find_last_assistant_entry(
    content: str,
) -> tuple[list[str], list[str]]:
    """Split JSONL lines into (compressible_prefix, preserved_tail).

    The tail starts at the **first** entry of the last assistant turn and
    includes everything after it (typically trailing user messages).  An
    assistant turn can span multiple consecutive JSONL entries sharing the
    same ``message.id`` (e.g., a thinking entry followed by a tool_use
    entry).  All entries of the turn are preserved verbatim.

    The Anthropic API requires that ``thinking`` and ``redacted_thinking``
    blocks in the **last** assistant message remain value-identical to the
    original response (the API validates parsed signature values, not raw
    JSON bytes).  By excluding the entire turn from compression we
    guarantee those blocks are never altered.

    Returns ``(all_lines, [])`` when no assistant entry is found.
    """
    lines = [ln for ln in content.strip().split("\n") if ln.strip()]

    # Parse all lines once to avoid double JSON deserialization.
    # json.loads with fallback=None returns Any; non-dict entries are
    # safely skipped by the isinstance(entry, dict) guards below.
    parsed: list = [json.loads(ln, fallback=None) for ln in lines]

    # Reverse scan: find the message.id and index of the last assistant entry.
    last_asst_msg_id: str | None = None
    last_asst_idx: int | None = None
    for i in range(len(parsed) - 1, -1, -1):
        entry = parsed[i]
        if not isinstance(entry, dict):
            continue
        msg = entry.get("message", {})
        if msg.get("role") == "assistant":
            last_asst_idx = i
            last_asst_msg_id = msg.get("id")
            break

    if last_asst_idx is None:
        return lines, []

    # If the assistant entry has no message.id, fall back to preserving
    # from that single entry onward — safer than compressing everything.
    if last_asst_msg_id is None:
        return lines[:last_asst_idx], lines[last_asst_idx:]

    # Forward scan: find the first entry of this turn (same message.id).
    first_turn_idx: int | None = None
    for i, entry in enumerate(parsed):
        if not isinstance(entry, dict):
            continue
        msg = entry.get("message", {})
        if msg.get("role") == "assistant" and msg.get("id") == last_asst_msg_id:
            first_turn_idx = i
            break

    if first_turn_idx is None:
        return lines, []
    return lines[:first_turn_idx], lines[first_turn_idx:]


async def compact_transcript(
    content: str,
    *,
    model: str,
    log_prefix: str = "[Transcript]",
    target_tokens: int | None = None,
) -> str | None:
    """Compact an oversized JSONL transcript using LLM summarization.

    Converts transcript entries to plain messages, runs ``compress_context``
    (the same compressor used for pre-query history), and rebuilds JSONL.

    The **last assistant entry** (and any entries after it) are preserved
    verbatim — never flattened or compressed.  The Anthropic API requires
    ``thinking`` and ``redacted_thinking`` blocks in the latest assistant
    message to be value-identical to the original response (the API
    validates parsed signature values, not raw JSON bytes); compressing
    them would destroy the cryptographic signatures and cause
    ``invalid_request_error``.

    Structured content in *older* assistant entries (``tool_use`` blocks,
    ``thinking`` blocks, ``tool_result`` nesting, images) is flattened to
    plain text for compression.  This matches the fidelity of the Plan C
    (DB compression) fallback path.

    Returns the compacted JSONL string, or ``None`` on failure.

    See also:
        ``_compress_messages`` in ``service.py`` — compresses ``ChatMessage``
        lists for pre-query DB history.
    """
    prefix_lines, tail_lines = _find_last_assistant_entry(content)

    # Build the JSONL string for the compressible prefix
    prefix_content = "\n".join(prefix_lines) + "\n" if prefix_lines else ""
    messages = _transcript_to_messages(prefix_content) if prefix_content else []

    if len(messages) + len(tail_lines) < 2:
        total = len(messages) + len(tail_lines)
        logger.warning("%s Too few messages to compact (%d)", log_prefix, total)
        return None
    if not messages:
        logger.warning("%s Nothing to compress (only tail entries remain)", log_prefix)
        return None
    try:
        result = await _run_compression(
            messages, model, log_prefix, target_tokens=target_tokens
        )
        if not result.was_compacted:
            logger.warning(
                "%s Compressor reports within budget but SDK rejected — "
                "signalling failure",
                log_prefix,
            )
            return None
        if not result.messages:
            logger.warning("%s Compressor returned empty messages", log_prefix)
            return None
        logger.info(
            "%s Compacted transcript: %d->%d tokens (%d summarized, %d dropped)",
            log_prefix,
            result.original_token_count,
            result.token_count,
            result.messages_summarized,
            result.messages_dropped,
        )
        compressed_part = _messages_to_transcript(result.messages)

        # Re-append the preserved tail (last assistant + trailing entries)
        # with parentUuid patched to chain onto the compressed prefix.
        tail_part = _rechain_tail(compressed_part, tail_lines)
        compacted = compressed_part + tail_part

        if len(compacted) >= len(content):
            # Byte count can increase due to preserved tail entries
            # (thinking blocks, JSON overhead) even when token count
            # decreased.  Log a warning but still return — the API
            # validates tokens not bytes, and the caller falls through
            # to DB fallback if the transcript is still too large.
            logger.warning(
                "%s Compacted transcript (%d bytes) is not smaller than "
                "original (%d bytes) — may still reduce token count",
                log_prefix,
                len(compacted),
                len(content),
            )
        # Authoritative validation — the caller (_reduce_context) also
        # validates, but this is the canonical check that guarantees we
        # never return a malformed transcript from this function.
        if not validate_transcript(compacted):
            logger.warning("%s Compacted transcript failed validation", log_prefix)
            return None
        return compacted
    except Exception as e:
        logger.error(
            "%s Transcript compaction failed: %s", log_prefix, e, exc_info=True
        )
        return None


def _rechain_tail(compressed_prefix: str, tail_lines: list[str]) -> str:
    """Patch tail entries so their parentUuid chain links to the compressed prefix.

    The first tail entry's ``parentUuid`` is set to the ``uuid`` of the
    last entry in the compressed prefix.  Subsequent tail entries are
    rechained to point to their predecessor in the tail — their original
    ``parentUuid`` values may reference entries that were compressed away.
    """
    if not tail_lines:
        return ""
    # Find the last uuid in the compressed prefix
    last_prefix_uuid = ""
    for line in reversed(compressed_prefix.strip().split("\n")):
        if not line.strip():
            continue
        entry = json.loads(line, fallback=None)
        if isinstance(entry, dict) and "uuid" in entry:
            last_prefix_uuid = entry["uuid"]
            break

    result_lines: list[str] = []
    prev_uuid: str | None = None
    for i, line in enumerate(tail_lines):
        entry = json.loads(line, fallback=None)
        if not isinstance(entry, dict):
            # Safety guard: _find_last_assistant_entry already filters empty
            # lines, and well-formed JSONL always parses to dicts.  Non-dict
            # lines are passed through unchanged; prev_uuid is intentionally
            # NOT updated so the next dict entry chains to the last known uuid.
            result_lines.append(line)
            continue
        if i == 0:
            entry["parentUuid"] = last_prefix_uuid
        elif prev_uuid is not None:
            entry["parentUuid"] = prev_uuid
        prev_uuid = entry.get("uuid")
        result_lines.append(json.dumps(entry, separators=(",", ":")))
    return "\n".join(result_lines) + "\n"
