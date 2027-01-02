"""Database operations for chat sessions."""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal, NamedTuple

import sentry_sdk
from prisma import Prisma
from prisma.errors import UniqueViolationError
from prisma.models import ChatMessage as PrismaChatMessage
from prisma.models import ChatSession as PrismaChatSession
from prisma.types import (
    ChatMessageCreateInput,
    ChatMessageCreateWithoutRelationsInput,
    ChatMessageUpdateInput,
    ChatMessageWhereInput,
    ChatSessionCreateInput,
    ChatSessionUpdateInput,
    ChatSessionWhereInput,
    FindManyChatMessageArgsFromChatSession,
)
from pydantic import BaseModel

from backend.data import db
from backend.data.expert_attribution import (
    resolve_attributable_expert,
    resolve_attributable_team_expert,
)
from backend.data.keyed_writes import answering_a_resend, created_once
from backend.data.personal_scope import canonical_personal_scope
from backend.data.tenancy import live_resource_access_barrier, tenancy_for_new_row
from backend.util.exceptions import (
    ExpertNotFoundError,
    NotAuthorizedError,
    NotFoundError,
)
from backend.util.json import SafeJson, dumps, sanitize_string
from backend.util.sql import escape_like

from .duplicate_message_id import is_duplicate_chat_message_id_error
from .limit_report import cut_to_limit
from .model import (
    CHAT_STATUS_IDLE,
    CHAT_STATUS_QUEUED,
    CHAT_STATUS_RUNNING,
    INTERVIEW_STAGES,
    ONBOARDING_INTERVIEW_KIND,
    PENDING_QUESTION_MAX_LENGTH,
    ChatMessage,
    ChatSessionGroup,
    ChatSessionInfo,
    ChatSessionMetadata,
    ChatSessionSaveFields,
    _get_session_lock,
    cache_chat_session,
)
from .model import get_chat_session as get_chat_session_cached
from .model import invalidate_session_cache
from .pending_messages import empty_for_new_chat
from .transports import resolve_default_chat_route

logger = logging.getLogger(__name__)

_BOUNDARY_SCAN_LIMIT = 10


class PaginatedMessages(BaseModel):
    """Result of a paginated message query."""

    messages: list[ChatMessage]
    has_more: bool
    oldest_sequence: int | None
    session: ChatSessionInfo
    # Stored bytes of the rows loaded.
    loaded_bytes: int = 0
    # Which cap ended the page, read before any expansion: an expansion reads on
    # past a spent budget, so it can carry a byte-cut page up to the row cap.
    cut_by: Literal["rows", "bytes"] | None = None


# Cap on messages eagerly loaded with a session. Set above the realistic p99
# of any actual copilot conversation (typical: 10-100 msgs; power user: a few
# hundred; cap engages only on pathological multi-thousand-message sessions).
# Older history beyond the cap relies on the GCS transcript checkpoint via
# ``extract_context_messages`` — if a session somehow exceeds this cap WITHOUT
# a transcript, the cap-hit warning below makes the case observable in logs.
MAX_LOADED_CHAT_MESSAGES = 1000

# Loads are also capped by stored size, above what a model context holds; past
# it older rows are left out exactly as when the row cap engages.
MAX_LOADED_CHAT_MESSAGE_BYTES = 4 * 1024 * 1024


# NOTE: there is intentionally no eager-load ``get_chat_session`` here. Callers
# that need the full session (LLM context, sub-session tools) call
# :func:`get_chat_messages_paginated` directly with
# ``limit=MAX_LOADED_CHAT_MESSAGES`` and assemble :class:`ChatSession` from the
# returned ``session`` (full :class:`ChatSessionInfo` — credentials,
# successful_agent_runs, usage, metadata) plus ``messages``.  Going through the
# paginated path means tool-pair boundary expansion and the visibility
# guarantee already apply, and the cap-hit signal lives in ``has_more``.


async def get_chat_session_expert_ids(
    user_id: str, session_ids: list[str]
) -> dict[str, str | None]:
    """Map each of *user_id*'s sessions in *session_ids* to the expert it is
    scoped to (``None`` for a personal Otto session). Sessions that do
    not belong to the user are left out."""
    if not session_ids:
        return {}
    rows = await PrismaChatSession.prisma().find_many(
        where={"id": {"in": session_ids}, "userId": user_id}
    )
    return {row.id: row.expertId for row in rows}


class ChatSessionSource(BaseModel):
    """Where a chat session came from: its expert (if any), whether the chat
    page would open it, and then its title."""

    expert_id: str | None = None
    opens: bool = False
    title: str | None = None


async def get_chat_session_sources(
    user_id: str,
    session_ids: list[str],
    *,
    organization_id: str,
    team_id: str | None,
    with_team_ids: list[str] | None = None,
) -> dict[str, ChatSessionSource]:
    """Map each session in *session_ids* that *user_id* can see in
    *organization_id* and *team_id* to its expert, and say whether the chat
    page would open it there, with its title only if so. *with_team_ids* adds
    the user's chats in those teams, for files listed across them.

    Visibility is the chat page's own (``_own_org_scope``), so a session left
    out is one that page would not open: deleted, someone else's, or one of
    the user's chats in another organization or team. An archived chat (an
    expert reset archives that expert's chats) keeps its expert but does not
    open: the chat page refuses it."""
    if not session_ids:
        return {}
    where: ChatSessionWhereInput = {"id": {"in": session_ids}, "userId": user_id}
    if with_team_ids and team_id is None:
        where["organizationId"] = organization_id
        where["OR"] = [{"teamId": None}, {"teamId": {"in": with_team_ids}}]
    elif org_scope := _own_org_scope(organization_id, team_id):
        where["AND"] = org_scope
    rows = await PrismaChatSession.prisma().find_many(where=where)
    opening = {row.id for row in rows if row.archivedAt is None}
    return {
        row.id: ChatSessionSource(
            expert_id=row.expertId,
            opens=row.id in opening,
            title=row.title if row.id in opening else None,
        )
        for row in rows
    }


async def get_chat_session_metadata(session_id: str) -> ChatSessionInfo | None:
    """Get chat session metadata (without messages) for ownership validation."""
    session = await PrismaChatSession.prisma().find_unique(
        where={"id": session_id},
    )
    return ChatSessionInfo.from_db(session) if session else None


async def chat_message_has_assistant_reply(
    message_id: str,
    session_id: str,
) -> bool | None:
    """Whether a persisted user message already has an assistant reply after it.

    ``None`` means the message does not exist, ``False`` means no assistant row
    follows it, and ``True`` means an assistant reply was persisted after it in
    the same session.
    """
    messages = PrismaChatMessage.prisma()
    existing = await messages.find_first(
        where={"id": message_id, "sessionId": session_id},
    )
    if existing is None:
        return None
    assistant_reply = await messages.find_first(
        where={
            "sessionId": session_id,
            "role": "assistant",
            "sequence": {"gt": existing.sequence},
        },
    )
    return assistant_reply is not None


async def get_chat_messages_by_ids(
    session_id: str, message_ids: list[str]
) -> list[ChatMessage]:
    if not message_ids:
        return []
    rows = await PrismaChatMessage.prisma().find_many(
        where={"sessionId": session_id, "id": {"in": message_ids}},
        order={"sequence": "asc"},
    )
    return [ChatMessage.from_db(row) for row in rows]


def _own_org_scope(
    organization_id: str | None,
    team_id: str | None = None,
) -> list[ChatSessionWhereInput]:
    """AND-clause scoping a user's own sessions to the active context."""
    if organization_id is None:
        return []
    return [{"organizationId": organization_id}, {"teamId": team_id}]


async def iter_chat_message_pages(
    session_id: str, *, role: str | None = None, tx: Prisma | None = None
) -> AsyncIterator[list[PrismaChatMessage]]:
    """Every message of a session (of *role*, when given), newest first, in
    pages that each fit ``MAX_LOADED_CHAT_MESSAGE_BYTES``."""
    sequence_filter: dict[str, Any] = {}
    while True:
        fit = await _newest_rows_within(
            session_id,
            MAX_LOADED_CHAT_MESSAGES,
            sequence_filter,
            MAX_LOADED_CHAT_MESSAGE_BYTES,
            role,
            tx=tx,
        )
        where: ChatMessageWhereInput = {"sessionId": session_id}
        if role is not None:
            where["role"] = role
        if sequence_filter:
            where["sequence"] = sequence_filter
        rows = await PrismaChatMessage.prisma(tx).find_many(
            where=where, order={"sequence": "desc"}, take=fit.rows
        )
        if rows:
            yield rows
        if not rows or (not fit.cut and len(rows) < fit.rows):
            return
        sequence_filter = {"lt": rows[-1].sequence}


async def get_chat_messages_paginated(
    session_id: str,
    limit: int = 50,
    before_sequence: int | None = None,
    user_id: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    *,
    after_sequence: int | None = None,
    message_sequences: list[int] | None = None,
) -> PaginatedMessages | None:
    """Get a window of messages for a session in ascending sequence order.

    Verifies session existence (and ownership when ``user_id`` is provided)
    in parallel with the message query.  Returns ``None`` when the session
    is not found or does not belong to the user.

    Three access patterns share this function:

    - **Cursor pagination (UI scroll-back)**: pass ``before_sequence`` to fetch
      ``limit`` messages older than the cursor.  Tool-pair boundary expansion
      and visibility expansion fire so the rendered chat is never malformed.
    - **Tail load (LLM-context eager-load)**: pass neither bound to fetch the
      most-recent ``limit`` messages.  Same boundary/visibility fixes apply.
    - **Range fetch (hole-fill)**: pass both ``after_sequence`` and
      ``before_sequence`` to fetch the inclusive-exclusive range
      ``[after_sequence, before_sequence)``.  Boundary/visibility expansion is
      skipped — the caller asked for an exact range, not a "best-effort window".

    ``has_more`` is ``True`` iff the underlying query found more rows than
    ``limit`` (i.e. the cap engaged); irrelevant for range fetches but
    harmlessly populated.

    Every pattern is also capped at ``MAX_LOADED_CHAT_MESSAGE_BYTES`` of stored
    messages: only the newest rows that fit are fetched, so the byte cap
    engaging looks to callers exactly like the row cap engaging.  The two
    expansions are the exception: each reads on past a spent budget to reach its
    stopping row, so an expanded page can exceed that cap.

    ``message_sequences`` selects exact message numbers within any bounds;
    tool-pair and visibility expansion are disabled for this selection.
    """
    session_where: ChatSessionWhereInput = {"id": session_id}
    if user_id is not None:
        session_where["userId"] = user_id
    if org_scope := _own_org_scope(organization_id, team_id):
        session_where["AND"] = org_scope
    # Sized only once the session is the caller's.
    if (user_id is not None or org_scope) and not (
        await PrismaChatSession.prisma().find_first(where=session_where)
    ):
        return None

    msg_filter: dict = {}
    if before_sequence is not None:
        msg_filter["lt"] = before_sequence
    if after_sequence is not None:
        msg_filter["gte"] = after_sequence
    if message_sequences is not None:
        msg_filter["in"] = message_sequences

    fit = await _newest_rows_within(
        session_id, limit + 1, msg_filter, MAX_LOADED_CHAT_MESSAGE_BYTES, keep=limit
    )
    budget_left = MAX_LOADED_CHAT_MESSAGE_BYTES - fit.size

    msg_include: FindManyChatMessageArgsFromChatSession = {
        "order_by": {"sequence": "desc"},
        "take": fit.rows,
    }
    if msg_filter:
        msg_include["where"] = {"sequence": msg_filter}

    session = await PrismaChatSession.prisma().find_first(
        where=session_where,
        include={"Messages": msg_include},
    )
    if session is None:
        return None

    session_info = ChatSessionInfo.from_db(session)
    results = list(session.Messages) if session.Messages else []
    has_more = fit.cut or len(results) > limit
    cut_by = "bytes" if fit.cut else "rows" if len(results) > limit else None
    results = results[:limit]
    # Reverse DESC → ASC so callers see oldest-first.
    results.reverse()

    # Range fetches (after_sequence set) ask for an exact window — never expand
    # outside it. Cursor / tail loads get the boundary + visibility fixes so
    # the UI render and LLM-context build are well-formed.
    is_range_fetch = after_sequence is not None or message_sequences is not None
    if not is_range_fetch:
        if results and results[0].role == "tool":
            results, has_more, budget_left = await _expand_tool_boundary(
                session_id, results, has_more, user_id, budget_left
            )
        if results and not any(m.role in ("user", "assistant") for m in results):
            results, has_more, budget_left = await _expand_for_visibility(
                session_id, results, has_more, user_id, budget_left
            )

    messages = [ChatMessage.from_db(m) for m in results]
    return PaginatedMessages(
        messages=messages,
        has_more=has_more,
        oldest_sequence=messages[0].sequence if messages else None,
        session=session_info,
        loaded_bytes=MAX_LOADED_CHAT_MESSAGE_BYTES - budget_left,
        cut_by=cut_by,
    )


async def _expand_tool_boundary(
    session_id: str,
    results: list[Any],
    has_more: bool,
    user_id: str | None,
    budget: int,
) -> tuple[list[Any], bool, int]:
    """Expand backward from the oldest message to include the owning assistant
    message when the page starts mid-tool-group; returns what is left of
    *budget* stored bytes."""
    boundary_msgs, budget = await _scan_back(
        session_id,
        results[0].sequence,
        user_id,
        _BOUNDARY_SCAN_LIMIT,
        budget,
        lambda msg: msg.role != "tool",
    )
    if not boundary_msgs or boundary_msgs[-1].role == "tool":
        logger.warning(
            "Boundary expansion did not find owning assistant message "
            "for session=%s before sequence=%s (%d msgs scanned)",
            session_id,
            results[0].sequence,
            len(boundary_msgs),
        )
    if boundary_msgs:
        boundary_msgs.reverse()
        results = boundary_msgs + results
        has_more = results[0].sequence > 0
    return results, has_more, budget


_VISIBILITY_EXPAND_LIMIT = 200


async def _expand_for_visibility(
    session_id: str,
    results: list[Any],
    has_more: bool,
    user_id: str | None,
    budget: int,
) -> tuple[list[Any], bool, int]:
    """Expand backward until the page contains at least one user or assistant
    message, so the chat is never blank; returns what is left of *budget*
    stored bytes."""
    prepend, budget = await _scan_back(
        session_id,
        results[0].sequence,
        user_id,
        _VISIBILITY_EXPAND_LIMIT,
        budget,
        lambda msg: msg.role in ("user", "assistant"),
    )
    if not prepend:
        return results, has_more, budget
    if prepend[-1].role not in ("user", "assistant"):
        logger.warning(
            "Visibility expansion did not find any user/assistant message "
            "for session=%s before sequence=%s (%d msgs scanned)",
            session_id,
            results[0].sequence,
            len(prepend),
        )
    prepend.reverse()
    results = prepend + results
    has_more = results[0].sequence > 0
    return results, has_more, budget


async def _scan_back(
    session_id: str,
    before_sequence: int,
    user_id: str | None,
    limit: int,
    budget: int,
    stop: Callable[[Any], bool],
) -> tuple[list[Any], int]:
    """Rows older than *before_sequence*, newest first, up to and including the
    first one *stop* accepts, at most *limit* of them; returns what is left of
    *budget* stored bytes.

    Fetched a budget's worth at a time, and on past an exhausted budget: a page
    that stops mid-tool-group, or that renders no message at all, is malformed
    whatever it cost, so reaching *stop* outranks the byte cap the way the
    one-row floor in :func:`_newest_rows_within` already does.  A batch *stop*
    ends part-way is charged for its kept rows alone.
    """
    where: ChatMessageWhereInput = {"sessionId": session_id}
    if user_id is not None:
        where["Session"] = {"is": {"userId": user_id}}
    scanned: list[Any] = []
    oldest = before_sequence
    while len(scanned) < limit:
        fit = await _newest_rows_within(
            session_id, limit - len(scanned), {"lt": oldest}, budget
        )
        rows = await PrismaChatMessage.prisma().find_many(
            where={**where, "sequence": {"lt": oldest}},
            order={"sequence": "desc"},
            take=fit.rows,
        )
        if not rows:
            return scanned, budget
        hit = next((i for i, row in enumerate(rows, 1) if stop(row)), 0)
        kept = hit or len(rows)
        scanned += rows[:kept]
        if kept == len(rows):
            budget -= fit.size
        else:
            # One more sizing over the same window, bounded to the rows kept:
            # the batch's own total would charge the page for rows left behind.
            prefix = await _newest_rows_within(
                session_id, len(rows), {"lt": oldest}, budget, keep=kept
            )
            budget -= prefix.size
        if hit:
            return scanned, budget
        oldest = rows[-1].sequence
    return scanned, budget


async def _newest_rows_within(
    session_id: str,
    limit: int,
    sequence_filter: dict[str, Any],
    budget: int,
    role: str | None = None,
    keep: int | None = None,
    tx: Prisma | None = None,
) -> "_Fit":
    """How many of the newest *limit* rows in the window fit in *budget*
    stored bytes, and what the *keep* the caller returns of them weigh.

    Sizes are summed in SQL, newest first, so an oversized window is never
    fetched. Never below one row, so a page always makes progress, and a
    window with no stored rows keeps *limit*. *keep* defaults to *limit*; a
    caller that probes one row past its page passes the page's own length, so
    the bytes it is charged leave out the row it drops.
    """
    conditions = ['"sessionId" = $1']
    params: list[Any] = [session_id]
    for key, condition in (
        ("lt", '"sequence" < ${}::int'),
        ("gte", '"sequence" >= ${}::int'),
        ("in", '"sequence" = ANY(${}::int[])'),
    ):
        if key in sequence_filter:
            params.append(sequence_filter[key])
            conditions.append(condition.format(len(params)))
    if role is not None:
        params.append(role)
        conditions.append(f'"role" = ${len(params)}')
    params += [limit, budget, limit if keep is None else keep]
    fits = f'"running" <= ${len(params) - 1}::bigint'
    kept = f'"rn" <= ${len(params)}::int'
    rows = await db.query_raw_with_schema(
        f"""
        SELECT COUNT(*) FILTER (WHERE {fits})::int AS "fit",
               COUNT(*)::int AS "rows",
               COALESCE(MAX("running") FILTER (WHERE {fits} AND {kept}),
                        MIN("running") FILTER (WHERE {kept}), 0)
                   ::bigint AS "size"
        FROM (
            SELECT SUM("size") OVER (ORDER BY "sequence" DESC) AS "running",
                   ROW_NUMBER() OVER (ORDER BY "sequence" DESC) AS "rn"
            FROM (
                SELECT "sequence",
                       COALESCE(octet_length("content"), 0)
                       + COALESCE(octet_length("refusal"), 0)
                       + COALESCE(octet_length("toolCalls"::text), 0)
                       + COALESCE(octet_length("functionCall"::text), 0)
                       + COALESCE(octet_length("metadata"::text), 0) AS "size"
                FROM {{schema_prefix}}"ChatMessage"
                WHERE {" AND ".join(conditions)}
                ORDER BY "sequence" DESC
                LIMIT ${len(params) - 2}::int
            ) newest
        ) sized
        """,
        *params,
        client=tx,
    )
    fit, total, size = rows[0]["fit"], rows[0]["rows"], rows[0]["size"]
    if fit == total:
        return _Fit(limit, False, size)
    # The floor can still take the whole window: one oversized row, alone in it,
    # leaves nothing older, and a page that says otherwise reports a false cap.
    taken = max(1, fit)
    return _Fit(taken, taken < total, size)


class _Fit(NamedTuple):
    rows: int  # how many of the window's newest rows to fetch
    cut: bool  # older rows of the window were left out
    size: int  # stored bytes of the rows to fetch


async def create_chat_session(
    session_id: str,
    user_id: str,
    *,
    organization_id: str | None = None,
    team_id: str | None = None,
    metadata: ChatSessionMetadata | None = None,
    expert_id: str | None = None,
    title: str | None = None,
) -> ChatSessionInfo:
    """Create a chat session, atomically validating expert attribution.

    *session_id*, minted by the caller once per chat, is the row's id: a
    resend of this call, made when its answer was lost, finds the chat its
    first send made and answers with it (`created_once`), where it would
    otherwise be refused on the id. Only the chat this call makes is its own:
    in the scope it names, as the database stores it (a personal organization
    named without a team is its default team), for its expert, and with the
    metadata and title it writes. A chat under the id that differs in any of
    them was made by another create, which this one is refused against on the
    id (`UniqueViolationError`), as before. Without an org the chat is the
    user's personal org's, in its default team (`tenancy_for_new_row`)."""
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )

    async def made() -> ChatSessionInfo | None:
        # By id first: a first send, nearly every create, finds nothing and
        # reads no scope. Only a chat found under the id is compared.
        chat = await PrismaChatSession.prisma().find_first(
            where={"id": session_id, "userId": user_id}
        )
        if chat is None:
            return None
        stored_org, stored_team = await canonical_personal_scope(
            organization_id or None, team_id or None
        )
        if (chat.organizationId, chat.teamId, chat.expertId) != (
            stored_org,
            stored_team,
            expert_id or None,
        ) or (title and chat.title != title):
            return None
        found = ChatSessionInfo.from_db(chat)
        asked = ChatSessionMetadata.model_validate(_stored_metadata(metadata).data)
        return found if found.metadata == asked else None

    async def make() -> ChatSessionInfo:
        async with live_resource_access_barrier(
            user_id, organization_id, team_id, "execute"
        ) as allowed:
            if not allowed:
                raise NotAuthorizedError("Chat execution access was revoked")
            return await _create_chat_session_locked(
                session_id,
                user_id,
                organization_id=organization_id,
                team_id=team_id,
                metadata=metadata,
                expert_id=expert_id,
                title=title,
            )

    # The lookup comes before the access barrier on purpose, on a first
    # send as on a resend: a chat already under the id with everything this
    # create writes is its answer, as the routes that open an existing chat
    # answer it. It writes nothing, and what is done in the chat afterwards
    # is checked where it is done.
    return await created_once(session_id, made, make)


async def _create_chat_session_locked(
    session_id: str,
    user_id: str,
    *,
    organization_id: str,
    team_id: str | None = None,
    metadata: ChatSessionMetadata | None = None,
    expert_id: str | None = None,
    title: str | None = None,
) -> ChatSessionInfo:
    async with db.transaction() as tx:
        if expert_id:
            requested_expert_id = expert_id
            if metadata is not None and metadata.team_expert:
                expert_id = await resolve_attributable_team_expert(
                    tx, user_id, requested_expert_id
                )
            else:
                expert_id = await resolve_attributable_expert(
                    tx,
                    user_id,
                    requested_expert_id,
                    lock_for_update=True,
                )
            if expert_id is None:
                # Fail closed: the expert vanished (archived/deleted/shared)
                # between the caller's tenancy pre-check and this locked
                # re-check. Creating an unattributed session would silently
                # land the chat in Otto memory scope — the opposite of
                # what the caller asked for.
                raise ExpertNotFoundError(requested_expert_id)
        prisma_session = await PrismaChatSession.prisma(tx).create(
            data=_chat_session_create_input(
                session_id=session_id,
                user_id=user_id,
                organization_id=organization_id,
                team_id=team_id,
                metadata=metadata,
                expert_id=expert_id or None,
                title=title,
            )
        )
        # After the insert, which fails while another chat has the id, and before
        # the commit, from when on the new chat can be opened.
        await empty_for_new_chat(session_id)
    return ChatSessionInfo.from_db(prisma_session)


def _chat_session_create_input(
    *,
    session_id: str,
    user_id: str,
    organization_id: str,
    team_id: str | None,
    metadata: ChatSessionMetadata | None,
    expert_id: str | None,
    title: str | None = None,
) -> ChatSessionCreateInput:
    data = ChatSessionCreateInput(
        id=session_id,
        userId=user_id,
        credentials=SafeJson({}),
        successfulAgentRuns=SafeJson({}),
        successfulAgentSchedules=SafeJson({}),
        organizationId=organization_id,
        **({"teamId": team_id} if team_id else {}),
        **({"expertId": expert_id} if expert_id else {}),
        **({"title": title} if title else {}),
        metadata=_stored_metadata(metadata),
    )
    return data


def _stored_metadata(metadata: ChatSessionMetadata | None) -> SafeJson:
    """The metadata column as a create writes it."""
    return SafeJson(_persisted_metadata(metadata).model_dump())


def _persisted_metadata(metadata: ChatSessionMetadata | None) -> ChatSessionMetadata:
    """Stamp a concrete origin on every row written here.

    ``origin=None`` means "persisted before the field existed", and readers
    treat it as legacy — so a row created now must never claim it, or a real
    pre-deploy session stops being distinguishable from a fresh one. An unset
    origin resolves to ``automation``: the only caller that reaches here
    without metadata is the expert kickoff thread, which a run opens. A thread
    the user is meant to type into must pass ``origin="interactive"`` itself
    rather than inherit this default — see ``append_plain_session_message``.
    """
    resolved = metadata or ChatSessionMetadata()
    if resolved.origin is None:
        return resolved.model_copy(update={"origin": "automation"})
    return resolved


async def update_chat_session(
    session_id: str,
    credentials: dict[str, Any] | None = None,
    successful_agent_runs: dict[str, Any] | None = None,
    successful_agent_schedules: dict[str, Any] | None = None,
    total_prompt_tokens: int | None = None,
    total_completion_tokens: int | None = None,
    title: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    update_tenancy: bool = False,
) -> ChatSessionInfo | None:
    """Update a chat session's mutable fields.

    Note: ``metadata`` (which includes ``dry_run``) is intentionally omitted —
    it is set once at creation time and treated as immutable for the lifetime
    of the session.
    """
    data: ChatSessionUpdateInput = {"updatedAt": datetime.now(UTC)}
    data.update(
        _save_fields_input(
            credentials=credentials,
            successful_agent_runs=successful_agent_runs,
            successful_agent_schedules=successful_agent_schedules,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
        )
    )
    if title is not None:
        data["title"] = title
    if update_tenancy:
        data["organizationId"] = organization_id
        data["teamId"] = team_id

    # Returns the bare session row (no eager Messages include): pulling the
    # full message history per update was a top-egress query, and the only
    # caller ignores the return value.
    session = await PrismaChatSession.prisma().update(
        where={"id": session_id},
        data=data,
    )
    return ChatSessionInfo.from_db(session) if session else None


def _save_fields_input(
    *,
    credentials: dict[str, Any] | None = None,
    successful_agent_runs: dict[str, Any] | None = None,
    successful_agent_schedules: dict[str, Any] | None = None,
    total_prompt_tokens: int | None = None,
    total_completion_tokens: int | None = None,
) -> ChatSessionUpdateInput:
    """The columns of the fields a save rewrites; ``None`` leaves one as is."""
    data: ChatSessionUpdateInput = {}
    if credentials is not None:
        data["credentials"] = SafeJson(credentials)
    if successful_agent_runs is not None:
        data["successfulAgentRuns"] = SafeJson(successful_agent_runs)
    if successful_agent_schedules is not None:
        data["successfulAgentSchedules"] = SafeJson(successful_agent_schedules)
    if total_prompt_tokens is not None:
        data["totalPromptTokens"] = total_prompt_tokens
    if total_completion_tokens is not None:
        data["totalCompletionTokens"] = total_completion_tokens
    return data


async def update_chat_session_title(
    session_id: str,
    user_id: str,
    title: str,
    *,
    only_if_empty: bool = False,
) -> bool:
    """Update the title of a chat session, scoped to the owning user.

    Always filters by (session_id, user_id) so callers cannot mutate another
    user's session even when they know the session_id.

    Args:
        only_if_empty: When True, uses an atomic ``UPDATE WHERE title IS NULL``
            guard so auto-generated titles never overwrite a user-set title.

    Returns True if a row was updated, False otherwise (session not found,
    wrong user, or — when only_if_empty — title was already set). With
    only_if_empty, a title already set to this one is True too: a resend of
    this call, made by its client when the answer was lost, finds the title
    its first send set. That holds for any send, not only a resend
    (`answering_a_resend`): the chat has the title this call asked for, so
    its caller caching it caches what is stored.
    """
    where: ChatSessionWhereInput = {"id": session_id, "userId": user_id}
    if only_if_empty:
        where["title"] = None
    result = await PrismaChatSession.prisma().update_many(
        where=where,
        data={"title": title, "updatedAt": datetime.now(UTC)},
    )
    if result > 0 or not only_if_empty:
        return result > 0
    titled = await PrismaChatSession.prisma().find_first(
        where={"id": session_id, "userId": user_id}
    )
    return titled is not None and titled.title == title


async def update_chat_session_pinned(
    session_id: str,
    user_id: str,
    is_pinned: bool,
) -> bool:
    """Pin or unpin a chat session, scoped to the owning user.

    Always filters by (session_id, user_id) so callers cannot mutate another
    user's session even when they know the session_id. Does not bump
    ``updatedAt`` — pinning is not an activity event and should not reorder
    the session within its pin bucket.

    Returns True if a row was updated, False otherwise (session not found or
    wrong user).
    """
    where: ChatSessionWhereInput = {"id": session_id, "userId": user_id}
    result = await PrismaChatSession.prisma().update_many(
        where=where,
        data={"isPinned": is_pinned},
    )
    return result > 0


async def update_chat_session_llm_route(
    session_id: str,
    user_id: str,
    llm_auth_provider: str,
    llm_credential_id: str | None,
) -> bool:
    """Point an existing session at a different connection, from now on.

    Atomically merges only the two route keys into stored metadata: everything
    else in there -- including a pending question written concurrently --
    belongs to other features and must survive a connection change.

    Always filters by (session_id, user_id) so callers cannot re-route another
    user's chat even knowing the id. Past turns keep the stamps they were
    written with; this only decides where the next one runs.

    Returns True if a row was updated, False otherwise (not found, wrong user).
    """
    result = await db.execute_raw_with_schema(
        'UPDATE {schema_prefix}"ChatSession" SET "metadata" = '
        "COALESCE(\"metadata\", '{{}}'::jsonb) || "
        "jsonb_build_object("
        "'llm_auth_provider', $3::text, "
        "'llm_credential_id', $4::text"
        '), "updatedAt" = NOW() '
        'WHERE "id" = $1 AND "userId" = $2',
        session_id,
        user_id,
        llm_auth_provider,
        llm_credential_id,
    )
    return result > 0


async def update_chat_session_autopilot_mode(
    session_id: str, user_id: str, mode: str, before: str | None = None
) -> bool:
    """Merge only the mode, and the one it had *before*, into stored metadata,
    scoped to the owner."""
    result = await db.execute_raw_with_schema(
        'UPDATE {schema_prefix}"ChatSession" SET "metadata" = '
        "COALESCE(\"metadata\", '{{}}'::jsonb) || "
        "jsonb_build_object("
        "'autopilot_mode', $3::text, 'autopilot_mode_before', $4::text), "
        '"updatedAt" = NOW() '
        'WHERE "id" = $1 AND "userId" = $2',
        session_id,
        user_id,
        mode,
        before,
    )
    return result > 0


async def update_chat_session_local_folders(
    session_id: str,
    user_id: str,
    folders: list[dict[str, Any]],
    last_folder_number: int,
) -> bool:
    """Replace only the folders-after-the-first key and the folder-number
    high-water mark of stored metadata, scoped to the owner."""
    result = await db.execute_raw_with_schema(
        'UPDATE {schema_prefix}"ChatSession" SET "metadata" = '
        "COALESCE(\"metadata\", '{{}}'::jsonb) || "
        "jsonb_build_object('local_folders', $3::jsonb, "
        "'last_folder_number', $4::int), "
        '"updatedAt" = NOW() '
        'WHERE "id" = $1 AND "userId" = $2',
        session_id,
        user_id,
        dumps(folders),
        last_folder_number,
    )
    return result > 0


async def update_chat_session_folder_notice_roots(
    session_id: str, user_id: str, roots: list[str]
) -> bool:
    """Remember the extra-folder roots last named in a folder-update notice."""
    result = await db.execute_raw_with_schema(
        'UPDATE {schema_prefix}"ChatSession" SET "metadata" = '
        "COALESCE(\"metadata\", '{{}}'::jsonb) || "
        "jsonb_build_object('folder_notice_roots', $3::jsonb), "
        '"updatedAt" = NOW() '
        'WHERE "id" = $1 AND "userId" = $2',
        session_id,
        user_id,
        dumps(roots),
    )
    return result > 0


# The stored stage's place in ``INTERVIEW_STAGES``: 0 for none yet, and past
# the end for a value this code does not know, which it then never moves. Built
# from our own constants, never from input.
_INTERVIEW_STAGE_RANK_SQL = (
    "(CASE WHEN \"metadata\"->>'onboarding_interview_stage' IS NULL THEN 0 "
    + " ".join(
        f"WHEN \"metadata\"->>'onboarding_interview_stage' = '{stage}' THEN {rank}"
        for rank, stage in enumerate(INTERVIEW_STAGES, start=1)
    )
    + f" ELSE {len(INTERVIEW_STAGES) + 1} END)"
)


async def update_chat_session_interview_stage(
    session_id: str, user_id: str, stage: str, first_task: str | None = None
) -> bool:
    """Move an onboarding interview's stage forward to *stage*, never back.

    One statement, scoped to the owner and to sessions of the interview kind,
    so it is atomic: True only for the call that moved the stage. Merges only
    the stage key into stored metadata, and *first_task*'s key with it when
    one is given, so a task is stored only by the move that made it.
    """
    if stage not in INTERVIEW_STAGES:
        raise ValueError(f"Unknown onboarding interview stage: {stage}")
    result = await db.execute_raw_with_schema(
        'UPDATE {schema_prefix}"ChatSession" SET "metadata" = '
        "COALESCE(\"metadata\", '{{}}'::jsonb) || jsonb_strip_nulls("
        "jsonb_build_object('onboarding_interview_stage', $3::text, "
        "'onboarding_interview_first_task', $6::text)), "
        '"updatedAt" = NOW() '
        'WHERE "id" = $1 AND "userId" = $2 '
        "AND \"metadata\"->>'kind' = $4 AND " + _INTERVIEW_STAGE_RANK_SQL + " < $5",
        session_id,
        user_id,
        stage,
        ONBOARDING_INTERVIEW_KIND,
        INTERVIEW_STAGES.index(stage) + 1,
        first_task,
    )
    return result > 0


async def update_chat_session_interview_ending(
    session_id: str, user_id: str, ending: str
) -> bool:
    """Stamp an onboarding interview's ending arm onto it, once.

    One statement, scoped to the owner and to sessions of the interview kind,
    that writes only while no arm is stamped: the arm a session carries is
    the first one read for it. Merges only the arm's key into stored
    metadata. True only for the call that stamped it.
    """
    result = await db.execute_raw_with_schema(
        'UPDATE {schema_prefix}"ChatSession" SET "metadata" = '
        "COALESCE(\"metadata\", '{{}}'::jsonb) || "
        "jsonb_build_object('onboarding_interview_ending', $3::text), "
        '"updatedAt" = NOW() '
        'WHERE "id" = $1 AND "userId" = $2 '
        "AND \"metadata\"->>'kind' = $4 "
        "AND \"metadata\"->>'onboarding_interview_ending' IS NULL",
        session_id,
        user_id,
        ending,
        ONBOARDING_INTERVIEW_KIND,
    )
    return result > 0


async def add_chat_message(
    session_id: str,
    role: str,
    sequence: int,
    content: str | None = None,
    name: str | None = None,
    tool_call_id: str | None = None,
    refusal: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    function_call: dict[str, Any] | None = None,
    *,
    message_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    author_user_id: str | None = None,
) -> ChatMessage:
    """Add a message to a chat session.

    Pass ``message_id`` to use an explicit PK (e.g. when the queue
    layer needs to reference the row before promotion) — otherwise
    Prisma generates one.  ``metadata`` is a generic per-row JSONB bag
    used by the queue path to stash dispatcher payload on the user
    row that triggered a queued turn.

    A ``message_id`` already saved raises ``UniqueViolationError``, which the
    queue reads as a second submit of the same message, except on a resend of
    this call (`answering_a_resend`): its client sent it again when the
    answer was lost, and the row there at that id, session and sequence is
    the one the first send saved, which is the answer.

    A second submit whose first attempt could not connect arrives as a
    resend too. At the place in the chat where the first submit saved the
    message, it is answered with that row instead of being refused, and its
    caller goes on as if it had saved it; the message is still saved once.
    The queue saves two submits of one chat at different places while it
    holds the chat's lock (``turn_queue.enqueue_turn``), so it drops the
    second then. A browser's two clicks never meet this: the chat route
    saves with its own database client, where every call is a first send.
    """
    # Build ChatMessageCreateInput with only non-None values
    # (Prisma TypedDict rejects optional fields set to None)
    data: ChatMessageCreateInput = {
        "Session": {"connect": {"id": session_id}},
        "role": role,
        "sequence": sequence,
    }

    if message_id is not None:
        data["id"] = message_id

    # Add optional string fields — sanitize to strip PostgreSQL-incompatible
    # control characters (null bytes etc.) that may appear in tool outputs.
    if content is not None:
        data["content"] = sanitize_string(content)
    if name is not None:
        data["name"] = name
    if tool_call_id is not None:
        data["toolCallId"] = tool_call_id
    if refusal is not None:
        data["refusal"] = sanitize_string(refusal)

    # Add optional JSON fields only when they have values
    if tool_calls is not None:
        data["toolCalls"] = SafeJson(tool_calls)
    if function_call is not None:
        data["functionCall"] = SafeJson(function_call)
    if metadata is not None:
        data["metadata"] = SafeJson(metadata)
    if author_user_id is not None:
        data["Author"] = {"connect": {"id": author_user_id}}

    # Run message create and session timestamp update in parallel for lower latency
    try:
        _, message = await asyncio.gather(
            PrismaChatSession.prisma().update(
                where={"id": session_id},
                data={"updatedAt": datetime.now(UTC)},
            ),
            PrismaChatMessage.prisma().create(data=data),
        )
    except UniqueViolationError:
        if message_id is None or not answering_a_resend():
            raise
        saved = await PrismaChatMessage.prisma().find_first(
            where={
                "id": message_id,
                "sessionId": session_id,
                "sequence": sequence,
                "role": role,
            }
        )
        if saved is None:
            raise
        return ChatMessage.from_db(saved)
    return ChatMessage.from_db(message)


async def add_chat_messages_batch(
    session_id: str,
    messages: list[dict[str, Any]],
    start_sequence: int,
    session_fields: ChatSessionSaveFields | None = None,
) -> int:
    """Add multiple messages to a chat session in a batch.

    Uses collision detection with retry: tries to create messages starting
    at start_sequence. If a unique constraint violation occurs (e.g., the
    streaming loop and long-running callback race), queries the latest
    sequence and retries with the correct offset. This avoids unnecessary
    upserts and DB queries in the common case (no collision).

    ``session_fields`` are written by the session update inside the rows'
    transaction, so they land with the rows or not at all (and not without
    rows: the call returns early when there are none).

    A resend of this call (`answering_a_resend`), made by its client when the
    answer was lost, finds the rows its first send saved: every message
    carries an id (`_save_session_to_db` mints one for each), so a collision
    with all of them saved in this session, in this order, is that first
    send's, and answers with the sequence they start at. On a first send, a
    message id already saved raises, as a second submit of the same message.

    Returns:
        The actual ``start_sequence`` used for the (successful) insert.
        Equals the input on the no-collision common path; differs after a
        retry when ``get_next_sequence`` returned a higher offset.  Callers
        must use this value to back-fill in-memory ``ChatMessage.sequence``
        — using the original ``start_sequence`` after a retry would point
        the in-memory rows at sequences a peer process already wrote.
    """
    if not messages:
        # No messages to add - the caller's offset is unchanged.
        return start_sequence

    max_retries = 5
    for attempt in range(max_retries):
        try:
            # Single timestamp for all messages and session update
            now = datetime.now(UTC)

            async with db.transaction() as tx:
                # Build all message data
                messages_data = []
                for i, msg in enumerate(messages):
                    # Build ChatMessageCreateInput with only non-None values
                    # (Prisma TypedDict rejects optional fields set to None)
                    # Note: create_many doesn't support nested creates, use sessionId directly
                    data: ChatMessageCreateInput = {
                        "sessionId": session_id,
                        "role": msg["role"],
                        "sequence": start_sequence + i,
                        "createdAt": now,
                    }

                    # Optional caller-supplied PK (frontend per-click UUID
                    # for user messages).  When omitted Prisma generates
                    # via ``@default(uuid())``.
                    if msg.get("id") is not None:
                        data["id"] = msg["id"]

                    # Add optional string fields — sanitize to strip
                    # PostgreSQL-incompatible control characters.
                    if msg.get("content") is not None:
                        data["content"] = sanitize_string(msg["content"])
                    if msg.get("name") is not None:
                        data["name"] = msg["name"]
                    if msg.get("tool_call_id") is not None:
                        data["toolCallId"] = msg["tool_call_id"]
                    if msg.get("refusal") is not None:
                        data["refusal"] = sanitize_string(msg["refusal"])

                    # Add optional JSON fields only when they have values
                    if msg.get("tool_calls") is not None:
                        data["toolCalls"] = SafeJson(msg["tool_calls"])
                    if msg.get("function_call") is not None:
                        data["functionCall"] = SafeJson(msg["function_call"])

                    if msg.get("duration_ms") is not None:
                        data["durationMs"] = msg["duration_ms"]

                    if msg.get("model") is not None:
                        data["model"] = msg["model"]
                    if msg.get("routing_source") is not None:
                        data["routingSource"] = msg["routing_source"]

                    if msg.get("llm_auth_provider") is not None:
                        data["llmAuthProvider"] = msg["llm_auth_provider"]
                    if msg.get("llm_credential_id") is not None:
                        data["llmCredentialId"] = msg["llm_credential_id"]
                    if msg.get("trace_id") is not None:
                        data["traceId"] = msg["trace_id"]

                    # Per-row bag. The single-message path already persisted
                    # this; the batch path silently dropped it, so anything
                    # written here by a turn never survived the insert.
                    if msg.get("metadata") is not None:
                        data["metadata"] = SafeJson(msg["metadata"])
                    if msg.get("author_user_id") is not None:
                        data["authorUserId"] = msg["author_user_id"]

                    messages_data.append(data)

                session_data: ChatSessionUpdateInput = {"updatedAt": now}
                if session_fields is not None:
                    session_data.update(
                        _save_fields_input(**session_fields.model_dump())
                    )

                # In turn, never gathered: a failed insert aborts the
                # transaction, and an update in flight would then raise in
                # place of the insert's error. The session's row first, then
                # the rows, with the same timestamp: in this order two saves
                # of one chat at once queue at the session's row; run
                # together, one could hold the row the other waits for while
                # waiting for that one's rows, and the database would end one
                # as a deadlock.
                await PrismaChatSession.prisma(tx).update(
                    where={"id": session_id},
                    data=session_data,
                )
                await PrismaChatMessage.prisma(tx).create_many(data=messages_data)

            # Return the offset actually used so callers can back-fill
            # in-memory sequences (matters after a retry).
            return start_sequence

        except UniqueViolationError as e:
            # A resend finds the rows its first send saved, whichever of the
            # two constraints below its insert hit first.
            if answering_a_resend():
                saved_at = await _start_of_saved_batch(session_id, messages)
                if saved_at is not None:
                    return saved_at
            # Two distinct unique constraints on ``ChatMessage`` can fire here:
            #   - the row ``id``: caller supplied a duplicate PK — this is
            #     the idempotency signal, propagate so the route layer can
            #     short-circuit.
            #   - ``(sessionId, sequence)``: the streaming loop
            #     and a long-running callback raced on ``sequence`` — retry
            #     with a freshly queried offset (existing behaviour).
            if is_duplicate_chat_message_id_error(e):
                raise
            if attempt < max_retries - 1:
                logger.info(
                    f"Collision detected for session {session_id} at sequence "
                    f"{start_sequence}, querying DB for latest sequence"
                )
                start_sequence = await get_next_sequence(session_id)
                logger.info(
                    f"Retrying batch insert with start_sequence={start_sequence}"
                )
                continue
            else:
                # Max retries exceeded - propagate error
                raise

    # Should never reach here due to raise in exception handler
    raise RuntimeError(f"Failed to insert messages after {max_retries} attempts")


async def _start_of_saved_batch(
    session_id: str, messages: list[dict[str, Any]]
) -> int | None:
    """The sequence *messages* start at, when each carries an id and all are
    saved in the session under those ids, one after another in this order,
    as one send of this batch saves them; otherwise None.

    The ids alone tell the batch, not its sequence, roles or content: its
    first send may have saved it at a later start than the call's
    ``start_sequence``, after a sequence collision. That holds because the
    ids are minted for each save
    (`backend.copilot.model._save_session_to_db`), so rows under them were
    saved by a send of this save. A caller that reused ids across saves
    would have a later save answered as this one's resend."""
    ids = [msg.get("id") for msg in messages]
    if not ids or not all(isinstance(message_id, str) for message_id in ids):
        return None
    saved = {
        row.id: row.sequence
        for row in await PrismaChatMessage.prisma().find_many(
            where={"sessionId": session_id, "id": {"in": ids}}
        )
    }
    if len(saved) != len(ids):
        return None
    start = saved[ids[0]]
    if any(saved[message_id] != start + i for i, message_id in enumerate(ids)):
        return None
    return start


# WHERE fragment shared by the user-facing session list and its count so
# the sidebar list, its pagination total, and /search/global stay
# consistent.
#
# ``IS DISTINCT FROM`` (not ``<>``) is load-bearing: sessions created
# before ``ChatSessionMetadata.kind`` existed have no ``kind`` key in
# their metadata JSON, so ``metadata->>'kind'`` evaluates to SQL NULL
# for them. ``NULL <> 'dream'`` is NULL → WHERE drops the row → every
# legacy chat would vanish from the sidebar. ``IS DISTINCT FROM`` treats
# NULL as an ordinary comparable value, so missing-key / null-metadata
# rows stay visible and only rows with ``kind = 'dream'`` are excluded.
#
# Raw SQL because the Python Prisma client's ``JsonFilter`` supports only
# whole-value ``equals`` / ``not`` — it has no ``path`` access at all.
#
# ``exclude_dream_sessions_sql`` is the public form for OTHER ChatSession
# listing surfaces (e.g. the search-embedding backfill in
# ``api/features/search/content_handlers.py``) so the predicate can't
# drift between them; ``column`` lets aliased queries pass
# ``cs.metadata``.


def exclude_dream_sessions_sql(column: str = "metadata") -> str:
    return f"({column}->>'kind' IS DISTINCT FROM 'dream')"


_EXCLUDE_DREAM_SESSIONS_SQL = exclude_dream_sessions_sql()

# A reset expert's chats are archived: kept, but out of every list.
EXCLUDE_ARCHIVED_SESSIONS_SQL = '"archivedAt" IS NULL'


# The onboarding interview is the sign-up conversation, not a chat the person
# returns to, so the list and its count, Home's waiting questions and search
# leave it out the same NULL-safe way, and it stays fetchable by id. Built
# from our own constant, never from input.
def exclude_onboarding_interview_sql(column: str = "metadata") -> str:
    return f"({column}->>'kind' IS DISTINCT FROM '{ONBOARDING_INTERVIEW_KIND}')"


_EXCLUDE_ONBOARDING_INTERVIEW_SQL = exclude_onboarding_interview_sql()


# A run of a team expert's routine (``is_routine_run``) is work for the team, under
# the expert's runs, and takes nobody's message, so it is no chat of whoever is
# responsible for the routine. It stays fetchable by id.
def exclude_routine_runs_sql(column: str = "metadata") -> str:
    return f"({column}->>'team_routine_id' IS NULL)"


_EXCLUDE_ROUTINE_RUNS_SQL = exclude_routine_runs_sql()


async def get_user_chat_sessions(
    user_id: str,
    limit: int = 50,
    offset: int = 0,
    organization_id: str | None = None,
    team_id: str | None = None,
    team_ids: list[str] | None = None,
    title_contains: str | None = None,
    expert_id: str | None = None,
    autopilot_only: bool = False,
    experts_only: bool = False,
    pinned_first: bool = True,
    pinned: bool | None = None,
    experts_elsewhere: dict[str, str | None] | None = None,
    without_team_experts: bool = False,
) -> list[ChatSessionInfo]:
    """Get chat sessions for a user, ordered by most recent.

    Dream-pass sessions (``metadata.kind == "dream"``) are hidden from
    this LIST path — they are pipeline artifacts, not user chats, until
    the UI grows a dedicated surface for them (P6). So is the onboarding
    interview (``ONBOARDING_INTERVIEW_KIND``), which belongs to sign-up, and a
    run of a team expert's routine, which belongs to the expert's runs.
    Fetch-by-id paths
    (:func:`get_chat_session_metadata`, :func:`get_chat_messages_paginated`)
    intentionally still return them.

    ``title_contains`` is a case-insensitive substring filter used by
    /search/global so sessions are findable by literal title match
    without waiting on async embedding.

    ``expert_id`` restricts the listing to sessions scoped to that expert.
    ``autopilot_only`` restricts it to sessions whose ``expertId`` is NULL,
    ``experts_only`` to those whose ``expertId`` is set. The explicit flags
    are necessary because ``expert_id=None`` retains the existing meaning of
    "all expert scopes" for user-facing session lists.

    ``pinned_first=False`` provides strict recency ordering for internal
    adoption flows; the user-facing sidebar keeps pinned sessions first.

    ``pinned`` keeps only pinned (``True``) or only unpinned (``False``)
    sessions; ``None`` keeps both.

    ``experts_elsewhere``, expert id to team id or None, adds to those of
    ``team_id`` the user's own private sessions with these experts, each in its
    expert's team, or in no team with its expert.

    ``without_team_experts`` leaves out those with an expert a team owns, also
    once that is gone.
    """
    where, params = _visible_sessions_where(
        user_id,
        organization_id,
        team_id=team_id,
        team_ids=team_ids,
        title_contains=title_contains,
        expert_id=expert_id,
        autopilot_only=autopilot_only,
        experts_only=experts_only,
        pinned=pinned,
        experts_elsewhere=experts_elsewhere,
        without_team_experts=without_team_experts,
    )
    params.extend((limit, offset))
    # "id" breaks ties: without a total order, LIMIT/OFFSET paging can skip or
    # repeat a row when two sessions share an updatedAt.
    ordering = (
        f'{_PINNED_FOR_VIEWER_SQL} DESC, "updatedAt" DESC, "id" DESC'
        if pinned_first
        else '"updatedAt" DESC, "id" DESC'
    )
    query = (
        'SELECT * FROM {schema_prefix}"ChatSession" WHERE '
        + where
        + f" ORDER BY {ordering} "
        + f"LIMIT ${len(params) - 1} OFFSET ${len(params)}"
    )
    sessions = await db.query_raw_with_schema(query, *params, model=PrismaChatSession)
    return [_as_seen_by(ChatSessionInfo.from_db(s), user_id) for s in sessions]


async def get_builder_session_id(
    user_id: str,
    graph_id: str,
    organization_id: str,
    team_id: str | None,
) -> str | None:
    """The newest chat *user_id* started in the builder of *graph_id*, placed
    in *organization_id* and *team_id* (None: the org's home), or None.

    A team's or organization's library entry is shared, so it can't point at
    each person's builder chat; their own chats are searched instead.
    """
    rows = await db.query_raw_with_schema(
        'SELECT "id" FROM {schema_prefix}"ChatSession" '
        'WHERE "userId" = $1 AND "metadata"->>\'builder_graph_id\' = $2 '
        'AND "organizationId" = $3 AND "teamId" IS NOT DISTINCT FROM $4 '
        f"AND {EXCLUDE_ARCHIVED_SESSIONS_SQL} "
        'ORDER BY "createdAt" DESC, "id" DESC LIMIT 1',
        user_id,
        graph_id,
        organization_id,
        team_id,
    )
    return rows[0]["id"] if rows else None


async def get_user_session_count(
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    team_ids: list[str] | None = None,
    expert_id: str | None = None,
    autopilot_only: bool = False,
    pinned: bool | None = None,
) -> int:
    """Get the total number of chat sessions for a user.

    Applies the same exclusions, org scoping, and expert filter as
    :func:`get_user_chat_sessions` so pagination totals always match the
    visible list.
    """
    where, params = _visible_sessions_where(
        user_id,
        organization_id,
        team_id=team_id,
        team_ids=team_ids,
        expert_id=expert_id,
        autopilot_only=autopilot_only,
        pinned=pinned,
    )
    rows = await db.query_raw_with_schema(
        'SELECT COUNT(*)::int AS "count" FROM {schema_prefix}"ChatSession" WHERE '
        + where,
        *params,
    )
    return rows[0]["count"] if rows else 0


async def get_user_chat_session_groups(
    user_id: str,
    min_per_group: int,
    fill_to: int,
    organization_id: str | None = None,
    team_id: str | None = None,
    team_ids: list[str] | None = None,
    pinned: bool | None = None,
) -> list[ChatSessionGroup]:
    """The user's sessions grouped by expert, Otto's own (``expert_id`` None)
    included, the most recently active group first, each with its real total.

    Every group gets its ``min_per_group`` newest sessions. The newest of the
    rest then fill the read up to ``fill_to`` sessions in all, so the groups
    in use show more. With many groups the minimums alone can pass
    ``fill_to``.

    Same visibility rules as :func:`get_user_chat_sessions`, so a group's
    total matches what paging through it with ``expert_id`` (or
    ``autopilot_only``) returns.
    """
    where, params = _visible_sessions_where(
        user_id, organization_id, team_id=team_id, team_ids=team_ids, pinned=pinned
    )
    totals, rows = await asyncio.gather(
        db.query_raw_with_schema(
            'SELECT "expertId", COUNT(*)::int AS "total" '
            'FROM {schema_prefix}"ChatSession" WHERE ' + where + ' GROUP BY "expertId"',
            *params,
        ),
        # Ranks the user's sessions on narrow columns only, then reads the few
        # kept by primary key. Measured on a 10,000-session account: ranking
        # whole rows costs a third more, and joining the ids back (`IN` or
        # `JOIN`) has Postgres scan the whole table, about five times more.
        db.query_raw_with_schema(
            "SELECT "
            + _SESSION_INFO_COLUMNS
            + ' FROM {schema_prefix}"ChatSession" WHERE "id" = ANY(ARRAY('
            'SELECT "id" FROM (SELECT "id", '
            'ROW_NUMBER() OVER (PARTITION BY "expertId" '
            'ORDER BY "updatedAt" DESC, "id" DESC) AS "groupRank", '
            'ROW_NUMBER() OVER (ORDER BY "updatedAt" DESC, "id" DESC) '
            'AS "overallRank" FROM {schema_prefix}"ChatSession" WHERE '
            + where
            + f') AS "ranked" WHERE "groupRank" <= ${len(params) + 1}'
            + f' OR "overallRank" <= ${len(params) + 2}))',
            *params,
            min_per_group,
            fill_to,
            model=PrismaChatSession,
        ),
    )
    return _group_newest_sessions(
        {row["expertId"]: row["total"] for row in totals},
        [_as_seen_by(ChatSessionInfo.from_db(row), user_id) for row in rows],
        min_per_group,
        fill_to,
    )


def _visible_sessions_where(
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    team_ids: list[str] | None = None,
    *,
    title_contains: str | None = None,
    expert_id: str | None = None,
    autopilot_only: bool = False,
    experts_only: bool = False,
    pinned: bool | None = None,
    experts_elsewhere: dict[str, str | None] | None = None,
    without_team_experts: bool = False,
) -> tuple[str, list[Any]]:
    """The WHERE clause, and its parameters, for the sessions a user sees in
    lists. The session list, its count and the grouped read all build theirs
    here, so their rows and totals can't drift apart."""
    if expert_id == "":
        raise ValueError("expert_id must be non-empty")
    if sum((expert_id is not None, autopilot_only, experts_only)) > 1:
        raise ValueError(
            "expert_id, autopilot_only and experts_only are mutually exclusive"
        )

    params: list[Any] = [user_id]
    conditions = [
        _OWN_OR_JOINED_SQL,
        _EXCLUDE_DREAM_SESSIONS_SQL,
        _EXCLUDE_ONBOARDING_INTERVIEW_SQL,
        _EXCLUDE_ROUTINE_RUNS_SQL,
        EXCLUDE_ARCHIVED_SESSIONS_SQL,
    ]
    if without_team_experts:
        # Not "<> 'true'", which is null, so no match, for a chat without the key.
        conditions.append("(\"metadata\"->>'team_expert') IS DISTINCT FROM 'true'")
    if team_id is not None and team_ids is not None:
        raise ValueError("team_id and team_ids are mutually exclusive")
    if organization_id is not None:
        params.append(organization_id)
        conditions.append(f'"organizationId" = ${len(params)}')
        if team_ids is not None:
            if team_ids:
                params.append(team_ids)
                conditions.append(
                    f'("teamId" IS NULL OR "teamId" = ANY(${len(params)}::text[]))'
                )
            else:
                conditions.append('"teamId" IS NULL')
        else:
            if team_id is None:
                in_team = '"teamId" IS NULL'
            else:
                params.append(team_id)
                in_team = f'"teamId" = ${len(params)}'
            if experts_elsewhere:
                # A missing team as "": NULL is IN nothing.
                teams = [team or "" for team in experts_elsewhere.values()]
                params.extend((list(experts_elsewhere), teams))
                in_team = (
                    f'({in_team} OR ("userId" = $1 AND NOT "isMultiplayer" '
                    'AND ("expertId", COALESCE("teamId", \'\')) IN (SELECT * FROM '
                    f"unnest(${len(params) - 1}::text[], ${len(params)}::text[]))))"
                )
            conditions.append(in_team)
    if title_contains:
        params.append(f"%{escape_like(title_contains)}%")
        conditions.append(f'"title" ILIKE ${len(params)}')
    if expert_id is not None:
        params.append(expert_id)
        conditions.append(f'"expertId" = ${len(params)}')
    elif autopilot_only:
        conditions.append('"expertId" IS NULL')
    elif experts_only:
        conditions.append('"expertId" IS NOT NULL')
    if pinned is not None:
        conditions.append(
            _PINNED_FOR_VIEWER_SQL if pinned else f"NOT {_PINNED_FOR_VIEWER_SQL}"
        )
    return " AND ".join(conditions), params


# The chats a person lists ($1 is their id): the ones they created, and the
# multiplayer chats they are in now. ARRAY(...) runs once, so both sides stay
# index lookups (userId, then the primary key) instead of a per-row check.
_OWN_OR_JOINED_SQL = (
    '("userId" = $1 OR "id" = ANY(ARRAY('
    'SELECT "sessionId" FROM {schema_prefix}"ChatSessionParticipant" '
    'WHERE "userId" = $1 AND "leftAt" IS NULL)))'
)
# A pin is its creator's: in someone else's list the chat is not pinned.
_PINNED_FOR_VIEWER_SQL = '("isPinned" AND "userId" = $1)'


def _as_seen_by(session: ChatSessionInfo, user_id: str) -> ChatSessionInfo:
    """*session* as *user_id* lists it: only its creator sees their pin."""
    if session.user_id != user_id and session.is_pinned:
        return session.model_copy(update={"is_pinned": False})
    return session


def _group_newest_sessions(
    totals: dict[str | None, int],
    sessions: list[ChatSessionInfo],
    min_per_group: int,
    fill_to: int,
) -> list[ChatSessionGroup]:
    """Builds one group per expert in ``totals``, newest session first, the
    group with the newest session first. The totals and the rows are two
    reads, so a group whose sessions were all deleted between them is
    dropped, and a session whose group appeared in between waits for the
    next read."""
    newest_first = sorted(
        sessions, key=lambda s: (s.updated_at, s.session_id), reverse=True
    )
    kept = _within_budget(newest_first, min_per_group, fill_to)
    groups = [
        ChatSessionGroup(
            expert_id=expert_id,
            total=total,
            sessions=[
                s
                for s in newest_first
                if s.expert_id == expert_id and s.session_id in kept
            ],
        )
        for expert_id, total in totals.items()
    ]
    return sorted(
        (group for group in groups if group.sessions),
        key=lambda g: (g.sessions[0].updated_at, g.sessions[0].session_id),
        reverse=True,
    )


def _within_budget(
    newest_first: list[ChatSessionInfo], min_per_group: int, fill_to: int
) -> set[str]:
    """Ids of the sessions the grouped read keeps: each group's
    ``min_per_group`` newest, then the newest of the rest until ``fill_to``
    sessions are kept in all."""
    per_group: dict[str | None, int] = {}
    guaranteed: list[str] = []
    rest: list[str] = []
    for session in newest_first:
        taken = per_group.get(session.expert_id, 0)
        if taken < min_per_group:
            per_group[session.expert_id] = taken + 1
            guaranteed.append(session.session_id)
        else:
            rest.append(session.session_id)
    return {*guaranteed, *rest[: max(0, fill_to - len(guaranteed))]}


async def user_has_any_session(
    user_id: str, *, exclude_kinds: Sequence[str] = ()
) -> bool:
    """Whether the user has at least one visible chat session, not counting
    sessions of any kind in *exclude_kinds*.

    The presence-only counterpart to :func:`get_user_session_count`, for
    callers that only compare the total against zero: it stops at the
    first matching row instead of scanning every session the user owns.
    Each kind is left out NULL-safely, like dreams, so a legacy session with
    no ``kind`` always counts.
    """
    kind_filters = "".join(
        f" AND (metadata->>'kind' IS DISTINCT FROM ${position})"
        for position in range(2, len(exclude_kinds) + 2)
    )
    rows = await db.query_raw_with_schema(
        'SELECT 1 FROM {schema_prefix}"ChatSession" WHERE "userId" = $1 AND '
        + _EXCLUDE_DREAM_SESSIONS_SQL
        + " AND "
        + _EXCLUDE_ROUTINE_RUNS_SQL
        + kind_filters
        + " AND "
        + EXCLUDE_ARCHIVED_SESSIONS_SQL
        + " LIMIT 1",
        user_id,
        *exclude_kinds,
    )
    return bool(rows)


# Bounds the Home "Needs You" question source. Questions are one-per-session
# and resolve as soon as the user replies, so a long tail is stale by
# definition — showing the newest few is the whole product surface.
PENDING_QUESTION_LIMIT = 10


async def set_session_pending_question(
    session_id: str, user_id: str, text: str, asked_at: datetime
) -> None:
    """Record the question this session is waiting on the user to answer.

    Writes the one key rather than the whole ``metadata`` blob: session
    metadata is otherwise immutable after creation, and a concurrent turn
    must not be able to clobber unrelated flags by round-tripping a stale
    copy of it. Scoped to *user_id* so a caller can never mark another
    user's session. *text* is cut to ``PENDING_QUESTION_MAX_LENGTH``.
    """
    text = cut_to_limit(
        text, PENDING_QUESTION_MAX_LENGTH, "pending_question_length", user_id
    )
    await db.execute_raw_with_schema(
        'UPDATE {schema_prefix}"ChatSession" SET "metadata" = '
        "COALESCE(\"metadata\", '{{}}'::jsonb) || "
        "jsonb_build_object('pending_question', $3::jsonb) "
        'WHERE "id" = $1 AND "userId" = $2',
        session_id,
        user_id,
        dumps({"text": text, "asked_at": asked_at.isoformat()}),
    )


async def mark_team_routine_read(session_id: str) -> None:
    """Keep that this run of a team expert's routine has read what mustn't go out
    (`copilot/unwatched_run.py`).

    Raises:
        NotFoundError: there is no such run.
    """
    kept = await db.execute_raw_with_schema(
        'UPDATE {schema_prefix}"ChatSession" SET "metadata" = '
        "\"metadata\" || jsonb_build_object('team_routine_has_read', true) "
        'WHERE "id" = $1 AND "metadata"->>\'team_routine_id\' IS NOT NULL',
        session_id,
    )
    if not kept:
        raise NotFoundError(f"No run of a routine in chat #{session_id}")


async def clear_session_pending_question(session_id: str, user_id: str) -> None:
    """Drop the pending question — the user answered, so it needs nobody."""
    await db.execute_raw_with_schema(
        'UPDATE {schema_prefix}"ChatSession" SET "metadata" = '
        "\"metadata\" - 'pending_question' "
        'WHERE "id" = $1 AND "userId" = $2',
        session_id,
        user_id,
    )


#  The columns the grouped sidebar read and the pending-question read select
#  (they read through subqueries, not straight from the table) = every field
#  ``ChatSessionInfo.from_db`` reads
#  ("id", "userId", "title", "credentials", "createdAt", "updatedAt",
#  "successfulAgentRuns", "successfulAgentSchedules", "metadata",
#  "totalPromptTokens", "totalCompletionTokens", "chatStatus",
#  "organizationId", "teamId", "isPinned", "expertId") plus "visibility",
#  "isShared", "autoShareExecutions" — those three are unused by ``from_db``
#  but have no default on the generated ``PrismaChatSession`` model, so
#  ``query_raw_with_schema(..., model=PrismaChatSession)`` raises a pydantic
#  validation error if they're left out of the row. "shareToken" and
#  "sharedAt" are the only columns safely dropped (both default to None).
_SESSION_INFO_COLUMNS = (
    '"id", "userId", "title", "credentials", "createdAt", "updatedAt", '
    '"successfulAgentRuns", "successfulAgentSchedules", "metadata", '
    '"totalPromptTokens", "totalCompletionTokens", "chatStatus", '
    '"organizationId", "teamId", "isPinned", "expertId", "visibility", '
    '"isShared", "autoShareExecutions", "isMultiplayer"'
)


async def get_sessions_with_pending_question(
    user_id: str,
    limit: int = PENDING_QUESTION_LIMIT,
    organization_id: str | None = None,
    team_ids: list[str] | None = None,
) -> list[ChatSessionInfo]:
    """Sessions of *user_id* still waiting on an answer, newest question first.

    Leaves out dream sessions and the onboarding interview, as the chat list
    does: neither is a chat the person returns to. Nor a run of a team expert's
    routine, where nobody can answer.

    Excludes *delegated* sub-threads (``delegated_by_session_id``): the caller
    that delegated is still waiting on that answer and owns reporting back, so
    the sub's question is an implementation detail of someone else's task —
    surfacing it on Home asks the user to unblock a thread whose result they
    will never see directly.

    *Handed-off* threads (``handed_off_from_expert_id``) are deliberately NOT
    excluded. A handoff transfers ownership outright: nobody is waiting behind
    it, and the receiving expert is told to ask the user directly when
    something only they can provide is missing. That question is the only path
    back to the user, so hiding it is how a handed-off request dies in silence.
    """
    params: list[Any] = [user_id]
    conditions = [
        '"userId" = $1',
        _EXCLUDE_DREAM_SESSIONS_SQL,
        _EXCLUDE_ONBOARDING_INTERVIEW_SQL,
        _EXCLUDE_ROUTINE_RUNS_SQL,
        EXCLUDE_ARCHIVED_SESSIONS_SQL,
    ]
    if organization_id is not None:
        params.append(organization_id)
        conditions.append(f'"organizationId" = ${len(params)}')
        if team_ids:
            params.append(team_ids)
            conditions.append(
                f'("teamId" IS NULL OR "teamId" = ANY(${len(params)}::text[]))'
            )
        else:
            conditions.append('"teamId" IS NULL')
    conditions.extend(
        [
            # jsonb_typeof, not IS NOT NULL: a session created after this field
            # existed persists an explicit ``"pending_question": null``, which is a
            # JSON null — present as far as ``->`` is concerned.
            "jsonb_typeof(\"metadata\" -> 'pending_question') = 'object'",
            # ``->>`` (text extraction), not ``->``: every session persists this
            # key with an explicit JSON null by default, and ``->`` returns that
            # as a "present" jsonb value rather than SQL NULL — an ``IS NULL``
            # check on ``->`` would silently exclude every normal session (same
            # class of bug as the dream-session filter above). ``->>`` collapses
            # "key absent" and "explicit JSON null" to the same SQL NULL, so only
            # a real delegating session id excludes the row.
            #
            # The second arm is load-bearing, not defensive: a handoff records the
            # delegation fields too (``handoff_to_expert._transfer`` sets
            # ``delegated_by_session_id`` for attribution and because
            # ``get_sub_session_result._in_caller_scope`` reads it to refuse the
            # poll), so "delegated" alone matches every handed-off thread as well.
            # Without this arm the receiving expert's question — the only path
            # back to the user — never reaches Home. See the docstring.
            "(\"metadata\" ->> 'delegated_by_session_id' IS NULL "
            "OR \"metadata\" ->> 'handed_off_from_expert_id' IS NOT NULL)",
        ]
    )
    params.append(limit)
    sessions = await db.query_raw_with_schema(
        f"SELECT {_SESSION_INFO_COLUMNS} "
        'FROM {schema_prefix}"ChatSession" WHERE ' + " AND ".join(conditions)
        # Lexicographic text sort — only correct because every writer emits
        # a UTC ``datetime.isoformat()`` timestamp (fixed-width, zero-padded
        # fields, so ISO-8601 string order matches chronological order).
        + " ORDER BY \"metadata\" -> 'pending_question' ->> 'asked_at' DESC "
        + f"LIMIT ${len(params)}",
        *params,
        model=PrismaChatSession,
    )
    return [ChatSessionInfo.from_db(s) for s in sessions]


async def get_session_titles(
    user_id: str, session_ids: list[str]
) -> dict[str, str | None]:
    """Titles for the given sessions of *user_id*, keyed by session id.

    Sessions that no longer exist (or belong to someone else) are simply
    absent — callers render a fallback label instead.
    """
    if not session_ids:
        return {}
    rows = await PrismaChatSession.prisma().find_many(
        where={"id": {"in": session_ids}, "userId": user_id}
    )
    return {row.id: row.title for row in rows}


async def existing_chat_ids(chat_ids: list[str]) -> list[str]:
    """Those of *chat_ids* that still have a chat, whoever owns it.

    For the servers' own clean-up, which works for no user: never answer a
    person with it. Keep it on the primary database: what it leaves out is
    removed, and a replica may not have a new chat yet."""
    rows = await db.query_raw_with_schema(
        'SELECT "id" FROM {schema_prefix}"ChatSession" WHERE "id" = ANY($1::text[])',
        chat_ids,
    )
    return [row["id"] for row in rows]


async def delete_chat_session(
    session_id: str,
    user_id: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> bool:
    """Delete a chat session and all its messages, if no turn holds its slot.

    A running or queued session is left in place: its ``chatStatus`` is the
    user's turn slot, so callers stop the turn first.

    Args:
        session_id: The session ID to delete.
        user_id: If provided, validates that the session belongs to this user
            before deletion. This prevents unauthorized deletion of other
            users' sessions.
        organization_id: If provided, scopes the deletion to sessions
            belonging to this organization.

    Returns:
        True if deleted successfully, False otherwise.
    """
    try:
        # In the statement itself, so a turn admitted since the caller looked
        # keeps its row.
        where_clause: ChatSessionWhereInput = {
            "id": session_id,
            "chatStatus": CHAT_STATUS_IDLE,
        }
        if user_id is not None:
            where_clause["userId"] = user_id
        if org_scope := _own_org_scope(organization_id, team_id):
            where_clause["AND"] = org_scope

        # A shared session's linkage rows cascade on delete, so a flat delete
        # would leave its CHAT_LINK execution shares live with no way to revoke.
        existing = (
            await PrismaChatSession.prisma().find_first(
                where={"id": session_id, "userId": user_id}
            )
            if user_id is not None
            else None
        )
        if existing and existing.isShared:
            result = await _delete_shared_chat_session(session_id, where_clause)
        else:
            result = await PrismaChatSession.prisma().delete_many(where=where_clause)
        if result == 0:
            logger.warning(
                f"No session deleted for {session_id} "
                f"(user_id validation: {user_id is not None})"
            )
            return False
        await _forget_onboarding_interview(session_id)
        return True
    except Exception as e:
        logger.error(f"Failed to delete chat session {session_id}: {e}")
        return False


async def _delete_shared_chat_session(
    session_id: str, where_clause: ChatSessionWhereInput
) -> int:
    """Revoke a shared session's shares and delete it in one transaction.

    The revocation's first write locks the row, so a turn admitted before it
    refuses the delete and rolls the revocation back, and one admitted after it
    finds the session gone.
    """
    # Lazy import to avoid the copilot→sharing→copilot import cycle.
    from backend.copilot.sharing.db import revoke_chat_session_share

    try:
        async with db.transaction() as tx:
            await revoke_chat_session_share(session_id, tx)
            deleted = await PrismaChatSession.prisma(tx).delete_many(where=where_clause)
            if deleted == 0:
                raise _SessionBusy()
        return deleted
    except _SessionBusy:
        return 0
    except Exception as cascade_exc:
        # The user asked for the delete; an operator cleans up the shares Sentry
        # reports rather than the delete being refused.
        logger.error(
            f"Share cascade failed during chat delete for session={session_id}; "
            "deletion will proceed",
            exc_info=True,
        )
        sentry_sdk.capture_exception(cascade_exc)
        return await PrismaChatSession.prisma().delete_many(where=where_clause)


class _SessionBusy(Exception):
    """Rolls a shared session's revocation back when a turn refuses its delete."""


async def _forget_onboarding_interview(session_id: str) -> None:
    """A deleted onboarding interview is forgotten on its owner's onboarding
    row, so their next start is a new interview and a new take. Best
    effort: the session is already gone."""
    # Lazy import: the onboarding module imports parts of the copilot package.
    from backend.data.onboarding import forget_onboarding_interview_session

    try:
        await forget_onboarding_interview_session(session_id)
    except Exception:
        logger.error(
            f"Deleted session {session_id} not cleared as an onboarding interview",
            exc_info=True,
        )


async def get_next_sequence(session_id: str) -> int:
    """Get the next sequence number for a new message in this session.

    Uses MAX(sequence) + 1 for robustness. Returns 0 if no messages exist.
    More robust than COUNT(*) because it's immune to deleted messages.

    Optimized to select only the sequence column using raw SQL.
    The unique index on (sessionId, sequence) makes this query fast.
    """
    results = await db.query_raw_with_schema(
        'SELECT "sequence" FROM {schema_prefix}"ChatMessage" WHERE "sessionId" = $1 ORDER BY "sequence" DESC LIMIT 1',
        session_id,
    )
    return 0 if not results else results[0]["sequence"] + 1


async def update_tool_message_content(
    session_id: str,
    tool_call_id: str,
    new_content: str,
) -> bool:
    """Update the content of a tool message in chat history.

    Used by background tasks to update pending operation messages with final results.

    Args:
        session_id: The chat session ID.
        tool_call_id: The tool call ID to find the message.
        new_content: The new content to set.

    Returns:
        True if a message was updated, False otherwise.
    """
    try:
        result = await PrismaChatMessage.prisma().update_many(
            where={
                "sessionId": session_id,
                "toolCallId": tool_call_id,
            },
            data={
                "content": sanitize_string(new_content),
            },
        )
        if result == 0:
            logger.warning(
                f"No message found to update for session {session_id}, "
                f"tool_call_id {tool_call_id}"
            )
            return False
        return True
    except Exception as e:
        logger.error(
            f"Failed to update tool message for session {session_id}, "
            f"tool_call_id {tool_call_id}: {e}"
        )
        return False


async def update_message_content_by_sequence(
    session_id: str,
    sequence: int,
    new_content: str,
) -> bool:
    """Update the content of a specific message by its sequence number.

    Used to persist content modifications (e.g. user-context prefix injection)
    to a message that was already saved to the DB.

    Authorization note: session_id is a high-entropy UUID generated at session
    creation time.  Callers (inject_user_context) only receive a session_id
    after the service layer has already validated that the requesting user owns
    the session, so a userId join is not required here.

    Args:
        session_id: The chat session ID.
        sequence: The 0-based sequence number of the message to update.
        new_content: The new content to set.

    Returns:
        True if a message was updated, False otherwise.
    """
    try:
        result = await PrismaChatMessage.prisma().update_many(
            where={"sessionId": session_id, "sequence": sequence},
            data={"content": sanitize_string(new_content)},
        )
        if result == 0:
            logger.warning(
                f"No message found to update for session {session_id}, sequence {sequence}"
            )
            return False
        if result > 1:
            # Defence-in-depth: (sessionId, sequence) is expected to identify
            # at most one message. If we ever hit this branch it indicates a
            # data integrity issue (non-unique sequence numbers within a
            # session) that silently corrupted multiple rows.
            logger.error(
                f"update_message_content_by_sequence touched {result} rows "
                f"for session {session_id}, sequence {sequence} — expected 1"
            )
        return True
    except Exception as e:
        logger.error(
            f"Failed to update message for session {session_id}, sequence {sequence}: {e}"
        )
        return False


# A dream's narrative, the message its session opens with, or *erased* when
# a hard forget has marked the pass (``DreamPass.erasedAt``), in one statement
# that holds the pass's row FOR SHARE: a forget's mark that lands first is
# read here, and one that comes after waits for the insert, which its blank
# of the pass's narratives (``blank_dream_narratives``) then finds. It goes
# only into the pass's own dream session (the pass's owner's, of kind dream,
# naming the pass), which takes a copy of the pass's read set
# (``DREAM_READ_UUIDS``), so a forget finds the narrative once the pass's row
# has aged out; the read set of a pass from before read sets were recorded
# holds ``*``, which the copy keeps. With no row for the pass, or a session
# that is not its own, nothing is written.
_DREAM_NARRATIVE_SQL = """
WITH pass AS (
    SELECT "id", "userId", "erasedAt", "readUuids"
    FROM {schema_prefix}"DreamPass" WHERE "id" = $3 FOR SHARE
),
session AS (
    UPDATE {schema_prefix}"ChatSession" AS s SET
        "metadata" = COALESCE(s."metadata", '{{}}'::jsonb) || jsonb_build_object(
            $7::text, to_jsonb(COALESCE(pass."readUuids", ARRAY[]::text[]))),
        "updatedAt" = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
    FROM pass
    WHERE s."id" = $2 AND s."userId" = pass."userId"
        AND s."metadata"->>'kind' = 'dream'
        AND s."metadata"->>'dream_pass_id' = pass."id"
    RETURNING s."id", pass."erasedAt"
)
INSERT INTO {schema_prefix}"ChatMessage"
    ("id", "sessionId", "role", "sequence", "content", "metadata")
SELECT $1, session."id", 'assistant', 0,
    CASE WHEN session."erasedAt" IS NOT NULL THEN $5 ELSE $4 END,
    $6::jsonb
FROM session
"""

# The key of a dream session's metadata holding its pass's read set, which
# ``ChatSessionMetadata`` leaves out: only the forget's SQL reads it, and
# every write to session metadata after its creation merges keys in SQL.
DREAM_READ_UUIDS = "dream_read_uuids"

# The narratives' blank's own deadline in the database, just under the
# forget's for it (``dream/forget_copies.NARRATIVE_TIMEOUT_SECONDS``).
NARRATIVE_BLANK_STATEMENT_TIMEOUT_MS = 9_000

# The narrative of each of the user's dream sessions a hard forget reached
# ($1): the session of a pass it marked or named ($2), one whose pass read
# what it reached ($3, matched against the session's copy of the read set by
# a hash join, which outlives the pass's row), or one of the forget's scope
# (the account's when $6 is null, else that expert's) that may have read
# anything: its session holds no read set (written before sessions kept
# one) or one holding ``*`` (its pass's, from before read sets were
# recorded: ``data/dream_pass_models.UNKNOWN_READS``). A narrative already
# blank is not written again.
_BLANK_NARRATIVES_SQL = """
WITH reached AS (
    SELECT DISTINCT uuid FROM unnest($3::text[]) AS reached(uuid)
),
dream AS (
    SELECT s."id", s."metadata", s."expertId"
    FROM {schema_prefix}"ChatSession" AS s
    WHERE s."userId" = $1 AND s."metadata"->>'kind' = 'dream'
),
hit AS (
    SELECT "id" FROM dream
    WHERE "metadata"->>'dream_pass_id' IN (SELECT unnest($2::text[]))
    UNION
    SELECT dream."id"
    FROM dream,
        jsonb_array_elements_text(CASE
            WHEN jsonb_typeof(dream."metadata"->$5::text) = 'array'
            THEN dream."metadata"->$5::text ELSE '[]'::jsonb END) AS read(uuid)
    WHERE read.uuid IN (SELECT uuid FROM reached)
    UNION
    SELECT "id" FROM dream
    WHERE "expertId" IS NOT DISTINCT FROM $6::text
        AND (jsonb_typeof("metadata"->$5::text) IS DISTINCT FROM 'array'
            OR "metadata"->$5::text @> '["*"]'::jsonb)
)
UPDATE {schema_prefix}"ChatMessage" AS m SET "content" = $4
WHERE m."sessionId" IN (SELECT "id" FROM hit)
    AND m."sequence" = 0 AND m."role" = 'assistant'
    AND m."content" IS DISTINCT FROM $4
"""


async def add_dream_narrative(
    session_id: str, pass_id: str, content: str, erased: str
) -> bool:
    """Open pass *pass_id*'s dream session *session_id* with its narrative
    *content*, or *erased* once a hard forget has marked the pass
    (``_DREAM_NARRATIVE_SQL``, ``dream/apply._write_dream_summary_message``).
    ``False``, logged, when nothing was written: the pass has no row, or the
    session is not its own."""
    written = await db.execute_raw_with_schema(
        _DREAM_NARRATIVE_SQL,
        str(uuid.uuid4()),
        session_id,
        pass_id,
        sanitize_string(content),
        sanitize_string(erased),
        dumps({"dream_pass_id": pass_id}),
        DREAM_READ_UUIDS,
    )
    if not written:
        logger.warning(
            f"Dream pass {pass_id}: no record of it, or session {session_id} is "
            "not its dream session; its narrative is not written"
        )
    return written > 0


async def blank_dream_narratives(
    user_id: str,
    expert_id: str | None,
    pass_ids: list[str],
    reached: list[str],
    placeholder: str,
) -> int:
    """Replace with *placeholder*, for a hard forget in *user_id*'s scope of
    *expert_id* (the account's when ``None``) (``dream/forget_copies.py``),
    the narrative of each of the user's dream sessions for *pass_ids*, whose
    pass read one of the *reached* uuids, or of the scope with no record of
    what its pass read (the assistant message a dream opens its session
    with, ``dream/apply._write_dream_summary_message``); how many changed.
    The rest of the session is the user's chat with it, which no forget
    reaches. Raises when the statement runs past
    ``NARRATIVE_BLANK_STATEMENT_TIMEOUT_MS``."""
    if not pass_ids and not reached:
        return 0
    async with db.bounded_transaction(NARRATIVE_BLANK_STATEMENT_TIMEOUT_MS) as tx:
        return await db.execute_raw_with_schema(
            _BLANK_NARRATIVES_SQL,
            user_id,
            pass_ids,
            reached,
            sanitize_string(placeholder),
            DREAM_READ_UUIDS,
            expert_id,
            client=tx,
        )


async def update_chat_message_stamps(
    session_id: str,
    sequence: int,
    model: str | None,
    routing_source: str | None,
    llm_auth_provider: str | None = None,
    llm_credential_id: str | None = None,
    trace_id: str | None = None,
    add_metadata: dict[str, Any] | None = None,
) -> bool:
    """Back-fill the execution stamps on an already-persisted message row.

    Mid-turn flushes persist assistant rows (assigning sequences) BEFORE
    the end-of-turn stamping runs; this repairs those rows so the
    analytics columns survive in the DB. Same mechanism and authorization
    reasoning as ``update_chat_message_tool_calls``.

    The route and the trace are written only when known. Passing None for the
    route would blank a row that a previous stamp already got right,
    which is precisely the rewriting of history per-turn segments exist to
    prevent. *add_metadata* is merged into the row's metadata, which others
    write to as well.
    """
    data: ChatMessageUpdateInput = {
        "model": model,
        "routingSource": routing_source,
    }
    if llm_auth_provider is not None:
        data["llmAuthProvider"] = llm_auth_provider
    if llm_credential_id is not None:
        data["llmCredentialId"] = llm_credential_id
    if trace_id is not None:
        data["traceId"] = trace_id
    if add_metadata:
        await db.execute_raw_with_schema(
            'UPDATE {schema_prefix}"ChatMessage" SET "metadata" = '
            "COALESCE(\"metadata\", '{{}}'::jsonb) || $3::jsonb "
            'WHERE "sessionId" = $1 AND "sequence" = $2',
            session_id,
            sequence,
            dumps(add_metadata),
        )
    result = await PrismaChatMessage.prisma().update(
        where={"sessionId_sequence": {"sessionId": session_id, "sequence": sequence}},
        data=data,
    )
    if not result:
        logger.warning(
            f"No message found to update stamps for session "
            f"{session_id}, sequence {sequence}"
        )
        return False
    return True


async def update_chat_message_tool_calls(
    session_id: str,
    sequence: int,
    tool_calls: list[dict[str, Any]],
) -> bool:
    """Back-fill ``toolCalls`` on an already-persisted message row.

    The streaming flush can persist an assistant row (assigning its sequence)
    before the turn's tool_use blocks arrive; this updates the row so the tool
    activity survives in session history. Same authorization reasoning as
    ``update_message_content_by_sequence``.

    Returns:
        True if a message was updated, False if no row matched.

    Raises:
        Propagates Prisma/connection errors — the caller (the back-fill
        loop in ``_save_session_to_db``) owns the retry policy.
    """
    result = await PrismaChatMessage.prisma().update(
        where={"sessionId_sequence": {"sessionId": session_id, "sequence": sequence}},
        data={"toolCalls": SafeJson(tool_calls)},
    )
    if not result:
        logger.warning(
            f"No message found to update tool_calls for session "
            f"{session_id}, sequence {sequence}"
        )
        return False
    return True


async def set_turn_duration(session_id: str, duration_ms: int) -> None:
    """Set durationMs on the last assistant message in a session.

    Updates the Redis cache in-place instead of invalidating it.
    Invalidation would delete the key, creating a window where concurrent
    ``get_chat_session`` calls re-populate the cache from DB — potentially
    with stale data if the DB write from the previous turn hasn't propagated.
    This race caused duplicate user messages on the next turn.
    """
    last_msg = await PrismaChatMessage.prisma().find_first(
        where={"sessionId": session_id, "role": "assistant"},
        order={"sequence": "desc"},
    )
    if last_msg:
        await PrismaChatMessage.prisma().update(
            where={"id": last_msg.id},
            data={"durationMs": duration_ms},
        )
        # Update cache in-place rather than invalidating to avoid a
        # race window where the empty cache gets re-populated with
        # stale data by a concurrent get_chat_session call.
        session = await get_chat_session_cached(session_id)
        if session and session.messages:
            for msg in reversed(session.messages):
                if msg.role == "assistant":
                    msg.duration_ms = duration_ms
                    break
            await cache_chat_session(session)


# Session lifecycle primitives.  Callers pass the ``CHAT_STATUS_*``
# constants from ``model``.  Counting and listing by ``chatStatus``
# covers both the per-user soft running cap (status='running') and the
# cross-session queue (status='queued').  Adding a new state is a
# code-only change at call sites.


async def count_chat_sessions_by_status(*, user_id: str, status: str) -> int:
    """Count user's ChatSession rows whose ``chatStatus`` matches."""
    return await PrismaChatSession.prisma().count(
        where={"userId": user_id, "chatStatus": status},
    )


async def list_chat_sessions_by_status(
    *, user_id: str, status: str
) -> list[ChatSessionInfo]:
    """User's ChatSession rows with the given status, oldest-first.

    Returns application-model :class:`ChatSessionInfo` instances so the
    function is RPC-safe — ``mark_session_completed`` invokes the
    dispatcher from the CoPilotExecutor subprocess (no direct Prisma
    connection), and ``DatabaseManagerAsyncClient``'s response
    serializer rejects raw Prisma rows."""
    rows = await PrismaChatSession.prisma().find_many(
        where={"userId": user_id, "chatStatus": status},
        order={"updatedAt": "asc"},
    )
    return [ChatSessionInfo.from_db(r) for r in rows]


async def list_chat_session_users_by_status(
    *, organization_id: str, status: str
) -> list[str]:
    """The users with a ChatSession of the given status in
    *organization_id*, each once: whose queues a change to the organization's
    plan can move. Grouped in the database, so it returns one row a user
    rather than every matching session."""
    rows = await PrismaChatSession.prisma().group_by(
        by=["userId"],
        where={"organizationId": organization_id, "chatStatus": status},
    )
    return [row["userId"] for row in rows]


async def list_recent_chat_sessions(
    *,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    expert_id: str | None = None,
    status: str | None = None,
    limit: int = 50,
    skip: int = 0,
    experts_elsewhere: dict[str, str | None] | None = None,
) -> list[ChatSessionInfo]:
    """The user's most recently active sessions, newest first.

    Backs ``find_session``. Scoped to ``user_id`` in the query itself, so
    another user's session is invisible rather than merely unlisted.
    ``organization_id`` is matched exactly, with none of the carve-outs of
    ``_own_org_scope``: this read feeds one session's data into another, and
    that must not cross organizations. ``None`` matches untagged rows only. The
    expert and status filters are applied in the query too, so ``limit``
    bounds the matches rather than the rows scanned — filtering them in
    Python would silently drop matches older than the window. ``skip`` pages
    the caller past rows it has already looked at, for the one filter that
    cannot move into the query (``task`` reads the metadata JSON). Only the
    exact organization and team are listed, with the private sessions with
    ``experts_elsewhere`` (expert id to team id or None), each in its expert's team
    or in none with it: a chat reaches no others of another workspace.
    """
    where: ChatSessionWhereInput = {
        "userId": user_id,
        "organizationId": organization_id,
        "archivedAt": None,
    }
    if experts_elsewhere:
        where["OR"] = [
            {"teamId": team_id},
            *(
                ChatSessionWhereInput(expertId=expert, teamId=team, isMultiplayer=False)
                for expert, team in experts_elsewhere.items()
            ),
        ]
    else:
        where["teamId"] = team_id
    if expert_id:
        where["expertId"] = expert_id
    if status:
        where["chatStatus"] = status
    rows = await PrismaChatSession.prisma().find_many(
        where=where,
        order={"updatedAt": "desc"},
        take=limit,
        skip=skip,
    )
    return [ChatSessionInfo.from_db(r) for r in rows]


async def has_message_from_session(session_id: str, from_session_id: str) -> bool:
    """Whether *from_session_id* sent *session_id* a message, by the server's stamp
    on it. Reads the stored messages, so it finds one a long chat no longer loads."""
    [found] = await db.query_raw_with_schema(
        """
        SELECT EXISTS (
            SELECT 1 FROM {schema_prefix}"ChatMessage"
             WHERE "sessionId" = $1 AND "role" = 'user'
               AND "metadata"->>'from_session_id' = $2
        ) AS "found"
        """,
        session_id,
        from_session_id,
    )
    return bool(found["found"])


async def get_latest_user_message_in_session(
    session_id: str,
) -> ChatMessage | None:
    """Return the most recent ``role='user'`` ChatMessage in the given
    session, or ``None`` if there are none.  Used by the queue dispatcher
    to recover the submit-time payload from ``metadata`` when promoting
    a queued session."""
    row = await PrismaChatMessage.prisma().find_first(
        where={"sessionId": session_id, "role": "user"},
        order={"sequence": "desc"},
    )
    return ChatMessage.from_db(row) if row else None


# On every row ``turn_queue.enqueue_turn`` writes, and on no other assistant's.
_QUEUED_ROW_KEY = "cost_context"


async def get_queued_chat_message(session_id: str) -> ChatMessage | None:
    """The row a queued session is queued for: its newest user message, or a
    newer assistant row the queue wrote, for a turn queued without one."""
    row_id = await _queued_row_id(session_id)
    if row_id is None:
        return None
    row = await PrismaChatMessage.prisma().find_unique(where={"id": row_id})
    return ChatMessage.from_db(row) if row else None


async def _queued_row_id(session_id: str, client: Prisma | None = None) -> str | None:
    rows = await db.query_raw_with_schema(
        'SELECT "id" FROM {schema_prefix}"ChatMessage" WHERE "sessionId" = $1 '
        'AND ("role" = \'user\' OR "metadata" -> $2 IS NOT NULL) '
        'ORDER BY "sequence" DESC LIMIT 1',
        session_id,
        _QUEUED_ROW_KEY,
        client=client,
    )
    return rows[0]["id"] if rows else None


async def get_chat_session_status(session_id: str) -> str | None:
    """Return ``ChatSession.chatStatus`` for ``session_id``, or ``None``
    if the row doesn't exist.  Used by in-flight gates that need to
    distinguish queued from running (the CAS-only ``update`` path can't
    tell them apart on its own)."""
    row = await PrismaChatSession.prisma().find_unique(where={"id": session_id})
    return row.chatStatus if row else None


async def claim_chat_session(session_id: str, user_id: str) -> ChatSessionInfo:
    """*session_id*, once it is *user_id*'s. Every chat has its user
    (`ChatSession.userId` is required), so none is left to claim: a chat of
    the caller's own is theirs already, and anyone else's is refused."""
    row = await PrismaChatSession.prisma().find_unique(where={"id": session_id})
    if row is None:
        raise NotFoundError(f"Session {session_id} not found")
    if row.userId != user_id:
        raise NotAuthorizedError(f"Not authorized to claim session {session_id}")
    return ChatSessionInfo.from_db(row)


async def admit_chat_session_turn(
    *, session_id: str, user_id: str, expect_status: str, capacity: int
) -> Literal["admitted", "full", "busy"]:
    """Flip the session ``expect_status`` → running while the user has fewer
    than ``capacity`` running: ``"full"`` at the cap, ``"busy"`` when the
    session is not in ``expect_status``.

    The count precedes the flip inside one per-user lock, and relies on READ
    COMMITTED (Postgres's default) to see every flip committed before the lock.
    The read, the count and the flip are one statement after the lock, so the
    admit costs two round trips besides its begin and commit.
    """
    async with db.transaction() as tx:
        # execute_raw, not query_raw: pg_advisory_xact_lock returns void.
        await tx.execute_raw(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            f"copilot-turns:{user_id}",
        )
        # Its own statement, never folded into the lock's: a statement's
        # snapshot is taken when it starts, so only one that starts once the
        # lock is held sees the admits committed while it waited.
        rows = await db.query_raw_with_schema(
            _ADMIT_TURN_QUERY,
            session_id,
            user_id,
            expect_status,
            CHAT_STATUS_RUNNING,
            capacity,
            client=tx,
        )
    row = rows[0]
    if row["status"] != expect_status:
        return "busy"
    if row["running"] >= capacity:
        return "full"
    # The flip re-checks the status: a transition outside this lock (a cancel)
    # may have moved the row since the statement's snapshot.
    return "admitted" if row["flipped"] else "busy"


# The session's status (NULL when it isn't the user's), the user's running
# count and the conditional flip, read and written against one snapshot.
# statement_timestamp(), not NOW() or CURRENT_TIMESTAMP: both are when the
# transaction began, before the lock wait, and a running row stamped that far
# back can look like an orphan to the stale-slot releases
# (``active_turns.ORPHAN_RUNNING_RESET_SECONDS``). The flip also drops the
# previous turn's recorded identity, so a newly admitted slot never inherits
# its cleanup.
_ADMIT_TURN_QUERY = """
WITH session_row AS (
    SELECT "chatStatus"::text AS status
    FROM {schema_prefix}"ChatSession"
    WHERE "id" = $1 AND "userId" = $2
), running AS (
    SELECT COUNT(*)::int AS count
    FROM {schema_prefix}"ChatSession"
    WHERE "userId" = $2 AND "chatStatus" = $4::{schema_prefix}"ChatSessionStatus"
), flipped AS (
    UPDATE {schema_prefix}"ChatSession"
    SET "chatStatus" = $4::{schema_prefix}"ChatSessionStatus",
        "updatedAt" = statement_timestamp(),
        "metadata" = COALESCE("metadata", '{{}}'::jsonb) - '_active_turn_id'
    WHERE "id" = $1 AND "userId" = $2
        AND "chatStatus" = $3::{schema_prefix}"ChatSessionStatus"
        AND (SELECT count FROM running) < $5
    RETURNING "id"
)
SELECT
    (SELECT status FROM session_row) AS status,
    (SELECT count FROM running) AS running,
    EXISTS (SELECT 1 FROM flipped) AS flipped
"""


async def record_chat_session_turn(session_id: str, user_id: str, turn_id: str) -> bool:
    """Persist the dispatched turn's identity independently of Redis stream TTLs.

    Admission clears the identity, so one admission records one turn: a
    dispatcher that stalled until orphan recovery freed its slot finds the
    successor's identity in place and refuses itself instead of overwriting it.
    """
    return bool(
        await db.execute_raw_with_schema(
            """UPDATE {schema_prefix}"ChatSession" SET metadata=
            COALESCE(metadata,'{{}}'::jsonb) || jsonb_build_object('_active_turn_id',$3::text),
            "updatedAt"=CURRENT_TIMESTAMP
            WHERE id=$1 AND "userId"=$2 AND "chatStatus"='running'
              AND metadata->>'_active_turn_id' IS NULL """,
            session_id,
            user_id,
            turn_id,
        )
    )


async def update_chat_session_status(
    *,
    session_id: str,
    status: str,
    expect_status: str | None = None,
    user_id: str | None = None,
) -> bool:
    """Update ``ChatSession.chatStatus`` to ``status``.

    Pass ``expect_status`` to CAS-gate the update on the current
    value — required for race-safe cancel/claim/restore (so two
    concurrent transitions can't both win).  Pass ``user_id`` to
    enforce ownership in the same statement (used by the user-initiated
    cancel path).  Returns True iff the row was matched and updated.
    """
    where: ChatSessionWhereInput = {"id": session_id}
    if expect_status is not None:
        where["chatStatus"] = expect_status
    if user_id is not None:
        where["userId"] = user_id
    updated = await PrismaChatSession.prisma().update_many(
        where=where, data={"chatStatus": status}
    )
    return updated > 0


async def close_queued_chat_turn(
    *,
    session_id: str,
    message_id: str,
    route: str,
    closing_id: str,
    content: str,
    metadata: dict[str, Any],
) -> bool:
    """Close the queued turn of *message_id* (:func:`get_queued_chat_message`): save *content* as the
    assistant row *closing_id* and flip the session queued → idle, both or
    neither. False, changing nothing, unless the session is queued for that very
    message on the connection *route*, so a closer that acts late never touches a
    turn that started, a newer message, or one moved to another connection. True again on a resend of a call
    that went through, unless the session has been queued again since.
    """
    async with db.transaction() as tx:
        # Holds off every change of status or connection until this commits.
        rows = await db.query_raw_with_schema(
            'SELECT "chatStatus"::text AS status, '
            "COALESCE(\"metadata\"->>'llm_auth_provider', 'platform') AS route "
            'FROM {schema_prefix}"ChatSession" WHERE "id" = $1 FOR UPDATE',
            session_id,
            client=tx,
        )
        if not rows:
            return False
        if rows[0]["status"] != CHAT_STATUS_QUEUED:
            closed = await PrismaChatMessage.prisma(tx).find_first(
                where={"id": closing_id, "sessionId": session_id}
            )
            return closed is not None
        # Sequence first: a message saved after this read takes it, and the
        # insert below then fails instead of landing behind that message.
        newest = await PrismaChatMessage.prisma(tx).find_first(
            where={"sessionId": session_id}, order={"sequence": "desc"}
        )
        if (
            newest is None
            or rows[0]["route"] != route
            or await _queued_row_id(session_id, tx) != message_id
        ):
            return False
        await PrismaChatSession.prisma(tx).update_many(
            where={"id": session_id}, data={"chatStatus": CHAT_STATUS_IDLE}
        )
        await PrismaChatMessage.prisma(tx).create(
            data={
                "id": closing_id,
                "Session": {"connect": {"id": session_id}},
                "role": "assistant",
                "sequence": newest.sequence + 1,
                "content": sanitize_string(content),
                "metadata": SafeJson(metadata),
            }
        )
    return True


async def _default_route_metadata(
    user_id: str, *, organization_id: str | None = None, origin: str | None = None
) -> ChatSessionMetadata:
    """Session metadata carrying the user's default connection.

    These sessions exist to hold an outbound message, but the user replies in
    them — so they start on the same connection a chat the user opened
    themselves would, instead of silently falling back to the platform route.

    ``origin`` is passed through for the sessions a user is meant to type into,
    which have to declare themselves interactive.
    """
    llm_auth_provider, llm_credential_id = await resolve_default_chat_route(
        user_id, organization_id=organization_id
    )
    fields: dict[str, object] = {
        "llm_auth_provider": llm_auth_provider,
        "llm_credential_id": llm_credential_id,
    }
    if origin is not None:
        fields["origin"] = origin
    return ChatSessionMetadata(**fields)


async def append_expert_run_message(
    user_id: str,
    expert_id: str,
    content: str,
    message_id: str,
    organization_id: str,
    team_id: str | None,
    metadata: dict[str, Any] | None = None,
    session_id: str | None = None,
) -> str | None:
    """Post an assistant message into the expert's latest thread, creating a
    thread when none exists — run results land in her workspace, not a void.

    With *session_id*, the message goes into that one chat of theirs with the
    expert, or nowhere when it is gone.

    Deduplicates on *message_id* (deterministic per event at the caller), so
    executor retries and double-fires never produce duplicate posts.
    ``metadata`` rides on the row's JSONB bag so the thread can render a
    structured work card; ``None`` keeps legacy posts rendering as plain text.
    Returns the session id the message landed in, or None when none was written.
    """
    if not organization_id:
        raise NotAuthorizedError("Expert messages require an organization scope")

    existing = await PrismaChatMessage.prisma().find_unique(where={"id": message_id})
    if existing is not None:
        return None

    where: ChatSessionWhereInput = {
        "userId": user_id,
        "expertId": expert_id,
        "organizationId": organization_id,
        "teamId": team_id,
    }
    if session_id is not None:
        where["id"] = session_id
    session = await PrismaChatSession.prisma().find_first(
        where=where, order={"updatedAt": "desc"}
    )
    if session is not None:
        session_id = session.id
    elif session_id is not None:
        return None
    else:
        created = await create_chat_session(
            session_id=str(uuid.uuid4()),
            user_id=user_id,
            expert_id=expert_id,
            organization_id=organization_id,
            team_id=team_id,
            metadata=await _default_route_metadata(
                user_id, organization_id=organization_id
            ),
        )
        session_id = created.session_id

    # Same Redis NX lock as turn_queue.append_and_save_message: the
    # sequence read + insert must not interleave with a concurrent turn
    # writer picking the same sequence and PK-colliding on
    # (sessionId, sequence).
    async with _get_session_lock(session_id):
        try:
            await add_chat_message(
                session_id=session_id,
                role="assistant",
                sequence=await get_next_sequence(session_id),
                content=content,
                message_id=message_id,
                metadata=metadata,
            )
        except UniqueViolationError as e:
            if is_duplicate_chat_message_id_error(e):
                return None
            # Reachable only in lock-degraded mode (Redis down yields the
            # lock without acquiring); one retry with a fresh sequence is
            # enough at this write volume.
            await add_chat_message(
                session_id=session_id,
                role="assistant",
                sequence=await get_next_sequence(session_id),
                content=content,
                message_id=message_id,
                metadata=metadata,
            )
    # The chat page reads the session through the Redis cache: drop a copy
    # from before this post, or the post shows only once the copy expires.
    await invalidate_session_cache(session_id)
    return session_id


async def append_session_message(
    session_id: str,
    user_id: str,
    content: str,
    message_id: str,
    metadata: dict[str, Any] | None = None,
) -> bool:
    """Post an assistant message into one chat the user owns, between turns.

    For a note about that chat, such as why its scheduled run was skipped.
    Unlike ``append_expert_run_message`` this never creates or re-targets a
    session: a note about a chat belongs in that chat or nowhere. Returns False
    when the chat is gone or not the user's, or when *message_id* was already
    written (deterministic at the caller, so a double fire posts once).
    """
    if await PrismaChatMessage.prisma().find_unique(where={"id": message_id}):
        return False
    session = await PrismaChatSession.prisma().find_first(
        where={"id": session_id, "userId": user_id}
    )
    if session is None:
        return False

    async def write_with_fresh_sequence() -> None:
        await add_chat_message(
            session_id=session_id,
            role="assistant",
            sequence=await get_next_sequence(session_id),
            content=content,
            message_id=message_id,
            metadata=metadata,
        )

    # Same Redis NX lock as append_expert_run_message: the sequence read and
    # the insert must not interleave with a turn writing the same sequence.
    async with _get_session_lock(session_id):
        try:
            await write_with_fresh_sequence()
        except UniqueViolationError as e:
            if is_duplicate_chat_message_id_error(e):
                return False
            # Reachable only in lock-degraded mode (Redis down yields the
            # lock without acquiring); one retry with a fresh sequence is
            # enough at this write volume.
            await write_with_fresh_sequence()
    # The next turn and the chat page load the session through the Redis cache
    # first; a stale copy would hide the row just written.
    await invalidate_session_cache(session_id)
    return True


async def append_plain_session_message(
    user_id: str,
    content: str,
    message_id: str,
    metadata: dict[str, Any] | None = None,
    title: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> str | None:
    """Deliver an assistant message in a new, non-expert Otto chat.

    Each distinct message gets its own chat, in the organization and team
    scope given (the personal org's default team by default). Deduplicates on
    *message_id* so retries and double-fires create neither duplicate posts nor
    empty chats. Returns the new session id, or None when deduped.
    """
    existing = await PrismaChatMessage.prisma().find_unique(where={"id": message_id})
    if existing is not None:
        return None

    session_id = str(uuid.uuid4())
    # The route is the one the caller's scope gives: with no org, the user's
    # own default connection, never one of a business ambient to the call.
    route = await _default_route_metadata(
        user_id, organization_id=organization_id, origin="interactive"
    )
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )
    data = _chat_session_create_input(
        session_id=session_id,
        user_id=user_id,
        organization_id=organization_id,
        team_id=team_id,
        expert_id=None,
        metadata=route,
    )
    message: ChatMessageCreateWithoutRelationsInput = {
        "id": message_id,
        "role": "assistant",
        "sequence": 0,
        "content": sanitize_string(content),
    }
    if metadata is not None:
        message["metadata"] = SafeJson(metadata)
    if title is not None:
        data["title"] = sanitize_string(title)
    data["Messages"] = {"create": message}

    # The nested write is atomic: a duplicate message rolls back its new chat too.
    try:
        await PrismaChatSession.prisma().create(data=data)
    except UniqueViolationError:
        # Nested writes report only "id", without naming the conflicting model.
        if await PrismaChatMessage.prisma().find_unique(where={"id": message_id}):
            return None
        raise
    return session_id
