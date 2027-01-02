"""Which background record a poll of a child chat should read."""

import json
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from backend.copilot.background_task import BackgroundChildResult, BackgroundTask
from backend.copilot.model import ChatMessage
from backend.data import db


class _MessageId(BaseModel):
    id: str


class _TurnWindow(BaseModel):
    """The recorded turn's window: from its launch row to the next user row
    after its answer, if any."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    written_from: datetime
    written_until: datetime | None = None


class _RecordedRow(_TurnWindow):
    """A row of the recorded turn, with the turn's window."""

    role: str
    content: str | None = None
    tool_calls: Any = None
    tool_call_id: str | None = None
    metadata: Any = None


def _tool_calls_of(raw: Any) -> list[dict[str, Any]]:
    """The tool calls a persisted assistant row carries, however the driver
    returned the JSON column."""
    calls = json.loads(raw) if isinstance(raw, str) else raw
    return [call for call in (calls or []) if isinstance(call, dict)]


def _result_of(row: _RecordedRow) -> ChatMessage:
    metadata = row.metadata
    return ChatMessage(
        role=row.role,
        content=row.content,
        tool_call_id=row.tool_call_id,
        metadata=json.loads(metadata) if isinstance(metadata, str) else metadata,
    )


async def _later_delegation_after(task: BackgroundTask, session_id: str) -> bool:
    """True when a later user row is a new spawn on this reused thread.

    A plain later message, a session-to-session note, or a clarification
    drained during the recorded turn stays out of this check so polling
    still returns the background answer. A later spawn stamps
    ``tool_call_id`` ``delegate:<parent>``, ``sub:<parent>``, or
    ``handoff:<parent>``. ``from_session_id`` alone is not a spawn: every
    session message carries it.
    """
    if task.result_sequence is not None:
        later = await db.query_raw_with_schema(
            """SELECT id FROM {schema_prefix}"ChatMessage"
            WHERE "sessionId"=$1 AND role='user' AND sequence>$2
              AND (
                metadata->>'tool_call_id' LIKE 'delegate:%'
                OR metadata->>'tool_call_id' LIKE 'sub:%'
                OR metadata->>'tool_call_id' LIKE 'handoff:%'
              )
            LIMIT 1""",
            session_id,
            task.result_sequence,
            model=_MessageId,
        )
    else:
        later = await db.query_raw_with_schema(
            """SELECT next.id FROM {schema_prefix}"ChatMessage" launch
            JOIN {schema_prefix}"ChatMessage" next
              ON next."sessionId"=launch."sessionId"
             AND next.role='user' AND next.sequence>launch.sequence
            WHERE launch.id=$1
              AND (
                next.metadata->>'tool_call_id' LIKE 'delegate:%'
                OR next.metadata->>'tool_call_id' LIKE 'sub:%'
                OR next.metadata->>'tool_call_id' LIKE 'handoff:%'
              )
            LIMIT 1""",
            task.child_turn_id,
            model=_MessageId,
        )
    return bool(later)


async def _task_for_poll(session_id: str, user_id: str) -> BackgroundTask | None:
    tasks = await db.query_raw_with_schema(
        """SELECT * FROM {schema_prefix}"ChatBackgroundTask"
        WHERE "userId"=$1 AND "childSessionId"=$2
        ORDER BY "createdAt" DESC""",
        user_id,
        session_id,
        model=BackgroundTask,
    )
    inflight = next((row for row in tasks if row.outcome is None), None)
    if inflight is not None:
        return inflight
    if not tasks:
        return None
    latest = tasks[0]
    # A later foreground delegation owns the thread; polling then reads that
    # turn. Other later rows leave the recorded background answer in place.
    if await _later_delegation_after(latest, session_id):
        return None
    return latest


async def _task_by_id(
    task_id: str, session_id: str, user_id: str
) -> BackgroundTask | None:
    rows = await db.query_raw_with_schema(
        """SELECT * FROM {schema_prefix}"ChatBackgroundTask"
        WHERE id=$1 AND "userId"=$2 AND "childSessionId"=$3""",
        task_id,
        user_id,
        session_id,
        model=BackgroundTask,
    )
    return rows[0] if rows else None


async def background_child_result(
    session_id: str, user_id: str, task_id: str | None = None
) -> BackgroundChildResult | None:
    """A background child's recorded state. None for a chat that is not a
    background child, or whose latest turn is no longer that record; an
    outcome of None while the child's turn has not been recorded; otherwise
    the answer and tool calls of that turn, read up to the row recorded when
    it ended, and the window the turn's files were written in. *task_id*
    pins the read to the task a completion wake named."""
    task = (
        await _task_by_id(task_id, session_id, user_id)
        if task_id
        else await _task_for_poll(session_id, user_id)
    )
    if task is None:
        return None
    if task.outcome is None:
        return BackgroundChildResult(parent_session_id=task.parent_session_id)
    if task.result_sequence is None:
        windows = await db.query_raw_with_schema(
            """SELECT launch."createdAt" AS "writtenFrom", (
                SELECT min(next."createdAt") FROM {schema_prefix}"ChatMessage" next
                WHERE next."sessionId"=$1 AND next.role='user'
                  AND next.sequence>launch.sequence
              ) AS "writtenUntil"
            FROM {schema_prefix}"ChatMessage" launch WHERE launch.id=$2""",
            session_id,
            task.child_turn_id,
            model=_TurnWindow,
        )
        window = windows[0] if windows else None
        return BackgroundChildResult(
            outcome=task.outcome,
            written_from=window.written_from if window else None,
            written_until=window.written_until if window else None,
            parent_session_id=task.parent_session_id,
        )
    rows = await db.query_raw_with_schema(
        """SELECT message.role, message.content, message."toolCalls",
          message."toolCallId", message.metadata,
          launch."createdAt" AS "writtenFrom", (
            SELECT min(next."createdAt") FROM {schema_prefix}"ChatMessage" next
            WHERE next."sessionId"=$1 AND next.role='user' AND next.sequence>$3
          ) AS "writtenUntil"
        FROM {schema_prefix}"ChatMessage" message
        JOIN {schema_prefix}"ChatMessage" launch ON launch.id=$2
        WHERE message."sessionId"=$1 AND message.role IN ('assistant','tool','user')
          AND message.sequence>launch.sequence
          -- The results of the answer row's own calls follow it.
          AND (message.sequence<=$3 OR (message.role='tool' AND NOT EXISTS (
            SELECT 1 FROM {schema_prefix}"ChatMessage" other
            WHERE other."sessionId"=$1 AND other.role<>'tool'
              AND other.sequence>$3 AND other.sequence<message.sequence
          )))
        ORDER BY message.sequence""",
        session_id,
        task.child_turn_id,
        task.result_sequence,
        model=_RecordedRow,
    )
    said = [row for row in rows if row.role == "assistant"]
    return BackgroundChildResult(
        outcome=task.outcome,
        response_text=(said[-1].content or "") if said else "",
        tool_calls=[call for row in said for call in _tool_calls_of(row.tool_calls)],
        turn_results=[_result_of(row) for row in rows if row.role != "assistant"],
        written_from=rows[0].written_from if rows else None,
        written_until=rows[0].written_until if rows else None,
        parent_session_id=task.parent_session_id,
    )
