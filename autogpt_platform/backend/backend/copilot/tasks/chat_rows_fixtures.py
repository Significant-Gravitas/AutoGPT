"""Saved chat rows for tests of tasks, shaped the way both engines save them.

An assistant row carries its tool calls as ``{"id", "type": "function",
"function": {"name", "arguments": <JSON string>}}``; the tool row answers by
``tool_call_id`` with the tool's JSON (or the CLI's plain text for
``TodoWrite`` in the SDK engine).
"""

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from prisma.models import ChatMessage as PrismaChatMessage

from backend.copilot.expert_kickoff import (
    EXPERT_KICKOFF_PROMPT,
    expert_kickoff_metadata,
)
from backend.copilot.model import ChatMessage
from backend.util.json import SafeJson

BASE_TIME = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)
# A turn's end after every row these fixtures save: the keeper reads them all.
TURN_ENDED = BASE_TIME + timedelta(days=1)


def at(sequence: int) -> datetime:
    """A creation time that grows with the sequence, one second apart."""
    return BASE_TIME + timedelta(seconds=sequence)


def user_row(sequence: int, text: str, **metadata: Any) -> ChatMessage:
    return ChatMessage(
        id=f"msg-{sequence}",
        role="user",
        content=text,
        sequence=sequence,
        created_at=at(sequence),
        metadata=metadata or None,
    )


def assistant_row(sequence: int, text: str = "", **metadata: Any) -> ChatMessage:
    return ChatMessage(
        id=f"msg-{sequence}",
        role="assistant",
        content=text,
        sequence=sequence,
        created_at=at(sequence),
        metadata=metadata or None,
    )


def call_row(
    sequence: int, call_id: str, name: str, args: dict[str, Any]
) -> ChatMessage:
    """An assistant row making one tool call."""
    return ChatMessage(
        id=f"msg-{sequence}",
        role="assistant",
        content="",
        sequence=sequence,
        created_at=at(sequence),
        tool_calls=[
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    )


def tool_row(sequence: int, call_id: str, result: dict[str, Any] | str) -> ChatMessage:
    return ChatMessage(
        id=f"msg-{sequence}",
        role="tool",
        content=result if isinstance(result, str) else json.dumps(result),
        tool_call_id=call_id,
        sequence=sequence,
        created_at=at(sequence),
    )


def todos(*items: tuple[str, str]) -> dict[str, Any]:
    """``TodoWrite`` arguments: ``(content, status)`` pairs."""
    return {
        "todos": [
            {"content": content, "activeForm": content, "status": status}
            for content, status in items
        ]
    }


def todo_call(
    sequence: int, call_id: str, *items: tuple[str, str]
) -> list[ChatMessage]:
    """A ``TodoWrite`` call and its (baseline) answer."""
    return [
        call_row(sequence, call_id, "TodoWrite", todos(*items)),
        tool_row(
            sequence + 1,
            call_id,
            {"type": "todo_write", "message": "Task list updated.", "todos": []},
        ),
    ]


def kickoff_row(sequence: int, expert_id: str = "expert-1") -> ChatMessage:
    """The hidden instruction the server sends a new hire's chat first."""
    return user_row(
        sequence, EXPERT_KICKOFF_PROMPT, **expert_kickoff_metadata(expert_id)
    )


def onboarding_card(
    sequence: int, call_id: str, *, refused: bool = False
) -> list[ChatMessage]:
    """A new hire's opening question card (``expert_onboarding``) and its
    answer: the card, or the tool's refusal."""
    question = {"question": "Which outcome should I start with?", "keyword": "start"}
    card = {
        "type": "expert_onboarding",
        "message": question["question"],
        "expert_id": "expert-1",
        "greeting": "Hi, I'm Riley.",
        "steps": [question | {"options": ["Weekly digest", "Churn report"]}],
    }
    answer = {"type": "error", "message": "Already opened."} if refused else card
    return [
        call_row(sequence, call_id, "expert_onboarding", {"greeting": "Hi"}),
        tool_row(sequence + 1, call_id, answer),
    ]


# What the onboarding card sends when the person answers on it.
ONBOARDING_ANSWER = (
    "**Here are my answers:**\n\n> Which outcome should I start with?\n\n"
    "Weekly digest\n\nPlease proceed."
)
# What the onboarding card's "Skip questions" sends (the frontend's
# ``SKIP_MESSAGE``, word for word).
SKIP_SETUP = "Let's skip the setup questions for now."


def file_written(
    sequence: int, call_id: str, name: str = "report.md"
) -> list[ChatMessage]:
    """A ``write_workspace_file`` call that saved *name*, and its answer."""
    return [
        call_row(sequence, call_id, "write_workspace_file", {"filename": name}),
        tool_row(
            sequence + 1,
            call_id,
            {"type": "workspace_file_written", "file_id": f"f-{name}", "name": name},
        ),
    ]


def setup_answer(*apps: tuple[str, str], agent_name: str = "Reader") -> dict[str, Any]:
    """A tool's answer that the person has to connect *apps* first: the
    "Connect your apps" card, each app a ``(provider, display name)`` pair,
    as ``connect_integration`` and a block's missing credentials write it."""
    credentials = [
        {
            "id": f"{provider}_credentials",
            "title": f"{name} Credentials",
            "provider": provider,
            "provider_name": name,
            "type": "api_key",
            "types": ["api_key"],
            "scopes": [],
        }
        for provider, name in apps
    ]
    return {
        "type": "setup_requirements",
        "message": "To continue, please connect your account.",
        "setup_info": {
            "agent_id": "connect",
            "agent_name": agent_name,
            "requirements": {
                "credentials": credentials,
                "inputs": [],
                "execution_modes": [],
            },
            "user_readiness": {
                "has_all_credentials": False,
                "missing_credentials": {c["id"]: c for c in credentials},
                "ready_to_run": False,
            },
        },
    }


def setup_card(
    sequence: int,
    call_id: str,
    *apps: tuple[str, str],
    tool: str = "run_capability",
    agent_name: str = "Reader",
) -> list[ChatMessage]:
    """A call whose answer asks the person to connect *apps* first."""
    return [
        call_row(sequence, call_id, tool, {}),
        tool_row(sequence + 1, call_id, setup_answer(*apps, agent_name=agent_name)),
    ]


def held_result(
    sequence: int,
    *,
    review_id: str,
    tool_call_id: str,
    outcome: str,
    succeeded: bool | None = None,
    tool_name: str = "send_email",
) -> ChatMessage:
    """The user row the gate writes when an answered approval resolves."""
    held: dict[str, Any] = {
        "review_id": review_id,
        "tool_name": tool_name,
        "tool_call_id": tool_call_id,
        "outcome": outcome,
    }
    if succeeded is not None:
        held["succeeded"] = succeeded
    return user_row(
        sequence,
        f'<held_call_result tool="{tool_name}">ok</held_call_result>',
        held_call=held,
    )


async def save_rows(session_id: str, rows: Sequence[ChatMessage]) -> None:
    """Save *rows* to the chat as the engines save them."""
    for row in rows:
        await PrismaChatMessage.prisma().create(
            data={
                "id": f"{session_id}:{row.id}",
                "sessionId": session_id,
                "role": row.role,
                "content": row.content,
                "toolCallId": row.tool_call_id,
                "sequence": row.sequence or 0,
                "createdAt": row.created_at or BASE_TIME,
                **({"toolCalls": SafeJson(row.tool_calls)} if row.tool_calls else {}),
                **({"metadata": SafeJson(row.metadata)} if row.metadata else {}),
                **({"authorUserId": row.author_user_id} if row.author_user_id else {}),
            }
        )
