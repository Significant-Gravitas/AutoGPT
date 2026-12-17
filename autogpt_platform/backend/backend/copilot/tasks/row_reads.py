"""What single rows and tool calls of a chat say, for the facts level 1
reads (``facts.row_facts``): an answer picked on Home, the files saved (and
whether one was saved after a sign-in was asked for), and an ask the
customer has not written back to since (a sign-in, an Expert's opening
question card). Pure."""

from collections.abc import Sequence

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.rows import SIGN_IN_TYPES, ToolCall
from backend.copilot.tasks.signals import (
    FILE_TOOL,
    FILE_WRITTEN_TYPE,
    HOME_ANSWER_KEY,
    ONBOARDING_TOOL,
    ONBOARDING_TYPE,
    is_typed_by_customer,
)
from backend.data.expert_task_models import ExpertTaskFile


def picked_on_home(row: ChatMessage) -> bool:
    """The row is an answer the person picked on Home, sent to the chat for
    them (``HOME_ANSWER_KEY``)."""
    return (row.metadata or {}).get(HOME_ANSWER_KEY) is True


def files_written(calls: Sequence[ToolCall]) -> list[ExpertTaskFile]:
    """The files the calls saved to the workspace, each once."""
    files: dict[str, ExpertTaskFile] = {}
    for call in calls:
        result = call.result or {}
        file_id = result.get("file_id")
        if call.answered(FILE_TOOL, FILE_WRITTEN_TYPE) and isinstance(file_id, str):
            files[file_id] = ExpertTaskFile(
                id=file_id, name=str(result.get("name") or file_id)
            )
    return list(files.values())


def open_sign_in(
    rows: Sequence[ChatMessage], calls: Sequence[ToolCall]
) -> ToolCall | None:
    """The newest sign-in asked for (the calls are in the order they were
    made), when the customer has not written since; None when none is
    open."""
    asked = [call for call in calls if call.result_type in SIGN_IN_TYPES]
    if not _not_written_since(rows, [call.sequence for call in asked]):
        return None
    return asked[-1]


def filed_after(calls: Sequence[ToolCall], sequence: int) -> bool:
    """Whether a call after *sequence* saved a file to the workspace."""
    return bool(files_written([call for call in calls if call.sequence > sequence]))


def card_open(rows: Sequence[ChatMessage], calls: Sequence[ToolCall]) -> bool:
    """The opening question card went through and the customer has not
    written since: any message settles it, as the chat reads it."""
    opened = [
        call.sequence
        for call in calls
        if call.answered(ONBOARDING_TOOL, ONBOARDING_TYPE)
    ]
    return _not_written_since(rows, opened)


def _not_written_since(rows: Sequence[ChatMessage], asked: Sequence[int]) -> bool:
    if not asked:
        return False
    return not any(
        (row.sequence or 0) > max(asked) and is_typed_by_customer(row) for row in rows
    )
