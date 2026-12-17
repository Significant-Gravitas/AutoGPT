"""Tool calls read from a chat's saved rows, each with its saved answer.

Both engines save the same shape: an assistant row carries its calls as
``{"id", "function": {"name", "arguments": <JSON string>}}`` (some rows a bare
``name`` and a dict), with tool names already stripped of the MCP prefix, and
a tool row answers by ``tool_call_id``. Anything unparsable reads as empty, so
a malformed row costs one skipped call, never the keeper's run.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from backend.copilot.model import ChatMessage

# Tool answers that ask the user to sign in or connect an account first: the
# call did nothing yet.
SIGN_IN_TYPES = frozenset({"need_login", "setup_requirements"})


class ToolCall(BaseModel):
    """One tool call from an assistant row, with its saved answer."""

    call_id: str
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    sequence: int
    answer: str | None = None
    """The tool row's text; None when no answer was saved."""
    result: dict[str, Any] | None = None
    """The answer parsed as a JSON object, when it is one."""

    @property
    def result_type(self) -> str:
        kind = (self.result or {}).get("type")
        return kind if isinstance(kind, str) else ""

    def answered(self, tool: str, result_type: str) -> bool:
        """Whether this is a call to *tool* whose answer is a *result_type*.
        The tool's name matters: any tool can print JSON of that shape."""
        return self.name == tool and self.result_type == result_type

    @property
    def went_through(self) -> bool:
        """An answer was saved and it is not an error."""
        if self.answer is None:
            return False
        if self.result is None:
            return "<tool_use_error>" not in self.answer
        kind = self.result_type
        return kind != "error" and not kind.endswith("_error")


def tool_calls(rows: Sequence[ChatMessage]) -> list[ToolCall]:
    """The tool calls made in *rows*, each with its answer when it was saved."""
    answers = {
        row.tool_call_id: row.content or ""
        for row in rows
        if row.role == "tool" and row.tool_call_id
    }
    return [
        _tool_call(raw, row.sequence or 0, answers)
        for row in rows
        if row.role == "assistant" and row.tool_calls
        for raw in row.tool_calls
        if raw.get("id")
    ]


def answered_call(
    call_id: str,
    name: str,
    args: Mapping[str, Any],
    *,
    sequence: int,
    answer: str | Mapping[str, Any],
) -> ToolCall:
    """One call and its answer as the turn streamed them, read as a saved
    pair would be: the answer parsed when it is a JSON object."""
    text = answer if isinstance(answer, str) else json.dumps(answer, default=str)
    return ToolCall(
        call_id=call_id,
        name=name.strip(),
        args=dict(args),
        sequence=sequence,
        answer=text,
        result=_json_object(answer),
    )


def _tool_call(
    raw: Mapping[str, Any], sequence: int, answers: Mapping[str, str]
) -> ToolCall:
    call_id = str(raw["id"])
    function = raw.get("function")
    source = function if isinstance(function, Mapping) else raw
    answer = answers.get(call_id)
    return ToolCall(
        call_id=call_id,
        name=str(source.get("name") or "").strip(),
        args=_json_object(source.get("arguments", source.get("input"))) or {},
        sequence=sequence,
        answer=answer,
        result=_json_object(answer),
    )


def _json_object(value: Any) -> dict[str, Any] | None:
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, str) or not value.lstrip().startswith("{"):
        return None
    try:
        parsed = json.loads(value)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None
