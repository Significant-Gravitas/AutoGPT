"""The rows a turn's stream folds to, by the design's row rules.

A reference for the fixture checks, in the canonical shape of
``stream_checkpoint.canonical_rows``: at every checkpoint, and at the end, the
fold of the entries so far must equal the rows the backend persisted.
"""

from collections.abc import Iterable
from typing import Any

from backend.copilot.constants import COMPACTION_TOOL_NAME


def _retire_tool_call(
    rows: list[list[Any]],
    call_id: str,
    assistant: int | None,
    blocks: dict[str, int],
) -> int | None:
    for i, row in enumerate(rows):
        calls = row[2]
        if any(call[0] == call_id for call in calls):
            row[2] = [call for call in calls if call[0] != call_id]
            if row == ["assistant", "", []]:
                del rows[i]
                for block_id, block_row in blocks.items():
                    if block_row > i:
                        blocks[block_id] = block_row - 1
                if assistant == i:
                    return None
                if assistant is not None and assistant > i:
                    return assistant - 1
            return assistant
    return assistant


def fold_rows(chunks: Iterable[dict[str, Any]]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    assistant: int | None = None  # the row text and tool calls land in
    blocks: dict[str, int] = {}
    tool_names: dict[str, str] = {}
    for chunk in chunks:
        kind = chunk["type"]
        if kind == "reasoning-start":
            rows.append(["reasoning", "", []])
            blocks[chunk["id"]] = len(rows) - 1
        elif kind == "reasoning-delta":
            rows[blocks[chunk["id"]]][1] += chunk["delta"]
        elif kind == "text-delta":
            # A text block that never carries a delta leaves no row.
            if assistant is None:
                rows.append(["assistant", "", []])
                assistant = len(rows) - 1
            rows[assistant][1] += chunk["delta"]
        elif kind == "tool-input-available":
            if assistant is None:
                rows.append(["assistant", "", []])
                assistant = len(rows) - 1
            tool_names[chunk["toolCallId"]] = chunk["toolName"]
            rows[assistant][2].append([chunk["toolCallId"], chunk["toolName"]])
        elif kind == "tool-output-available":
            call_id = chunk["toolCallId"]
            output = chunk.get("output")
            if (
                tool_names.get(call_id) == COMPACTION_TOOL_NAME
                and isinstance(output, str)
                and output.strip() == ""
            ):
                assistant = _retire_tool_call(rows, call_id, assistant, blocks)
                continue
            rows.append(["tool", call_id, []])
            assistant = None
        elif kind == "data-pending-drained":
            rows.extend(["user", m["content"], []] for m in chunk["messages"])
            assistant = None
    return rows
