"""What Otto reads back from computer use: the tool list, results, errors."""

import json
from typing import Any

from backend.copilot.sdk.computer_use_approval import approval_arguments
from backend.copilot.sdk.computer_use_policy import LOCAL_PC_COMPUTER_TOOL

_SUMMARY_CHARS = 280
# A structured-content string this long that a text block already shows is
# sent once, not twice.
_DUPLICATE_STRING_CHARS = 200

# What Otto is told beside a tool's own description, where the driver's words
# leave out, or point away from, what a web page does. Each sentence is
# something measured with cua-driver 0.38.0 in Safari and Chrome on a Mac.
# Only what any browser does on any system is told everywhere; the rest is
# told on a Mac, the one system it was measured on.
_MAC = "darwin"
_NOTES = {
    "press_key": (
        "In a web form, Return or Enter in a one-line text field sends the form. "
        "Never press it in a form you were not asked to send."
    ),
}
_MAC_NOTES = {
    "press_key": (
        "On a Mac it also sends the form from a checkbox or a closed pop-up menu; "
        "Space does not. So never press Return to choose from a pop-up menu: use "
        "`type_text` on the menu's element, or the arrow keys and Space in a menu "
        "that is open. Escape closes an open menu."
    ),
    "set_value": (
        "Not for a web page in Safari: with Safari's settings as they come the "
        "call fails on a pop-up menu, and on a text field it writes nothing. Use "
        "`type_text` on the element for both."
    ),
    "type_text": (
        "In a web page, pass the field's `element_token`: with `x`,`y` the text "
        "does not reach the field. On a web page's pop-up menu, the option's first "
        "letters typed in one call on the menu's `element_token` choose it without "
        "opening the menu; read the value afterwards. After `type_text "
        "incomplete`, read the field: the lost character can be the first, so "
        "clear the field and type the whole text again, not only the rest."
    ),
}


def catalog_view(
    catalog: dict[str, Any], requested: list[str], platform: str = ""
) -> dict[str, Any]:
    """The tool list as Otto reads it. ``platform`` is the connected
    computer's system as its hello names it; without one, only the notes that
    hold on every system are shown."""
    tools = [tool for tool in catalog.get("tools") or [] if isinstance(tool, dict)]
    by_name = {tool.get("name"): tool for tool in tools}
    view: dict[str, Any] = {
        "driver": catalog.get("driver"),
        "instructions": catalog.get("instructions") or "",
        "tools": [
            {
                "name": tool.get("name"),
                "summary": _summary(tool.get("description")),
                **_note(tool.get("name"), platform),
                **_approval(tool),
            }
            for tool in tools
        ],
        "how_to_call": (
            f"Call `{LOCAL_PC_COMPUTER_TOOL}` with `tool` and `arguments`. Pass "
            "`tools` here to get the input schemas of the tools you will use. A "
            "call that uses one of a tool's `approval_arguments` reaches the "
            "user's disk: it waits for the user to approve it on a card, so use "
            "one only when the task needs that file."
        ),
    }
    if requested:
        # The note again, beside the driver's whole description: that is the
        # text that recommends what the note says does not work.
        view["schemas"] = {
            name: {
                "description": by_name[name].get("description"),
                **_note(name, platform),
                "input_schema": by_name[name].get("input_schema"),
            }
            for name in requested
            if name in by_name
        }
        unknown = [name for name in requested if name not in by_name]
        if unknown:
            view["unknown_tools"] = unknown
    return view


def _note(name: Any, platform: str) -> dict[str, str]:
    notes = [_NOTES.get(name), _MAC_NOTES.get(name) if platform == _MAC else None]
    told = " ".join(note for note in notes if note)
    return {"note": told} if told else {}


def _approval(tool: dict[str, Any]) -> dict[str, Any]:
    named = approval_arguments(tool)
    return {"approval_arguments": named} if named else {}


def _summary(description: Any) -> str:
    text = str(description or "").strip()
    first = text.split("\n\n", 1)[0].replace("\n", " ")
    return first if len(first) <= _SUMMARY_CHARS else first[: _SUMMARY_CHARS - 1] + "…"


def mcp_result(result: dict[str, Any]) -> dict[str, Any]:
    """The driver's answer as MCP content: its text and images as they came,
    then its structured content without strings the text already shows."""
    content: list[dict[str, Any]] = []
    texts: list[str] = []
    for block in result.get("content") or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            texts.append(block["text"])
            content.append({"type": "text", "text": block["text"]})
        elif block.get("type") == "image" and isinstance(block.get("data"), str):
            content.append(
                {
                    "type": "image",
                    "data": block["data"],
                    "mimeType": str(block.get("mime_type") or "image/png"),
                }
            )
    structured = result.get("structured_content")
    if isinstance(structured, dict) and structured:
        shown = _without_duplicates(structured, texts)
        content.append({"type": "text", "text": json.dumps(shown, default=str)})
    if not content:
        content.append({"type": "text", "text": "(no output)"})
    return {"content": content, "isError": bool(result.get("is_error"))}


def _without_duplicates(structured: dict[str, Any], texts: list[str]) -> dict[str, Any]:
    return {
        key: (
            "(shown in the text above)"
            if isinstance(value, str)
            and len(value) >= _DUPLICATE_STRING_CHARS
            and any(value.strip() in text for text in texts)
            else value
        )
        for key, value in structured.items()
    }


def ok(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, default=str)}],
        "isError": False,
    }


def err(code: str, message: str, details: dict | None = None) -> dict[str, Any]:
    """A structured error: the LLM-friendly message and the code to branch on."""
    body: dict[str, Any] = {"code": code, "error": message}
    if details:
        body["details"] = details
    return {
        "content": [{"type": "text", "text": json.dumps(body, default=str)}],
        "isError": True,
    }
