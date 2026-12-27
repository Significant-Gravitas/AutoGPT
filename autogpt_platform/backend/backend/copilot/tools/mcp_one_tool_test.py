"""One tool's reply when not even the shortest cut of its schema fits."""

from backend.blocks.mcp.client import MCPTool

from .mcp_discovery_messages import shortened_note
from .mcp_one_tool import EXPANDED_REPLY_MAX_CHARS, _schema_within, one_tool_reply

SCHEMA = {
    "type": "object",
    "properties": {f"p{i}": {"type": "string"} for i in range(50)},
    "required": ["p0"],
}


def test_a_schema_no_cut_fits_is_marked_as_left_out():
    left_out = {"$truncated": "schema omitted to fit the reply"}

    assert _schema_within(SCHEMA, 60) == (left_out, True)


def test_a_schema_with_no_room_at_all_is_sent_empty():
    assert _schema_within(SCHEMA, 0) == ({}, True)


def test_a_reply_with_no_room_for_its_schema_says_part_is_shortened():
    tool = MCPTool(
        name="t" * EXPANDED_REPLY_MAX_CHARS,
        description="Does one thing.",
        input_schema=SCHEMA,
    )

    reply = one_tool_reply(tool, "m", True, "https://example.com/mcp", "s")

    [info] = reply.tools
    assert info.input_schema == {}
    assert reply.message == "m" + shortened_note(True, False)
