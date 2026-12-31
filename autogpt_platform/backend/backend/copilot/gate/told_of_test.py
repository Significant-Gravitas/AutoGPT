"""What there is to tell of a block that acts outside, and of an outside server's tool."""

import pytest

from backend.blocks.discord.bot_blocks import SendDiscordMessageBlock
from backend.blocks.email_block import SendEmailBlock
from backend.blocks.http import SendAuthenticatedWebRequestBlock, SendWebRequestBlock
from backend.blocks.mcp.block import MCPToolBlock
from backend.blocks.search import GetWikipediaSummaryBlock
from backend.blocks.sql_query_block import SQLQueryBlock
from backend.blocks.zendesk.tickets import ZendeskUpdateTicketBlock
from backend.copilot.gate.subject import block_subject, mcp_subject
from backend.copilot.gate.told import fitted, quoted
from backend.integrations.mcp_catalog import get_mcp_catalog, get_mcp_effect_maps

_UNMAPPED = "https://tools.example/mcp"


@pytest.mark.parametrize(
    "block, inputs, kind, floor",
    [
        (SendEmailBlock, {}, "block", "consequential"),
        (SendDiscordMessageBlock, {}, "block", "own_recoverable"),
        (ZendeskUpdateTicketBlock, {"status": "solved"}, "block", "consequential"),
        (ZendeskUpdateTicketBlock, {"status": "open"}, "block", "own_recoverable"),
        (SQLQueryBlock, {"read_only": False}, "sql", "own_recoverable"),
        # A question to an AI service is a POST as much as an order is.
        (SendWebRequestBlock, {"method": "POST"}, "web_request", "own_recoverable"),
        (SendWebRequestBlock, {"method": "DELETE"}, "web_request", "own_recoverable"),
        (SendAuthenticatedWebRequestBlock, {}, "web_request", "own_recoverable"),
    ],
)
def test_what_a_block_declares_is_the_least_it_may_be_made(block, inputs, kind, floor):
    told = block_subject(block(), inputs).told

    assert told is not None
    assert (told.kind, told.floor, told.unread, told.light) == (
        kind,
        floor,
        False,
        False,
    )


@pytest.mark.parametrize(
    "block, inputs",
    [
        (GetWikipediaSummaryBlock, {}),
        (SendWebRequestBlock, {"method": "GET"}),
        (SQLQueryBlock, {}),
        # Nobody can say what these do.
        (MCPToolBlock, {}),
        (SendWebRequestBlock, {"method": 7}),
        (SQLQueryBlock, {"read_only": "no"}),
    ],
)
def test_there_is_nothing_to_tell_of_a_read_or_of_what_cannot_be_read(block, inputs):
    assert block_subject(block(), inputs).told is None


def test_a_request_and_a_query_are_told_as_what_their_arguments_say():
    request = block_subject(SendWebRequestBlock(), {"method": "put"}).told
    query = block_subject(SQLQueryBlock(), {"read_only": False}).told

    assert request is not None and query is not None
    assert request.facts == (
        "It runs SendWebRequestBlock: one HTTP request, sent exactly as the arguments "
        "say. The platform has read only its method, PUT.",
    )
    assert query.facts == (
        "It runs SQLQueryBlock on a database the user connected, with read_only off: the "
        "query in the arguments may change or delete data.",
    )


def test_a_tool_nobody_checked_is_told_as_one():
    told = mcp_subject(_UNMAPPED, "look_up").told

    assert told is not None
    assert told.facts == (
        'It calls the tool "look_up" on the server tools.example, at '
        '"tools.example/mcp".',
        "Nobody has checked what this tool does. Its name is the server's own word for "
        "it.",
    )
    assert told.on_card == ("Nobody has checked what this tool does.",)
    assert (told.kind, told.floor, told.unread) == ("mcp", "own_recoverable", False)


@pytest.mark.parametrize(
    "listed, floor, checked",
    [
        (
            "external",
            "own_recoverable",
            "The platform's own check of this server says the tool changes something in "
            "the outside service.",
        ),
        (
            "irreversible",
            "consequential",
            "The platform's own check of this server says what the tool does cannot be "
            "undone.",
        ),
        ("read", None, None),
    ],
)
def test_a_checked_tool_is_told_as_it_was_checked(listed, floor, checked):
    server, tool = _a_tool_listed_as(listed)
    told = mcp_subject(server, tool).told

    if floor is None:
        assert told is None
        return
    assert told is not None
    assert (told.floor, told.facts[1], told.on_card) == (floor, checked, ())


def _a_tool_listed_as(listed: str) -> tuple[str, str]:
    addresses = {entry.name: entry.mcp_server.server_url for entry in get_mcp_catalog()}
    return next(
        (url, tools[0])
        for name, effects in get_mcp_effect_maps().items()
        if (url := addresses[name]) and (tools := effects.model_dump()[listed])
    )


def test_somebody_elses_words_stay_in_their_quotation():
    assert quoted('a"\n b\u202e\\', 80) == '"a\' b \\\\"'
    assert quoted("x" * 50, 10) == f'"{"x" * 9}…"'


def test_what_does_not_fit_is_said_to_be_left_out():
    whole = ["a" * 4_000, "b" * 4_000]
    assert fitted(whole) == (tuple(whole), False)
    assert fitted([*whole, "c"]) == ((*whole, "More of it is not shown."), True)
