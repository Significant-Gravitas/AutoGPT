"""``find_capability`` in a chat that works on the user's own computer
(SECRT-3953).

Asked "whats on my screen", Otto searched "screenshot screen capture", got
cloud tools, and said it could not see the screen. Pressed, it found
"Bash Exec ... on the user's Local PC" by search, in a chat where commands
were off, and was refused. A search now offers nothing the turn would
refuse, finds screen control when it is on, and when it is off says why and
where the switch is.
"""

from collections.abc import Iterator
from unittest.mock import AsyncMock, patch

import pytest

from backend.copilot.capabilities.index import CapabilityIndex
from backend.copilot.capabilities.models import CapabilityEntry
from backend.copilot.capabilities.ranking import ConnectionState
from backend.copilot.capabilities.registry import get_registry, reset_registry
from backend.copilot.context import set_execution_context
from backend.copilot.local_pc_access import (
    LOCAL_PC_GATED_TOOLS,
    LocalPCAccess,
    off_sentence,
)
from backend.copilot.tools.local_pc_shim import LocalPCShim

from ._test_data import make_session
from .find_capability import FindCapabilityTool
from .models import CapabilityListResponse, NoResultsResponse

USER = "user-find-local-pc"
SCREEN_QUERY = "screenshot screen capture"
SCREEN_ID = "tool:local_pc_computer"
ON = LocalPCAccess(name="OFFICE-PC", platform="windows", folder="C:\\work")
SCREEN_OFF = ON.model_copy(update={"screen_off": "not_offered"})
COMMANDS_OFF = ON.model_copy(update={"commands_off": "not_offered"})


@pytest.fixture(autouse=True)
def _quiet_session_sources() -> Iterator[None]:
    """Skills, experts and credentials are read from stores a unit test has
    not got; none of them is what these tests are about."""
    with (
        patch(
            "backend.copilot.tools.session_registry.is_skills_feature_enabled",
            AsyncMock(return_value=False),
        ),
        patch(
            "backend.copilot.tools.session_registry.session_expert_entries",
            AsyncMock(return_value=[]),
        ),
        patch(
            "backend.copilot.tools.find_capability.load_connection_state",
            AsyncMock(return_value=ConnectionState()),
        ),
    ):
        yield
    set_execution_context(None, None)


# An index in which nothing answers a question about the screen.
_UNRELATED = CapabilityIndex(
    [
        CapabilityEntry(id=f"tool:{name}", kind="tool", name=name, purpose=purpose)
        for name, purpose in (
            ("send_invoice", "Send an invoice to a customer."),
            ("list_orders", "List the orders of a shop."),
            ("book_meeting", "Book a meeting in a calendar."),
            ("count_words", "Count the words of a document."),
        )
    ]
)


def _shim(platform: str = "windows") -> LocalPCShim:
    shim = LocalPCShim.__new__(LocalPCShim)
    shim.platform = platform
    return shim


async def _find(access: LocalPCAccess | None, query: str, **kwargs):
    session = make_session(USER)
    set_execution_context(
        USER,
        session,
        sandbox=_shim(access.platform) if access is not None else None,
        hidden_tools=access.hidden_tools() if access is not None else frozenset(),
        local_pc_access=access,
    )
    return await FindCapabilityTool()._execute(USER, session, query=query, **kwargs)


def _names(result: CapabilityListResponse) -> list[str]:
    return [
        listing["name"]
        for listing in result.capabilities + result.fallback + result.other_kinds
    ]


class TestScreenControlOn:
    @pytest.mark.parametrize(
        "query", [SCREEN_QUERY, "screenshot", "what is on my screen", "click a button"]
    )
    async def test_a_search_for_the_screen_leads_to_the_users_own(self, query: str):
        result = await _find(ON, query)
        assert isinstance(result, CapabilityListResponse)
        first = result.capabilities[0]
        assert first["id"] == SCREEN_ID
        assert first["name"] == "local_pc_computer"
        assert first["eager"] is True
        assert "`local_pc_computer_tools` first" in first["purpose"]

    async def test_it_leads_a_cloud_screenshot_service_the_user_has_connected(self):
        """A connected service ranks over a platform tool that covers the
        query as well, which is right between two cloud things and wrong
        here: a screenshot of a web page is not the user's screen."""
        connected = ConnectionState(providers=frozenset({"screenshotone"}))
        with patch(
            "backend.copilot.tools.find_capability.load_connection_state",
            AsyncMock(return_value=connected),
        ):
            result = await _find(ON, "screenshot")
        assert isinstance(result, CapabilityListResponse)
        assert result.capabilities[0]["id"] == SCREEN_ID
        cloud = next(
            c for c in result.capabilities if c["name"] == "ScreenshotWebPageBlock"
        )
        assert cloud["connected"] is True

    async def test_a_cloud_screenshot_is_still_listed_after_it(self):
        """The cloud browser is the right tool for a web page; it is the
        wrong answer to "my screen" only when it comes first."""
        result = await _find(ON, "screenshot")
        assert isinstance(result, CapabilityListResponse)
        assert len(result.capabilities) > 1
        assert [c["id"] for c in result.capabilities].count(SCREEN_ID) == 1

    async def test_nothing_is_said_to_be_off(self):
        result = await _find(ON, SCREEN_QUERY)
        assert " off " not in result.message
        assert "stand-in" not in result.message

    async def test_an_unrelated_search_does_not_list_it(self):
        result = await _find(ON, "send an email")
        assert isinstance(result, CapabilityListResponse)
        assert SCREEN_ID not in [c["id"] for c in result.capabilities]


class TestScreenControlOff:
    async def test_it_is_not_offered_and_the_search_says_why(self):
        result = await _find(SCREEN_OFF, SCREEN_QUERY)
        assert isinstance(result, CapabilityListResponse)
        assert "local_pc_computer" not in _names(result)
        assert result.message.startswith(off_sentence("screen", SCREEN_OFF))
        assert 'then "Computer use"' in result.message
        assert (
            "Don't use a cloud tool from this list as a stand-in for the user's "
            "computer." in result.message
        )
        # The usual guidance on the results still follows.
        assert "Call describe_capability(id) before first use" in result.message

    @pytest.mark.parametrize(
        "reason", ["not_rolled_out", "not_offered", "not_approved", "declined"]
    )
    async def test_each_reason_reaches_the_search(self, reason: str):
        access = ON.model_copy(update={"screen_off": reason})
        result = await _find(access, SCREEN_QUERY)
        assert off_sentence("screen", access) in result.message

    async def test_a_search_that_finds_nothing_else_still_says_why(self):
        with patch(
            "backend.copilot.tools.find_capability.session_registry",
            AsyncMock(return_value=_UNRELATED),
        ):
            result = await _find(SCREEN_OFF, SCREEN_QUERY)
        assert isinstance(result, NoResultsResponse)
        assert result.message.startswith(f"No capability found for '{SCREEN_QUERY}'.")
        assert off_sentence("screen", SCREEN_OFF) in result.message
        assert result.suggestions == []

    async def test_a_search_that_finds_nothing_at_all_keeps_its_suggestions(self):
        with patch(
            "backend.copilot.tools.find_capability.session_registry",
            AsyncMock(return_value=_UNRELATED),
        ):
            result = await _find(SCREEN_OFF, "translate a poem")
        assert isinstance(result, NoResultsResponse)
        assert result.message == "No capability found for 'translate a poem'"
        assert result.suggestions

    async def test_an_unrelated_search_says_nothing_of_the_computer(self):
        result = await _find(SCREEN_OFF, "send an email")
        assert "Screen control" not in result.message


class TestCommands:
    async def test_off_they_are_not_offered_and_the_search_says_why(self):
        result = await _find(COMMANDS_OFF, "bash_exec")
        assert "bash_exec" not in (
            _names(result) if isinstance(result, CapabilityListResponse) else []
        )
        assert off_sentence("commands", COMMANDS_OFF) in result.message
        assert 'then "Commands"' in result.message

    async def test_on_they_are_listed_in_this_computers_words(self):
        result = await _find(ON, "bash_exec")
        assert isinstance(result, CapabilityListResponse)
        listing = next(c for c in result.capabilities if c["name"] == "bash_exec")
        assert listing["purpose"].startswith(
            "Execute a command with the Windows command shell on the user's Local PC."
        )
        assert "Commands are off" not in result.message


@pytest.mark.parametrize("access", [ON, SCREEN_OFF, COMMANDS_OFF])
@pytest.mark.parametrize(
    "query",
    [SCREEN_QUERY, "desktop", "run a shell command", "grep files", "browser"],
)
async def test_a_search_offers_nothing_the_turn_would_refuse(access, query):
    """A hidden tool used to be listed, and marked as already in the tool
    list (``eager``) when it was one of the tools every turn starts with."""
    result = await _find(access, query)
    if isinstance(result, NoResultsResponse):
        return
    assert isinstance(result, CapabilityListResponse)
    assert not set(_names(result)) & access.hidden_tools()


async def test_any_tool_the_turn_hid_is_left_out_whatever_hid_it():
    """Not only a computer's: a turn refuses every tool it hid."""
    session = make_session(USER)
    set_execution_context(USER, session)
    query = "find_library_agent"
    shown = await FindCapabilityTool()._execute(USER, session, query=query)
    assert isinstance(shown, CapabilityListResponse)
    assert query in _names(shown)

    set_execution_context(USER, session, hidden_tools=frozenset({query}))
    hidden = await FindCapabilityTool()._execute(USER, session, query=query)
    assert query not in (
        _names(hidden) if isinstance(hidden, CapabilityListResponse) else []
    )


async def test_a_cloud_chat_is_told_nothing_about_a_computer():
    result = await _find(None, SCREEN_QUERY)
    assert isinstance(result, CapabilityListResponse)
    assert not set(_names(result)) & (LOCAL_PC_GATED_TOOLS - {"bash_exec", "grep"})
    assert "computer" not in result.message.split("Found", 1)[0]


async def test_the_index_is_not_built_in_one_chats_words():
    """The platform index is built once per process, by whichever chat
    searches first, and ``bash_exec`` describes itself by the turn's
    computer: built in a Local PC turn, every cloud chat after it was told
    "Execute a command with the Windows command shell on the user's Local
    PC"."""
    reset_registry()
    try:
        await _find(ON, "bash_exec")
        entry = get_registry().get("tool:bash_exec")
        assert entry is not None
        assert "Local PC" not in entry.purpose + entry.description
        assert entry.purpose.startswith("Execute a Bash command or script.")
    finally:
        reset_registry()
