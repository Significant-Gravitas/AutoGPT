"""``find_capability`` in a chat that works on the user's own computer
(SECRT-3953).

Asked "whats on my screen", Otto searched "screenshot screen capture", got
cloud tools, and said it could not see the screen. Pressed, it found the
cloud desktop by search and was refused. A search now offers nothing the turn
would refuse and leads to the user's own screen, whose tool says, when
called, whether computer use is on.

Computer use is what the switch on the computer is called and what every
sentence about it says, so it is also what a search for it is made of: the
name itself, and the words for what it does.
"""

from collections.abc import Iterator
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest

from backend.copilot.capabilities.index import CapabilityIndex
from backend.copilot.capabilities.models import CapabilityEntry
from backend.copilot.capabilities.ranking import ConnectionState
from backend.copilot.capabilities.registry import get_registry, reset_registry
from backend.copilot.capabilities.sources.local_pc import local_pc_entries
from backend.copilot.config import ChatConfig
from backend.copilot.context import set_execution_context
from backend.copilot.local_pc_access import (
    CLOUD_DESKTOP_TOOLS,
    LOCAL_PC_COMPUTER_TOOL,
    LOCAL_PC_COMPUTER_TOOLS_TOOL,
    SCREEN_TOOLS,
    STAND_IN,
    LocalPCAccess,
)
from backend.copilot.tools.local_pc_shim import LocalPCShim

from ._test_data import make_session
from .find_capability import FindCapabilityTool
from .models import CapabilityListResponse, NoResultsResponse

USER = "user-find-local-pc"
SCREEN_QUERY = "screenshot screen capture"
SCREEN_ID = "tool:local_pc_computer"
PURPOSE = (
    "Computer use on the user's own computer: see the screen, click, type. May "
    "be off: a call says why. In your tool list."
)
CATALOG_FIRST = " Call `local_pc_computer_tools` first."
ON = LocalPCAccess(name="OFFICE-PC", platform="windows")
SCREEN_OFF = ON.model_copy(update={"screen_off": "not_offered"})
NOT_ROLLED_OUT = ON.model_copy(update={"screen_off": "not_rolled_out"})
COMMANDS_OFF = ON.model_copy(update={"commands": False})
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
_CLOUD_DESKTOP = CapabilityEntry(
    id="tool:start_desktop",
    kind="tool",
    name="start_desktop",
    purpose="Turn on the cloud sandbox's desktop and stream it to the user.",
)


@pytest.fixture(autouse=True, params=[None, "e2b-key"], ids=["no-e2b", "e2b"])
def _quiet_session_sources(request: pytest.FixtureRequest) -> Iterator[None]:
    """Skills, experts and credentials are read from stores a unit test has
    not got; none of them is what these tests are about. ``bash_exec`` is
    offered wherever this server can run a command, which is not a fact
    about the machine the tests run on.

    Every test runs on a backend with and without E2B: with it, as on dev and
    in production, the cloud desktop tools are in the index, and a Local PC
    chat must still not be offered them."""
    with (
        patch.object(
            ChatConfig,
            "active_e2b_api_key",
            new_callable=PropertyMock,
            return_value=request.param,
        ),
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
        patch("backend.copilot.tools.bash_exec.has_full_sandbox", return_value=True),
    ):
        reset_registry()
        yield
        reset_registry()
    set_execution_context(None, None)


def _shim(access: LocalPCAccess) -> LocalPCShim:
    shim = LocalPCShim.__new__(LocalPCShim)
    shim.platform = access.platform
    shim.capability_set = frozenset(
        {"files", "shell"} if access.commands else {"files"}
    )
    return shim


async def _find(
    access: LocalPCAccess | None,
    query: str,
    *,
    also_hidden: frozenset[str] = frozenset(),
    **kwargs,
):
    """A search in a turn on *access*, whose permissions also took
    *also_hidden*."""
    session = make_session(USER)
    set_execution_context(
        USER,
        session,
        sandbox=_shim(access) if access is not None else None,
        hidden_tools=(
            (access.hidden_tools() if access is not None else frozenset()) | also_hidden
        ),
        local_pc_access=access,
    )
    return await FindCapabilityTool()._execute(USER, session, query=query, **kwargs)


def _names(result: CapabilityListResponse) -> list[str]:
    return [
        listing["name"]
        for listing in result.capabilities + result.fallback + result.other_kinds
    ]


@pytest.mark.parametrize("access", [ON, SCREEN_OFF], ids=["on", "off"])
class TestTheUsersOwnScreen:
    """Found wherever the turn has the tools, on or off: a call says which."""

    @pytest.mark.parametrize(
        "query",
        [
            # Its name, and one word each for what it does.
            "computer use",
            "screenshot",
            "screen",
            "click",
            # As it was asked for that day, and as a person would put it.
            SCREEN_QUERY,
            "what is on my screen",
            "click a button",
            "use my computer",
            "control the mouse and keyboard",
        ],
    )
    async def test_a_search_for_it_leads_to_it(self, access, query: str):
        result = await _find(access, query)
        assert isinstance(result, CapabilityListResponse)
        first = result.capabilities[0]
        assert first["id"] == SCREEN_ID
        assert first["name"] == "local_pc_computer"
        assert first["eager"] is True
        assert first["purpose"] == PURPOSE + CATALOG_FIRST
        assert len(first["purpose"]) <= 160

    async def test_it_leads_a_cloud_screenshot_service_the_user_has_connected(
        self, access
    ):
        """A connected service ranks over a platform tool that covers the
        query as well, which is right between two cloud things and wrong
        here: a screenshot of a web page is not the user's screen."""
        connected = ConnectionState(providers=frozenset({"screenshotone"}))
        with patch(
            "backend.copilot.tools.find_capability.load_connection_state",
            AsyncMock(return_value=connected),
        ):
            result = await _find(access, "screenshot")
        assert isinstance(result, CapabilityListResponse)
        assert result.capabilities[0]["id"] == SCREEN_ID
        cloud = next(
            c for c in result.capabilities if c["name"] == "ScreenshotWebPageBlock"
        )
        assert cloud["connected"] is True

    async def test_the_cloud_results_after_it_are_not_a_stand_in(self, access):
        """The cloud browser is the right tool for a web page; it is the
        wrong answer to "my screen"."""
        result = await _find(access, "screenshot")
        assert isinstance(result, CapabilityListResponse)
        assert len(result.capabilities) > 1
        assert [c["id"] for c in result.capabilities].count(SCREEN_ID) == 1
        assert STAND_IN in result.message.split("Found ", 1)[0]
        # The usual guidance on the results still follows.
        assert "Call describe_capability(id) before first use" in result.message

    async def test_the_search_does_not_say_whether_it_is_on(self, access):
        """The turn's view may be minutes old by the time of a call. The
        call reads it fresh."""
        result = await _find(access, SCREEN_QUERY)
        assert "Computer use is off" not in result.message
        assert "Computer use is on" not in result.message

    async def test_an_unrelated_search_says_nothing_of_the_computer(self, access):
        result = await _find(access, "send an email")
        assert isinstance(result, CapabilityListResponse)
        assert SCREEN_ID not in [c["id"] for c in result.capabilities]
        assert STAND_IN not in result.message
        assert "computer" not in result.message.split("Found", 1)[0]


@pytest.mark.parametrize("access", [ON, SCREEN_OFF], ids=["on", "off"])
class TestATurnWhosePermissionsTookOneOfTheTwoTools:
    """What a search says about computer use names only a tool the turn
    has."""

    async def test_without_the_catalog_tool_the_listing_does_not_send_it_there(
        self, access
    ):
        result = await _find(
            access,
            "screenshot",
            also_hidden=frozenset({LOCAL_PC_COMPUTER_TOOLS_TOOL}),
        )
        assert isinstance(result, CapabilityListResponse)
        first = result.capabilities[0]
        assert first["id"] == SCREEN_ID
        assert first["purpose"] == PURPOSE
        assert LOCAL_PC_COMPUTER_TOOLS_TOOL not in str(result.model_dump())

    @pytest.mark.parametrize("query", ["computer use", "screenshot", "screen", "click"])
    async def test_without_the_tool_that_acts_there_is_nothing_to_list(
        self, access, query
    ):
        result = await _find(
            access, query, also_hidden=frozenset({LOCAL_PC_COMPUTER_TOOL})
        )
        # With E2B a search for the screen also matches the cloud desktop,
        # which the chat hides and says so; that sentence names no tool.
        assert "local_pc_computer" not in str(result.model_dump())
        if isinstance(result, CapabilityListResponse):
            assert not set(_names(result)) & SCREEN_TOOLS

    @pytest.mark.parametrize(
        ("took", "says", "does_not_say"),
        [
            (
                LOCAL_PC_COMPUTER_TOOLS_TOOL,
                "user's screen. Call `local_pc_computer` to see a window or act "
                "in it. If computer use is off, the call says why.",
                "`local_pc_computer_tools`",
            ),
            (
                LOCAL_PC_COMPUTER_TOOL,
                f"so it has no cloud desktop. {STAND_IN}",
                "local_pc_computer",
            ),
        ],
    )
    async def test_a_search_for_the_cloud_desktop_points_only_at_what_is_there(
        self, access, took, says, does_not_say
    ):
        with patch(
            "backend.copilot.tools.find_capability.session_registry",
            AsyncMock(return_value=_UNRELATED.with_entries([_CLOUD_DESKTOP])),
        ):
            result = await _find(access, "desktop", also_hidden=frozenset({took}))
        assert says in result.message
        assert does_not_say not in result.message


def test_the_entry_is_for_the_tool_that_acts_and_names_only_tools_the_turn_has():
    """What the source builds, before any search filters it: an entry named
    for a tool the turn lacks would be one more thing to keep out later."""
    both = local_pc_entries(_UNRELATED, None, screen_tools=SCREEN_TOOLS)
    acts = local_pc_entries(
        _UNRELATED, None, screen_tools=frozenset({LOCAL_PC_COMPUTER_TOOL})
    )
    assert [(entry.name, entry.purpose) for entry in both] == [
        ("local_pc_computer", PURPOSE + CATALOG_FIRST)
    ]
    assert [(entry.name, entry.purpose) for entry in acts] == [
        ("local_pc_computer", PURPOSE)
    ]
    for without_it in (frozenset({LOCAL_PC_COMPUTER_TOOLS_TOOL}), frozenset()):
        assert local_pc_entries(_UNRELATED, None, screen_tools=without_it) == []


class TestOutsideTheRollout:
    """The feature does not exist for that account: the tools are not shown
    at all, so there is nothing to find and nothing said about it."""

    @pytest.mark.parametrize(
        "query", ["computer use", "screenshot", "screen", "click", SCREEN_QUERY]
    )
    async def test_no_search_for_it_finds_it(self, query):
        result = await _find(NOT_ROLLED_OUT, query)
        if isinstance(result, NoResultsResponse):
            assert result.message == f"No capability found for '{query}'"
            return
        assert isinstance(result, CapabilityListResponse)
        assert not set(_names(result)) & SCREEN_TOOLS
        assert "local_pc_computer" not in str(result.model_dump())
        assert "omputer use" not in result.message

    async def test_a_search_for_the_screen_does_not_find_it(self):
        result = await _find(NOT_ROLLED_OUT, SCREEN_QUERY)
        assert isinstance(result, CapabilityListResponse)
        assert not set(_names(result)) & SCREEN_TOOLS
        assert "local_pc_computer" not in result.message
        assert "Computer use" not in result.message

    async def test_a_search_that_matched_only_it_finds_nothing(self):
        with patch(
            "backend.copilot.tools.find_capability.session_registry",
            AsyncMock(return_value=_UNRELATED),
        ):
            result = await _find(NOT_ROLLED_OUT, SCREEN_QUERY)
            found = await _find(SCREEN_OFF, SCREEN_QUERY)
        assert isinstance(result, NoResultsResponse)
        assert result.message == f"No capability found for '{SCREEN_QUERY}'"
        assert result.suggestions
        assert isinstance(found, CapabilityListResponse)
        assert _names(found) == ["local_pc_computer"]


class TestCommands:
    @pytest.mark.parametrize("access", [ON, COMMANDS_OFF], ids=["on", "off"])
    async def test_they_are_listed_in_this_computers_words_on_or_off(self, access):
        result = await _find(access, "bash_exec")
        assert isinstance(result, CapabilityListResponse)
        listing = next(c for c in result.capabilities if c["name"] == "bash_exec")
        assert listing["eager"] is True
        assert listing["purpose"].startswith(
            "Execute a command with the Windows command shell on the user's Local PC."
        )


@pytest.mark.parametrize("access", [ON, SCREEN_OFF, COMMANDS_OFF, NOT_ROLLED_OUT])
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
    assert not set(_names(result)) & CLOUD_DESKTOP_TOOLS


async def test_a_search_for_the_cloud_desktop_is_pointed_at_the_users_screen():
    """With E2B the cloud desktop tools are in the index; a Local PC chat
    hides them, and says what stands in their place."""
    with patch(
        "backend.copilot.tools.find_capability.session_registry",
        AsyncMock(return_value=_UNRELATED.with_entries([_CLOUD_DESKTOP])),
    ):
        result = await _find(ON, "desktop")
        outside = await _find(NOT_ROLLED_OUT, "desktop")
    assert "start_desktop" not in (
        _names(result) if isinstance(result, CapabilityListResponse) else []
    )
    assert (
        'This chat works on the user\'s own computer, "OFFICE-PC", so it has no '
        "cloud desktop. Computer use on that computer is the way to see or "
        "use the user's screen. Call `local_pc_computer_tools` first, then "
        "`local_pc_computer` to see a window or act in it. If computer use is "
        f"off, the call says why. {STAND_IN}" in result.message
    )
    assert STAND_IN in result.message
    assert isinstance(outside, NoResultsResponse)
    assert outside.message == (
        "No capability found for 'desktop'. This chat works on the user's own "
        f'computer, "OFFICE-PC", so it has no cloud desktop. {STAND_IN}'
    )
    # "Look for an MCP server" is no answer to that.
    assert outside.suggestions == []


async def test_a_workflow_search_keeps_the_block_folded_into_a_hidden_tool():
    """``ExecuteCodeBlock`` is listed under ``bash_exec``, the tool it is the
    workflow form of. A turn without the tool still builds workflows that run
    code in the cloud."""
    session = make_session(USER)
    set_execution_context(USER, session, hidden_tools=frozenset({"bash_exec"}))
    tool = FindCapabilityTool()
    query = "execute python code"

    to_run_now = await tool._execute(USER, session, query=query)
    for_a_workflow = await tool._execute(USER, session, query=query, context="graph")

    assert isinstance(to_run_now, CapabilityListResponse)
    assert "bash_exec" not in _names(to_run_now)
    assert isinstance(for_a_workflow, CapabilityListResponse)
    assert "bash_exec" in _names(for_a_workflow)


async def test_a_workflow_search_is_not_given_the_computers_wording():
    """A workflow runs in the cloud, whatever computer the chat is on."""
    result = await _find(ON, "bash_exec", context="graph")
    assert isinstance(result, CapabilityListResponse)
    listing = next(c for c in result.capabilities if c["name"] == "bash_exec")
    assert listing["purpose"].startswith("Execute a Bash command or script.")
    assert SCREEN_ID not in [c["id"] for c in result.capabilities]
    assert result.message.startswith("Found ")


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
    assert not set(_names(result)) & SCREEN_TOOLS
    assert result.message.startswith("Found ")


async def test_the_index_is_not_built_in_one_chats_words():
    """The platform index is built once per process, by whichever chat
    searches first, and ``bash_exec`` describes itself by the turn's
    computer: built in a Local PC turn, every cloud chat after it was told
    "Execute a command with the Windows command shell on the user's Local
    PC"."""
    await _find(ON, "bash_exec")
    entry = get_registry().get("tool:bash_exec")
    assert entry is not None
    assert "Local PC" not in entry.purpose + entry.description
    assert entry.purpose.startswith("Execute a Bash command or script.")
