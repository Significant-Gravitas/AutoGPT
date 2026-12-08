"""The owner's first use of a connected computer, replayed as a whole turn
(SECRT-3953).

He connected his Windows PC, where commands and computer use were off, and
asked "whats on my screen". Otto had no tool for either, searched for
"screenshot screen capture" and got cloud tools, called ``start_desktop`` and
a ``bash_exec`` it found by search, was told both were "not available in this
session", and told him to open a chat where desktop access is enabled.

Here the same turn runs for real, up to the model: the turn's own tool list,
MCP handlers and CLI hook, and a computer that answers what its hello said.
The model's part is the calls it made that day. Nothing in the prompt helps:
it is the prompt ``dev`` has.

That day each chat asked about computer use in a dialog of its own, which a
chat's first turn began without. The ask is a card in the chat now
(SECRT-3966): the approval system's where the account has it, a review card
where it has not. The last tests here run a chat's first message up to the
card, and on from the user's yes.
"""

import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import PropertyMock, patch

import pytest

from backend.copilot.capabilities.registry import reset_registry
from backend.copilot.config import ChatConfig
from backend.copilot.gate import held
from backend.copilot.local_pc_turn_harness_test import (
    ASKED,
    THE_USER_APPROVES,
    THE_USER_APPROVES_FROM_NOW_ON,
    USER,
    a_yes_from_before,
    chat,
    computer,
)
from backend.copilot.prompting import get_local_pc_sdk_supplement
from backend.copilot.sdk.computer_use_approvals_harness_test import Approvals
from backend.copilot.sdk.computer_use_reviews_harness_test import Reviews

_SCREEN_TOOLS = {"local_pc_computer", "local_pc_computer_tools"}
# The capability's name, and one word each for what it does.
_SEARCHES = ("computer use", "screenshot", "screen", "click")


@pytest.fixture(autouse=True, params=[None, "e2b-key"], ids=["no-e2b", "e2b"])
def _with_and_without_a_cloud_sandbox(request: pytest.FixtureRequest) -> Iterator[None]:
    """With E2B, as on dev and in production, the cloud desktop tools exist
    and are in the search index; without it they are in neither."""
    with patch.object(
        ChatConfig,
        "active_e2b_api_key",
        new_callable=PropertyMock,
        return_value=request.param,
    ):
        reset_registry()
        yield
        reset_registry()


def _found(answer: str) -> list[str]:
    return [listing["name"] for listing in json.loads(answer)["capabilities"]]


# What the model called that day, in order.
_THAT_DAY: list[tuple[str, dict[str, Any]]] = [
    ("find_capability", {"query": "screenshot screen capture"}),
    ("local_pc_computer", {"tool": "get_window_state", "arguments": {"pid": 1}}),
    ("start_desktop", {}),
    ("bash_exec", {"command": "dir"}),
]


async def test_with_both_off_every_call_says_what_is_off_and_where_the_switch_is():
    pc = computer(commands=False, screen=False)

    turn = await chat(pc, _THAT_DAY)
    search, screen, desktop, command = turn.answers

    # The tools are in the list, off or not: that is how Otto knows what a
    # connected computer can do. Each says in a clause that it may be off.
    assert {"bash_exec", *_SCREEN_TOOLS} <= turn.tools
    assert {"bash_exec", *_SCREEN_TOOLS} <= set(turn.descriptions)
    assert not turn.tools & {"start_desktop", "desktop_browser", "grep"}
    assert (
        "The user can turn commands off on that computer: a call then says so, "
        "and how they are turned on." in turn.descriptions["bash_exec"]
    )
    assert "explicitly enabled" not in turn.descriptions["bash_exec"]
    assert (
        "Computer use can be off on that computer: a call then says so, and "
        "what the user does." in turn.descriptions["local_pc_computer_tools"]
    )
    assert (
        "If computer use is off, the call says why and what the user does."
        in turn.descriptions["local_pc_computer"]
    )
    # Having the tools changed nothing else about the turn.
    assert turn.cli_beta is False

    # The search leads to the user's own screen and offers no cloud desktop.
    found = _found(search)
    assert found[0] == "local_pc_computer"
    assert not set(found) & {"start_desktop", "desktop_browser"}
    assert "Don't use a cloud tool from this list as a stand-in" in search

    # Each call comes back with the reason and the switch, and reaches nothing.
    assert (
        '`local_pc_computer` did not run. Computer use is off on \\"OFFICE-PC\\"'
        in (screen)
    )
    assert "AutoGPT's icon by the clock" in screen
    assert 'then \\"Computer use\\"' in screen
    pc.computer.call.assert_not_awaited()
    pc.computer.tools.assert_not_awaited()

    assert '`bash_exec` did not run. Commands are off on \\"OFFICE-PC\\"' in command
    assert "AutoGPT's icon by the clock" in command
    assert 'then \\"Commands\\"' in command
    pc.commands.run.assert_not_awaited()

    assert (
        "`start_desktop` did not run. This chat works on the user's own computer"
        in (desktop)
    )
    assert "so it has no cloud desktop" in desktop

    for answer in (search, screen, desktop, command):
        assert "not available in this session" not in answer


async def test_with_both_on_the_same_calls_reach_the_computer():
    """In a chat of a user who has said yes to computer use on this computer
    from now on."""
    pc = computer(commands=True, screen=True)

    turn = await chat(pc, _THAT_DAY, approvals=await a_yes_from_before(pc))
    search, screen, desktop, command = turn.answers

    assert {"bash_exec", *_SCREEN_TOOLS} <= turn.tools
    assert turn.cli_beta is True
    assert _found(search)[0] == "local_pc_computer"

    assert "Inbox - Mail" in screen
    pc.computer.call.assert_awaited_once()
    assert pc.computer.call.await_args.args[:2] == (
        "get_window_state",
        {"pid": 1},
    )

    assert "Volume in drive C" in command
    pc.commands.run.assert_awaited_once()
    assert pc.commands.run.await_args.args == ("dir",)

    # There is still no cloud desktop here: the user's own screen is the way.
    assert "so it has no cloud desktop" in desktop
    assert "Call `local_pc_computer_tools` first" in desktop


async def test_nothing_in_the_prompt_tells_the_model_what_is_off():
    """The instructions and the message are what they are on ``dev``: the
    tools carry it."""
    turn = await chat(computer(commands=False, screen=False), [])

    assert get_local_pc_sdk_supplement() in turn.system_prompt
    told = turn.system_prompt + turn.query
    for phrase in ("connected_computer", "are off", "is off", "by the clock"):
        assert phrase not in told, phrase
    assert ASKED in turn.query


async def test_the_screen_tools_are_there_while_the_computer_offers_none_of_it():
    pc = computer(commands=True, screen=False)

    turn = await chat(pc, _THAT_DAY[1:2], approvals=Approvals(USER))

    assert _SCREEN_TOOLS <= turn.tools
    assert 'Computer use is off on \\"OFFICE-PC\\"' in turn.answers[0]
    pc.computer.call.assert_not_awaited()
    # The tools being there is all that changed: the CLI subprocess starts as
    # it did for a turn without computer use.
    assert turn.cli_beta is False


@pytest.mark.parametrize("screen", [False, True], ids=["off", "on"])
async def test_a_search_by_its_name_or_by_what_it_does_leads_to_it(screen: bool):
    """ "Computer use" is what the switch and every sentence about it say, so
    it is what Otto searches for after reading one."""
    pc = computer(commands=True, screen=screen)

    turn = await chat(pc, [("find_capability", {"query": q}) for q in _SEARCHES])

    assert _SCREEN_TOOLS <= turn.tools
    for query, answer in zip(_SEARCHES, turn.answers, strict=True):
        assert _found(answer)[0] == "local_pc_computer", query


async def test_outside_the_rollout_the_tools_are_not_shown_at_all():
    """The feature does not exist for that account: no tool, no search
    result, no mention."""
    pc = computer(commands=True, screen=True)

    turn = await chat(
        pc,
        [*(("find_capability", {"query": q}) for q in _SEARCHES), _THAT_DAY[2]],
        rolled_out=False,
    )
    *searches, desktop = turn.answers

    assert not turn.tools & _SCREEN_TOOLS
    assert not set(turn.descriptions) & _SCREEN_TOOLS
    for query, search in zip(_SEARCHES, searches, strict=True):
        assert "local_pc_computer" not in search, query
        assert "omputer use" not in json.loads(search)["message"], query
    assert "local_pc_computer" not in desktop
    assert desktop.endswith("so it has no cloud desktop.")


@pytest.mark.parametrize(
    ("taken", "left", "desktop_ends", "by_id_says"),
    [
        (
            "local_pc_computer_tools",
            "local_pc_computer",
            "user's screen. Call `local_pc_computer` to see a window or act in "
            "it. If computer use is off, the call says why.",
            "`local_pc_computer` is in your tool list: call it by name, not "
            "through run_capability or describe_capability. Call "
            "`local_pc_computer` to see a window or act in it.",
        ),
        (
            "local_pc_computer",
            "local_pc_computer_tools",
            "so it has no cloud desktop.",
            "`local_pc_computer_tools` is in your tool list: call it by name, "
            "not through run_capability or describe_capability.",
        ),
    ],
)
async def test_a_turn_whose_permissions_took_one_of_the_two_tools_is_not_sent_to_it(
    taken: str, left: str, desktop_ends: str, by_id_says: str
):
    """The turn works out what it hides after it has read its computer. A
    sentence that says how to use computer use names only what is left, in
    the search, the cloud desktop's refusal and the answer to an id."""
    pc = computer(commands=True, screen=True)

    turn = await chat(
        pc,
        [
            ("find_capability", {"query": "screenshot"}),
            _THAT_DAY[2],
            ("run_capability", {"id": f"tool:{left}", "input": {}}),
        ],
        taken=frozenset({taken}),
    )
    search, desktop, by_id = turn.answers

    assert turn.tools & _SCREEN_TOOLS == {left}
    assert set(turn.descriptions) & _SCREEN_TOOLS == {left}
    listed = json.loads(search)["capabilities"]
    assert ("local_pc_computer" in _found(search)) == (left == "local_pc_computer")
    for listing in listed:
        assert f"`{taken}`" not in listing["purpose"]
    assert desktop.endswith(desktop_ends)
    assert by_id_says in by_id
    for answer in (json.loads(search)["message"], desktop, by_id):
        assert f"`{taken}`" not in answer


async def test_a_command_the_turns_permissions_took_is_not_blamed_on_the_computer():
    """Commands are off on the computer as well, and its switch would not
    help: the permission still refuses the call. The answer is the one a
    permission gets in any chat."""
    pc = computer(commands=False, screen=True)

    turn = await chat(pc, [_THAT_DAY[3]], taken=frozenset({"bash_exec"}))
    [command] = turn.answers

    assert "bash_exec" not in turn.tools
    assert "'bash_exec' is not available in this session" in command
    for phrase in ("Commands are off", "by the clock", "--disable-shell"):
        assert phrase not in command
    pc.commands.run.assert_not_awaited()


async def test_grep_on_the_owners_computer_is_not_sent_to_commands_that_are_off():
    """Windows, commands off: `findstr` with `bash_exec` would come back
    refused, so the answer is what works now."""
    pc = computer(commands=False, screen=False)

    turn = await chat(pc, [("grep", {"pattern": "invoice"})])
    [search] = turn.answers

    assert "grep" not in turn.tools
    assert search.startswith('`grep` did not run. Commands are off on "OFFICE-PC"')
    assert search.endswith(
        "Until then, find files with `glob` and read one with `read_file`."
    )
    assert "bash_exec" not in search
    assert {"glob", "read_file"} <= turn.tools


async def test_grep_does_not_send_the_model_to_a_file_tool_a_permission_took():
    """A permission takes `glob` by the SDK's name for it, `Glob`, which is
    how the turn's hidden set carries it."""
    pc = computer(commands=True, screen=True)

    turn = await chat(pc, [("grep", {"pattern": "invoice"})], taken=frozenset({"Glob"}))
    [search] = turn.answers

    assert "glob" not in turn.tools
    assert {"read_file", "bash_exec"} <= turn.tools
    assert search == (
        "`grep` did not run. A Windows computer has no grep. Read a file with "
        "`read_file` or run `findstr` with `bash_exec`."
    )


_SEE = _THAT_DAY[1]
_READ_THE_TOOLS: tuple[str, dict[str, Any]] = ("local_pc_computer_tools", {})
_CLICK: tuple[str, dict[str, Any]] = (
    "local_pc_computer",
    {"tool": "click", "arguments": {"element_token": "s1:4"}},
)


async def test_the_first_message_of_a_chat_leads_to_the_card_and_a_yes_runs_the_call():
    """A chat's first turn began before its dialog could be answered, so it
    had no computer use, and the yes changed nothing until a second message
    (SECRT-3817). Nothing is kept per chat now: the first turn has the tools,
    its first call opens the approval system's card, and the user's Approve
    starts the turn that runs the call and hands Otto what came back. One
    message, one answer."""
    pc = computer(commands=True, screen=True)
    approvals = Approvals(USER)

    asked = await chat(
        pc, [_READ_THE_TOOLS, _SEE, THE_USER_APPROVES], approvals=approvals
    )
    listed, waiting = asked.answers

    assert _SCREEN_TOOLS <= asked.tools
    assert asked.cli_beta is True
    # Reading what the computer offers asks nobody.
    assert "Work window by window." in listed
    # The call that sees a window waits for the user, and says so to Otto.
    assert json.loads(waiting)["type"] == "approval_required"
    assert "Held for the user's approval" in waiting
    assert "the result arrives later as a <held_call_result>" in waiting
    pc.computer.call.assert_not_awaited()
    (card,) = approvals.rows.values()
    assert card.message == "Use your computer “OFFICE-PC”"
    assert card.payload["subject"]["name"] == "computer use on “OFFICE-PC”"
    approvals.supervisor.assert_not_awaited()

    # The answer wakes the chat: no second message from the user.
    woken = await chat(pc, [], approvals=approvals, message=held.WAKE_MESSAGE)

    pc.computer.call.assert_awaited_once()
    assert pc.computer.call.await_args.args[:2] == ("get_window_state", {"pid": 1})
    assert '<held_call_result tool="local_pc_computer"' in woken.query
    assert "Inbox - Mail" in woken.query
    # Spent on that call: nothing is left to run a second one.
    assert approvals.rows == {} and approvals.held == []


async def test_after_a_yes_from_now_on_the_same_turn_goes_on_using_the_computer():
    """The menu's "Approve computer use on “OFFICE-PC” from now on", answered
    while the turn that asked is still running: its next calls run at once,
    and so does every later turn's."""
    pc = computer(commands=True, screen=True)
    approvals = Approvals(USER)
    another_window = (_SEE[0], {"tool": "get_window_state", "arguments": {"pid": 2}})

    turn = await chat(
        pc,
        [_SEE, THE_USER_APPROVES_FROM_NOW_ON, _CLICK, another_window],
        approvals=approvals,
    )
    waiting, clicked, seen = turn.answers

    assert json.loads(waiting)["type"] == "approval_required"
    assert "Inbox - Mail" in clicked and "Inbox - Mail" in seen
    assert _ran(pc) == [("click", None), ("get_window_state", 2)]

    later = await chat(pc, [_CLICK], approvals=approvals, message="and now?")

    assert "Inbox - Mail" in later.answers[0]
    # The call the card was for ran when the next turn began, and the click
    # after it. No card was opened after the first.
    assert _ran(pc)[2:] == [("get_window_state", 1), ("click", None)]
    assert approvals.rows == {}
    approvals.supervisor.assert_not_awaited()


@pytest.mark.parametrize(
    "answer", [THE_USER_APPROVES, THE_USER_APPROVES_FROM_NOW_ON], ids=["once", "always"]
)
async def test_the_call_made_again_after_the_yes_runs_in_that_turn_and_only_once(
    answer: tuple[str, dict[str, Any]],
):
    """The user answers while the turn that asked still runs, and Otto makes
    the same call again: it runs there and then, on the card's approval. That
    approval is spent by it, so the turn the answer wakes runs nothing more."""
    pc = computer(commands=True, screen=True)
    approvals = Approvals(USER)

    turn = await chat(pc, [_SEE, answer, _SEE], approvals=approvals)
    waiting, seen = turn.answers

    assert json.loads(waiting)["type"] == "approval_required"
    assert "Inbox - Mail" in seen
    assert _ran(pc) == [("get_window_state", 1)]

    woken = await chat(pc, [], approvals=approvals, message=held.WAKE_MESSAGE)

    assert _ran(pc) == [("get_window_state", 1)]
    assert "held_call_result" not in woken.query
    assert approvals.rows == {}


def _ran(pc: Any) -> list[tuple[str, Any]]:
    """What the computer was asked to do: each tool, and the window it named."""
    return [
        (call.args[0], call.args[1].get("pid"))
        for call in pc.computer.call.await_args_list
    ]


async def test_an_unsupervised_chat_is_asked_nothing():
    pc = computer(commands=True, screen=True)
    approvals = Approvals(USER)

    turn = await chat(pc, [_SEE, _CLICK], approvals=approvals, mode="unsupervised")

    assert all("Inbox - Mail" in answer for answer in turn.answers)
    assert pc.computer.call.await_count == 2
    assert approvals.rows == {}


# What the chat page sends once the user has answered a review card.
_THE_PAGE_SAYS = (
    "All pending reviews have been processed. For any approved reviews, call "
    "resume_capability with the corresponding review_id to execute them. For "
    "rejected reviews, no further action is needed."
)


async def test_an_account_without_the_approval_system_is_asked_on_a_review_card():
    """Computer use does not depend on the approval system. Without it the
    first turn has the tools and the CLI's computer-use beta all the same,
    and the first call asks on a review card: the same question, in the
    same words. The user's yes there, and the page's message, bring Otto
    back to run the call, and "for the rest of this chat" covers the next."""
    pc = computer(commands=True, screen=True)
    reviews = Reviews(USER)

    asked = await chat(pc, [_READ_THE_TOOLS, _SEE], reviews=reviews)
    listed, waiting = asked.answers

    assert _SCREEN_TOOLS <= asked.tools
    assert asked.cli_beta is True
    assert "Work window by window." in listed
    told = json.loads(waiting)
    assert told["type"] == "review_required"
    assert f"call resume_capability(review_id='{told['review_id']}')" in told["message"]
    pc.computer.call.assert_not_awaited()
    (card,) = reviews.waiting()
    assert card.instructions == "Use your computer “OFFICE-PC”"
    assert card.payload["tool"] == "get_window_state"

    # The user answers the card, with its switch as it opened: on.
    await reviews.answer()
    resumed = await chat(
        pc,
        [("resume_capability", {"review_id": told["review_id"]}), _CLICK],
        reviews=reviews,
        message=_THE_PAGE_SAYS,
    )
    saw, clicked = resumed.answers

    assert "Inbox - Mail" in saw
    assert "Inbox - Mail" in clicked
    assert _ran(pc) == [("get_window_state", 1), ("click", None)]
    assert reviews.waiting() == []


async def test_on_a_review_card_a_no_runs_nothing_and_otto_is_told():
    pc = computer(commands=True, screen=True)
    reviews = Reviews(USER)
    asked = await chat(pc, [_SEE], reviews=reviews)
    review_id = json.loads(asked.answers[0])["review_id"]

    await reviews.answer(approved=False)
    told = await chat(
        pc,
        [("resume_capability", {"review_id": review_id})],
        reviews=reviews,
        message=_THE_PAGE_SAYS,
    )

    assert "Review was rejected. The capability will not run." in told.answers[0]
    pc.computer.call.assert_not_awaited()


async def test_on_a_review_card_a_yes_in_the_turn_that_asked_covers_its_next_calls():
    """The user answers "Allow for the rest of this chat" while the turn that
    asked is still running. Its next calls run at once; the one that asked
    runs when Otto resumes it."""
    pc = computer(commands=True, screen=True)
    reviews = Reviews(USER)

    turn = await chat(
        pc, [_SEE, THE_USER_APPROVES_FROM_NOW_ON, _CLICK, _SEE], reviews=reviews
    )
    waiting, clicked, saw = turn.answers

    assert json.loads(waiting)["type"] == "review_required"
    assert "Inbox - Mail" in clicked and "Inbox - Mail" in saw
    assert _ran(pc) == [("click", None), ("get_window_state", 1)]


async def test_nothing_about_the_card_is_in_the_prompt_or_the_message():
    """What Otto learns of the ask, it learns from the call that was held."""
    pc = computer(commands=True, screen=True)
    approvals = Approvals(USER)

    turn = await chat(pc, [_SEE], approvals=approvals)

    (card,) = approvals.rows.values()
    said_by_the_card = (
        card.message,
        card.payload["headline"]["ask"],
        card.payload["subject"]["name"],
        card.payload["reason"],
        "from now on",
        "local_pc_computer",
    )
    assert card.payload["headline"]["ask"] == "Use your computer"
    for told in (turn.system_prompt, turn.query):
        for phrase in said_by_the_card:
            assert phrase not in told, phrase
