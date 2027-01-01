"""How computer use asks, in the two ways there are.

Where approvals are enforced, on the approval system's card: from the chat's
first turn, and its button covers the rest of the chat. Everywhere else in
Local PC's own pop-up, as before. Played as a person meets it, turn by turn
(``computer_use_harness_test``): what goes in is what Otto calls and what the
person answers, what comes out is the card, what the computer is asked to do
and what Otto reads back.
"""

import asyncio
import copy
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, get_args
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from backend.copilot.autopilot_mode import AutopilotMode
from backend.copilot.gate import (
    Decision,
    chat_rules,
    check_action,
    held,
    mcp_seam,
)
from backend.copilot.gate import review as review_store
from backend.copilot.gate.classifier import Judgement
from backend.copilot.gate.review import find_review
from backend.copilot.sdk.computer_use_harness_test import (
    ACME,
    CATALOG,
    CLICK,
    COPY,
    FILE,
    OWN,
    PASTE,
    SCRIPT,
    SEE,
    USER,
    Scene,
    begin_turn,
    connected,
    held_for_a_card,
    read,
)
from backend.copilot.tools.local_pc_shim import ShimComputerUseError

TYPE = {"tool": "type_text", "arguments": {"text": "hello"}}
SCOPES = get_args(chat_rules.Scope)
MODES = get_args(AutopilotMode)
# Whatever else ``copilot-auto-mode`` serves, and a chat with no buttons to
# answer a card with.
NO_CARDS: list[Any] = [
    pytest.param(False, None, id="approvals off"),
    pytest.param("shadow", None, id="approvals in shadow"),
    pytest.param(True, "whatsapp", id="nobody can answer a card"),
]


@pytest_asyncio.fixture
async def scene() -> AsyncIterator[Scene]:
    with Scene().playing() as scene:
        yield scene
        await scene.settle()


def both_look_first() -> Callable[..., Awaitable[Any]]:
    """``find_review`` for two identical calls made at once: each looks for a card
    before the other has opened it."""
    both_looked, looks = asyncio.Barrier(2), 0

    async def look(*args: Any) -> Any:
        nonlocal looks
        looks += 1
        found, at_first = await find_review(*args), looks <= 2
        if at_first:
            async with asyncio.timeout(10):
                await both_looked.wait()
        return found

    return look


@pytest.mark.parametrize("approvals", [True, "shadow", False])
@pytest.mark.parametrize("mode", MODES)
async def test_nobody_else_in_the_chat_may_use_the_computer(
    scene: Scene, approvals, mode
):
    """It is the computer of the person whose chat it is. Another one's turn has no
    computer use, whatever they or the owner would answer."""
    scene.approvals = approvals
    chat = scene.chat(mode)
    if approvals is not True:
        await scene.answer_the_popup(chat, allow=True)
    owners_turn = await scene.turn(chat)
    assert "local_pc_computer" in owners_turn.tools

    theirs = await begin_turn("somebody-else", chat, scene.computer)

    assert "local_pc_computer" not in theirs.tools
    refused = read(await owners_turn.call(SEE))
    assert refused["code"] == "COMPUTER_USE_CONSENT_REQUIRED"
    assert scene.cards.rows == {}
    assert scene.sent() == []


class TestOnACard:
    """Approvals are enforced for the chat."""

    @pytest.mark.parametrize("served", [True, "enforce"])
    @pytest.mark.parametrize("mode", ["auto", "ask_first"])
    @pytest.mark.parametrize("call", [SEE, CLICK], ids=["see", "act"])
    async def test_the_first_call_of_the_first_turn_asks_on_the_card(
        self, scene: Scene, served, mode, call
    ):
        scene.approvals = served
        chat = scene.chat(mode)
        turn = await scene.turn(chat)
        assert not await scene.popup_opens(chat)

        result = await turn.call(call)

        assert held_for_a_card(result)
        assert scene.sent() == []
        scene.supervisor.assert_not_awaited()
        (card,) = scene.cards.waiting()
        assert card.instructions == "Use your computer “OFFICE-PC”"
        assert isinstance(card.payload, dict)
        assert card.payload["headline"] == {
            "ask": "Use your computer",
            "object": "OFFICE-PC",
            "object_key": None,
        }
        assert card.payload["reason"] == (
            "Otto can see what is on this computer's screen, and click and type "
            "in its apps. That reaches past the folder you shared, so he asks "
            "first."
        )
        # The only kind of reason a card repeats, so it explains itself in
        # both modes.
        assert card.payload["reason_kind"] == "subject"
        assert card.payload["subject"]["name"] == "computer use on “OFFICE-PC”"
        assert card.payload["chat_rules_allowed"] == ["allow", "judge"]
        assert card.payload["approve_covers_chat"] is True
        # The driver's tool and its numbers are left off the card.
        assert set(card.payload["arguments"]) <= set(card.payload["preview"]["covers"])
        assert not await scene.popup_opens(chat)

    async def test_the_chats_row_reads_as_the_card_is_headed(self, scene: Scene):
        turn = await scene.turn(scene.chat())

        for _asked in ("first", "again while it waits"):
            row = read(await turn.call(SEE))
            assert (row["ask"], row["object"]) == ("Use your computer", "OFFICE-PC")
        assert len(scene.cards.waiting()) == 1

    async def test_two_such_calls_at_once_share_a_card_and_read_alike(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch
    ):
        """Each looks for a card before the other has opened it."""
        turn = await scene.turn(scene.chat())
        monkeypatch.setattr(review_store, "find_review", both_look_first())

        for result in await asyncio.gather(turn.call(SEE), turn.call(SEE)):
            row = read(result)
            assert (row["ask"], row["object"]) == ("Use your computer", "OFFICE-PC")
        assert len(scene.cards.waiting()) == 1

    @pytest.mark.parametrize("mode", ["auto", "ask_first"])
    async def test_approve_for_this_chat_covers_the_rest_of_it(
        self, scene: Scene, mode
    ):
        chat = scene.chat(mode)
        await (await scene.turn(chat)).call(SEE)

        await scene.answer()
        turn = await scene.turn(chat)

        assert turn.heard == [
            "Running the action you approved: Use your computer “OFFICE-PC”"
        ]
        (late,) = turn.delivered
        assert late.metadata["held_call"]["outcome"] == "approved"
        assert "Copied." in late.content
        # Nor does the chat's row show the driver's call once it ran.
        assert "arguments" not in late.metadata["held_call"]
        for call in (CLICK, SEE, TYPE):
            assert not held_for_a_card(await turn.call(call))
        assert not held_for_a_card(await (await scene.turn(chat)).call(CLICK))
        assert [tool for tool, _ in scene.sent()] == [
            "get_window_state",
            "click",
            "get_window_state",
            "type_text",
            "click",
        ]
        scene.supervisor.assert_not_awaited()

        other = await scene.turn(scene.chat(mode, id="session-2"))
        assert held_for_a_card(await other.call(SEE))

    async def test_a_button_that_only_says_approve_covers_the_one_call(
        self, scene: Scene
    ):
        """An app from before it could say "for this chat" sends no rule, and
        its person was told of none."""
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)

        await scene.answer(for_one_call=True)
        turn = await scene.turn(chat)

        assert [tool for tool, _ in scene.sent()] == ["get_window_state"]
        assert held_for_a_card(await turn.call(CLICK))

    async def test_two_cards_approved_together_run_both_and_cover_the_chat(
        self, scene: Scene
    ):
        """What the "Approve both for this chat" button sends."""
        chat = scene.chat()
        turn = await scene.turn(chat)
        for call in (SEE, CLICK):
            assert held_for_a_card(await turn.call(call))

        await scene.answer(cards=2)
        turn = await scene.turn(chat)

        outcomes = [row.metadata["held_call"]["outcome"] for row in turn.delivered]
        assert outcomes == ["approved", "approved"]
        assert [tool for tool, _ in scene.sent()] == ["get_window_state", "click"]
        assert not held_for_a_card(await turn.call(TYPE))
        assert scene.cards.rows == {}

    @pytest.mark.parametrize("call", [SEE, CLICK, PASTE, COPY, FILE, SCRIPT])
    async def test_an_unsupervised_chat_is_asked_nothing(self, scene: Scene, call):
        chat = scene.chat("unsupervised")

        result = await (await scene.turn(chat)).call(call)

        assert result["isError"] is False
        assert [tool for tool, _ in scene.sent()] == [call["tool"]]
        assert scene.cards.rows == {}
        assert not await scene.popup_opens(chat)

    @pytest.mark.parametrize(
        "scope, elsewhere", [("chat", False), ("expert", True), ("team", True)]
    )
    async def test_from_now_on_holds_where_the_person_picked(
        self, scene: Scene, scope, elsewhere: bool
    ):
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)

        await scene.answer(rule="allow", scope=scope)

        assert not held_for_a_card(await (await scene.turn(chat)).call(CLICK))
        other = await scene.turn(scene.chat(id="session-2"))
        assert held_for_a_card(await other.call(CLICK)) is not elsewhere

    async def test_a_pick_from_the_menu_counts_and_not_what_the_button_says(
        self, scene: Scene
    ):
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)

        await scene.answer(rule="judge")
        turn = await scene.turn(chat)
        scene.supervisor.assert_not_awaited()

        assert not held_for_a_card(await turn.call(CLICK))
        scene.supervisor.assert_awaited_once()
        scene.supervisor.return_value = Judgement(allowed=False, reason="it pays")
        assert held_for_a_card(await turn.call(TYPE))
        (card,) = scene.cards.waiting()
        assert isinstance(card.payload, dict)
        assert card.payload["reason_kind"] == "supervisor"
        assert card.payload["reason"] == "it pays"

    async def test_a_no_runs_nothing_and_the_next_call_asks_again(self, scene: Scene):
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)

        await scene.answer(approved=False)
        turn = await scene.turn(chat)

        (late,) = turn.delivered
        assert late.metadata["held_call"]["outcome"] == "rejected"
        assert held_for_a_card(await turn.call(CLICK))
        (card,) = scene.cards.waiting()
        assert isinstance(card.payload, dict)
        assert (
            card.payload["reason"] == "You declined this action earlier in this chat."
        )
        assert scene.sent() == []
        # A yes to that one covers the rest of the chat, as any does.
        await scene.answer()
        assert not held_for_a_card(await (await scene.turn(chat)).call(SEE))

    async def test_a_no_takes_back_a_yes_for_every_chat(self, scene: Scene):
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)
        await scene.answer(rule="judge", scope="expert")
        scene.supervisor.return_value = Judgement(allowed=False, reason="unasked")
        await (await scene.turn(chat)).call(CLICK)

        await scene.answer(approved=False)
        await scene.turn(chat)

        scene.supervisor.return_value = Judgement(allowed=True, reason="fine")
        other = await scene.turn(scene.chat(id="session-2"))
        assert held_for_a_card(await other.call(SEE))

    @pytest.mark.parametrize("scope", SCOPES)
    async def test_a_second_computer_asks_for_itself(self, scene: Scene, scope):
        await (await scene.turn(scene.chat())).call(SEE)
        await scene.answer(rule="allow", scope=scope)
        await scene.turn(scene.chats["session-1"])

        scene.computer = connected("machine-2", "LAPTOP")
        turn = await scene.turn(scene.chat(id="session-2"))

        assert held_for_a_card(await turn.call(SEE))
        assert scene.sent() == []
        (card,) = scene.cards.waiting()
        assert card.instructions == "Use your computer “LAPTOP”"

    @pytest.mark.parametrize("scope", ["expert", "team"])
    @pytest.mark.parametrize("given, other", [(OWN, ACME), (ACME, OWN)])
    async def test_a_yes_counts_only_in_the_organization_it_was_given_in(
        self, scene: Scene, scope, given: str, other: str
    ):
        chat = scene.chat(organization=given)
        await (await scene.turn(chat)).call(SEE)
        await scene.answer(rule="allow", scope=scope)
        await scene.turn(chat)
        same = await scene.turn(scene.chat(id="session-2", organization=given))
        assert not held_for_a_card(await same.call(SEE))

        turn = await scene.turn(scene.chat(id="session-3", organization=other))

        assert held_for_a_card(await turn.call(SEE))

    @pytest.mark.parametrize(
        "organization, menu",
        [
            (OWN, "computer use on “OFFICE-PC”"),
            (None, "computer use on “OFFICE-PC”"),
            (ACME, "computer use on “OFFICE-PC” in Acme"),
        ],
    )
    async def test_the_menu_names_a_teams_organization_only(
        self, scene: Scene, organization, menu: str
    ):
        turn = await scene.turn(scene.chat(organization=organization))

        await turn.call(SEE)

        (card,) = scene.cards.waiting()
        assert isinstance(card.payload, dict)
        assert card.payload["subject"]["name"] == menu
        assert card.instructions == "Use your computer “OFFICE-PC”"

    async def test_an_organization_whose_name_cannot_be_read_still_keeps_its_yes(
        self, scene: Scene
    ):
        """The card goes without its name, and the rule is for it alone."""
        scene.names_can_be_read = False
        chat = scene.chat(organization=ACME)
        await (await scene.turn(chat)).call(SEE)
        (card,) = scene.cards.waiting()
        assert isinstance(card.payload, dict)
        assert card.payload["subject"]["name"] == "computer use on “OFFICE-PC”"

        await scene.answer(rule="allow", scope="expert")

        assert not held_for_a_card(await (await scene.turn(chat)).call(CLICK))
        own = await scene.turn(scene.chat(id="session-2", organization=OWN))
        assert held_for_a_card(await own.call(SEE))

    @pytest.mark.parametrize("folders, said", [(1, "folder"), (3, "folders")])
    async def test_the_card_says_how_many_folders_are_shared(
        self, scene: Scene, folders: int, said: str
    ):
        turn = await scene.turn(scene.chat(folders=folders))

        for call in (SEE, SCRIPT):
            await turn.call(call)

        for card in scene.cards.waiting():
            assert isinstance(card.payload, dict)
            assert f"That reaches past the {said} you shared, so" in (
                card.payload["reason"]
            )

    @pytest.mark.parametrize("call", [PASTE, COPY, FILE, SCRIPT])
    @pytest.mark.parametrize("scope", [None, *SCOPES])
    async def test_the_clipboard_and_the_disk_never_ride_a_yes_to_computer_use(
        self, scene: Scene, call, scope
    ):
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)
        await scene.answer(**({"rule": "allow", "scope": scope} if scope else {}))
        turn = await scene.turn(chat)
        assert not held_for_a_card(await turn.call(CLICK))

        assert held_for_a_card(await turn.call(call))

        assert [tool for tool, _ in scene.sent()] == ["get_window_state", "click"]
        (card,) = scene.cards.waiting()
        assert isinstance(card.payload, dict)
        assert card.payload["approve_covers_chat"] is False
        # What it will do is on the card: the script, the path, the text.
        assert card.payload["arguments"] == call
        assert card.payload["preview"]["covers"] == []

    @pytest.mark.parametrize("call", [PASTE, COPY, FILE, SCRIPT])
    async def test_a_plain_approve_of_those_is_for_that_one_call(
        self, scene: Scene, call
    ):
        chat = scene.chat()
        await (await scene.turn(chat)).call(call)

        await scene.answer()
        turn = await scene.turn(chat)

        assert [tool for tool, _ in scene.sent()] == [call["tool"]]
        (late,) = turn.delivered
        assert late.metadata["held_call"]["arguments"] == call
        assert held_for_a_card(await turn.call(call))
        assert len(scene.sent()) == 1

    @pytest.mark.parametrize(
        "call, code",
        [
            ({"tool": "Click"}, "INVALID_ARGUMENT"),
            ({"tool": "click", "arguments": [1]}, "INVALID_ARGUMENT"),
            ({"tool": "click", "timeout_seconds": 0}, "INVALID_ARGUMENT"),
            ({"tool": "kill_app", "arguments": {"pid": 1}}, "FEATURE_NOT_SUPPORTED"),
            (
                {"tool": "run_script", "arguments": {"script": "x" * 30_000}},
                "TOO_LONG_TO_APPROVE",
            ),
        ],
    )
    async def test_nobody_is_asked_about_a_call_that_cannot_run(
        self, scene: Scene, call, code: str
    ):
        result = await (await scene.turn(scene.chat("ask_first"))).call(call)

        assert read(result)["code"] == code
        assert scene.cards.rows == {} and scene.sent() == []

    async def test_nobody_is_asked_while_the_tool_list_cannot_be_read(
        self, scene: Scene
    ):
        """Only that list says what a call acts on. Made again once it reads,
        the call asks on the card that is true for it."""
        turn = await scene.turn(scene.chat("ask_first"))
        scene.computer.computer.tools = AsyncMock(
            side_effect=ShimComputerUseError("SHIM_OVERLOADED", "too busy")
        )

        assert read(await turn.call(FILE))["code"] == "SHIM_OVERLOADED"
        assert scene.cards.rows == {}

        scene.computer.computer.tools = AsyncMock(return_value=CATALOG)
        assert held_for_a_card(await turn.call(FILE))
        (card,) = scene.cards.waiting()
        assert card.instructions == (
            "Copy a file on your computer to its clipboard “/home/me/cv.pdf”"
        )

    @pytest.mark.parametrize("allow", [True, False])
    async def test_an_answer_to_the_popup_counts_for_nothing(
        self, scene: Scene, allow: bool
    ):
        chat = scene.chat()
        await scene.answer_the_popup(chat, allow)

        turn = await scene.turn(chat)

        assert held_for_a_card(await turn.call(SEE))
        assert not await scene.popup_opens(chat)


class TestAnApprovalIsForWhatItsCardNamed:
    """The gate ties an approval to the exact call. Whether that call reaches
    the disk, the computer's list of tools says, and it can change meanwhile."""

    CLICK_AND_SAVE = {
        "tool": "click",
        "arguments": {"element_token": "s1:4", "debug_image_out": "/home/me/.bashrc"},
    }

    def updated(self) -> dict[str, Any]:
        """The list after an update of the app there, in which a click that
        saves a picture says so."""
        later = copy.deepcopy(CATALOG)
        click = next(tool for tool in later["tools"] if tool["name"] == "click")
        click["approval_arguments"] = {"debug_image_out": "writes a screenshot here"}
        return later

    async def test_a_yes_to_computer_use_runs_no_call_that_came_to_reach_the_disk(
        self, scene: Scene
    ):
        chat = scene.chat()
        await (await scene.turn(chat)).call(self.CLICK_AND_SAVE)
        (card,) = scene.cards.waiting()
        assert card.instructions == "Use your computer “OFFICE-PC”"

        scene.computer.computer.tools = AsyncMock(return_value=self.updated())
        await scene.answer()
        turn = await scene.turn(chat)

        assert scene.sent() == []
        (late,) = turn.delivered
        assert "the call no longer matches what was approved" in late.content
        # Made again, it asks about what it is now, and runs on that.
        assert held_for_a_card(await turn.call(self.CLICK_AND_SAVE))
        (card,) = scene.cards.waiting()
        assert card.instructions == (
            "Save a screenshot on your computer “/home/me/.bashrc”"
        )
        await scene.answer()
        await scene.turn(chat)
        assert scene.sent() == [("click", ["debug_image_out"])]

    async def test_what_it_was_asked_about_before_its_last_card_counts_for_nothing(
        self, scene: Scene
    ):
        """Asked about as a call that reaches the disk and declined; then as
        computer use, by a list that no longer says so; and by the time it runs
        the list says so again."""
        chat = scene.chat()
        scene.computer.computer.tools = AsyncMock(return_value=self.updated())
        await (await scene.turn(chat)).call(self.CLICK_AND_SAVE)
        await scene.answer(approved=False)
        await scene.turn(chat)

        scene.computer.computer.tools = AsyncMock(return_value=CATALOG)
        await (await scene.turn(chat)).call(self.CLICK_AND_SAVE)
        (card,) = scene.cards.waiting()
        assert card.instructions == "Use your computer “OFFICE-PC”"
        scene.computer.computer.tools = AsyncMock(return_value=self.updated())
        await scene.answer()
        await scene.turn(chat)

        assert scene.sent() == []

    async def test_the_same_call_while_approvals_only_watch_changes_nothing(
        self, scene: Scene
    ):
        """The card for it waits; by the time it comes again, the list says that it
        reaches the disk, and nobody is shown that."""
        chat = scene.chat()
        await (await scene.turn(chat)).call(self.CLICK_AND_SAVE)
        scene.computer.computer.tools = AsyncMock(return_value=self.updated())
        scene.approvals = "shadow"
        await scene.answer_the_popup(chat, allow=True)
        refused = read(await (await scene.turn(chat)).call(self.CLICK_AND_SAVE))
        assert refused["code"] == "APPROVAL_REQUIRED"

        scene.approvals = True
        await scene.answer()
        await scene.turn(chat)

        assert scene.sent() == []

    async def test_of_two_at_once_the_card_that_opened_is_the_one_approved(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch
    ):
        """The computer connects again between them with another list. Both find no
        card yet, and only the first one's opens."""
        turn = await scene.turn(chat := scene.chat())

        async def listed(**_: Any) -> dict[str, Any]:
            task = asyncio.current_task()
            if task is None or task.get_name() != "after it connected again":
                return CATALOG
            async with asyncio.timeout(10):
                while not scene.cards.waiting():
                    await asyncio.sleep(0)
            return self.updated()

        with monkeypatch.context() as patched:
            patched.setattr(review_store, "find_review", both_look_first())
            scene.computer.computer.tools = AsyncMock(side_effect=listed)
            told = await asyncio.gather(
                asyncio.create_task(turn.call(self.CLICK_AND_SAVE)),
                asyncio.create_task(
                    turn.call(self.CLICK_AND_SAVE), name="after it connected again"
                ),
            )
        (card,) = scene.cards.waiting()
        assert card.instructions == "Use your computer “OFFICE-PC”"
        # The chat's rows both read as that card.
        assert {read(row)["ask"] for row in told} == {"Use your computer"}

        scene.computer.computer.tools = AsyncMock(return_value=self.updated())
        await scene.answer()
        await scene.turn(chat)

        assert scene.sent() == []

    @pytest.mark.parametrize("found_first", ["the one that opened it", "the other"])
    async def test_a_yes_for_the_chat_covers_only_what_its_card_named(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch, found_first: str
    ):
        """As above, and the gate can't read the card back, so it goes on holding
        both calls. Redis gives them in any order."""
        turn = await scene.turn(chat := scene.chat())

        async def listed(**_: Any) -> dict[str, Any]:
            task = asyncio.current_task()
            if task is None or task.get_name() != "after it connected again":
                return CATALOG
            async with asyncio.timeout(10):
                while not scene.cards.waiting():
                    await asyncio.sleep(0)
            return self.updated()

        with monkeypatch.context() as patched:
            patched.setattr(review_store, "find_review", both_look_first())
            patched.setattr(held, "kept_for_its_card", AsyncMock(return_value=True))
            scene.computer.computer.tools = AsyncMock(side_effect=listed)
            await asyncio.gather(
                asyncio.create_task(
                    turn.call(self.CLICK_AND_SAVE), name="after it connected again"
                ),
                asyncio.create_task(turn.call(self.CLICK_AND_SAVE)),
            )
        scene.computer.computer.tools = AsyncMock(return_value=self.updated())

        async def both_held(session_id: str) -> dict[str, held.HeldCall]:
            calls = list((await as_stored(session_id)).items())
            assert [call.rule_key for _, call in calls] == [
                f"local_pc_computer:use@machine-1@{OWN}",
                f"local_pc_computer:click:debug_image_out@machine-1@{OWN}",
            ]
            return dict(
                calls if found_first == "the one that opened it" else calls[::-1]
            )

        as_stored = held._held
        with monkeypatch.context() as patched:
            patched.setattr(held, "_held", both_held)
            await scene.answer()
        turn = await scene.turn(chat)

        assert held_for_a_card(await turn.call(self.CLICK_AND_SAVE))
        (card,) = scene.cards.waiting()
        assert card.instructions.startswith("Save a screenshot on your computer")

    async def test_a_card_that_named_the_file_still_runs_its_call(self, scene: Scene):
        chat = scene.chat()
        await (await scene.turn(chat)).call(FILE)

        await scene.answer()
        await scene.turn(chat)

        assert scene.sent() == [("clipboard_write", ["file_path"])]

    async def test_a_call_made_again_in_the_turn_that_asked_runs_on_the_answer(
        self, scene: Scene
    ):
        """The person answers while the turn is still running."""
        turn = await scene.turn(scene.chat())
        await turn.call(FILE)
        await scene.answer()

        assert not held_for_a_card(await turn.call(FILE))

        assert scene.sent() == [("clipboard_write", ["file_path"])]
        assert held_for_a_card(await turn.call(FILE))

    async def test_a_list_that_changes_under_a_call_approves_nothing(
        self, scene: Scene
    ):
        """Between the gate's look at the call and its run, in a chat that asks
        nothing."""
        turn = await scene.turn(scene.chat("unsupervised"))
        scene.computer.computer.tools = AsyncMock(side_effect=[CATALOG, self.updated()])

        result = await turn.call(self.CLICK_AND_SAVE)

        assert read(result)["code"] == "APPROVAL_REQUIRED"
        assert scene.sent() == []

    async def test_another_computer_connecting_under_a_call_approves_nothing(
        self, scene: Scene
    ):
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)
        await scene.answer()
        turn = await scene.turn(chat)
        sent = len(scene.sent())

        async def read_while_another_connects(**_: Any) -> dict[str, Any]:
            scene.computer.machine_id = "machine-2"
            return CATALOG

        scene.computer.computer.tools = AsyncMock(
            side_effect=read_while_another_connects
        )

        assert read(await turn.call(CLICK))["code"] == "APPROVAL_REQUIRED"
        assert len(scene.sent()) == sent


@pytest.mark.parametrize("approvals, platform", NO_CARDS)
class TestInThePopUp:
    """No card can ask, so everything is as it was."""

    async def test_the_popup_asks_and_the_tools_wait_for_its_answer(
        self, scene: Scene, approvals, platform
    ):
        scene.approvals = approvals
        chat = scene.chat(source_platform=platform)

        assert "local_pc_computer" not in (await scene.turn(chat)).tools
        assert await scene.popup_opens(chat)
        assert (await scene.status(chat)).computer_use_asks_on_a_card is False

        await scene.answer_the_popup(chat, allow=True)

        assert "local_pc_computer" in (await scene.turn(chat)).tools
        assert not await scene.popup_opens(chat)

    @pytest.mark.parametrize("mode", MODES)
    async def test_its_yes_covers_every_call_but_one_that_reaches_the_disk(
        self, scene: Scene, approvals, platform, mode
    ):
        scene.approvals = approvals
        chat = scene.chat(mode, source_platform=platform)
        await scene.answer_the_popup(chat, allow=True)
        turn = await scene.turn(chat)

        for call in (SEE, CLICK, PASTE, COPY):
            assert (await turn.call(call))["isError"] is False
        for call in (FILE, SCRIPT):
            refused = read(await turn.call(call))
            assert refused["code"] == "APPROVAL_REQUIRED"
            assert "this chat may not be able to ask" in refused["error"]

        assert [tool for tool, _ in scene.sent()] == [
            "get_window_state",
            "click",
            "clipboard_read",
            "clipboard_write",
        ]
        assert scene.cards.rows == {}

    async def test_a_call_that_cannot_run_is_told_why_and_nobody_is_asked(
        self, scene: Scene, approvals, platform
    ):
        scene.approvals = approvals
        chat = scene.chat(source_platform=platform)
        await scene.answer_the_popup(chat, allow=True)
        turn = await scene.turn(chat)

        too_long = {"tool": "run_script", "arguments": {"script": "x" * 30_000}}
        assert read(await turn.call({"tool": "Click"}))["code"] == "INVALID_ARGUMENT"
        assert read(await turn.call(too_long))["code"] == "APPROVAL_REQUIRED"
        scene.computer.computer.tools = AsyncMock(
            side_effect=ShimComputerUseError("SHIM_OVERLOADED", "too busy")
        )
        assert read(await turn.call(SEE))["code"] == "SHIM_OVERLOADED"
        assert scene.cards.rows == {} and scene.sent() == []

    async def test_its_no_keeps_the_tools_away_and_does_not_ask_again(
        self, scene: Scene, approvals, platform
    ):
        scene.approvals = approvals
        chat = scene.chat(source_platform=platform)

        await scene.answer_the_popup(chat, allow=False)

        assert "local_pc_computer" not in (await scene.turn(chat)).tools
        assert not await scene.popup_opens(chat)

    async def test_a_computer_that_offers_more_asks_again(
        self, scene: Scene, approvals, platform
    ):
        scene.approvals = approvals
        chat = scene.chat(source_platform=platform)
        await scene.answer_the_popup(chat, allow=True)

        scene.computer.computer_use_tools = [
            *scene.computer.computer_use_tools,
            "zoom",
        ]

        assert "local_pc_computer" not in (await scene.turn(chat)).tools
        assert await scene.popup_opens(chat)


async def test_shadow_records_what_the_card_would_have_asked(scene: Scene):
    """Nothing is held in shadow, and the record says what enforcing would do."""
    scene.approvals = "shadow"
    chat = scene.chat()
    await scene.answer_the_popup(chat, allow=True)

    await (await scene.turn(chat)).call(SEE)
    await scene.settle()

    (event,) = scene.shadowed.call_args_list
    recorded = event.args[2]
    assert recorded["reason_code"] == "subject_ask"
    assert {mode: recorded[f"verdict_{mode}"] for mode in MODES} == {
        "ask_first": "ask",
        "auto": "ask",
        "unsupervised": "run",
    }


class TestApprovalsSwitchedInTheMiddleOfAChat:
    async def test_on_the_popups_yes_no_longer_counts_and_the_card_asks(
        self, scene: Scene
    ):
        scene.approvals = False
        chat = scene.chat()
        await scene.answer_the_popup(chat, allow=True)
        turn = await scene.turn(chat)
        assert not held_for_a_card(await turn.call(SEE))

        scene.approvals = True

        # In the turn that was running, and in the next.
        assert held_for_a_card(await turn.call(CLICK))
        assert not await scene.popup_opens(chat)
        await scene.answer()
        assert not held_for_a_card(await (await scene.turn(chat)).call(TYPE))

    async def test_on_before_anyone_answered_shuts_the_popup(self, scene: Scene):
        scene.approvals = False
        chat = scene.chat()
        assert "local_pc_computer" not in (await scene.turn(chat)).tools
        assert await scene.popup_opens(chat)

        scene.approvals = True

        assert not await scene.popup_opens(chat)
        assert held_for_a_card(await (await scene.turn(chat)).call(SEE))

    async def test_off_a_yes_on_the_card_no_longer_counts_and_the_popup_asks(
        self, scene: Scene
    ):
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)
        await scene.answer()
        turn = await scene.turn(chat)
        assert not held_for_a_card(await turn.call(CLICK))
        sent = len(scene.sent())

        scene.approvals = False

        refused = read(await turn.call(CLICK))
        assert refused["code"] == "COMPUTER_USE_CONSENT_REQUIRED"
        assert len(scene.sent()) == sent
        assert await scene.popup_opens(chat)
        await scene.answer_the_popup(chat, allow=True)
        assert (await turn.call(CLICK))["isError"] is False
        assert (await (await scene.turn(chat)).call(SEE))["isError"] is False

    async def test_off_before_an_approved_call_ran_it_does_not_run(self, scene: Scene):
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)
        await scene.answer()

        scene.approvals = False
        turn = await scene.turn(chat)

        (late,) = turn.delivered
        assert late.metadata["held_call"]["outcome"] == "closed"
        assert scene.sent() == []
        assert await scene.popup_opens(chat)

    @pytest.mark.parametrize("before", [True, False])
    async def test_between_the_gates_look_at_a_call_and_its_run_nothing_runs(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch, before: bool
    ):
        """Unsupervised with approvals on, and the pop-up's yes with them off:
        either would have run the call, and neither is a yes in the other."""
        scene.approvals = before
        chat = scene.chat("unsupervised")
        if not before:
            await scene.answer_the_popup(chat, allow=True)
        turn = await scene.turn(chat)

        async def check_then_switch(*args: Any, **kwargs: Any) -> Decision:
            decision = await check_action(*args, **kwargs)
            scene.approvals = not before
            return decision

        monkeypatch.setattr(mcp_seam, "check_action", check_then_switch)
        result = await turn.call(CLICK)

        assert result["isError"] is True
        assert scene.sent() == []


async def test_what_is_on_record_names_the_person_the_computer_and_the_organization(
    scene: Scene,
):
    """The rule's own key: another account's yes is no yes here either."""
    chat = scene.chat(organization=ACME)
    await (await scene.turn(chat)).call(SEE)
    await scene.answer(rule="allow", scope="expert")

    keys = {key.decode() for key in await scene.redis.keys("copilot:gate:ask:*")}

    assert keys == {
        f"copilot:gate:ask:chat:session-1:{USER}:local_pc_computer:use@machine-1@{ACME}",
        f"copilot:gate:ask:expert:{USER}:otto:local_pc_computer:use@machine-1@{ACME}",
    }
