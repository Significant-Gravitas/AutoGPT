"""Taking computer use back: what the chat's page says of it, and what its "Stop
allowing" does. Played as a person meets it (``computer_use_harness_test``)."""

import asyncio
import time
from collections.abc import AsyncIterator
from itertools import count
from typing import Any
from unittest.mock import AsyncMock

import fastapi
import pytest
import pytest_asyncio

from backend.copilot.gate import chat_rules, held
from backend.copilot.gate.classifier import Judgement
from backend.copilot.gate.review import APPROVAL_TTL
from backend.copilot.model import ChatSession
from backend.copilot.sdk import computer_use_asking
from backend.copilot.sdk.computer_use_harness_test import (
    ACME,
    CATALOG,
    CLICK,
    OWN,
    PASTE,
    SCRIPT,
    SEE,
    USER,
    Scene,
    connected,
    held_for_a_card,
    read,
)
from backend.copilot.tools.local_pc_shim import _CAPACITY_WAIT_TIMEOUT_SECONDS

WIDER = ["expert", "team"]
_HANG_SECONDS = 30
# What the page says of a chat that has nothing to stop.
ASKS = ("asks", None, False)


@pytest_asyncio.fixture
async def scene() -> AsyncIterator[Scene]:
    with Scene().playing() as scene:
        yield scene
        await scene.settle()


async def allowed(scene: Scene, call: dict[str, Any] = SEE, **chat: Any) -> ChatSession:
    """A chat in which Otto made *call* and the person said yes on its card."""
    made = scene.chat(**chat)
    assert held_for_a_card(await (await scene.turn(made)).call(call))
    await scene.answer()
    await scene.turn(made)
    return made


async def allow_from_now_on(
    scene: Scene, scope: Any, call: dict[str, Any] = SEE, **chat: Any
) -> ChatSession:
    made = scene.chat(**chat)
    assert held_for_a_card(await (await scene.turn(made)).call(call))
    await scene.answer(rule="allow", scope=scope)
    await scene.turn(made)
    return made


async def approved_and_waiting(scene: Scene) -> ChatSession:
    """A chat whose next turn starts a call that the person approved, and only that."""
    chat = scene.chat()
    await (await scene.turn(chat)).call(PASTE)
    await scene.answer(for_one_call=True)
    return chat


async def asks(scene: Scene, chat: ChatSession, call: dict[str, Any] = CLICK) -> bool:
    return held_for_a_card(await (await scene.turn(chat)).call(call))


def lost_from(broken: pytest.MonkeyPatch, module: Any, name: str, nth: int) -> None:
    """The store is out of reach from the *nth* time that *module* uses it so."""
    use, uses = getattr(module, name), count(1)

    async def lost(*args: Any, **kwargs: Any) -> Any:
        if next(uses) >= nth:
            raise ConnectionError("out of reach")
        return await use(*args, **kwargs)

    broken.setattr(module, name, lost)


class TestWhereACardAsks:
    async def test_the_next_call_asks_in_the_running_turn_and_in_later_ones(
        self, scene: Scene
    ):
        chat = await allowed(scene)
        turn = await scene.turn(chat)
        assert not held_for_a_card(await turn.call(CLICK))
        ran = len(scene.sent())

        await scene.stop_allowing(chat)

        assert held_for_a_card(await turn.call(CLICK))
        (card,) = scene.cards.waiting()
        assert isinstance(card.payload, dict)
        # As if nobody had answered: they took a yes back and declined nothing.
        assert card.payload["reason_kind"] == "subject"
        assert "so he asks first" in card.payload["reason"]
        assert await asks(scene, chat, SEE)
        assert len(scene.sent()) == ran

        await scene.answer(cards=2)
        assert not await asks(scene, chat)

    async def test_a_call_approved_before_it_does_not_start_after_it(
        self, scene: Scene
    ):
        """An approved call can wait an hour for its turn, as while the chat's other
        cards have no answer."""
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)
        await scene.answer()

        await scene.stop_allowing(chat)
        turn = await scene.turn(chat)

        (late,) = turn.delivered
        assert "pressed Stop allowing" in late.content
        assert scene.sent() == []
        # Asked again and approved again, it runs.
        assert await asks(scene, chat, SEE)
        await scene.answer()
        await scene.turn(chat)
        assert [tool for tool, _ in scene.sent()] == ["get_window_state"]

    @pytest.mark.parametrize(
        "scope, stopped", [("chat", False), ("expert", True), ("team", True)]
    )
    async def test_nor_does_one_approved_in_another_chat_that_the_stop_reaches(
        self, scene: Scene, scope, stopped: bool
    ):
        chat = await allow_from_now_on(scene, scope, id="session-2")
        waiting = await approved_and_waiting(scene)

        await scene.stop_allowing(chat)
        await scene.turn(waiting)

        ran = [tool for tool, _ in scene.sent()]
        assert ran == ["get_window_state"] + ([] if stopped else ["clipboard_read"])

    async def test_of_two_at_once_the_later_counts(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch
    ):
        """The later in time, also where the earlier is written after it."""
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)
        await scene.answer()
        (card,) = scene.cards.rows.values()
        assert card.reviewed_at is not None
        approved = card.reviewed_at.timestamp()

        for at in (approved + 1, approved - 1):
            monkeypatch.setattr(computer_use_asking, "time", lambda: at)
            await scene.stop_allowing(chat)
        await scene.turn(chat)

        assert scene.sent() == []

    async def test_no_chat_of_theirs_asks_less_after_it(self, scene: Scene):
        """As an Unsupervised one would, in which the supervisor looks first on the
        user's word."""
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)
        await scene.answer(rule="judge", scope="team")
        scene.supervisor.return_value = Judgement(allowed=False, reason="no")
        unsupervised = scene.chat("unsupervised", id="session-2")
        assert await asks(scene, unsupervised, SEE)

        await scene.stop_allowing(chat)

        assert await asks(scene, unsupervised, CLICK)
        assert await scene.stands(unsupervised) == ASKS

    async def test_nor_one_that_cannot_be_told_from_it(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch
    ):
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)
        await scene.answer()
        monkeypatch.setattr(
            computer_use_asking,
            "get_redis_async",
            AsyncMock(side_effect=ConnectionError("out of reach")),
        )

        turn = await scene.turn(chat)

        (late,) = turn.delivered
        assert "could not be checked just now" in late.content
        assert scene.sent() == []

    async def test_one_that_failed_halfway_is_finished_by_the_next(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch
    ):
        """From a chat that has no yes of its own, so that only the one for every
        chat leads to the others."""
        with_its_own = await allowed(scene, id="session-0")
        given_in = await allow_from_now_on(scene, "team")
        chat = scene.chat(id="session-2")

        with monkeypatch.context() as broken:
            lost_from(broken, chat_rules, "string_compare_and_set", 2)
            with pytest.raises(fastapi.HTTPException):
                await scene.stop_allowing(chat)
        assert await scene.stands(chat) == ("allowed", "team", True)

        await scene.stop_allowing(chat)

        for one in (chat, given_in, with_its_own):
            assert await asks(scene, one)

    @pytest.mark.parametrize("nth", [1, 2])
    async def test_one_that_failed_halfway_ends_the_calls_that_wait(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch, nth: int
    ):
        """In each chat that it reaches, however little of the yes it took back."""
        chat = await allow_from_now_on(scene, "team", id="session-2")
        waiting = await approved_and_waiting(scene)

        with monkeypatch.context() as broken:
            lost_from(broken, chat_rules, "string_compare_and_set", nth)
            with pytest.raises(fastapi.HTTPException):
                await scene.stop_allowing(chat)
        await scene.turn(waiting)

        assert [tool for tool, _ in scene.sent()] == ["get_window_state"]

    async def test_one_that_could_not_begin_leaves_the_next_its_whole_reach(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch
    ):
        chat = await allow_from_now_on(scene, "team", id="session-2")
        waiting = await approved_and_waiting(scene)

        with monkeypatch.context() as broken:
            # What was asked about is read, and then the stop can't be kept.
            lost_from(broken, computer_use_asking, "get_redis_async", 2)
            with pytest.raises(fastapi.HTTPException):
                await scene.stop_allowing(chat)
        assert await scene.stands(chat) == ("allowed", "team", True)

        await scene.stop_allowing(chat)
        await scene.turn(waiting)

        assert [tool for tool, _ in scene.sent()] == ["get_window_state"]

    async def test_one_that_has_taken_the_yes_back_has_worked(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch
    ):
        """Though all that comes after it fails: nobody is told that computer use is still
        allowed, and to try again."""
        chat = await allow_from_now_on(scene, "team", id="session-2")
        waiting = await approved_and_waiting(scene)

        with monkeypatch.context() as broken:
            lost_from(broken, computer_use_asking, "get_redis_async", 3)
            await scene.stop_allowing(chat)
        await scene.turn(waiting)

        assert await scene.stands(chat) == ASKS
        assert [tool for tool, _ in scene.sent()] == ["get_window_state"]

    async def test_a_yes_for_another_chat_stands(self, scene: Scene):
        chat, other = await allowed(scene), await allowed(scene, id="session-2")

        await scene.stop_allowing(chat)

        assert await asks(scene, chat)
        assert not await asks(scene, other)

    @pytest.mark.parametrize("scope", WIDER)
    async def test_a_yes_for_every_chat_ends_in_every_chat(self, scene: Scene, scope):
        """In one that has a yes of its own too, and in the one it was given in,
        where it is kept as that chat's as well."""
        with_its_own = await allowed(scene, id="session-0")
        given_in = await allow_from_now_on(scene, scope)
        chat = scene.chat(id="session-2")
        assert not await asks(scene, chat)

        await scene.stop_allowing(chat)

        for one in (chat, given_in, with_its_own, scene.chat(id="session-3")):
            assert await asks(scene, one)
            assert await scene.stands(one) == ASKS

    @pytest.mark.parametrize("scope, ends", [("expert", False), ("team", True)])
    async def test_whose_chats_it_ends_in(self, scene: Scene, scope, ends: bool):
        """Every chat with Otto is not every chat with Maya. Every Expert is."""
        with_maya = await allow_from_now_on(
            scene, "expert", id="session-2", expert="maya"
        )
        chat = await allow_from_now_on(scene, scope)

        await scene.stop_allowing(chat)

        assert await asks(scene, chat)
        assert await asks(scene, with_maya) is ends
        another = scene.chat(id="session-3", expert="maya")
        assert await asks(scene, another) is ends

    @pytest.mark.parametrize("scope", WIDER)
    async def test_nothing_is_left_of_it_where_it_was_given(self, scene: Scene, scope):
        chat = await allow_from_now_on(scene, scope)

        await scene.stop_allowing(chat)

        assert await asks(scene, chat)
        assert await scene.redis.keys("copilot:gate:ask:*") == []

    @pytest.mark.parametrize("call", [PASTE, SCRIPT], ids=["clipboard", "script"])
    @pytest.mark.parametrize("scope", ["chat", *WIDER])
    async def test_what_has_a_card_of_its_own_ends_with_it(
        self, scene: Scene, scope, call
    ):
        """A script works apps too, on a yes of its own. In another chat, too."""
        chat = await allow_from_now_on(scene, scope, call)
        used_in = chat
        if scope != "chat":
            used_in = await allowed(scene, id="session-2")
            assert not await asks(scene, scene.chat(id="session-3"), call)
        assert not await asks(scene, used_in, call)

        await scene.stop_allowing(used_in)

        assert await asks(scene, used_in, call)
        if scope != "chat":
            assert await asks(scene, scene.chat(id="session-4"), call)

    async def test_letting_otto_judge_ends_too(self, scene: Scene):
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)
        await scene.answer(rule="judge", scope="expert")
        await scene.turn(chat)
        assert not await asks(scene, chat)
        judged = scene.supervisor.await_count

        await scene.stop_allowing(chat)

        assert await asks(scene, chat)
        assert scene.supervisor.await_count == judged

    async def test_another_computer_and_another_organization_keep_theirs(
        self, scene: Scene
    ):
        chat = await allow_from_now_on(scene, "expert")
        at_acme = await allow_from_now_on(
            scene, "expert", id="session-2", organization=ACME
        )
        office, scene.computer = scene.computer, connected("machine-2", "LAPTOP")
        on_the_laptop = await allow_from_now_on(scene, "expert", id="session-3")

        await scene.stop_allowing(chat)

        assert not await asks(scene, on_the_laptop)
        scene.computer = office
        assert not await asks(scene, at_acme)
        assert await asks(scene, chat)

    async def test_a_no_stays_a_no(self, scene: Scene):
        chat = await allowed(scene)
        assert held_for_a_card(await (await scene.turn(chat)).call(SCRIPT))
        await scene.answer(approved=False)
        await scene.turn(chat)

        await scene.stop_allowing(chat)

        assert await asks(scene, chat, SCRIPT)
        (card,) = scene.cards.waiting()
        assert isinstance(card.payload, dict)
        assert (
            card.payload["reason"] == "You declined this action earlier in this chat."
        )

    async def test_it_works_while_the_computer_is_off(self, scene: Scene):
        chat = await allowed(scene)
        scene.online = False

        await scene.stop_allowing(chat)

        scene.online = True
        assert await asks(scene, chat)

    @pytest.mark.parametrize("call", [SEE, SCRIPT], ids=["see", "script"])
    async def test_nobody_is_asked_for_a_yes_that_nothing_could_take_back(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch, call
    ):
        """What a stop goes by could not be kept."""
        chat = scene.chat()
        turn = await scene.turn(chat)
        monkeypatch.setattr(
            computer_use_asking,
            "get_redis_async",
            AsyncMock(side_effect=ConnectionError("out of reach")),
        )

        refused = read(await turn.call(call))

        assert "could not be checked just now" in refused["error"]
        assert scene.cards.waiting() == []
        assert scene.sent() == []


class TestWhereThePopUpAsks:
    async def test_the_tools_go_and_it_does_not_open_by_itself(self, scene: Scene):
        scene.approvals = "shadow"
        chat = scene.chat()
        await scene.answer_the_popup(chat, allow=True)
        turn = await scene.turn(chat)
        assert (await turn.call(CLICK))["isError"] is False

        await scene.stop_allowing(chat)

        assert read(await turn.call(CLICK))["code"] == "COMPUTER_USE_CONSENT_REQUIRED"
        assert "local_pc_computer" not in (await scene.turn(chat)).tools
        assert not await scene.popup_opens(chat)
        assert [tool for tool, _ in scene.sent()] == ["click"]

        # Its own "Allow" is the way back.
        await scene.answer_the_popup(chat, allow=True)
        assert (await (await scene.turn(chat)).call(SEE))["isError"] is False

    async def test_its_yes_is_taken_back_in_an_unsupervised_chat_too(
        self, scene: Scene
    ):
        """The pop-up asks whatever the chat's mode."""
        scene.approvals = False
        chat = scene.chat("unsupervised")
        await scene.answer_the_popup(chat, allow=True)

        await scene.stop_allowing(chat)

        assert await scene.stands(chat) == ("refused", None, False)
        assert "local_pc_computer" not in (await scene.turn(chat)).tools

    async def test_a_yes_for_another_chat_stands(self, scene: Scene):
        scene.approvals = False
        chat, other = scene.chat(), scene.chat(id="session-2")
        for one in (chat, other):
            await scene.answer_the_popup(one, allow=True)

        await scene.stop_allowing(chat)

        assert "local_pc_computer" in (await scene.turn(other)).tools


class TestApprovalsSwitchedAfterwards:
    """Each way of asking has an answer of its own, and neither comes back."""

    async def test_off_the_popups_yes_from_before_stays_taken_back(self, scene: Scene):
        scene.approvals = False
        chat = scene.chat()
        await scene.answer_the_popup(chat, allow=True)
        scene.approvals = True
        await (await scene.turn(chat)).call(SEE)
        await scene.answer()
        await scene.turn(chat)

        await scene.stop_allowing(chat)
        scene.approvals = False

        assert "local_pc_computer" not in (await scene.turn(chat)).tools

    async def test_on_the_cards_yes_from_before_stays_taken_back(self, scene: Scene):
        chat = await allowed(scene)
        scene.approvals = False
        await scene.answer_the_popup(chat, allow=True)

        await scene.stop_allowing(chat)
        scene.approvals = True

        assert await asks(scene, chat)


class TestWhatThePageSays:
    async def test_it_follows_a_yes_and_its_end(self, scene: Scene):
        chat = scene.chat()
        assert await scene.stands(chat) == ASKS
        await (await scene.turn(chat)).call(SEE)
        assert await scene.stands(chat) == ASKS

        await scene.answer()
        assert await scene.stands(chat) == ("allowed", "chat", True)

        await scene.stop_allowing(chat)
        assert await scene.stands(chat) == ASKS

    @pytest.mark.parametrize("scope", ["chat", *WIDER])
    @pytest.mark.parametrize("rule, how", [("allow", "allowed"), ("judge", "judged")])
    async def test_it_says_how_far_the_yes_reaches(
        self, scene: Scene, scope, rule, how
    ):
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)
        await scene.answer(rule=rule, scope=scope)

        # In the chat it was given in, where it is that chat's own yes as well.
        assert await scene.stands(chat) == (how, scope, True)
        elsewhere = await scene.stands(scene.chat(id="session-2"))
        assert elsewhere == (ASKS if scope == "chat" else (how, scope, True))

    async def test_a_script_allowed_from_now_on_can_be_taken_back_by_itself(
        self, scene: Scene
    ):
        chat = await allow_from_now_on(scene, "expert", SCRIPT)
        assert await scene.stands(chat) == ("asks", None, True)

        await scene.stop_allowing(chat)

        assert await scene.stands(chat) == ASKS

    async def test_unsupervised_asks_nothing_until_the_person_says_no(
        self, scene: Scene
    ):
        chat = scene.chat("unsupervised")
        assert await scene.stands(chat) == ("unsupervised", None, False)

        key = computer_use_asking.use_key(
            computer_use_asking.place_of(scene.computer.machine_id, chat)
        )
        await chat_rules.set_ask(chat.session_id, key, USER, None)

        assert await scene.stands(chat) == ASKS

    @pytest.mark.parametrize("scope", ["chat", *WIDER])
    @pytest.mark.parametrize(
        "rule, how", [("allow", "unsupervised"), ("judge", "judged")]
    )
    async def test_a_yes_from_before_the_chat_was_unsupervised(
        self, scene: Scene, scope, rule, how
    ):
        """Without it the next call would run all the same, or run without the
        supervisor's look. So there is nothing to stop, and a page from before the
        switch is not told that it was."""
        chat = scene.chat()
        await (await scene.turn(chat)).call(SEE)
        await scene.answer(rule=rule, scope=scope)
        before = await scene.stands(chat)

        chat.metadata.autopilot_mode = "unsupervised"

        holds = scope if rule == "judge" else None
        assert await scene.stands(chat) == (how, holds, False)
        with pytest.raises(fastapi.HTTPException) as told:
            await scene.stop_allowing(chat)
        assert told.value.status_code == 409
        # It counts again once the chat asks again, and can be stopped then.
        chat.metadata.autopilot_mode = "auto"
        assert await scene.stands(chat) == before

    async def test_while_the_computer_is_off_it_says_only_what_can_be_taken_back(
        self, scene: Scene
    ):
        chat, other = await allowed(scene), scene.chat(id="session-2")
        scene.online = False

        assert await scene.stands(chat) == ("allowed", "chat", True)
        assert await scene.stands(other) is None

    async def test_so_it_does_of_the_popups_yes(self, scene: Scene):
        scene.approvals = False
        chat = scene.chat()
        await scene.answer_the_popup(chat, allow=True)
        scene.online = False
        assert await scene.stands(chat) == ("allowed", "chat", True)

        await scene.stop_allowing(chat)

        assert await scene.stands(chat) is None
        scene.online = True
        assert "local_pc_computer" not in (await scene.turn(chat)).tools

    async def test_the_line_is_about_computer_use_and_the_stop_about_all_of_it(
        self, scene: Scene
    ):
        """Seeing the screen is allowed in this chat, the clipboard in every one."""
        chat = await allowed(scene)
        await (await scene.turn(chat)).call(PASTE)
        await scene.answer(rule="allow", scope="team")
        other = scene.chat(id="session-2")
        assert await scene.stands(chat) == ("allowed", "chat", True)
        assert await scene.stands(other) == ("asks", None, True)

        await scene.stop_allowing(chat)

        assert await scene.stands(chat) == await scene.stands(other) == ASKS
        assert await asks(scene, other, PASTE)

    async def test_the_popups_answers(self, scene: Scene):
        scene.approvals = False
        chat = scene.chat()
        assert await scene.stands(chat) == ASKS
        await scene.answer_the_popup(chat, allow=True)
        assert await scene.stands(chat) == ("allowed", "chat", True)
        await scene.stop_allowing(chat)
        assert await scene.stands(chat) == ("refused", None, False)
        scene.online = False
        assert await scene.stands(chat) is None

    async def test_an_answer_that_cannot_be_read_leaves_the_rest_of_the_status(
        self, scene: Scene, monkeypatch: pytest.MonkeyPatch
    ):
        chat = await allowed(scene)
        monkeypatch.setattr(
            chat_rules,
            "get_redis_async",
            AsyncMock(side_effect=ConnectionError("out of reach")),
        )

        status = await scene.status(chat)

        assert status.kind == "shim"
        assert status.computer_use_stands is None


@pytest.mark.parametrize("approvals, asked", [(True, 2), (False, 1)])
async def test_a_call_that_is_being_taken_up_does_not_start_after_a_stop(
    scene: Scene, approvals: bool, asked: int
):
    """The computer is asked for its tools just before a call: *asked* counts how often.
    The user stops it while that is under way."""
    scene.approvals = approvals
    chat = await allowed(scene) if approvals else scene.chat()
    await scene.answer_the_popup(chat, allow=True)
    turn, ran = await scene.turn(chat), scene.sent()
    times: list[Any] = []

    async def then_stopped(**guard: Any) -> dict[str, Any]:
        times.append(guard)
        if len(times) == asked:
            await scene.stop_allowing(chat)
        return CATALOG

    scene.computer.computer.tools.side_effect = then_stopped
    answer = await turn.call(CLICK)

    assert "pressed Stop allowing" in read(answer)["error"]
    assert scene.sent() == ran


@pytest.mark.parametrize("approvals", [True, False])
async def test_a_call_let_run_while_the_yes_is_going_does_not_start_after_the_stop(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, approvals: bool
):
    """The yes still counts when the call is made. Then the computer is busy until the
    stop is done."""
    scene.approvals = approvals
    chat = await allowed(scene) if approvals else scene.chat()
    await scene.answer_the_popup(chat, allow=True)
    turn, ran = await scene.turn(chat), scene.sent()
    calls: list[asyncio.Task[dict[str, Any]]] = []
    let_run, stopped = asyncio.Event(), asyncio.Event()
    take_back, send = chat_rules.take_back, scene.computer.computer.call.side_effect

    async def with_a_call_before_it(*args: Any, **kwargs: Any) -> None:
        calls.append(asyncio.create_task(turn.call(CLICK)))
        await asyncio.wait_for(let_run.wait(), _HANG_SECONDS)
        await take_back(*args, **kwargs)

    async def once_there_is_room(*args: Any, **kwargs: Any) -> dict[str, Any]:
        let_run.set()
        await stopped.wait()
        return await send(*args, **kwargs)

    monkeypatch.setattr(chat_rules, "take_back", with_a_call_before_it)
    scene.computer.computer.call.side_effect = once_there_is_room
    try:
        await scene.stop_allowing(chat)
    finally:
        stopped.set()
        (answer,) = await asyncio.gather(*calls)

    assert "pressed Stop allowing" in read(answer)["error"]
    assert scene.sent() == ran


async def test_a_call_that_the_supervisor_looks_at_does_not_start_after_a_stop(
    scene: Scene,
):
    """It takes seconds to decide, and they stop it meanwhile."""
    chat = scene.chat()
    await (await scene.turn(chat)).call(SEE)
    await scene.answer(rule="judge")
    turn, ran = await scene.turn(chat), scene.sent()

    async def then_stopped(*_: Any, **__: Any) -> Judgement:
        await scene.stop_allowing(chat)
        return Judgement(allowed=True, reason="looks fine")

    scene.supervisor.side_effect = then_stopped
    answer = await turn.call(CLICK)

    scene.supervisor.assert_awaited()
    assert "pressed Stop allowing" in read(answer)["error"]
    assert scene.sent() == ran


async def test_a_chat_with_a_teams_expert_neither_shows_nor_ends_a_wider_yes(
    scene: Scene,
):
    """That is the person's word on their own Experts, and counts for nothing there."""
    own = await allow_from_now_on(scene, "team")
    with_the_teams = scene.chat(id="session-2", expert="finance")
    with_the_teams.metadata.team_expert = True
    assert await scene.stands(with_the_teams) == ASKS

    await scene.stop_allowing(with_the_teams)

    assert await scene.stands(own) == ("allowed", "team", True)


@pytest.mark.parametrize("approvals", [True, False])
@pytest.mark.parametrize(
    "out_of_reach",
    [
        "backend.copilot.gate.chat_rules.get_redis_async",
        "backend.copilot.gate.chat_rules.string_compare_and_set",
        "backend.copilot.sdk.computer_use_asking.get_redis_async",
        "backend.api.features.local_executor.consent.get_redis_async",
    ],
)
async def test_a_stop_that_did_not_happen_says_so(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, approvals: bool, out_of_reach: str
):
    """That it is still allowed, which is then so: the answer that counts goes last."""
    chat = await allowed(scene)
    await scene.answer_the_popup(chat, allow=True)
    scene.approvals = approvals

    with monkeypatch.context() as broken:
        broken.setattr(
            out_of_reach, AsyncMock(side_effect=ConnectionError("out of reach"))
        )
        with pytest.raises(fastapi.HTTPException) as told:
            await scene.stop_allowing(chat)

    assert told.value.status_code == 503
    assert await scene.stands(chat) == ("allowed", "chat", True)


async def test_the_person_is_the_one_who_said_yes(scene: Scene):
    """Another account's answers are neither shown nor touched."""
    chat = await allowed(scene, organization=OWN)
    place = computer_use_asking.place_of(scene.computer.machine_id, chat)
    key = computer_use_asking.use_key(place)
    await chat_rules.set_rule(chat.session_id, "somebody-else", key, "allow")

    await scene.stop_allowing(chat)

    theirs = await chat_rules.rule_for(chat.session_id, key, "somebody-else", None)
    assert theirs is not None and theirs.rule == "allow"


async def test_a_stop_is_kept_until_no_call_from_before_it_can_start(scene: Scene):
    """One can be taken up in the last second of its approval, and then the computer has
    no room for it."""
    chat = await allowed(scene)

    await scene.stop_allowing(chat)

    place = computer_use_asking.place_of(scene.computer.machine_id, chat)
    kept = await scene.redis.ttl(computer_use_asking._stopped_key(USER, place))
    at_the_latest = APPROVAL_TTL.total_seconds() + _CAPACITY_WAIT_TIMEOUT_SECONDS
    assert kept > at_the_latest


def test_what_was_asked_about_is_kept_longer_than_any_answer_to_it():
    """A stop finds a yes by it. An answer can come as late as its card waits,
    and then lasts as long as a rule does."""
    assert computer_use_asking._ASKED_ABOUT_TTL_SECONDS > (
        held._TTL_SECONDS + chat_rules._TTL_SECONDS
    )


async def test_what_was_asked_about_long_ago_is_let_go(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
):
    """Though the person has gone on using the computer all along."""
    start, day = time.time(), 24 * 60 * 60
    for id, days in (("old", 0), ("in between", 100), ("new", 151)):
        monkeypatch.setattr(computer_use_asking, "time", lambda: start + days * day)
        chat = scene.chat(id=id)
        await (await scene.turn(chat)).call(SEE)

    place = computer_use_asking.place_of(scene.computer.machine_id, chat)
    kept = await computer_use_asking._asked_about(USER, place)
    assert [one.session_id for one in kept] == ["in between", "new"]


async def test_the_judge_is_asked_nothing_by_the_page(scene: Scene):
    """Polling the status costs no model call."""
    scene.supervisor.return_value = Judgement(allowed=False, reason="no")
    chat = scene.chat()
    await (await scene.turn(chat)).call(SEE)
    await scene.answer(rule="judge")

    await scene.stands(chat)

    scene.supervisor.assert_not_awaited()
