"""How a chat asks before Otto uses the person's computer, end to end: the chat,
its card and the person's answers go through the real app, and the database and
Redis are real. The computer is a stand-in that keeps what it was asked to do,
and a turn begins as the engine begins one.
"""

import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio

from backend.api.features.graph_executions.review import service as review_service
from backend.api.features.local_executor import consent
from backend.api.features.local_executor import routes as local_routes
from backend.api.request_path.conftest import Account, Accounts
from backend.copilot.gate import chat_rules, held
from backend.copilot.model import (
    LocalExecutionTargetMetadata,
    create_chat_session,
    get_chat_session,
)
from backend.copilot.sdk import computer_use_asking
from backend.copilot.sdk.computer_use_harness_test import (
    CLICK,
    SCRIPT,
    SEE,
    Turn,
    asked_of,
    begin_turn,
    connected,
    held_for_a_card,
    hello_of,
)
from backend.copilot.tools.local_pc_shim import LocalPCShim
from backend.data.redis_client import get_redis_async

pytestmark = pytest.mark.asyncio(loop_scope="session")

Headers = dict[str, str]


@pytest.fixture
def computer(monkeypatch: pytest.MonkeyPatch) -> LocalPCShim:
    """The person's computer, OFFICE-PC, for an account with approvals on."""
    shim = connected()
    for flag in (
        "COPILOT_AUTO_MODE",
        "LOCAL_PC_EXECUTOR",
        "LOCAL_PC_COMPUTER_USE",
        "SHOW_ORG_SETTINGS",
    ):
        monkeypatch.setenv(f"FORCE_FLAG_{flag}", "true")
    # Nothing reads what the computer answers: that would take a model.
    monkeypatch.setenv("FORCE_FLAG_COPILOT_READ_SCREEN", "false")
    monkeypatch.setattr(
        local_routes,
        "_get_session_executor_hello",
        AsyncMock(return_value=hello_of(shim)),
    )
    monkeypatch.setattr(
        # The turn an answer starts, which needs the executor's queue.
        review_service,
        "wake_for_held_calls",
        AsyncMock(return_value=True),
    )
    return shim


@pytest_asyncio.fixture(autouse=True, loop_scope="session")
async def what_was_answered_goes_with_the_test(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[None]:
    keys: set[str] = set()

    def record(make: Callable[..., str]) -> Callable[..., str]:
        def recorded(*parts: Any) -> str:
            keys.add(key := make(*parts))
            return key

        return recorded

    for module, name in (
        (chat_rules, "_key"),
        (chat_rules, "_scoped_key"),
        (held, "_key"),
        (consent, "_consent_key"),
        (computer_use_asking, "_asked_about_key"),
        (computer_use_asking, "_stopped_key"),
    ):
        monkeypatch.setattr(module, name, record(vars(module)[name]))
    yield
    redis = await get_redis_async()
    for key in keys:
        await redis.delete(key)


async def test_a_yes_is_for_its_chat_and_a_rule_for_its_organization(
    api: httpx.AsyncClient, accounts: Accounts, computer: LocalPCShim
) -> None:
    me = await accounts.personal()
    org_id, team_id = await accounts.team_org(me)
    at_work = me.headers(org_id, team_id)

    chat = await _chat(me, org_id, team_id)
    assert not _popup_opens(await _status(api, chat, at_work))
    # The first call of the chat's first turn asks, and nothing has run.
    assert held_for_a_card(await (await _turn(me, chat, computer)).call(SEE))
    assert asked_of(computer) == []
    card = await _card(api, chat, at_work)
    assert card["payload"]["headline"]["ask"] == "Use your computer"
    assert card["payload"]["headline"]["object"] == "OFFICE-PC"
    name = "computer use on “OFFICE-PC” in Request path"
    assert card["payload"]["subject"]["name"] == name

    await _approve(api, card, at_work)

    turn = await _turn(me, chat, computer)
    assert not held_for_a_card(await turn.call(CLICK))
    assert [tool for tool, _ in asked_of(computer)] == ["get_window_state", "click"]
    assert held_for_a_card(await turn.call(SCRIPT))

    # Another chat asks for itself. There the person picks from the menu.
    second = await _chat(me, org_id, team_id)
    assert held_for_a_card(await (await _turn(me, second, computer)).call(SEE))
    card = await _card(api, second, at_work)
    await _approve(api, card, at_work, chat_rule="allow", chat_rule_scope="expert")

    third = await _chat(me, org_id, team_id)
    assert not held_for_a_card(await (await _turn(me, third, computer)).call(CLICK))
    own = await _chat(me, me.org_id, me.team_id)
    assert held_for_a_card(await (await _turn(me, own, computer)).call(SEE))
    card = await _card(api, own, me.headers())
    assert card["payload"]["subject"]["name"] == "computer use on “OFFICE-PC”"


async def test_a_button_that_only_says_approve_is_a_yes_to_one_call(
    api: httpx.AsyncClient, accounts: Accounts, computer: LocalPCShim
) -> None:
    """The mobile app, until its button can say "for this chat"."""
    me = await accounts.personal()
    chat = await _chat(me, me.org_id, me.team_id)
    assert held_for_a_card(await (await _turn(me, chat, computer)).call(SEE))

    await _answer(api, await _card(api, chat, me.headers()), me.headers())

    turn = await _turn(me, chat, computer)
    assert [tool for tool, _ in asked_of(computer)] == ["get_window_state"]
    assert held_for_a_card(await turn.call(CLICK))
    assert [tool for tool, _ in asked_of(computer)] == ["get_window_state"]


async def test_approvals_switched_on_and_off_in_the_middle_of_a_chat(
    api: httpx.AsyncClient,
    accounts: Accounts,
    computer: LocalPCShim,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    me = await accounts.personal()
    chat = await _chat(me, me.org_id, me.team_id)

    # Off: the pop-up asks, and the tool is there once that is a yes.
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    shown = await _status(api, chat, me.headers())
    assert _popup_opens(shown)
    assert "local_pc_computer" not in (await _turn(me, chat, computer)).tools
    await _allow_in_the_popup(api, chat, shown, me.headers())
    turn = await _turn(me, chat, computer)
    assert not held_for_a_card(await turn.call(SEE))

    # On: that yes was the pop-up's, so a card asks, from the same turn on.
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")
    assert held_for_a_card(await turn.call(CLICK))
    assert not _popup_opens(await _status(api, chat, me.headers()))
    await _approve(api, await _card(api, chat, me.headers()), me.headers())
    assert not held_for_a_card(await (await _turn(me, chat, computer)).call(CLICK))

    # Off again: the pop-up's own answer still stands.
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    assert not _popup_opens(await _status(api, chat, me.headers()))
    assert not held_for_a_card(await (await _turn(me, chat, computer)).call(SEE))
    ran = ["get_window_state", "click", "click", "get_window_state"]
    assert [tool for tool, _ in asked_of(computer)] == ran


async def test_stop_allowing_ends_a_yes_for_this_chat_or_for_every_chat(
    api: httpx.AsyncClient, accounts: Accounts, computer: LocalPCShim
) -> None:
    me, somebody_else = await accounts.personal(), await accounts.personal()
    chat, other = [await _chat(me, me.org_id, me.team_id) for _ in range(2)]
    for one in (chat, other):
        await (await _turn(me, one, computer)).call(SEE)
        await _approve(api, await _card(api, one, me.headers()), me.headers())
        await _turn(me, one, computer)
    yes_here = {"how": "allowed", "scope": "chat", "can_stop": True}
    assert (await _status(api, chat, me.headers()))["computer_use_stands"] == yes_here

    refused = await _stop_allowing(api, chat, somebody_else.headers())
    assert refused.status_code == 404
    assert not held_for_a_card(await (await _turn(me, chat, computer)).call(CLICK))
    assert (await _stop_allowing(api, chat, me.headers())).status_code == 204

    asks = {"how": "asks", "scope": None, "can_stop": False}
    assert (await _status(api, chat, me.headers()))["computer_use_stands"] == asks
    assert held_for_a_card(await (await _turn(me, chat, computer)).call(CLICK))
    assert not held_for_a_card(await (await _turn(me, other, computer)).call(CLICK))

    # This time for every chat. It is stopped from the other one.
    card = await _card(api, chat, me.headers())
    rule = {"chat_rule": "allow", "chat_rule_scope": "expert"}
    await _approve(api, card, me.headers(), **rule)
    await _turn(me, chat, computer)
    yes_everywhere = yes_here | {"scope": "expert"}
    status = await _status(api, other, me.headers())
    assert status["computer_use_stands"] == yes_everywhere
    assert (await _stop_allowing(api, other, me.headers())).status_code == 204

    for one in (chat, other, await _chat(me, me.org_id, me.team_id)):
        assert held_for_a_card(await (await _turn(me, one, computer)).call(SEE))


async def _chat(me: Account, org_id: str, team_id: str) -> str:
    """A new chat of *me* with Otto on OFFICE-PC, in Auto."""
    made = await create_chat_session(
        me.user_id,
        dry_run=False,
        session_id=str(uuid.uuid4()),
        organization_id=org_id,
        team_id=team_id,
        autopilot_mode="auto",
        execution_target=LocalExecutionTargetMetadata(
            machine_id="machine-1",
            directory_ref="ref",
            allowed_root="C:\\Users\\Ada\\Projects",
            root_fingerprint="a" * 64,
            root_grant="grant",
        ),
    )
    return made.session_id


async def _turn(me: Account, chat: str, computer: LocalPCShim) -> Turn:
    session = await get_chat_session(chat, me.user_id)
    assert session is not None
    return await begin_turn(me.user_id, session, computer)


async def _status(
    api: httpx.AsyncClient, chat: str, headers: Headers
) -> dict[str, Any]:
    """What the chat's page reads of its computer every few seconds."""
    status = await api.get(f"/api/copilot/sessions/{chat}/executor", headers=headers)
    assert status.status_code == 200, status.text
    return status.json()


async def _stop_allowing(
    api: httpx.AsyncClient, chat: str, headers: Headers
) -> httpx.Response:
    url = f"/api/copilot/sessions/{chat}/executor/consent"
    return await api.delete(url, headers=headers)


def _popup_opens(status: dict[str, Any]) -> bool:
    assert status["computer_use_tools"]
    return status["computer_use_consent"] == "pending"


async def _allow_in_the_popup(
    api: httpx.AsyncClient, chat: str, shown: dict[str, Any], headers: Headers
) -> None:
    answer = {
        "approved": True,
        "expected_machine_id": shown["machine_id"],
        "expected_driver": shown["computer_use_driver"],
        "expected_tools": shown["computer_use_tools"],
    }
    allowed = await api.post(
        f"/api/copilot/sessions/{chat}/executor/consent", json=answer, headers=headers
    )
    assert allowed.status_code == 200, allowed.text


async def _card(api: httpx.AsyncClient, chat: str, headers: Headers) -> dict[str, Any]:
    """The one card that waits in the chat, as its page lists it."""
    listed = await api.get(f"/api/review/session/{chat}", headers=headers)
    assert listed.status_code == 200, listed.text
    [card] = [card for card in listed.json() if card["status"] == "WAITING"]
    return card


async def _approve(
    api: httpx.AsyncClient, card: dict[str, Any], headers: Headers, **rule: str
) -> None:
    """Approve the card: with a *rule* picked from its menu, or by its main
    button, which sends the rule that it says."""
    if card["payload"]["approve_covers_chat"] and not rule:
        rule = {"chat_rule": "allow", "chat_rule_scope": "chat"}
    await _answer(api, card, headers, **rule)


async def _answer(
    api: httpx.AsyncClient, card: dict[str, Any], headers: Headers, **rule: str
) -> None:
    answer = {"node_exec_id": card["node_exec_id"], "approved": True, **rule}
    answered = await api.post(
        "/api/review/action", json={"reviews": [answer]}, headers=headers
    )
    assert answered.status_code == 200, answered.text
