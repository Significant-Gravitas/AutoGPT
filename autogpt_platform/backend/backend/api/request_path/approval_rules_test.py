"""An approval rule counts for the person who gave it, through the real app: the
card is held by the gate, answered through the review route, and the gate asked
again, with the database and Redis real.
"""

import uuid
from collections.abc import AsyncIterator, Callable
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.features.graph_executions.review import service as review_service
from backend.api.request_path.conftest import Account, Accounts
from backend.copilot import gate, transports
from backend.copilot.context import set_execution_context
from backend.copilot.gate import Decision, chat_rules, check_action, held
from backend.copilot.model import (
    AutopilotMode,
    get_chat_session,
    invalidate_session_cache,
    update_session_autopilot_mode,
)
from backend.copilot.participants_db import add_chat_participants
from backend.copilot.tree import root_envelope
from backend.data.redis_client import get_redis_async

pytestmark = pytest.mark.asyncio(loop_scope="session")

SESSIONS = "/api/chat/sessions"
TOOL = "post_to_chat_platform"


class People(BaseModel):
    """Two members of one organization, and the chat they share in it."""

    creator: Account
    guest: Account
    org_id: str
    team_id: str
    chat_id: str

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.team_id)

    def giver_and_other(self, giver_is: str) -> tuple[Account, Account]:
        if giver_is == "creator":
            return self.creator, self.guest
        return self.guest, self.creator

    async def set_mode(self, mode: AutopilotMode) -> None:
        await update_session_autopilot_mode(self.chat_id, self.creator.user_id, mode)


@pytest.fixture(autouse=True)
def an_enforcing_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(gate, "get_flag_variant", AsyncMock(return_value=True))
    monkeypatch.setattr(transports, "is_deployment_chat_available", lambda: True)
    monkeypatch.setattr(
        # The turn an answer starts, which needs the executor's queue.
        review_service,
        "wake_for_held_calls",
        AsyncMock(return_value=True),
    )


@pytest_asyncio.fixture(autouse=True, loop_scope="session")
async def rules_go_with_the_test(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[None]:
    """Deletes every rule and held call the test could have written."""
    keys: set[str] = set()

    def record(make: Callable[..., str]) -> Callable[..., str]:
        def recorded(*parts: str | None) -> str:
            keys.add(key := make(*parts))
            return key

        return recorded

    for module, name in (
        (chat_rules, "_key"),
        (chat_rules, "_unnamed_key"),
        (chat_rules, "_scoped_key"),
        (held, "_key"),
    ):
        monkeypatch.setattr(module, name, record(vars(module)[name]))
    yield
    redis = await get_redis_async()
    for key in keys:
        await redis.delete(key)


@pytest_asyncio.fixture(loop_scope="session")
async def people(
    api: httpx.AsyncClient, accounts: Accounts, no_schedules: None
) -> People:
    creator, guest = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(creator)
    await accounts.join(guest, org_id, team_id)
    chat_id = str(uuid.uuid4())
    made = People(
        creator=creator, guest=guest, org_id=org_id, team_id=team_id, chat_id=chat_id
    )
    await _start(api, chat_id, made.headers(creator))
    # Adding people has no open route yet (``closed_doors_test.py``).
    await add_chat_participants(
        chat_id, creator.user_id, creator.user_id, [guest.user_id]
    )
    await invalidate_session_cache(chat_id)
    return made


@pytest.mark.parametrize("giver_is", ["creator", "guest"])
async def test_an_allow_in_a_chat_counts_for_who_gave_it(
    api: httpx.AsyncClient, people: People, giver_is: str
) -> None:
    giver, other = people.giver_and_other(giver_is)
    await people.set_mode("ask_first")

    card = await _propose(giver, people.chat_id)
    await _answer(api, card, people.headers(giver), rule="allow")

    assert (await _propose(giver, people.chat_id)).allowed
    others = await _propose(other, people.chat_id)
    assert not others.allowed and others.review_id
    # Theirs is a card of their own, and their answer to it stands beside.
    await _answer(api, others, people.headers(other), rule="allow")
    assert (await _propose(other, people.chat_id)).allowed


@pytest.mark.parametrize("giver_is", ["creator", "guest"])
async def test_a_decline_asks_only_who_declined_from_then_on(
    api: httpx.AsyncClient, people: People, giver_is: str
) -> None:
    giver, other = people.giver_and_other(giver_is)
    await people.set_mode("ask_first")
    card = await _propose(giver, people.chat_id, "a post")
    await _answer(api, card, people.headers(giver), rule=None)
    refused = await _propose(giver, people.chat_id, "a post")
    assert not refused.allowed and refused.review_id is None

    # The mode would run it for anyone, so what still asks is the decline.
    await people.set_mode("unsupervised")

    asked = await _propose(giver, people.chat_id)
    assert not asked.allowed and asked.reason == chat_rules.DECLINED
    assert (await _propose(other, people.chat_id)).allowed


@pytest.mark.parametrize("giver_is", ["creator", "guest"])
@pytest.mark.parametrize("scope", ["expert", "team"])
async def test_a_rule_for_every_chat_counts_for_who_gave_it(
    api: httpx.AsyncClient, people: People, scope: str, giver_is: str
) -> None:
    giver, other = people.giver_and_other(giver_is)
    await people.set_mode("ask_first")
    card = await _propose(giver, people.chat_id)
    await _answer(api, card, people.headers(giver), rule="allow", scope=scope)

    for person, runs in ((giver, True), (other, False)):
        chat_id = await _own_chat(api, person)
        assert (await _propose(person, chat_id)).allowed is runs
    assert not (await _propose(other, people.chat_id)).allowed


@pytest.mark.parametrize("decliner_is", ["creator", "guest"])
async def test_a_decline_takes_back_only_the_decliners_rule_for_every_chat(
    api: httpx.AsyncClient, people: People, decliner_is: str
) -> None:
    decliner, other = people.giver_and_other(decliner_is)
    await people.set_mode("ask_first")
    declined = await _propose(decliner, people.chat_id, "a post")
    for person in (decliner, other):
        card = await _propose(person, people.chat_id)
        headers = people.headers(person)
        await _answer(api, card, headers, rule="allow", scope="expert")

    await _answer(api, declined, people.headers(decliner), rule=None)
    refused = await _propose(decliner, people.chat_id, "a post")
    assert not refused.allowed and refused.review_id is None
    asked = await _propose(decliner, people.chat_id)
    assert not asked.allowed and asked.reason == chat_rules.DECLINED

    for person, runs in ((decliner, False), (other, True)):
        chat_id = await _own_chat(api, person)
        assert (await _propose(person, chat_id)).allowed is runs


async def test_an_answer_is_handed_on_even_if_its_wider_rule_cannot_be_saved(
    api: httpx.AsyncClient, people: People, monkeypatch: pytest.MonkeyPatch
) -> None:
    guest = people.guest
    await people.set_mode("ask_first")
    card = await _propose(guest, people.chat_id)
    handed_on = AsyncMock(return_value=True)
    monkeypatch.setattr(review_service, "wake_for_held_calls", handed_on)

    with monkeypatch.context() as failing:
        lookup = AsyncMock(side_effect=ConnectionError("database is away"))
        failing.setattr(chat_rules, "get_chat_session_metadata", lookup)
        headers = people.headers(guest)
        await _answer(api, card, headers, rule="allow", scope="expert")
    lookup.assert_awaited_once()

    handed_on.assert_awaited_once()
    assert (await _propose(guest, people.chat_id)).allowed
    assert not (await _propose(guest, await _own_chat(api, guest))).allowed


async def test_a_deleted_chats_rule_is_not_the_next_persons_under_its_id(
    api: httpx.AsyncClient, accounts: Accounts
) -> None:
    first, second = await accounts.personal(), await accounts.personal()
    chat_id = await _own_chat(api, first)
    card = await _propose(first, chat_id)
    await _answer(api, card, first.headers(), rule="allow")
    assert (await _propose(first, chat_id)).allowed

    gone = await api.delete(f"{SESSIONS}/{chat_id}", headers=first.headers())
    assert gone.status_code == 204, gone.text
    await _own_chat(api, second, chat_id)

    assert not (await _propose(second, chat_id)).allowed


async def test_a_decline_that_names_nobody_asks_in_the_chat_it_was_stored_in(
    api: httpx.AsyncClient, accounts: Accounts
) -> None:
    """Rules stored before they named a person, on the real Redis. The chats'
    mode would run the action, so what asks is the decline."""
    first, second = await accounts.personal(), await accounts.personal()
    chat_id = await _own_chat(api, first, mode="unsupervised")
    redis = await get_redis_async()
    key = chat_rules._unnamed_key(chat_id, TOOL)
    # Stored a minute after the chat was made, by the time it has left.
    await redis.set(key, "ask", ex=90 * 24 * 3600 + 60)

    asked = await _propose(first, chat_id)
    assert not asked.allowed and asked.reason == chat_rules.DECLINED

    gone = await api.delete(f"{SESSIONS}/{chat_id}", headers=first.headers())
    assert gone.status_code == 204, gone.text
    await _own_chat(api, second, chat_id, mode="unsupervised")
    # A minute before this one was.
    await redis.expire(key, 90 * 24 * 3600 - 60)

    assert (await _propose(second, chat_id)).allowed


async def _own_chat(
    api: httpx.AsyncClient,
    person: Account,
    chat_id: str | None = None,
    mode: AutopilotMode = "ask_first",
) -> str:
    """A chat of *person*'s own, which by default asks before every outward
    action."""
    chat_id = chat_id or str(uuid.uuid4())
    await _start(api, chat_id, person.headers())
    await update_session_autopilot_mode(chat_id, person.user_id, mode)
    return chat_id


async def _start(api: httpx.AsyncClient, chat_id: str, headers: dict[str, str]) -> None:
    made = await api.post(SESSIONS, json={"session_id": chat_id}, headers=headers)
    assert made.status_code == 200, made.text


async def _propose(person: Account, chat_id: str, text: str = "") -> Decision:
    """The gate's word on an outward call in a turn that runs as *person*."""
    chat = await get_chat_session(chat_id, person.user_id, participants=True)
    assert chat is not None
    turn = root_envelope(f"turn-{uuid.uuid4()}", session_id=chat_id)
    set_execution_context(person.user_id, chat, envelope=turn)
    try:
        return await check_action(
            TOOL,
            {"text": text or uuid.uuid4().hex},
            person.user_id,
            chat,
            tool_call_id=f"call-{uuid.uuid4().hex}",
        )
    finally:
        set_execution_context(None, None)


async def _answer(
    api: httpx.AsyncClient,
    card: Decision,
    headers: dict[str, str],
    *,
    rule: str | None,
    scope: str = "chat",
) -> None:
    """Approve the card with *rule*, or decline it without one."""
    assert card.review_id
    review = {
        "node_exec_id": card.review_id,
        "approved": rule is not None,
        "chat_rule": rule,
        "chat_rule_scope": scope,
    }
    answered = await api.post(
        "/api/review/action", json={"reviews": [review]}, headers=headers
    )
    assert answered.status_code == 200, answered.text
