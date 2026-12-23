"""An Otto turn's writes, against Postgres, through the database manager's own
app and the retrying client its callers use.

The turn acts for its user in its chat's scope (`backend.data.acting_for`), so
each write on the database manager's list, its messages among them, is
checked in the call that makes it. Its debits pay for usage already made:
they are close-outs, sent without that scope (`closing_out`), so they land
whatever the user's access is by then, and each carries a key of its own, so
a resend of one whose answer was lost debits it once. A tool's write that
does slow work with a provider is checked where it writes, so the provider's
work holds none of the scope's locks.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OrgMemberStatus
from prisma.models import ChatMessage
from prisma.models import ChatSession as ChatSessionRow
from prisma.models import OrgBalance, OrgCreditTransaction

from backend.api.features.library import triggers
from backend.api.request_path.conftest import Account, Accounts
from backend.copilot import credit_billing
from backend.copilot import db as chat_store
from backend.copilot import model as chat_model
from backend.copilot.credit_billing import CreditBilledTurn
from backend.copilot.tools import setup_agent_webhook_trigger as trigger_tool
from backend.copilot.tools.setup_agent_webhook_trigger import (
    SetupAgentWebhookTriggerTool,
)
from backend.copilot.turn_pause import TurnPause
from backend.data import credit
from backend.data.acting_for import acting_for
from backend.data.checked_slow_writes_db_test import _Trigger
from backend.data.checked_writes_test_support import database_manager
from backend.data.db import prisma
from backend.data.db_accessors import LiveResourceAccessRevoked
from backend.data.db_manager import DatabaseManager
from backend.data.scoped_writes_test import AnotherProcess
from backend.data.tenancy import scope_lock_keys

pytestmark = pytest.mark.asyncio(loop_scope="session")

OUT_OF_TODAY = TurnPause(
    reason="daily",
    resets_at=datetime(2026, 10, 15, tzinfo=UTC),
    checkpoint_saved=False,
    started=False,
)
# 10,000 microdollars to a credit: $1.20.
A_DOLLAR_TWENTY = 1_200_000


class _LosesTheFirstAnswer(AnotherProcess):
    """Serves the app as another process would, but loses the answer to the
    first call of *method* on its way back: the call is made and committed,
    and the client sees the connection drop, as a lost answer looks, so it
    sends the call again."""

    def __init__(self, app, method: str) -> None:
        super().__init__(app)
        self.method = method
        self.lost: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await super().handle_async_request(request)
        if request.url.path.endswith(f"/{self.method}") and not self.lost:
            self.lost.append(self.method)
            await response.aclose()
            raise httpx.ReadError("the answer was lost", request=request)
        return response


@pytest.fixture(autouse=True)
def _credits_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ledgers debit only with credits on, as they are where billed."""
    monkeypatch.setattr(credit.settings.config, "enable_credit", True)


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


@pytest_asyncio.fixture(loop_scope="session")
async def billed_orgs(accounts: Accounts) -> AsyncIterator[list[str]]:
    """The orgs a test bills. Their ledger rows go before the orgs do: the
    rows hold the org, and nothing removes them with it."""
    orgs: list[str] = []
    try:
        yield orgs
    finally:
        await OrgCreditTransaction.prisma().delete_many(where={"orgId": {"in": orgs}})


async def _a_member_with_a_chat(
    accounts: Accounts, billed_orgs: list[str], balance: int
) -> tuple[Account, str, str, str]:
    """A member of a team org whose balance is *balance*, and a chat of theirs
    there: the member, the org, its team and the chat."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    billed_orgs.append(org_id)
    await accounts.join(member, org_id, team_id)
    await OrgBalance.prisma().upsert(
        where={"orgId": org_id},
        data={
            "create": {"orgId": org_id, "balance": balance},
            "update": {"balance": balance},
        },
    )
    chat_id = str(uuid.uuid4())
    await chat_store.create_chat_session(
        chat_id, member.user_id, organization_id=org_id, team_id=team_id
    )
    return member, org_id, team_id, chat_id


def _billed_turn(
    member: Account, org_id: str, team_id: str, chat_id: str
) -> CreditBilledTurn:
    """An AutoPilot block turn on the org's credits, as `bill_to_credits`
    makes one, holding up to 500 credits."""
    return CreditBilledTurn(
        user_id=member.user_id,
        session_id=chat_id,
        cap_credits=500,
        refusal=OUT_OF_TODAY,
        organization_id=org_id,
        team_id=team_id,
    )


async def _ledger(org_id: str) -> list[int]:
    """The org's debits in the order they were made. Each one lowers the
    balance it records, so the highest balance left came first, even for
    two made within the millisecond `createdAt` keeps."""
    rows = await OrgCreditTransaction.prisma().find_many(
        where={"orgId": org_id}, order={"runningBalance": "desc"}
    )
    assert all(row.amount < 0 for row in rows), "only debits keep this order"
    return [row.amount for row in rows]


async def test_a_removal_mid_turn_refuses_its_next_messages_and_bills_its_usage(
    accounts: Accounts, billed_orgs: list[str], monkeypatch: pytest.MonkeyPatch
):
    """A member's turn saves a batch of messages and records cost, then the
    member is removed from the org. The turn's next batch is refused in the
    call that writes it. What the turn's model used is still debited, before
    and after the removal: the turn's charged credits are what the ledger
    holds."""
    member, org_id, team_id, chat_id = await _a_member_with_a_chat(
        accounts, billed_orgs, 1_000
    )
    turn = _billed_turn(member, org_id, team_id, chat_id)

    async with database_manager(monkeypatch) as (client, _):
        monkeypatch.setattr(credit_billing, "credit_db", lambda: client)
        with acting_for(member.user_id, org_id, team_id, "execute"):
            await client.add_chat_messages_batch(
                session_id=chat_id,
                messages=[{"role": "user", "content": "before"}],
                start_sequence=0,
            )
            await turn.record(250_000)

            await prisma.orgmember.update(
                where={"orgId_userId": {"orgId": org_id, "userId": member.user_id}},
                data={"status": OrgMemberStatus.REMOVED},
            )

            with pytest.raises(LiveResourceAccessRevoked):
                await client.add_chat_messages_batch(
                    session_id=chat_id,
                    messages=[{"role": "assistant", "content": "after"}],
                    start_sequence=1,
                )
            await turn.record(155_000)
            await turn.end()

    messages = await ChatMessage.prisma().find_many(where={"sessionId": chat_id})
    assert {
        "messages": [message.content for message in messages],
        "debits": await _ledger(org_id),
        "charged": turn.charged_credits,
    } == {
        "messages": ["before"],
        # 25 credits as the first cost landed, 15 more, then the half credit
        # rounded up as the turn ended.
        "debits": [-25, -15, -1],
        "charged": 41,
    }


async def test_a_save_refused_after_a_removal_leaves_the_session_as_it_was(
    accounts: Accounts, billed_orgs: list[str], monkeypatch: pytest.MonkeyPatch
):
    """A turn's save sends its new messages with the session's fields, in one
    call. Once the member is removed, that call is refused whole: neither the
    reply nor the session's updated counts land."""
    member, org_id, team_id, chat_id = await _a_member_with_a_chat(
        accounts, billed_orgs, 1_000
    )
    session = chat_model.ChatSession.new(
        member.user_id,
        dry_run=False,
        session_id=chat_id,
        organization_id=org_id,
        team_id=team_id,
    )

    async with database_manager(monkeypatch) as (client, _):
        monkeypatch.setattr(chat_model, "chat_db", lambda: client)
        with acting_for(member.user_id, org_id, team_id, "execute"):
            session.messages = [chat_model.ChatMessage(role="user", content="before")]
            session.successful_agent_runs = {"graph-1": 1}
            await chat_model._save_session_to_db(session, 0, skip_existence_check=True)

            await prisma.orgmember.update(
                where={"orgId_userId": {"orgId": org_id, "userId": member.user_id}},
                data={"status": OrgMemberStatus.REMOVED},
            )

            session.messages.append(
                chat_model.ChatMessage(role="assistant", content="after")
            )
            session.successful_agent_runs = {"graph-1": 2}
            with pytest.raises(LiveResourceAccessRevoked):
                await chat_model._save_session_to_db(
                    session, 1, skip_existence_check=True
                )

    messages = await ChatMessage.prisma().find_many(where={"sessionId": chat_id})
    row = await ChatSessionRow.prisma().find_unique_or_raise(where={"id": chat_id})
    assert {
        "messages": [message.content for message in messages],
        "runs": row.successfulAgentRuns,
    } == {"messages": ["before"], "runs": {"graph-1": 1}}


# The writes a chat's save makes apart from its new messages, each as the
# save sends it: the chat's fields when there are no new messages, a scope
# change, and the repairs to a message already saved. The executor makes its
# scope change before the turn names a scope
# (`processor._normalize_private_expert_session_tenancy`), so in service that
# one goes unchecked; it is sent scoped here to keep its check, on
# `SCOPED_WRITES`, working for the day it is made under one.
_SAVES_APART: dict[str, Any] = {
    "the chat's fields": lambda client, chat_id, org_id: client.update_chat_session(
        session_id=chat_id, successful_agent_runs={"graph-1": 1}
    ),
    "a scope change": lambda client, chat_id, org_id: client.update_chat_session(
        session_id=chat_id,
        organization_id=org_id,
        team_id=None,
        update_tenancy=True,
    ),
    "a message's stamps": lambda client, chat_id, org_id: (
        client.update_chat_message_stamps(
            session_id=chat_id, sequence=0, model="model-1", routing_source=None
        )
    ),
    "a message's tool calls": lambda client, chat_id, org_id: (
        client.update_chat_message_tool_calls(
            session_id=chat_id,
            sequence=0,
            tool_calls=[{"id": "call-1", "type": "function"}],
        )
    ),
}


@pytest.mark.parametrize("save", list(_SAVES_APART))
async def test_each_save_apart_from_the_messages_is_refused_after_a_removal(
    accounts: Accounts,
    billed_orgs: list[str],
    monkeypatch: pytest.MonkeyPatch,
    save: str,
):
    """A turn saves a message, then the member is removed. Each write a save
    makes apart from its new messages is checked in its own call, as the
    messages are, and refused: the chat and the message keep what they had."""
    member, org_id, team_id, chat_id = await _a_member_with_a_chat(
        accounts, billed_orgs, 1_000
    )

    async with database_manager(monkeypatch) as (client, _):
        with acting_for(member.user_id, org_id, team_id, "execute"):
            await client.add_chat_messages_batch(
                session_id=chat_id,
                messages=[{"role": "assistant", "content": "before"}],
                start_sequence=0,
            )
            await prisma.orgmember.update(
                where={"orgId_userId": {"orgId": org_id, "userId": member.user_id}},
                data={"status": OrgMemberStatus.REMOVED},
            )
            with pytest.raises(LiveResourceAccessRevoked):
                await _SAVES_APART[save](client, chat_id, org_id)

    row = await ChatSessionRow.prisma().find_unique_or_raise(where={"id": chat_id})
    message = await ChatMessage.prisma().find_first_or_raise(
        where={"sessionId": chat_id}
    )
    assert {
        "runs": row.successfulAgentRuns,
        "team": row.teamId,
        "model": message.model,
        "tool calls": message.toolCalls,
    } == {"runs": {}, "team": team_id, "model": None, "tool calls": None}


# What each of those writes changes when it lands.
_LANDED: dict[str, tuple[str, Any]] = {
    "the chat's fields": ("runs", {"graph-1": 1}),
    "a scope change": ("team", None),
    "a message's stamps": ("model", "model-1"),
    "a message's tool calls": ("tool calls", [{"id": "call-1", "type": "function"}]),
}


@pytest.mark.parametrize("save", list(_SAVES_APART))
async def test_each_save_apart_from_the_messages_lands_while_access_is_live(
    accounts: Accounts,
    billed_orgs: list[str],
    monkeypatch: pytest.MonkeyPatch,
    save: str,
):
    """The control for the test above: the same write, made while the
    member is still in the organization, lands, so the chat and message
    keeping what they had there is the refusal's doing."""
    member, org_id, team_id, chat_id = await _a_member_with_a_chat(
        accounts, billed_orgs, 1_000
    )

    async with database_manager(monkeypatch) as (client, _):
        with acting_for(member.user_id, org_id, team_id, "execute"):
            await client.add_chat_messages_batch(
                session_id=chat_id,
                messages=[{"role": "assistant", "content": "before"}],
                start_sequence=0,
            )
            await _SAVES_APART[save](client, chat_id, org_id)

    row = await ChatSessionRow.prisma().find_unique_or_raise(where={"id": chat_id})
    message = await ChatMessage.prisma().find_first_or_raise(
        where={"sessionId": chat_id}
    )
    state = {
        "runs": row.successfulAgentRuns,
        "team": row.teamId,
        "model": message.model,
        "tool calls": message.toolCalls,
    }
    field, landed = _LANDED[save]
    assert state[field] == landed


async def test_three_billed_turns_at_a_dollar_twenty_bill_three_sixty_with_one_resent(
    accounts: Accounts, billed_orgs: list[str], monkeypatch: pytest.MonkeyPatch
):
    """Three AutoPilot block turns on the org's credits each use $1.20. The
    answer to the first turn's debit is lost on its way back, and the client
    sends it again: the org is billed $3.60 in all, one debit per turn."""
    member, org_id, team_id, chat_id = await _a_member_with_a_chat(
        accounts, billed_orgs, 1_000
    )
    turns = [_billed_turn(member, org_id, team_id, chat_id) for _ in range(3)]
    transport = _LosesTheFirstAnswer(
        DatabaseManager().build_fastapi_app(), "spend_org_credits"
    )

    async with database_manager(monkeypatch, transport) as (client, _):
        monkeypatch.setattr(credit_billing, "credit_db", lambda: client)
        with acting_for(member.user_id, org_id, team_id, "execute"):
            for turn in turns:
                await turn.record(A_DOLLAR_TWENTY)
                await turn.end()

    balance = await OrgBalance.prisma().find_unique_or_raise(where={"orgId": org_id})
    assert {
        "answers lost": transport.lost,
        "debits": await _ledger(org_id),
        "charged": [turn.charged_credits for turn in turns],
        "balance": balance.balance,
    } == {
        "answers lost": ["spend_org_credits"],
        "debits": [-120, -120, -120],
        "charged": [120, 120, 120],
        "balance": 640,
    }


async def _until_the_scopes_locks_are_free(
    user_id: str, org_id: str, team_id: str
) -> bool:
    """Whether a membership change could take every lock of the scope
    (`scope_lock_keys`, the barrier's own): each is tried on the exclusive
    side a membership change takes, in a transaction of its own, which fails
    while a check holds the shared side. Tried for up to 30 seconds, since
    the tool's own access checks hold them for a moment too, and a check
    held through the provider's work would hold them all that time."""
    keys = scope_lock_keys(user_id, org_id, team_id)
    assert len(keys) == 3, keys
    for _ in range(600):
        async with prisma.tx() as tx:
            tried = await tx.query_raw(
                "SELECT pg_try_advisory_xact_lock(hashtextextended($1, 0)) "
                "AND pg_try_advisory_xact_lock(hashtextextended($2, 0)) "
                "AND pg_try_advisory_xact_lock(hashtextextended($3, 0)) AS free",
                *keys,
            )
        if tried[0]["free"]:
            return True
        await asyncio.sleep(0.05)
    return False


async def test_an_otto_tool_holds_none_of_the_scopes_locks_while_its_trigger_registers(
    accounts: Accounts, billed_orgs: list[str], monkeypatch: pytest.MonkeyPatch
):
    """Otto's webhook trigger tool sets up a preset, acting for its user,
    through the database manager. The setup is checked where it writes:
    while the provider is still registering the webhook, none of the scope's
    locks is held, so a membership change wouldn't wait on the provider. Then
    the preset is written, checked, with the webhook."""
    member, org_id, team_id, chat_id = await _a_member_with_a_chat(
        accounts, billed_orgs, 1_000
    )
    trigger = _Trigger(monkeypatch, member.user_id, org_id, team_id)
    registered = trigger.registered.return_value
    registering, release = asyncio.Event(), asyncio.Event()

    async def held_by_the_provider(*_args: Any, **_kwargs: Any) -> Any:
        registering.set()
        await release.wait()
        return registered

    trigger.registered.side_effect = held_by_the_provider
    # The tool's own steps before the setup, stood in for: the workflow it
    # resolves is the trigger's, and nothing is missing or needs approval.
    tool = SetupAgentWebhookTriggerTool()
    workflow = triggers.get_graph.return_value
    monkeypatch.setattr(tool, "_released_read", AsyncMock(return_value=None))
    monkeypatch.setattr(tool, "_gate", AsyncMock(return_value=(None, None)))
    monkeypatch.setattr(
        tool, "_resolve_graph", AsyncMock(return_value=(workflow, None))
    )
    monkeypatch.setattr(tool, "_missing_setup_config", lambda *_args: None)
    monkeypatch.setattr(
        tool, "_resolve_credentials", AsyncMock(return_value=({}, None))
    )
    monkeypatch.setattr(
        trigger_tool, "require_installed_workflow", AsyncMock(return_value=None)
    )
    library_entry = SimpleNamespace(
        id="library-1", organization_id=org_id, team_id=team_id
    )
    monkeypatch.setattr(
        trigger_tool,
        "get_or_create_library_agent",
        AsyncMock(return_value=library_entry),
    )
    session = chat_model.ChatSession.new(
        member.user_id,
        dry_run=False,
        session_id=chat_id,
        organization_id=org_id,
        team_id=team_id,
    )

    async with database_manager(monkeypatch) as (client, transport):
        monkeypatch.setattr(trigger_tool, "triggers_db", lambda: client)
        run = asyncio.create_task(
            tool.execute(member.user_id, session, "call-1", name="On a push")
        )
        reached = asyncio.create_task(registering.wait())
        try:
            done, _ = await asyncio.wait(
                {run, reached}, timeout=30, return_when=asyncio.FIRST_COMPLETED
            )
            free_while_registering = reached in done and (
                await _until_the_scopes_locks_are_free(member.user_id, org_id, team_id)
            )
        finally:
            # Released whatever happens above, so the setup never waits on the
            # provider past the test, and the tool's run ends with it.
            release.set()
            reached.cancel()
            async with asyncio.timeout(30):
                output = await run

    assert {
        "free while registering": free_while_registering,
        "succeeded": output.success,
        "answers": transport.statuses,
        "written": [preset.name for preset in trigger.created],
        "pruned": trigger.pruned,
    } == {
        "free while registering": True,
        "succeeded": True,
        "answers": [200],
        "written": ["On a push"],
        "pruned": [],
    }
