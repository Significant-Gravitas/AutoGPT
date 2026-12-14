"""An Otto turn's writes, against Postgres, through the database manager's own
app and the retrying client its callers use.

The turn acts for its user in its chat's scope (`backend.data.acting_for`), so
each write on the database manager's list, its messages among them, is
checked in the call that makes it. Its debits pay for usage already made:
they are close-outs, sent without that scope (`closing_out`), so they land
whatever the user's access is by then, and each carries a key of its own, so
a resend of one whose answer was lost debits it once.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OrgMemberStatus
from prisma.models import ChatMessage
from prisma.models import ChatSession as ChatSessionRow
from prisma.models import OrgBalance, OrgCreditTransaction

from backend.api.request_path.conftest import Account, Accounts
from backend.copilot import credit_billing
from backend.copilot import db as chat_store
from backend.copilot import model as chat_model
from backend.copilot.credit_billing import CreditBilledTurn
from backend.copilot.turn_pause import TurnPause
from backend.data import credit
from backend.data.acting_for import acting_for
from backend.data.checked_writes_test_support import database_manager
from backend.data.db import prisma
from backend.data.db_accessors import LiveResourceAccessRevoked
from backend.data.db_manager import DatabaseManager
from backend.data.scoped_writes_test import AnotherProcess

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
