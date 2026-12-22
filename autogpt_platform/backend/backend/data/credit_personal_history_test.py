"""A personal wallet's history is its owner's alone, whoever asks for it."""

from unittest.mock import AsyncMock

import pytest

from backend.data import credit
from backend.data.credit import UserCredit
from backend.data.model import TransactionHistory
from backend.data.spend_view import SpendView
from backend.util.exceptions import NotAuthorizedError


def _view(reader: str) -> SpendView:
    return SpendView(
        user_id=reader, organization_id="personal-org", kind="own", every_charge=True
    )


@pytest.fixture
def history(mocker) -> AsyncMock:
    return mocker.patch.object(
        credit,
        "get_credit_history",
        AsyncMock(
            return_value=TransactionHistory(transactions=[], next_transaction_time=None)
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller, reader",
    [("member", "member"), ("member", "owner"), ("owner", "member")],
    ids=["another-member", "view-of-the-owner", "view-of-another"],
)
async def test_no_one_but_its_owner_reads_a_personal_wallets_history(
    history: AsyncMock, caller: str, reader: str
):
    """Even someone the organization's membership lists, and whatever the
    cached owner lookup says: a personal organization has one member, but its
    wallet doesn't rely on that."""
    wallet = UserCredit(billing_user_id="owner")

    with pytest.raises(NotAuthorizedError):
        await wallet.get_transaction_history(caller, spend_view=_view(reader))

    history.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("billing_user_id", ["owner", None])
async def test_its_owner_reads_a_personal_wallets_history(
    history: AsyncMock, billing_user_id: str | None
):
    wallet = UserCredit(billing_user_id=billing_user_id)

    await wallet.get_transaction_history("owner", spend_view=_view("owner"))

    assert history.await_args is not None
    assert history.await_args.kwargs["user_id"] == "owner"
