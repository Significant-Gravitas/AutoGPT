"""Enabling a credit transaction is tried again only when its query lost its
connection: anything else it raises is its answer, and its caller's."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.errors import DataError

from backend.data import credit
from backend.data.credit import UserCredit
from backend.data.db_errors import DatabaseConnectionError
from backend.util.json import SafeJson

_LOST = {
    "user_facing_error": {
        "error_code": "P1017",
        "message": "Server has closed the connection.",
    }
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure, tries",
    [
        pytest.param(DatabaseConnectionError(_LOST), 2, id="lost-connection"),
        pytest.param(
            DataError({"user_facing_error": {"message": "invalid input"}}),
            1,
            id="query-refused",
        ),
        pytest.param(RuntimeError("a bug"), 1, id="a-bug"),
    ],
)
async def test_enabling_a_transaction_is_tried_again_only_on_a_lost_connection(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, tries: int
):
    """The first look for the inactive transaction fails, and the second
    finds none: a lost connection is tried again, so the second look answers
    the call (None, nothing to enable); any other failure is raised from the
    first."""
    looks = AsyncMock(side_effect=[failure, None])
    transactions = MagicMock()
    transactions.prisma.return_value.find_first = looks
    monkeypatch.setattr(credit, "CreditTransaction", transactions)
    # The retry's own sleep, bound when it was made, not asyncio's: the try
    # again starts at once.
    monkeypatch.setattr(UserCredit._enable_transaction.retry, "sleep", AsyncMock())

    call = UserCredit()._enable_transaction(
        transaction_key="top-up-1", user_id="user-1", metadata=SafeJson({})
    )
    if tries == 1:
        with pytest.raises(type(failure)):
            await call
    else:
        assert await call is None

    assert looks.await_count == tries
