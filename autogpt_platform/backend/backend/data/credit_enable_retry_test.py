"""Enabling a credit transaction is tried again only while the database is out
of reach: its connection lost, or no pooled connection free, whether answered
busy or, after its call's writes, as Prisma's own error. Anything else it
raises is its answer, and its caller's. The whole flow, a pool held for real,
is `credit_top_up_pool_e2e_test`."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.errors import DataError

from backend.data import credit, db
from backend.data.credit import UserCredit
from backend.data.db_errors import DatabaseConnectionError, DatabasePoolBusyError
from backend.util.json import SafeJson
from backend.util.settings import Config

_LOST = {
    "user_facing_error": {
        "error_code": "P1017",
        "message": "Server has closed the connection.",
    }
}
_POOL_TIMEOUT = {
    "user_facing_error": {
        "error_code": "P2024",
        "message": "Timed out fetching a new connection from the connection pool.",
    }
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure, tries",
    [
        pytest.param(DatabaseConnectionError(_LOST), 2, id="lost-connection"),
        pytest.param(DatabasePoolBusyError(_POOL_TIMEOUT), 2, id="pool-busy"),
        pytest.param(DataError(_POOL_TIMEOUT), 2, id="pool-timeout-after-a-write"),
        pytest.param(
            DataError({"user_facing_error": {"message": "invalid input"}}),
            1,
            id="query-refused",
        ),
        pytest.param(RuntimeError("a bug"), 1, id="a-bug"),
    ],
)
async def test_activation_is_tried_again_only_while_the_database_is_out_of_reach(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, tries: int
):
    """The first look for the inactive transaction fails, and the second
    finds none: a failure of the database's reach is tried again, so the
    second look answers the call (None, nothing to enable); any other
    failure is raised from the first."""
    looks = AsyncMock(side_effect=[failure, None])
    transactions = MagicMock()
    transactions.prisma.return_value.find_first = looks
    monkeypatch.setattr(credit, "CreditTransaction", transactions)
    # The retry's own sleep, bound when it was made, not asyncio's: the try
    # again starts at once.
    monkeypatch.setattr(
        UserCredit._enable_inactive_transaction.retry, "sleep", AsyncMock()
    )

    call = UserCredit()._enable_transaction(
        transaction_key="top-up-1", user_id="user-1", metadata=SafeJson({})
    )
    if tries == 1:
        with pytest.raises(type(failure)):
            await call
    else:
        assert await call is None

    assert looks.await_count == tries


def test_activation_gives_up_before_its_callers_stop_waiting_for_the_spend():
    """In the database manager, activation's tries, each waiting out its pool,
    and the waits between them end within its clients' call timeout. A call
    that outlasts it ends for its client in `httpx.ReadTimeout`, which the
    client sends again while the call's deadline lasts
    (`backend.util.service._sent_again`): the spend that started the top-up
    would be sent again."""
    bound = (
        credit.ENABLE_TRANSACTION_ATTEMPTS * db.DATABASE_MANAGER_POOL_WAIT_SECONDS
        + (credit.ENABLE_TRANSACTION_ATTEMPTS - 1)
        * credit.ENABLE_TRANSACTION_MAX_WAIT_SECONDS
    )

    assert bound < Config().rpc_client_call_timeout
