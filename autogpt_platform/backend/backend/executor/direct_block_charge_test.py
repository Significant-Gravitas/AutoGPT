"""A block run directly, from the builder or the v1 API, is charged to the
ledger of the context it runs under, as a workflow run's blocks are
(`executor/billing.py`): to the wallet of the organization it runs in
(`spend_org_credits`, which bills a personal organization's owner), never to
a team member's own. Through the real app and database:
`api/request_path/direct_block_wallet_test.py`."""

from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_mock

from backend.data.execution import ExecutionContext
from backend.executor import utils


@pytest.fixture
def wallets(mocker: pytest_mock.MockFixture) -> tuple[AsyncMock, MagicMock]:
    mocker.patch.object(utils, "block_usage_cost", return_value=(7, {"model": "x"}))
    organization = mocker.patch.object(utils, "spend_org_credits", AsyncMock())
    own = MagicMock(spend_credits=AsyncMock())
    mocker.patch.object(utils, "get_user_credit_model", AsyncMock(return_value=own))
    return organization, own


def _block() -> MagicMock:
    block = MagicMock(id="block-1")
    block.name = "Fixed price"
    return block


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", ["team-1", None], ids=["in-a-team", "at-home"])
async def test_a_block_run_in_an_organization_is_charged_to_it(
    wallets: tuple[AsyncMock, MagicMock], team_id: str | None
):
    organization, own = wallets

    await utils.charge_for_direct_block_execution(
        "member-1",
        _block(),
        {},
        source="internal",
        execution_context=ExecutionContext(
            user_id="member-1", organization_id="org-1", team_id=team_id
        ),
    )

    organization.assert_awaited_once()
    charged = organization.await_args.kwargs
    assert (charged["org_id"], charged["user_id"], charged["amount"]) == (
        "org-1",
        "member-1",
        7,
    )
    assert charged["team_id"] == team_id
    assert (
        charged["metadata"]["reason"]
        == "Direct internal block execution of Fixed price"
    )
    own.spend_credits.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_block_run_naming_no_organization_is_charged_to_the_caller(
    wallets: tuple[AsyncMock, MagicMock],
):
    organization, own = wallets

    await utils.charge_for_direct_block_execution(
        "member-1",
        _block(),
        {},
        source="external",
        execution_context=ExecutionContext(user_id="member-1"),
    )

    own.spend_credits.assert_awaited_once()
    assert own.spend_credits.await_args.kwargs["cost"] == 7
    organization.assert_not_awaited()
