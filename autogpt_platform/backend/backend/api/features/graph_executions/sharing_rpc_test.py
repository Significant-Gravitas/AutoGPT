"""Otto shares a run, and stops sharing it, from its executor.

Otto's executor keeps no Prisma connection of its own, so its share_run and
unshare_run reach the sharing service over the database manager: the real
one here. The run's public page is read from the route the share page loads
it from, signed out.
"""

import pytest
import pytest_mock

from backend.api.external.v2.mcp_share_run_test import GREETING, _open, _person
from backend.copilot.model import ChatSession
from backend.copilot.tools import TOOL_REGISTRY
from backend.copilot.tools.share_run import RunShareResponse
from backend.util.clients import get_database_manager_async_client
from backend.util.test import SpinTestServer


@pytest.mark.asyncio(loop_scope="session")
async def test_otto_shares_a_run_and_stops_sharing_it_from_its_executor(
    server: SpinTestServer, mocker: pytest_mock.MockFixture
):
    owner = await _person()
    # Untimed: the database manager may still be starting.
    await get_database_manager_async_client().health_check_async()
    # The executor's view of the database: only the database manager.
    mocker.patch("backend.data.db.is_connected", return_value=False)
    session = ChatSession.new(owner.user_id, dry_run=False, origin="interactive")

    shared = await TOOL_REGISTRY["share_run"]._execute(
        owner.user_id, session, run_id=owner.run_id
    )
    assert isinstance(shared, RunShareResponse) and shared.share_url
    page = await _open(shared.share_url)
    unshared = await TOOL_REGISTRY["unshare_run"]._execute(
        owner.user_id, session, run_id=owner.run_id
    )

    assert page.status_code == 200, page.text
    assert page.json()["outputs"] == {"greeting": [GREETING]}
    assert isinstance(unshared, RunShareResponse) and not unshared.shared
    assert (await _open(shared.share_url)).status_code == 404
