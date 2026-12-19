"""Otto shares a run, and stops sharing it, from its executor.

Otto's executor keeps no Prisma connection of its own, so its share_run and
unshare_run reach the sharing service over the database manager: the real
one here. The run's public page is read from the route the share page loads
it from, signed out. An expert's chat reaches only the runs that expert
started, as view_agent_output shows it only those.
"""

import prisma.models
import pytest
import pytest_mock

from backend.api.external.v2.mcp_share_run_test import (
    GREETING,
    _is_shared,
    _open,
    _person,
    _run,
)
from backend.copilot.model import ChatSession
from backend.copilot.tools import TOOL_REGISTRY
from backend.copilot.tools.models import ErrorResponse, ToolResponseBase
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


@pytest.mark.asyncio(loop_scope="session")
async def test_an_expert_shares_and_stops_sharing_only_the_runs_it_started(
    server: SpinTestServer, mocker: pytest_mock.MockFixture
):
    """Another expert's run, or one personal Otto started, is answered as not
    found and its share is left as it was. Personal Otto reaches every run."""
    owner = await _person()  # owner.run_id: a run personal Otto started
    scout = await _expert(owner.user_id, "Scout")
    sage = await _expert(owner.user_id, "Sage")
    scouts_run = await _run(owner.user_id, owner.org_id, expert_id=scout)
    await get_database_manager_async_client().health_check_async()
    mocker.patch("backend.data.db.is_connected", return_value=False)

    async def call(tool: str, expert_id: str | None, run_id: str) -> ToolResponseBase:
        """`tool` in a chat with `expert_id`, or in personal Otto's."""
        chat = ChatSession.new(owner.user_id, dry_run=False, expert_id=expert_id)
        return await TOOL_REGISTRY[tool]._execute(owner.user_id, chat, run_id=run_id)

    refused = [await call("share_run", sage, scouts_run)]
    shared_by_sage = await _is_shared(scouts_run)
    refused.append(await call("share_run", sage, owner.run_id))
    by_scout = await call("share_run", scout, scouts_run)
    assert isinstance(by_scout, RunShareResponse) and by_scout.share_url
    refused.append(await call("unshare_run", sage, scouts_run))
    page = await _open(by_scout.share_url)
    by_otto = await call("unshare_run", None, scouts_run)

    for reply in refused:
        assert isinstance(reply, ErrorResponse), reply
        assert reply.error == "execution_not_found"
    assert not shared_by_sage
    assert not await _is_shared(owner.run_id)
    assert page.status_code == 200, page.text
    assert isinstance(by_otto, RunShareResponse) and not by_otto.shared
    assert (await _open(by_scout.share_url)).status_code == 404


async def _expert(owner_id: str, name: str) -> str:
    """One of the owner's hired experts."""
    expert = await prisma.models.Expert.prisma().create(
        data={
            "ownerUserId": owner_id,
            "name": name,
            "role": "Research",
            "identity": f"You are {name}, an expert.",
        }
    )
    return expert.id
