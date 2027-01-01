"""Get Current Time set to the user's own time zone, for someone whose profile
has none: it tells the time where the step says, not in UTC. End to end
through the real app and Postgres, however the step is run, in someone's own
organization and in a company's.

Once they pick a time zone the step follows it, and a colleague's choice never
changes theirs.
"""

from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import APIKeyPermission
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.time_blocks import GetCurrentTimeBlock
from backend.copilot.tools.helpers import execute_block
from backend.copilot.tools.models import BlockOutputResponse
from backend.data import credit
from backend.data.auth import api_key
from backend.data.execution import GraphExecutionEntry
from backend.executor import utils as execution_utils

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("blocks_run_in_process"),
]

BLOCK = GetCurrentTimeBlock()
# Asks for the user's time zone, with Tokyo as its own.
STEP = {
    "trigger": "go",
    "format_type": {
        "discriminator": "strftime",
        "format": "%z",
        "timezone": "Asia/Tokyo",
        "use_user_timezone": True,
    },
}
TOKYO, KATHMANDU = "+0900", "+0545"


class Desk(BaseModel):
    """Where someone works, beside a colleague who has picked a time zone."""

    me: Account
    colleague: Account
    org_id: str
    team_id: str
    in_a_company: bool


@pytest.fixture(autouse=True)
def queued(monkeypatch: pytest.MonkeyPatch, mocker) -> list[GraphExecutionEntry]:
    """The runs handed to the queue, a service these tests don't start."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(credit.settings.config, "enable_credit", False)
    runs: list[GraphExecutionEntry] = []

    async def publish(*, message: str, **_: Any) -> None:
        runs.append(GraphExecutionEntry.model_validate_json(message))

    # A saved workflow gets a cover picture later, from an image service.
    mocker.patch("backend.api.features.library.db.add_generated_agent_image")
    queue = MagicMock(publish_message=AsyncMock(side_effect=publish))
    mocker.patch.object(
        execution_utils, "get_async_execution_queue", AsyncMock(return_value=queue)
    )
    return runs


@pytest_asyncio.fixture(loop_scope="session", params=["their own", "a company"])
async def desk(request, api: httpx.AsyncClient, accounts: Accounts) -> Desk:
    me, colleague = await accounts.personal(), await accounts.personal()
    org_id, team_id = me.org_id, me.team_id
    if request.param == "a company":
        org_id, team_id = await accounts.team_org(colleague)
        await accounts.join(me, org_id, team_id)
    await _picks(api, colleague, "Asia/Kathmandu")
    return Desk(
        me=me,
        colleague=colleague,
        org_id=org_id,
        team_id=team_id,
        in_a_company=request.param == "a company",
    )


async def _picks(api: httpx.AsyncClient, person: Account, zone: str) -> None:
    answer = await api.post(
        "/api/auth/user/timezone", headers=person.signed_in(), json={"timezone": zone}
    )
    assert answer.status_code == 200, answer.text


async def _from_the_app(api: httpx.AsyncClient, desk: Desk, person: Account) -> str:
    answer = await api.post(
        f"/api/blocks/{BLOCK.id}/execute",
        headers=person.headers(desk.org_id, desk.team_id),
        json=STEP,
    )
    assert answer.status_code == 200, answer.text
    return answer.json()["time"][0]


async def _by_api_key(api: httpx.AsyncClient, desk: Desk, person: Account) -> str:
    _, plaintext = await api_key.create_api_key(
        name="time zone",
        user_id=person.user_id,
        permissions=list(APIKeyPermission),
        organization_id=desk.org_id,
        team_id_restriction=desk.team_id,
    )
    answer = await api.post(
        f"/external-api/v1/blocks/{BLOCK.id}/execute",
        headers={"X-API-Key": plaintext},
        json=STEP,
    )
    assert answer.status_code == 200, answer.text
    return answer.json()["time"][0]


async def _in_a_chat(_: httpx.AsyncClient, desk: Desk, person: Account) -> str:
    answer = await execute_block(
        block=BLOCK,
        block_id=BLOCK.id,
        input_data={**STEP},
        user_id=person.user_id,
        session_id=f"chat-{person.user_id}",
        node_exec_id="step",
        matched_credentials={},
        dry_run=False,
        organization_id=desk.org_id,
        team_id=desk.team_id,
    )
    assert isinstance(answer, BlockOutputResponse), answer
    return answer.outputs["time"][0]


@pytest.mark.parametrize("run", [_from_the_app, _by_api_key, _in_a_chat])
async def test_a_step_uses_its_own_time_zone_until_the_person_has_one(
    api: httpx.AsyncClient,
    desk: Desk,
    run: Callable[[httpx.AsyncClient, Desk, Account], Awaitable[str]],
):
    unset = await run(api, desk, desk.me)
    colleagues = (
        await run(api, desk, desk.colleague) if desk.in_a_company else KATHMANDU
    )
    await _picks(api, desk.me, "UTC")

    assert (unset, colleagues) == (TOKYO, KATHMANDU)
    assert await run(api, desk, desk.me) == "+0000"


async def test_a_workflows_run_does_too(
    api: httpx.AsyncClient, desk: Desk, queued: list[GraphExecutionEntry]
):
    """The run is followed to the queue, and its step run as the worker would."""
    headers = desk.me.headers(desk.org_id, desk.team_id)
    node = {"block_id": BLOCK.id, "input_default": STEP}
    graph = {"name": "Clock", "description": "", "nodes": [node], "links": []}
    saved = await api.post("/api/graphs", headers=headers, json={"graph": graph})
    assert saved.status_code == 200, saved.text
    started = await api.post(
        f"/api/graphs/{saved.json()['id']}/execute/1",
        headers=headers,
        json={"inputs": {}, "credentials_inputs": {}},
    )
    assert started.status_code == 200, started.text

    [run] = queued
    context = run.execution_context
    told = [
        value async for _, value in BLOCK.execute({**STEP}, execution_context=context)
    ]

    assert told == [TOKYO]
    assert (context.organization_id, context.team_id) == (desk.org_id, desk.team_id)
