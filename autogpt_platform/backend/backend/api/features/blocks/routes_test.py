"""Tests for the block and file-upload routes."""

import json
from contextlib import asynccontextmanager
from io import BytesIO
from unittest.mock import AsyncMock, Mock, patch

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
import starlette.datastructures
from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException, UploadFile
from fastapi.routing import APIRoute
from pytest_snapshot.plugin import Snapshot

from backend.api.features.blocks.routes import router, upload_file
from backend.api.rest_api import app as real_app
from backend.blocks import get_blocks
from backend.blocks._base import (
    DEFAULT_DIRECT_RUN_TIMEOUT_SECONDS,
    Block,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks.llm import AITextGeneratorBlock, LLMModel
from backend.executor.direct_block_execution import block_requires_graph_run
from backend.util.exceptions import InsufficientBalanceError


def _test_ctx(user_id: str) -> RequestContext:
    return RequestContext(
        user_id=user_id,
        org_id="test-org",
        team_id="test-workspace",
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


app = fastapi.FastAPI()
app.include_router(router)
client = fastapi.testclient.TestClient(app)

pytestmark = pytest.mark.usefixtures("blocks_run_in_process")


@pytest.fixture(autouse=True)
def allow_live_scope(mocker: pytest_mock.MockFixture):
    """These tests pin the routes, not the live tenancy barriers. A real
    barrier reads memberships in a database transaction, and the sync
    TestClient runs it on its own event loop, which leaves the shared Prisma
    client unusable for every later test in the process."""

    @asynccontextmanager
    async def allowed(*_args, **_kwargs):
        yield True

    mocker.patch("backend.api.live_auth.live_resource_permission_barrier", allowed)
    mocker.patch(
        "backend.api.features.blocks.routes.live_resource_permission_barrier", allowed
    )


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user, test_user_id):
    from autogpt_libs.auth.dependencies import get_request_context
    from autogpt_libs.auth.jwt_utils import get_jwt_payload
    from autogpt_libs.auth.models import RequestContext

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]

    async def _fake_request_context() -> RequestContext:
        return RequestContext(
            user_id=test_user_id,
            org_id="test-org",
            team_id=None,
            is_org_owner=True,
            is_org_admin=True,
            is_org_billing_manager=False,
            is_team_admin=True,
            is_team_billing_manager=False,
            seat_status="ACTIVE",
        )

    app.dependency_overrides[get_request_context] = _fake_request_context
    yield
    app.dependency_overrides.clear()


# Tags differ across the three, so they stay per-route and the mount supplies
# only ["v1"]; execute keeps its paywall on top of the router's auth.
EXPECTED_OPERATIONS = {
    ("get", "/api/blocks"): ["v1", "blocks"],
    ("post", "/api/blocks/{block_id}/execute"): ["v1", "blocks"],
    ("post", "/api/files/upload"): ["v1", "files"],
}


@pytest.mark.parametrize(
    "method,path,tags", [(m, p, t) for (m, p), t in EXPECTED_OPERATIONS.items()]
)
def test_block_operation_is_published(method: str, path: str, tags: list[str]):
    operation = real_app.openapi()["paths"][path][method]
    assert operation["tags"] == tags


@pytest.mark.parametrize("path", sorted({p for _, p in EXPECTED_OPERATIONS}))
def test_block_route_requires_an_authenticated_user(path: str):
    """`security` in the schema does not prove this — each handler's own
    Security(get_user_id) puts it there. Assert the dependency."""
    for route in real_app.routes:
        if isinstance(route, APIRoute) and route.path == path:
            assert "requires_user" in {
                d.call.__name__ for d in route.dependant.dependencies if d.call
            }


def test_execute_block_is_behind_the_payment_paywall():
    """The only one of the three with a dependency beyond auth, and it gates
    spending."""
    route = next(
        r
        for r in real_app.routes
        if isinstance(r, APIRoute) and r.path == "/api/blocks/{block_id}/execute"
    )
    assert "enforce_payment_paywall" in {
        d.call.__name__ for d in route.dependant.dependencies if d.call
    }


def test_block_surface_has_no_other_operations():
    served = {
        (method.lower(), route.path)
        for route in real_app.routes
        if isinstance(route, APIRoute)
        and route.endpoint.__module__ == "backend.api.features.blocks.routes"
        for method in route.methods
        if method != "HEAD"
    }
    assert served == set(EXPECTED_OPERATIONS)


def test_get_graph_blocks(
    mocker: pytest_mock.MockFixture,
    snapshot: Snapshot,
) -> None:
    """Test get blocks endpoint"""
    # Mock block
    mock_block = Mock()
    mock_block.to_dict.return_value = {
        "id": "test-block",
        "name": "Test Block",
        "description": "A test block",
        "disabled": False,
    }
    mock_block.id = "test-block"
    mock_block.disabled = False

    # Mock get_blocks
    mocker.patch(
        "backend.api.features.blocks.routes.get_blocks",
        return_value={"test-block": lambda: mock_block},
    )

    # Mock block costs
    mocker.patch(
        "backend.data.credit.get_block_cost",
        return_value=[{"cost": 10, "type": "credit"}],
    )

    response = client.get("/blocks")

    assert response.status_code == 200
    response_data = response.json()
    assert len(response_data) == 1
    assert response_data[0]["id"] == "test-block"

    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(response_data, indent=2, sort_keys=True),
        "blks_all",
    )


def test_execute_graph_block(
    mocker: pytest_mock.MockFixture,
    snapshot: Snapshot,
) -> None:
    """Test execute block endpoint"""
    # Mock block
    mock_block = Mock()
    mock_block.disabled = False
    mock_block.input_schema = BlockSchemaInput
    mock_block.direct_run_timeout_seconds = DEFAULT_DIRECT_RUN_TIMEOUT_SECONDS
    mock_block.name = "TestBlock"

    async def mock_execute(*args, **kwargs):
        yield "output1", {"data": "result1"}
        yield "output2", {"data": "result2"}

    mock_block.execute = mock_execute

    mocker.patch(
        "backend.api.features.blocks.routes.get_block",
        return_value=mock_block,
    )

    # Mock user for user_context
    mock_user = Mock()
    mock_user.timezone = "UTC"

    mocker.patch(
        "backend.api.features.blocks.routes.get_user_by_id",
        return_value=mock_user,
    )

    # Default to free block: cost = 0, no charge call. The credit model is
    # patched where the charge would actually go through — the sibling
    # charging test below patches the same target — so "not awaited" is a
    # claim about the code path rather than about an unrelated mock.
    cost_mock = mocker.patch(
        "backend.api.features.blocks.routes.execution_utils.block_usage_cost",
        return_value=(0, {}),
    )
    mock_credit_model = mocker.AsyncMock()
    mocker.patch(
        "backend.executor.utils.get_user_credit_model",
        return_value=mock_credit_model,
    )
    request_data = {
        "input_name": "test_input",
        "input_value": "test_value",
    }

    response = client.post("/blocks/test-block/execute", json=request_data)

    assert response.status_code == 200
    response_data = response.json()

    # Cost = 0 path: no spend_credits call.
    cost_mock.assert_called_once()
    mock_credit_model.spend_credits.assert_not_awaited()

    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(response_data, indent=2, sort_keys=True),
        "blks_exec",
    )


@pytest.mark.parametrize("revoke_during_run", [False, True])
def test_direct_block_releases_request_transactions_during_work(
    mocker, revoke_during_run
):
    active = 0
    allowed = True

    @asynccontextmanager
    async def barrier(*_args, **_kwargs):
        nonlocal active
        active += 1
        try:
            yield allowed
        finally:
            active -= 1

    mocker.patch("backend.api.live_auth.live_resource_permission_barrier", barrier)
    mocker.patch(
        "backend.api.features.blocks.routes.live_resource_permission_barrier", barrier
    )
    # A block with no credential fields: the run needs none.
    block = Mock(disabled=False, input_schema=BlockSchemaInput)
    block.execute.return_value = None
    mocker.patch("backend.api.features.blocks.routes.get_block", return_value=block)
    mocker.patch(
        "backend.api.features.blocks.routes.get_user_by_id",
        AsyncMock(return_value=Mock(timezone="UTC")),
    )

    async def charge(**_kwargs):
        assert active == 1

    async def run(*_args, **_kwargs):
        nonlocal allowed
        assert active == 0
        allowed = not revoke_during_run
        return json.dumps({"answer": ["ok"]}).encode()

    mocker.patch(
        "backend.api.features.blocks.routes.execution_utils.charge_for_direct_block_execution",
        AsyncMock(side_effect=charge),
    )
    mocker.patch(
        "backend.api.features.blocks.routes.run_block_in_child",
        AsyncMock(side_effect=run),
    )
    response = client.post("/blocks/test-block/execute", json={})
    assert response.status_code == (403 if revoke_during_run else 200)
    assert active == 0


def test_execute_graph_block_refuses_someone_who_only_views_the_team(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
) -> None:
    """Running one block is running something in the team, so it takes the
    same role as a workflow run: someone who only views the team is refused
    and the block never runs. A billing manager is a member like any other
    there (`api/request_path/billing_manager_parity_test.py`).
    """
    from autogpt_libs.auth.dependencies import get_request_context

    async def _viewer() -> RequestContext:
        return RequestContext(
            user_id=test_user_id,
            org_id="test-org",
            team_id="team-1",
            is_org_owner=False,
            is_org_admin=True,
            is_org_billing_manager=True,
            is_team_admin=False,
            is_team_billing_manager=True,
            seat_status="ACTIVE",
            team_view_only=True,
        )

    app.dependency_overrides[get_request_context] = _viewer
    get_block = mocker.patch("backend.api.features.blocks.routes.get_block")

    response = client.post("/blocks/test-block/execute", json={})

    assert response.status_code == 403, f"got {response.status_code}"
    assert "role in this workspace" in response.text, response.text
    get_block.assert_not_called()


@pytest.mark.parametrize(
    "owner, status, block_runs", [(False, 403, False), (True, 200, True)]
)
def test_execute_graph_block_checks_the_role_before_the_run(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
    owner: bool,
    status: int,
    block_runs: bool,
) -> None:
    """A run happens in a process of its own, so the role is checked before the
    route gets there: someone who only views the team never reaches the
    block, and an owner's run does, which is what makes "never reached" a
    claim about this route rather than about a stub nothing calls."""
    from autogpt_libs.auth.dependencies import get_request_context

    reached: list[str] = []

    async def _execute(*_args, **_kwargs):
        reached.append("ran")
        yield "output1", {"data": "result1"}

    block = Mock()
    block.disabled = False
    block.input_schema = BlockSchemaInput
    block.direct_run_timeout_seconds = DEFAULT_DIRECT_RUN_TIMEOUT_SECONDS
    block.name = "TestBlock"
    block.execute = _execute

    async def _ctx() -> RequestContext:
        if owner:
            return _test_ctx(test_user_id)
        return RequestContext(
            user_id=test_user_id,
            org_id="test-org",
            team_id="team-1",
            is_org_owner=False,
            is_org_admin=True,
            is_org_billing_manager=True,
            is_team_admin=False,
            is_team_billing_manager=True,
            seat_status="ACTIVE",
            team_view_only=True,
        )

    app.dependency_overrides[get_request_context] = _ctx
    mocker.patch("backend.api.features.blocks.routes.get_block", return_value=block)
    user = Mock()
    user.timezone = "UTC"
    mocker.patch("backend.api.features.blocks.routes.get_user_by_id", return_value=user)
    mocker.patch(
        "backend.api.features.blocks.routes.execution_utils.block_usage_cost",
        return_value=(0, {}),
    )
    mocker.patch(
        "backend.executor.utils.get_user_credit_model",
        return_value=mocker.AsyncMock(),
    )

    response = client.post("/blocks/test-block/execute", json={})

    assert response.status_code == status, response.text
    assert bool(reached) is block_runs, f"reached={reached}"
    if block_runs:
        assert response.json() == {"output1": [{"data": "result1"}]}, response.text


@pytest.mark.parametrize("user_timezone", ["America/New_York", "not-set"])
def test_execute_graph_block_forwards_execution_context(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
    user_timezone: str,
) -> None:
    """Regression for #12648: blocks that read execution_context (e.g. time
    blocks) crashed because the direct-block-execute route didn't forward
    one. The route must construct an ExecutionContext carrying the caller's
    user_id + timezone and pass it through to ``Block.execute``."""
    captured_kwargs: dict = {}

    mock_block = Mock()
    mock_block.disabled = False
    mock_block.input_schema = BlockSchemaInput
    mock_block.direct_run_timeout_seconds = DEFAULT_DIRECT_RUN_TIMEOUT_SECONDS
    mock_block.name = "TestBlock"

    async def mock_execute(*args, **kwargs):
        captured_kwargs.update(kwargs)
        yield "output", {"data": "ok"}

    mock_block.execute = mock_execute

    mocker.patch(
        "backend.api.features.blocks.routes.get_block",
        return_value=mock_block,
    )

    mock_user = Mock()
    mock_user.timezone = user_timezone
    mocker.patch(
        "backend.api.features.blocks.routes.get_user_by_id",
        return_value=mock_user,
    )

    mocker.patch(
        "backend.api.features.blocks.routes.execution_utils.block_usage_cost",
        return_value=(0, {}),
    )

    response = client.post("/blocks/test-block/execute", json={"x": "y"})

    assert response.status_code == 200
    assert "execution_context" in captured_kwargs
    ctx = captured_kwargs["execution_context"]
    assert ctx.user_id == test_user_id
    assert ctx.user_timezone == user_timezone


def test_execute_graph_block_charges_when_cost_positive(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
) -> None:
    """Paid blocks are charged before they run, to the wallet of the
    organization the request runs them in (`spend_org_credits`, which bills a
    personal organization's owner), never to the member's own."""
    mock_block = Mock()
    mock_block.disabled = False
    mock_block.input_schema = BlockSchemaInput
    mock_block.direct_run_timeout_seconds = DEFAULT_DIRECT_RUN_TIMEOUT_SECONDS
    mock_block.id = "paid-block"
    mock_block.name = "PaidBlock"

    async def mock_execute(*args, **kwargs):
        yield "output", {"data": "ok"}

    mock_block.execute = mock_execute

    mocker.patch(
        "backend.api.features.blocks.routes.get_block",
        return_value=mock_block,
    )
    mock_user = Mock()
    mock_user.timezone = "UTC"
    mocker.patch(
        "backend.api.features.blocks.routes.get_user_by_id",
        return_value=mock_user,
    )

    cost_filter = {"model": "gpt-4"}
    mocker.patch(
        "backend.executor.utils.block_usage_cost",
        return_value=(42, cost_filter),
    )
    spend = mocker.patch(
        "backend.executor.utils.spend_org_credits", new_callable=AsyncMock
    )
    own_wallet = mocker.AsyncMock()
    mocker.patch(
        "backend.executor.utils.get_user_credit_model",
        return_value=own_wallet,
    )

    response = client.post(
        "/blocks/paid-block/execute", json={"input_name": "x", "input_value": "y"}
    )

    assert response.status_code == 200
    spend.assert_awaited_once()
    charged = spend.await_args.kwargs
    assert (
        charged["org_id"],
        charged["team_id"],
        charged["user_id"],
        charged["amount"],
    ) == ("test-org", None, test_user_id, 42)
    assert charged["metadata"] == {
        **charged["metadata"],
        "block_id": "paid-block",
        "block": "PaidBlock",
        "input": cost_filter,
        "reason": "Direct internal block execution of PaidBlock",
    }
    own_wallet.spend_credits.assert_not_awaited()


def test_execute_graph_block_returns_402_on_insufficient_balance(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
) -> None:
    """A wallet that can't pay refuses the run with a 402 before it starts."""
    mock_block = Mock()
    mock_block.disabled = False
    mock_block.input_schema = BlockSchemaInput
    mock_block.id = "paid-block"
    mock_block.name = "PaidBlock"
    mock_block.execute = AsyncMock()

    mocker.patch(
        "backend.api.features.blocks.routes.get_block",
        return_value=mock_block,
    )
    mock_user = Mock()
    mock_user.timezone = "UTC"
    mocker.patch(
        "backend.api.features.blocks.routes.get_user_by_id",
        return_value=mock_user,
    )
    mocker.patch(
        "backend.executor.utils.block_usage_cost",
        return_value=(99, {}),
    )

    spend = mocker.patch(
        "backend.executor.utils.spend_org_credits",
        AsyncMock(
            side_effect=InsufficientBalanceError(
                message="Insufficient balance",
                user_id=test_user_id,
                balance=10,
                amount=99,
            )
        ),
    )

    response = client.post(
        "/blocks/paid-block/execute", json={"input_name": "x", "input_value": "y"}
    )

    assert response.status_code == 402
    spend.assert_awaited_once()
    mock_block.execute.assert_not_called()


def test_a_direct_run_is_admitted_charged_and_run_in_the_requests_scope(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
) -> None:
    """The organization and team the request names are the ones the paywall
    admits the run in, the live role check holds, the charge goes to and the
    block runs under: the run's one context, built once."""
    from autogpt_libs.auth.dependencies import get_request_context

    async def _ctx() -> RequestContext:
        return RequestContext(
            user_id=test_user_id,
            org_id="org-a",
            team_id="team-a",
            is_org_owner=False,
            is_org_admin=False,
            is_org_billing_manager=False,
            is_team_admin=False,
            is_team_billing_manager=False,
            seat_status="ACTIVE",
        )

    app.dependency_overrides[get_request_context] = _ctx
    seen: dict[str, object] = {}

    async def admitted(_user_id: str, org_id: str | None, **_kwargs) -> None:
        seen["admitted"] = org_id

    @asynccontextmanager
    async def checked(_user_id: str, org_id: str, team_id: str | None, *_args):
        seen["checked"] = (org_id, team_id)
        yield True

    async def charged(**kwargs) -> int:
        seen["charged"] = (kwargs["org_id"], kwargs["team_id"])
        return 0

    async def execute(*_args, execution_context, **_kwargs):
        seen["ran"] = (execution_context.organization_id, execution_context.team_id)
        yield "output", "ok"

    mocker.patch("backend.data.entitlement.enforce_entitlement", side_effect=admitted)
    mocker.patch(
        "backend.api.features.blocks.routes.live_resource_permission_barrier", checked
    )
    mocker.patch("backend.executor.utils.spend_org_credits", side_effect=charged)
    mocker.patch("backend.executor.utils.block_usage_cost", return_value=(4, {}))
    block = Mock(disabled=False, input_schema=BlockSchemaInput, id="paid-block")
    block.name = "PaidBlock"
    block.direct_run_timeout_seconds = DEFAULT_DIRECT_RUN_TIMEOUT_SECONDS
    block.execute = execute
    mocker.patch("backend.api.features.blocks.routes.get_block", return_value=block)
    mocker.patch(
        "backend.api.features.blocks.routes.get_user_by_id",
        return_value=Mock(timezone="UTC"),
    )

    response = client.post("/blocks/paid-block/execute", json={})

    assert response.status_code == 200, response.text
    assert seen == {
        "admitted": "org-a",
        "checked": ("org-a", "team-a"),
        "charged": ("org-a", "team-a"),
        "ran": ("org-a", "team-a"),
    }


def test_execute_graph_block_not_found(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Test execute block with non-existent block"""
    mocker.patch(
        "backend.api.features.blocks.routes.get_block",
        return_value=None,
    )

    response = client.post("/blocks/nonexistent-block/execute", json={})

    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


def test_execute_graph_block_refuses_blocks_requiring_a_workflow(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Internal direct execute applies the same workflow-only gate as v1."""
    charge_mock = mocker.patch(
        "backend.api.features.blocks.routes.execution_utils.charge_for_direct_block_execution",
        new_callable=AsyncMock,
    )
    outcomes: dict[str, tuple[int, str]] = {}
    for block_id, block_cls in get_blocks().items():
        block = block_cls()
        if block.disabled or not block_requires_graph_run(block):
            continue
        response = client.post(f"/blocks/{block_id}/execute", json={})
        outcomes[block.name] = (response.status_code, response.json().get("detail"))

    assert {
        name: outcome
        for name, outcome in outcomes.items()
        if outcome[0] != 403 or "inside a workflow" not in str(outcome[1])
    } == {}
    assert {
        "AgentExecutorBlock",
        "AutoPilotBlock",
        "OrchestratorBlock",
        "AddMemoryBlock",
        "PersistInformationBlock",
        "RetrieveInformationBlock",
        "VideoClipBlock",
        "VideoConcatBlock",
        "VideoNarrationBlock",
    } <= set(outcomes)
    charge_mock.assert_not_awaited()


def test_execute_graph_block_validates_input_before_charging(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Invalid input returns 400 without charging credits."""

    class _StrictInputBlock(Block):
        class Input(BlockSchemaInput):
            required_text: str

        class Output(BlockSchemaOutput):
            out: str

        def __init__(self):
            super().__init__(
                id="00000000-0000-0000-0000-000000000098",
                description="Block requiring a string input",
                input_schema=_StrictInputBlock.Input,
                output_schema=_StrictInputBlock.Output,
            )

        async def run(self, input_data: Input, **_kwargs):
            yield "out", input_data.required_text

    block = _StrictInputBlock()
    mocker.patch("backend.api.features.blocks.routes.get_block", return_value=block)
    mock_user = Mock()
    mock_user.timezone = "UTC"
    mocker.patch(
        "backend.api.features.blocks.routes.get_user_by_id",
        return_value=mock_user,
    )
    charge_mock = mocker.patch(
        "backend.api.features.blocks.routes.execution_utils.charge_for_direct_block_execution",
        new_callable=AsyncMock,
    )

    response = client.post(f"/blocks/{block.id}/execute", json={})

    assert response.status_code == 400
    assert "invalid input data" in response.json()["detail"].lower()
    charge_mock.assert_not_awaited()


def _serve_text_generator(mocker: pytest_mock.MockFixture) -> list[dict]:
    """Serve the real AI Text Generator, whose run records its input instead of
    calling a model."""
    ran: list[dict] = []
    block = AITextGeneratorBlock()

    async def _execute(input_data, **_kwargs):
        ran.append(input_data)
        yield "response", "ok"

    mocker.patch.object(block, "execute", _execute)
    mocker.patch("backend.api.features.blocks.routes.get_block", return_value=block)
    user = Mock()
    user.timezone = "UTC"
    mocker.patch("backend.api.features.blocks.routes.get_user_by_id", return_value=user)
    return ran


@pytest.mark.parametrize(
    "data",
    [
        pytest.param({"prompt": "hi"}, id="default-model"),
        pytest.param(
            {
                "prompt": "hi",
                "credentials": {
                    "id": "cred-1",
                    "provider": "openai",
                    "type": "api_key",
                    "title": "Mine",
                },
            },
            id="credentials-given",
        ),
    ],
)
def test_execute_block_needing_credentials_is_refused_before_charging(
    mocker: pytest_mock.MockFixture, data: dict
) -> None:
    """The route passes no credentials, so a block that needs one can't run:
    it is refused before the charge, not charged and then failed."""
    ran = _serve_text_generator(mocker)
    charge = mocker.patch(
        "backend.executor.utils.charge_for_direct_block_execution",
        new_callable=AsyncMock,
    )

    response = client.post(f"/blocks/{AITextGeneratorBlock().id}/execute", json=data)

    assert response.status_code == 400, response.text
    assert "needs credentials" in response.json()["detail"]
    assert "agent" not in response.json()["detail"].lower()
    charge.assert_not_awaited()
    assert ran == []


def test_execute_block_with_a_credential_free_selection_charges_and_runs(
    mocker: pytest_mock.MockFixture,
) -> None:
    """An Ollama model needs no credential, so the LLM block still runs."""
    ran = _serve_text_generator(mocker)
    charge = mocker.patch(
        "backend.executor.utils.charge_for_direct_block_execution",
        new_callable=AsyncMock,
    )

    response = client.post(
        f"/blocks/{AITextGeneratorBlock().id}/execute",
        json={"prompt": "hi", "model": LLMModel.OLLAMA_LLAMA3_3.value},
    )

    assert response.status_code == 200, response.text
    charge.assert_awaited_once()
    assert len(ran) == 1


@pytest.mark.asyncio
async def test_upload_file_success(test_user_id: str):
    """Test successful file upload."""
    # Create mock upload file
    file_content = b"test file content"
    file_obj = BytesIO(file_content)
    upload_file_mock = UploadFile(
        filename="test.txt",
        file=file_obj,
        headers=starlette.datastructures.Headers({"content-type": "text/plain"}),
    )

    # Mock dependencies
    with (
        patch("backend.api.features.blocks.routes.scan_content_safe") as mock_scan,
        patch(
            "backend.api.features.blocks.routes.get_cloud_storage_handler"
        ) as mock_handler_getter,
    ):
        mock_scan.return_value = None
        mock_handler = AsyncMock()
        mock_handler.store_file.return_value = "gcs://test-bucket/uploads/123/test.txt"
        mock_handler_getter.return_value = mock_handler

        # Mock file.read()
        upload_file_mock.read = AsyncMock(return_value=file_content)

        result = await upload_file(
            file=upload_file_mock,
            user_id=test_user_id,
            ctx=_test_ctx(test_user_id),
            expiration_hours=24,
        )

        # Verify result
        assert result.file_uri == "gcs://test-bucket/uploads/123/test.txt"
        assert result.file_name == "test.txt"
        assert result.size == len(file_content)
        assert result.content_type == "text/plain"
        assert result.expires_in_hours == 24

        # Verify virus scan was called
        mock_scan.assert_called_once_with(file_content, filename="test.txt")

        # Verify cloud storage operations
        mock_handler.store_file.assert_called_once_with(
            content=file_content,
            filename="test.txt",
            expiration_hours=24,
            user_id=test_user_id,
        )


@pytest.mark.asyncio
async def test_upload_file_no_filename(test_user_id: str):
    """Test file upload without filename."""
    file_content = b"test content"
    file_obj = BytesIO(file_content)
    upload_file_mock = UploadFile(
        filename=None,
        file=file_obj,
        headers=starlette.datastructures.Headers(
            {"content-type": "application/octet-stream"}
        ),
    )

    with (
        patch("backend.api.features.blocks.routes.scan_content_safe") as mock_scan,
        patch(
            "backend.api.features.blocks.routes.get_cloud_storage_handler"
        ) as mock_handler_getter,
    ):
        mock_scan.return_value = None
        mock_handler = AsyncMock()
        mock_handler.store_file.return_value = (
            "gcs://test-bucket/uploads/123/uploaded_file"
        )
        mock_handler_getter.return_value = mock_handler

        upload_file_mock.read = AsyncMock(return_value=file_content)

        result = await upload_file(
            file=upload_file_mock, user_id=test_user_id, ctx=_test_ctx(test_user_id)
        )

        assert result.file_name == "uploaded_file"
        assert result.content_type == "application/octet-stream"

        # Verify virus scan was called with default filename
        mock_scan.assert_called_once_with(file_content, filename="uploaded_file")


@pytest.mark.asyncio
async def test_upload_file_invalid_expiration(test_user_id: str):
    """Test file upload with invalid expiration hours."""
    file_obj = BytesIO(b"content")
    upload_file_mock = UploadFile(
        filename="test.txt",
        file=file_obj,
        headers=starlette.datastructures.Headers({"content-type": "text/plain"}),
    )

    # Test expiration too short
    with pytest.raises(HTTPException) as exc_info:
        await upload_file(
            file=upload_file_mock,
            user_id=test_user_id,
            ctx=_test_ctx(test_user_id),
            expiration_hours=0,
        )
    assert exc_info.value.status_code == 400
    assert "between 1 and 48" in exc_info.value.detail

    # Test expiration too long
    with pytest.raises(HTTPException) as exc_info:
        await upload_file(
            file=upload_file_mock,
            user_id=test_user_id,
            ctx=_test_ctx(test_user_id),
            expiration_hours=49,
        )
    assert exc_info.value.status_code == 400
    assert "between 1 and 48" in exc_info.value.detail


@pytest.mark.asyncio
async def test_upload_file_virus_scan_failure(test_user_id: str):
    """Test file upload when virus scan fails."""
    file_content = b"malicious content"
    file_obj = BytesIO(file_content)
    upload_file_mock = UploadFile(
        filename="virus.txt",
        file=file_obj,
        headers=starlette.datastructures.Headers({"content-type": "text/plain"}),
    )

    with patch("backend.api.features.blocks.routes.scan_content_safe") as mock_scan:
        # Mock virus scan to raise exception
        mock_scan.side_effect = RuntimeError("Virus detected!")

        upload_file_mock.read = AsyncMock(return_value=file_content)

        with pytest.raises(RuntimeError, match="Virus detected!"):
            await upload_file(
                file=upload_file_mock,
                user_id=test_user_id,
                ctx=_test_ctx(test_user_id),
            )


@pytest.mark.asyncio
async def test_upload_file_cloud_storage_failure(test_user_id: str):
    """Test file upload when cloud storage fails."""
    file_content = b"test content"
    file_obj = BytesIO(file_content)
    upload_file_mock = UploadFile(
        filename="test.txt",
        file=file_obj,
        headers=starlette.datastructures.Headers({"content-type": "text/plain"}),
    )

    with (
        patch("backend.api.features.blocks.routes.scan_content_safe") as mock_scan,
        patch(
            "backend.api.features.blocks.routes.get_cloud_storage_handler"
        ) as mock_handler_getter,
    ):
        mock_scan.return_value = None
        mock_handler = AsyncMock()
        mock_handler.store_file.side_effect = RuntimeError("Storage error!")
        mock_handler_getter.return_value = mock_handler

        upload_file_mock.read = AsyncMock(return_value=file_content)

        with pytest.raises(RuntimeError, match="Storage error!"):
            await upload_file(
                file=upload_file_mock,
                user_id=test_user_id,
                ctx=_test_ctx(test_user_id),
            )


@pytest.mark.asyncio
async def test_upload_file_size_limit_exceeded(test_user_id: str):
    """Test file upload when file size exceeds the limit."""
    # Create a file that exceeds the default 256MB limit
    large_file_content = b"x" * (257 * 1024 * 1024)  # 257MB
    file_obj = BytesIO(large_file_content)
    upload_file_mock = UploadFile(
        filename="large_file.txt",
        file=file_obj,
        headers=starlette.datastructures.Headers({"content-type": "text/plain"}),
    )

    upload_file_mock.read = AsyncMock(return_value=large_file_content)

    with pytest.raises(HTTPException) as exc_info:
        await upload_file(
            file=upload_file_mock,
            user_id=test_user_id,
            ctx=_test_ctx(test_user_id),
        )

    assert exc_info.value.status_code == 400
    assert "exceeds the maximum allowed size of 256MB" in exc_info.value.detail


@pytest.mark.asyncio
async def test_upload_file_gcs_not_configured_fallback(test_user_id: str):
    """Test file upload fallback to base64 when GCS is not configured."""
    file_content = b"test file content"
    file_obj = BytesIO(file_content)
    upload_file_mock = UploadFile(
        filename="test.txt",
        file=file_obj,
        headers=starlette.datastructures.Headers({"content-type": "text/plain"}),
    )

    with (
        patch("backend.api.features.blocks.routes.scan_content_safe") as mock_scan,
        patch(
            "backend.api.features.blocks.routes.get_cloud_storage_handler"
        ) as mock_handler_getter,
    ):
        mock_scan.return_value = None
        mock_handler = AsyncMock()
        mock_handler.config.gcs_bucket_name = ""  # Simulate no GCS bucket configured
        mock_handler_getter.return_value = mock_handler

        upload_file_mock.read = AsyncMock(return_value=file_content)

        result = await upload_file(
            file=upload_file_mock,
            user_id=test_user_id,
            ctx=_test_ctx(test_user_id),
        )

        # Verify fallback behavior
        assert result.file_name == "test.txt"
        assert result.size == len(file_content)
        assert result.content_type == "text/plain"
        assert result.expires_in_hours == 24

        # Verify file_uri is base64 data URI
        expected_data_uri = "data:text/plain;base64,dGVzdCBmaWxlIGNvbnRlbnQ="
        assert result.file_uri == expected_data_uri

        # Verify virus scan was called
        mock_scan.assert_called_once_with(file_content, filename="test.txt")

        # Verify cloud storage methods were NOT called
        mock_handler.store_file.assert_not_called()
