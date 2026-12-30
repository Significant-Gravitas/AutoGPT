import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest
import pytest_asyncio
import pytest_mock
from prisma.enums import APIKeyPermission

import backend.api.external.middleware as middleware_mod
import backend.api.external.v1.integrations as integrations_mod
import backend.api.external.v1.routes as routes_mod
import backend.api.external.v1.tools as tools_mod
import backend.blocks
from backend.api.external.middleware import require_auth
from backend.api.external.v1.routes import v1_router
from backend.api.utils.exceptions import add_exception_handlers
from backend.blocks._base import (
    DEFAULT_DIRECT_RUN_TIMEOUT_SECONDS,
    Block,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks.llm import AITextGeneratorBlock, LLMModel
from backend.blocks.time_blocks import GetCurrentDateBlock
from backend.copilot.capabilities.block_meta import is_graph_only_block
from backend.copilot.rate_limit import UserPaywalledError
from backend.copilot.response_model import StreamToolOutputAvailable
from backend.copilot.tools.models import ExecutionStartedResponse
from backend.data import entitlement
from backend.data.auth.base import APIAuthorizationInfo
from backend.executor.direct_block_execution import (
    DirectBlockExecutionBusyError,
    block_requires_graph_run,
)
from backend.util.exceptions import InsufficientBalanceError

pytestmark = pytest.mark.usefixtures("blocks_run_in_process")

app = fastapi.FastAPI()
app.include_router(v1_router)
client = fastapi.testclient.TestClient(app)


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def server():
    return None


@pytest_asyncio.fixture(scope="session", loop_scope="session", autouse=True)
async def graph_cleanup():
    yield


@pytest.fixture(autouse=True)
def setup_auth(test_user_id, v1_counter):
    """Give each case an authenticated principal and a fresh quota counter."""

    async def fake_require_auth() -> APIAuthorizationInfo:
        return APIAuthorizationInfo(
            user_id=test_user_id,
            scopes=list(APIKeyPermission),
            type="api_key",
            created_at=datetime.now(timezone.utc),
            organization_id="test-org",
            team_id_restriction="test-team",
        )

    app.dependency_overrides[require_auth] = fake_require_auth
    yield
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def live_resource_access(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "backend.api.external.middleware.has_live_resource_access",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        "backend.api.external.middleware.has_live_resource_permission",
        AsyncMock(return_value=True),
    )


@pytest.fixture(autouse=True)
def resource_barriers(monkeypatch: pytest.MonkeyPatch):
    @asynccontextmanager
    async def allow(*_args, **_kwargs):
        yield True

    monkeypatch.setattr(routes_mod, "live_resource_access_barrier", allow)
    monkeypatch.setattr(routes_mod, "agent_graph_attachment_barrier", allow)
    monkeypatch.setattr(middleware_mod, "_live_authorization_principal", allow)
    monkeypatch.setattr(integrations_mod, "live_resource_permission_barrier", allow)


@pytest.fixture(autouse=True)
def exact_external_graph_scope(monkeypatch: pytest.MonkeyPatch):
    async def exact_library_agent(**kwargs):
        return MagicMock(team_id=kwargs["team_id_restriction"])

    monkeypatch.setattr(
        "backend.api.features.library.db.get_library_agent_by_graph_id",
        exact_library_agent,
    )


def _stub_block(
    *,
    block_id: str = "00000000-0000-0000-0000-000000000001",
    name: str = "TestBlock",
    disabled: bool = False,
    capture: dict | None = None,
):
    """Build a minimal block stub for get_block(...) replacement.

    Async-iterable execute() yields one (name, value) pair so the route's
    `async for` loop can iterate without touching real block logic. If
    ``capture`` is supplied, the stub stores the kwargs it was called with
    so tests can assert on them (e.g. ``execution_context``).
    """
    block = MagicMock()
    block.id = block_id
    block.name = name
    block.disabled = disabled
    block.execution_timeout_seconds = 30

    block.direct_run_timeout_seconds = DEFAULT_DIRECT_RUN_TIMEOUT_SECONDS
    block.disabled_message.return_value = (
        f'The "{name}" step is switched off and can\'t run.'
    )

    async def _execute(_data, **kwargs):
        if capture is not None:
            capture.update(kwargs)
        yield "result", "ok"

    block.execute = _execute
    return block


@pytest.fixture(autouse=True)
def stub_personal_org(monkeypatch: pytest.MonkeyPatch):
    """The principal names no organization, so it acts in its owner's personal one."""
    monkeypatch.setattr(
        "backend.api.external.middleware.get_user_default_team",
        AsyncMock(return_value=("personal-org", "personal-team")),
    )


@pytest.fixture(autouse=True)
def stub_user_lookup(monkeypatch: pytest.MonkeyPatch, test_user_id: str):
    """The direct-block-execute route fetches the user to build an
    ExecutionContext; stub it so block-route tests don't need a real DB."""
    user = MagicMock()
    user.id = test_user_id
    user.timezone = "UTC"
    monkeypatch.setattr(
        "backend.api.external.v1.routes.user_db.get_user_by_id",
        AsyncMock(return_value=user),
    )


def test_zero_balance_returns_402_on_paid_block(monkeypatch: pytest.MonkeyPatch):
    """A wallet that can't pay refuses a paid block before it runs."""
    captured: dict = {}
    block = _stub_block(name="PaidBlock", capture=captured)
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)
    monkeypatch.setattr(
        "backend.executor.utils.block_usage_cost", lambda *_a, **_k: (5, {})
    )
    spend_mock = AsyncMock(
        side_effect=InsufficientBalanceError(
            user_id="test-user-id",
            message="No credits left.",
            balance=0,
            amount=5,
        )
    )
    monkeypatch.setattr("backend.executor.utils.spend_org_credits", spend_mock)

    response = client.post(f"/blocks/{block.id}/execute", json={})

    assert response.status_code == 402, f"got {response.status_code}: {response.text}"
    spend_mock.assert_awaited_once()
    assert captured == {}


def test_paid_block_charges_then_runs(
    monkeypatch: pytest.MonkeyPatch, test_user_id: str
):
    """A paid static-cost block is charged first, to the wallet of the
    organization and team the key acts in, then runs there."""
    captured: dict = {}
    block = _stub_block(name="PaidBlock", capture=captured)
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)
    monkeypatch.setattr(
        "backend.executor.utils.block_usage_cost",
        lambda *_a, **_k: (3, {"matched": True}),
    )
    spend_mock = AsyncMock(return_value=97)
    monkeypatch.setattr("backend.executor.utils.spend_org_credits", spend_mock)
    own_wallet = AsyncMock()
    monkeypatch.setattr(
        "backend.executor.utils.get_user_credit_model",
        AsyncMock(return_value=MagicMock(spend_credits=own_wallet)),
    )

    response = client.post(f"/blocks/{block.id}/execute", json={})

    assert response.status_code == 200, f"got {response.status_code}: {response.text}"
    assert response.json() == {"result": ["ok"]}
    spend_mock.assert_awaited_once()
    kwargs = spend_mock.await_args.kwargs
    assert (kwargs["org_id"], kwargs["team_id"], kwargs["user_id"]) == (
        "test-org",
        "test-team",
        test_user_id,
    )
    assert kwargs["amount"] == 3
    assert kwargs["metadata"] == {
        **kwargs["metadata"],
        "block_id": block.id,
        "block": "PaidBlock",
        "input": {"matched": True},
        "reason": "Direct external block execution of PaidBlock",
    }
    run = captured["execution_context"]
    assert (run.organization_id, run.team_id) == ("test-org", "test-team")
    own_wallet.assert_not_awaited()


def test_free_block_runs_without_charging(monkeypatch: pytest.MonkeyPatch):
    """A block with cost == 0 should execute and never call spend_credits."""
    block = _stub_block(name="FreeBlock")
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)
    monkeypatch.setattr(
        "backend.executor.utils.block_usage_cost", lambda *_a, **_k: (0, {})
    )
    spend_mock = AsyncMock()
    monkeypatch.setattr(
        "backend.executor.utils.get_user_credit_model",
        AsyncMock(return_value=MagicMock(spend_credits=spend_mock)),
    )

    response = client.post(f"/blocks/{block.id}/execute", json={})

    assert response.status_code == 200, f"got {response.status_code}: {response.text}"
    assert response.json() == {"result": ["ok"]}
    spend_mock.assert_not_awaited()


def test_execute_block_rejects_out_of_range_date_offset(
    monkeypatch: pytest.MonkeyPatch,
):
    block = GetCurrentDateBlock()
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)
    monkeypatch.setattr(
        "backend.executor.utils.block_usage_cost", lambda *_a, **_k: (0, {})
    )

    app_with_handlers = fastapi.FastAPI()
    app_with_handlers.include_router(v1_router)
    app_with_handlers.dependency_overrides.update(app.dependency_overrides)
    add_exception_handlers(app_with_handlers, server_error_detail=False)
    with fastapi.testclient.TestClient(
        app_with_handlers, raise_server_exceptions=False
    ) as client:
        response = client.post(
            f"/blocks/{block.id}/execute", json={"trigger": "test", "offset": 1000000}
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Days Offset is out of range"


@pytest.mark.parametrize("user_timezone", ["Europe/Amsterdam", "not-set"])
def test_execute_block_forwards_execution_context(
    monkeypatch: pytest.MonkeyPatch, test_user_id: str, user_timezone: str
):
    """Regression for #12648: blocks that read ``execution_context`` (e.g.
    time blocks) crashed because this route didn't forward one. The route
    must build an ExecutionContext carrying the caller's user_id +
    timezone and pass it through to ``Block.execute``."""
    captured: dict = {}
    block = _stub_block(name="FreeBlock", capture=captured)
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)
    monkeypatch.setattr(
        "backend.executor.utils.block_usage_cost", lambda *_a, **_k: (0, {})
    )

    user = MagicMock()
    user.id = test_user_id
    user.timezone = user_timezone
    monkeypatch.setattr(
        "backend.api.external.v1.routes.user_db.get_user_by_id",
        AsyncMock(return_value=user),
    )

    response = client.post(f"/blocks/{block.id}/execute", json={})

    assert response.status_code == 200, f"got {response.status_code}: {response.text}"
    assert "execution_context" in captured
    ctx = captured["execution_context"]
    assert ctx.user_id == test_user_id
    assert ctx.user_timezone == user_timezone


def test_execute_block_past_the_time_budget_returns_504(
    monkeypatch: pytest.MonkeyPatch,
):
    block = _stub_block(name="SlowBlock")
    block.direct_run_timeout_seconds = 0.5

    async def _never_finishes(_data, **kwargs):
        await asyncio.Event().wait()
        yield "result", "unreachable"

    block.execute = _never_finishes
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)
    monkeypatch.setattr(
        "backend.executor.utils.block_usage_cost", lambda *_a, **_k: (0, {})
    )

    response = client.post(f"/blocks/{block.id}/execute", json={})

    assert response.status_code == 504, f"got {response.status_code}: {response.text}"
    assert "did not finish within 0.5 seconds" in response.json()["detail"]


def test_execute_block_with_the_run_parent_lost_after_the_claim_returns_503(
    monkeypatch: pytest.MonkeyPatch,
):
    block = _stub_block(name="UnstartedBlock")
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)
    monkeypatch.setattr(
        "backend.executor.utils.block_usage_cost", lambda *_a, **_k: (0, {})
    )
    monkeypatch.setattr(
        "backend.api.external.v1.routes.run_block_in_child",
        AsyncMock(side_effect=DirectBlockExecutionBusyError()),
    )

    response = client.post(f"/blocks/{block.id}/execute", json={})

    assert response.status_code == 503, f"got {response.status_code}: {response.text}"
    assert "temporarily unavailable" in response.json()["detail"]


def test_execute_block_over_the_run_cap_returns_429_before_charging(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        "backend.executor.direct_block_execution.DIRECT_BLOCK_EXECUTION_MAX_RUNS_PER_USER",
        0,
    )
    block = _stub_block(name="CappedBlock")
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)
    charge = AsyncMock()
    monkeypatch.setattr(
        "backend.api.external.v1.routes.charge_for_direct_block_execution", charge
    )

    response = client.post(f"/blocks/{block.id}/execute", json={})

    assert response.status_code == 429, f"got {response.status_code}: {response.text}"
    assert "Wait for one to finish" in response.json()["detail"]
    charge.assert_not_awaited()


def test_execute_block_at_the_server_run_cap_returns_503_before_charging(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        "backend.executor.direct_block_execution.DIRECT_BLOCK_EXECUTION_MAX_RUNS", 0
    )
    block = _stub_block(name="UnavailableBlock")
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)
    charge = AsyncMock()
    monkeypatch.setattr(
        "backend.api.external.v1.routes.charge_for_direct_block_execution", charge
    )

    response = client.post(f"/blocks/{block.id}/execute", json={})

    assert response.status_code == 503, f"got {response.status_code}: {response.text}"
    assert "temporarily unavailable" in response.json()["detail"]
    charge.assert_not_awaited()


def test_disabled_block_still_403(monkeypatch: pytest.MonkeyPatch):
    """Pre-existing behavior: disabled blocks return 403, not bypassed by new gates."""
    block = _stub_block(name="DisabledBlock", disabled=True)
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)

    response = client.post(f"/blocks/{block.id}/execute", json={})

    assert response.status_code == 403
    assert response.json()["detail"] == block.disabled_message()


def test_registry_blocks_needing_a_workflow_are_refused(
    monkeypatch: pytest.MonkeyPatch,
    v1_counter: AsyncMock,
):
    """Check graph-only blocks before charging or running, independent of quota."""
    v1_counter.side_effect = None
    v1_counter.return_value = 1
    ran: list[str] = []

    async def _record_run(self, _data, **_kwargs):
        ran.append(self.name)
        yield "result", "ok"

    charge_mock = AsyncMock()
    monkeypatch.setattr(routes_mod, "charge_for_direct_block_execution", charge_mock)

    outcomes: dict[str, tuple[int, str]] = {}
    for block_id, block_cls in backend.blocks.get_blocks().items():
        block = block_cls()
        if block.disabled or not block_requires_graph_run(block):
            continue
        monkeypatch.setattr(block_cls, "execute", _record_run)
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
        "SearchMemoryBlock",
        "GetAllMemoriesBlock",
        "GetLatestMemoryBlock",
        "PersistInformationBlock",
        "RetrieveInformationBlock",
        "VideoClipBlock",
        "VideoConcatBlock",
        "VideoNarrationBlock",
    } <= set(outcomes)
    assert all(
        name in outcomes
        for block_cls in backend.blocks.get_blocks().values()
        if not (b := block_cls()).disabled and is_graph_only_block(b)
        for name in (b.name,)
    )
    charge_mock.assert_not_awaited()
    assert not ran


def test_execute_block_validates_input_before_charging(
    monkeypatch: pytest.MonkeyPatch,
):
    """Invalid input must be rejected with 400 before credits are charged."""

    class _StrictInputBlock(Block):
        class Input(BlockSchemaInput):
            required_text: str

        class Output(BlockSchemaOutput):
            out: str

        def __init__(self):
            super().__init__(
                id="00000000-0000-0000-0000-000000000099",
                description="Block requiring a string input",
                input_schema=_StrictInputBlock.Input,
                output_schema=_StrictInputBlock.Output,
            )

        async def run(self, input_data: Input, **_kwargs):
            yield "out", input_data.required_text

    block = _StrictInputBlock()
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)
    charge_mock = AsyncMock()
    monkeypatch.setattr(routes_mod, "charge_for_direct_block_execution", charge_mock)

    response = client.post(f"/blocks/{block.id}/execute", json={})

    assert response.status_code == 400, f"got {response.status_code}: {response.text}"
    assert "invalid input data" in response.json()["detail"].lower()
    charge_mock.assert_not_awaited()


def test_execute_block_context_carries_key_org_and_team(
    monkeypatch: pytest.MonkeyPatch, test_user_id: str
):
    """A team-restricted org key's block run carries that org and team, as
    execute_graph's runs do."""

    async def org_scoped_auth() -> APIAuthorizationInfo:
        return APIAuthorizationInfo(
            user_id=test_user_id,
            scopes=[APIKeyPermission.EXECUTE_BLOCK],
            type="api_key",
            created_at=datetime.now(timezone.utc),
            organization_id="org-a",
            team_id_restriction="team-a",
        )

    app.dependency_overrides[require_auth] = org_scoped_auth
    captured: dict = {}
    block = _stub_block(name="FreeBlock", capture=captured)
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)
    monkeypatch.setattr(
        "backend.executor.utils.block_usage_cost", lambda *_a, **_k: (0, {})
    )

    response = client.post(f"/blocks/{block.id}/execute", json={})

    assert response.status_code == 200, f"got {response.status_code}: {response.text}"
    ctx = captured["execution_context"]
    assert (ctx.organization_id, ctx.team_id) == ("org-a", "team-a")


def test_execute_block_context_carries_the_personal_organization(
    monkeypatch: pytest.MonkeyPatch, test_user_id: str
):
    """A credential naming no organization runs the block in its owner's
    personal one, as execute_graph's runs do, rather than in none."""
    monkeypatch.setattr(
        "backend.api.org_rollout.get_user_default_team",
        AsyncMock(return_value=("personal-org", "personal-team")),
    )

    async def personal_auth() -> APIAuthorizationInfo:
        return await middleware_mod._scope_api_key(
            APIAuthorizationInfo(
                user_id=test_user_id,
                scopes=[APIKeyPermission.EXECUTE_BLOCK],
                type="api_key",
                created_at=datetime.now(timezone.utc),
            )
        )

    app.dependency_overrides[require_auth] = personal_auth
    captured: dict = {}
    block = _stub_block(name="FreeBlock", capture=captured)
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)
    monkeypatch.setattr(
        "backend.executor.utils.block_usage_cost", lambda *_a, **_k: (0, {})
    )

    response = client.post(f"/blocks/{block.id}/execute", json={})

    assert response.status_code == 200, f"got {response.status_code}: {response.text}"
    ctx = captured["execution_context"]
    assert (ctx.organization_id, ctx.team_id) == ("personal-org", "personal-team")


def _serve_text_generator(monkeypatch: pytest.MonkeyPatch) -> tuple[list, AsyncMock]:
    """Serve the real AI Text Generator, whose run records its input instead of
    calling a model, and stub the charge."""
    ran: list = []
    block = AITextGeneratorBlock()

    async def _execute(input_data, **_kwargs):
        ran.append(input_data)
        yield "response", "ok"

    monkeypatch.setattr(block, "execute", _execute)
    monkeypatch.setattr("backend.blocks.get_block", lambda _: block)
    charge = AsyncMock()
    monkeypatch.setattr(routes_mod, "charge_for_direct_block_execution", charge)
    return ran, charge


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
def test_block_needing_credentials_is_refused_before_charging(
    monkeypatch: pytest.MonkeyPatch, data: dict
):
    """The route passes no credentials, so a block that needs one can't run:
    it is refused before the charge, not charged and then failed."""
    ran, charge = _serve_text_generator(monkeypatch)

    response = client.post(f"/blocks/{AITextGeneratorBlock().id}/execute", json=data)

    assert response.status_code == 400, f"got {response.status_code}: {response.text}"
    assert "needs credentials" in response.json()["detail"]
    charge.assert_not_awaited()
    assert ran == []


def test_block_with_a_credential_free_selection_charges_and_runs(
    monkeypatch: pytest.MonkeyPatch,
):
    """An Ollama model needs no credential, so the LLM block still runs."""
    ran, charge = _serve_text_generator(monkeypatch)

    response = client.post(
        f"/blocks/{AITextGeneratorBlock().id}/execute",
        json={"prompt": "hi", "model": LLMModel.OLLAMA_LLAMA3_3.value},
    )

    assert response.status_code == 200, f"got {response.status_code}: {response.text}"
    charge.assert_awaited_once()
    assert len(ran) == 1


def test_unknown_block_returns_404(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("backend.blocks.get_block", lambda _: None)
    response = client.post("/blocks/00000000-0000-0000-0000-deadbeef/execute", json={})
    assert response.status_code == 404


def test_execute_graph_paywall_error_propagates_not_400(
    monkeypatch: pytest.MonkeyPatch,
):
    """The route's broad ``except Exception`` must NOT swallow
    ``UserPaywalledError`` — otherwise the 402 handler registered on
    ``external_api`` never fires and a paywalled user gets a confusing
    400 instead of 402. Locks the explicit re-raise added for this gap.
    """
    monkeypatch.setattr(
        routes_mod,
        "add_graph_execution",
        AsyncMock(side_effect=UserPaywalledError("subscription required")),
    )
    monkeypatch.setattr(routes_mod.graph_db, "get_graph", AsyncMock())

    with pytest.raises(UserPaywalledError):
        client.post(
            "/graphs/00000000-0000-0000-0000-000000000001/execute/1",
            json={"node_input": {}},
        )


def test_execute_graph_other_errors_still_return_400(monkeypatch: pytest.MonkeyPatch):
    """Non-paywall exceptions retain the existing 400 behaviour — only
    ``UserPaywalledError`` is the surgical exception to the catch-all."""
    monkeypatch.setattr(
        routes_mod,
        "add_graph_execution",
        AsyncMock(side_effect=ValueError("graph missing")),
    )
    monkeypatch.setattr(routes_mod.graph_db, "get_graph", AsyncMock())

    response = client.post(
        "/graphs/00000000-0000-0000-0000-000000000001/execute/1",
        json={"node_input": {}},
    )
    assert response.status_code == 400
    assert "graph missing" in response.json()["detail"]


def test_execute_graph_uses_key_org_not_user_default(
    monkeypatch: pytest.MonkeyPatch, test_user_id: str
):
    """An org-scoped API key must attribute the execution to the KEY's org,
    not the user's default (personal) org. Regression: the route previously
    discarded ``auth.organization_id`` and always resolved via
    ``get_user_default_team`` → multi-org key runs/credits misattributed."""

    async def fake_require_auth() -> APIAuthorizationInfo:
        return APIAuthorizationInfo(
            user_id=test_user_id,
            scopes=list(APIKeyPermission),
            type="api_key",
            created_at=datetime.now(timezone.utc),
            organization_id="org-from-key",
        )

    app.dependency_overrides[require_auth] = fake_require_auth

    monkeypatch.setattr(routes_mod, "enforce_entitlement", AsyncMock())
    captured: dict = {}

    async def fake_add(**kwargs):
        captured.update(kwargs)
        return MagicMock(id="exec-1")

    monkeypatch.setattr(routes_mod, "add_graph_execution", fake_add)
    # If the key-org path is honored, the user-default resolver is never hit.
    default_team = AsyncMock(return_value=("personal-org", "personal-team"))
    monkeypatch.setattr(
        "backend.api.external.middleware.get_user_default_team", default_team
    )

    response = client.post(
        "/graphs/00000000-0000-0000-0000-000000000001/execute/1",
        json={"node_input": {}},
    )

    assert response.status_code == 200
    assert captured["organization_id"] == "org-from-key"
    assert captured["team_id"] is None
    default_team.assert_not_called()


def test_execute_graph_honors_key_team_restriction(
    monkeypatch: pytest.MonkeyPatch, test_user_id: str
):
    """A team-restricted API key must pin the execution to that team —
    previously ``teamIdRestriction`` was stored but never consumed."""

    async def fake_require_auth() -> APIAuthorizationInfo:
        return APIAuthorizationInfo(
            user_id=test_user_id,
            scopes=list(APIKeyPermission),
            type="api_key",
            created_at=datetime.now(timezone.utc),
            organization_id="org-from-key",
            team_id_restriction="team-from-key",
        )

    app.dependency_overrides[require_auth] = fake_require_auth

    monkeypatch.setattr(routes_mod, "enforce_entitlement", AsyncMock())
    captured: dict = {}

    async def fake_add(**kwargs):
        captured.update(kwargs)
        return MagicMock(id="exec-1")

    monkeypatch.setattr(routes_mod, "add_graph_execution", fake_add)

    response = client.post(
        "/graphs/00000000-0000-0000-0000-000000000001/execute/1",
        json={"node_input": {}},
    )

    assert response.status_code == 200
    assert captured["organization_id"] == "org-from-key"
    assert captured["team_id"] == "team-from-key"


def test_execute_graph_org_home_key_asks_for_no_team_grant(
    monkeypatch: pytest.MonkeyPatch, test_user_id: str
):
    async def fake_require_auth() -> APIAuthorizationInfo:
        return APIAuthorizationInfo(
            user_id=test_user_id,
            scopes=list(APIKeyPermission),
            type="api_key",
            created_at=datetime.now(timezone.utc),
            organization_id="org-from-key",
        )

    app.dependency_overrides[require_auth] = fake_require_auth
    monkeypatch.setattr(routes_mod, "enforce_entitlement", AsyncMock())
    exact_lookup = AsyncMock(return_value=None)
    resolve_grant = AsyncMock()
    add_execution = AsyncMock()
    monkeypatch.setattr(
        "backend.api.features.library.db.get_library_agent_by_graph_id",
        exact_lookup,
    )
    monkeypatch.setattr(routes_mod.graph_db, "get_graph", AsyncMock(return_value=None))
    monkeypatch.setattr(routes_mod, "resolve_graph_grant", resolve_grant)
    monkeypatch.setattr(routes_mod, "add_graph_execution", add_execution)

    response = client.post(
        "/graphs/00000000-0000-0000-0000-000000000001/execute/1",
        json={"node_input": {}},
    )

    assert response.status_code == 404
    exact_lookup.assert_awaited_once_with(
        user_id=test_user_id,
        graph_id="00000000-0000-0000-0000-000000000001",
        graph_version=1,
        organization_id="org-from-key",
        team_id_restriction=None,
        exact_scope=True,
    )
    resolve_grant.assert_not_awaited()
    add_execution.assert_not_awaited()


def test_execute_graph_team_key_accepts_exact_team_grant(
    monkeypatch: pytest.MonkeyPatch, test_user_id: str
):
    async def fake_require_auth() -> APIAuthorizationInfo:
        return APIAuthorizationInfo(
            user_id=test_user_id,
            scopes=list(APIKeyPermission),
            type="api_key",
            created_at=datetime.now(timezone.utc),
            organization_id="org-from-key",
            team_id_restriction="team-from-key",
        )

    app.dependency_overrides[require_auth] = fake_require_auth
    monkeypatch.setattr(routes_mod, "enforce_entitlement", AsyncMock())
    monkeypatch.setattr(
        "backend.api.features.library.db.get_library_agent_by_graph_id",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(routes_mod.graph_db, "get_graph", AsyncMock(return_value=None))
    grant = MagicMock(principalId="team-from-key")
    resolve_grant = AsyncMock(return_value=grant)
    add_execution = AsyncMock(return_value=MagicMock(id="exec-1"))
    monkeypatch.setattr(routes_mod, "resolve_graph_grant", resolve_grant)
    monkeypatch.setattr(routes_mod, "add_graph_execution", add_execution)

    response = client.post(
        "/graphs/00000000-0000-0000-0000-000000000001/execute/1",
        json={"node_input": {}},
    )

    assert response.status_code == 200
    resolve_grant.assert_awaited_once_with(
        test_user_id,
        "00000000-0000-0000-0000-000000000001",
        capability=routes_mod.GrantCapability.EXECUTE,
        graph_version=1,
        organization_id="org-from-key",
        team_id_restriction="team-from-key",
    )
    assert add_execution.await_args.kwargs["organization_id"] == "org-from-key"
    assert add_execution.await_args.kwargs["team_id"] == "team-from-key"


def test_run_agent_tool_honors_key_team_restriction(
    mocker: pytest_mock.MockerFixture, test_user_id: str
):
    async def fake_require_auth() -> APIAuthorizationInfo:
        return APIAuthorizationInfo(
            user_id=test_user_id,
            scopes=list(APIKeyPermission),
            type="api_key",
            created_at=datetime.now(timezone.utc),
            organization_id="org-from-key",
            team_id_restriction="team-from-key",
        )

    app.dependency_overrides[require_auth] = fake_require_auth
    captured: dict = {}

    async def fake_execute(**kwargs):
        captured.update(kwargs)
        return StreamToolOutputAvailable(
            toolCallId=kwargs["tool_call_id"],
            toolName="run_agent",
            output={"ok": True},
        )

    # Patched with mocker, not monkeypatch: undoing monkeypatch on the shared
    # instance leaves the original method on it, which shadows later class
    # patches (see ``../conftest.py``).
    mocker.patch.object(tools_mod.run_agent_tool, "execute", fake_execute)

    response = client.post(
        "/tools/run-agent",
        json={"username_agent_slug": "test/agent"},
    )

    assert response.status_code == 200
    assert captured["session"].organization_id == "org-from-key"
    assert captured["session"].team_id == "team-from-key"


def test_external_scheduled_run_checks_execute_and_create_access(
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
):
    """Scheduling a run creates as well as runs, so the call checks both, in
    the key's organization and team, before the tool acts."""

    async def fake_require_auth() -> APIAuthorizationInfo:
        return APIAuthorizationInfo(
            user_id=test_user_id,
            scopes=list(APIKeyPermission),
            type="api_key",
            created_at=datetime.now(timezone.utc),
            organization_id="org-from-key",
            team_id_restriction="team-from-key",
        )

    app.dependency_overrides[require_auth] = fake_require_auth
    checked: list[tuple[str, str | None, str | None, str]] = []

    async def has_access(user_id, organization_id, team_id, access):
        checked.append((user_id, organization_id, team_id, access))
        return True

    scope_db = MagicMock(has_live_resource_access=AsyncMock(side_effect=has_access))

    async def fake_execute(user_id, session, **_kwargs):
        assert user_id == test_user_id
        assert {access for *_, access in checked} == {"create", "execute"}
        assert {check[:3] for check in checked} == {
            (test_user_id, "org-from-key", "team-from-key")
        }
        return ExecutionStartedResponse(
            message="Scheduled",
            session_id=session.session_id,
            execution_id="schedule-1",
            graph_id="graph-1",
            graph_name="Agent",
            status="SCHEDULED",
        )

    monkeypatch.setattr("backend.copilot.tools.base.credit_db", lambda: scope_db)
    mocker.patch.object(tools_mod.run_agent_tool, "_execute", fake_execute)

    response = client.post(
        "/tools/run-agent",
        json={
            "username_agent_slug": "test/agent",
            "schedule_name": "Daily",
            "cron": "0 9 * * *",
        },
    )

    assert response.status_code == 200
    assert response.json()["execution_id"] == "schedule-1"


@pytest.mark.asyncio
async def test_execution_results_scope_lookup_to_key_org_and_team(
    monkeypatch: pytest.MonkeyPatch, test_user_id: str
):
    lookup = AsyncMock(return_value=None)
    monkeypatch.setattr(routes_mod.execution_db, "get_graph_execution", lookup)
    auth = APIAuthorizationInfo(
        user_id=test_user_id,
        scopes=list(APIKeyPermission),
        type="api_key",
        created_at=datetime.now(timezone.utc),
        organization_id="org-from-key",
        team_id_restriction="team-from-key",
    )

    with pytest.raises(fastapi.HTTPException) as exc:
        await routes_mod.get_graph_execution_results(
            "graph-other-org",
            "execution-other-org",
            auth,
        )

    assert exc.value.status_code == 404
    lookup.assert_awaited_once_with(
        user_id=test_user_id,
        execution_id="execution-other-org",
        include_node_executions=True,
        organization_id="org-from-key",
        team_id_restriction="team-from-key",
    )


@pytest.mark.asyncio
async def test_execution_results_reject_mismatched_path_graph(
    monkeypatch: pytest.MonkeyPatch, test_user_id: str
):
    execution = MagicMock(graph_id="graph-real", graph_version=1)
    monkeypatch.setattr(
        routes_mod.execution_db,
        "get_graph_execution",
        AsyncMock(return_value=execution),
    )
    graph_lookup = AsyncMock()
    monkeypatch.setattr(routes_mod.graph_db, "get_graph", graph_lookup)
    auth = APIAuthorizationInfo(
        user_id=test_user_id,
        scopes=list(APIKeyPermission),
        type="api_key",
        created_at=datetime.now(timezone.utc),
        organization_id="org-from-key",
    )

    with pytest.raises(fastapi.HTTPException) as exc:
        await routes_mod.get_graph_execution_results(
            "graph-wrong",
            "execution-1",
            auth,
        )

    assert exc.value.status_code == 404
    graph_lookup.assert_not_called()


def test_execute_graph_block_paywall_propagates(monkeypatch: pytest.MonkeyPatch):
    """``execute_graph_block`` must let ``UserPaywalledError`` propagate
    out so the external app's 402 handler fires. There's no surrounding
    catch-all on this route, so we just lock the propagation."""
    monkeypatch.setattr(
        routes_mod,
        "enforce_entitlement",
        AsyncMock(side_effect=UserPaywalledError("subscription required")),
    )

    with pytest.raises(UserPaywalledError):
        client.post(
            "/blocks/00000000-0000-0000-0000-000000000001/execute",
            json={},
        )


def test_an_ended_plans_refusal_names_nobody_on_the_v1_api(
    mocker: pytest_mock.MockerFixture,
):
    """As on v2: the External API tells an active member to ask "its owner",
    and doesn't read the owner's name."""
    mocker.patch.object(
        entitlement, "paywall_reason", AsyncMock(return_value="org_plan_ended")
    )
    members = MagicMock(
        query_renewal_role=AsyncMock(return_value="member"),
        query_owner_display_name=AsyncMock(return_value="Dana"),
    )
    mocker.patch.object(entitlement, "org_plan_db", return_value=members)

    with pytest.raises(UserPaywalledError) as refused:
        client.post("/blocks/00000000-0000-0000-0000-000000000001/execute", json={})

    assert str(refused.value).endswith("Ask its owner to renew it.")
    members.query_owner_display_name.assert_not_awaited()


@pytest.mark.parametrize(
    "provider, scope",
    [
        ("smtp", None),
        ("smtp", ""),
        ("smtp", "smtp.example.com"),
        ("smtp", "smtp://*.example.com"),
        ("smtp", "postgresql://smtp.example.com"),
        ("database", None),
        ("database", "db.example.com:5432"),
        ("database", "smtp://db.example.com"),
    ],
)
def test_create_login_without_a_valid_scope_is_rejected(
    monkeypatch: pytest.MonkeyPatch, provider: str, scope: str | None
):
    create = AsyncMock()
    monkeypatch.setattr(integrations_mod.creds_manager, "create", create)
    body = {"type": "user_password", "username": "u", "password": "p", "title": "t"}
    if scope is not None:
        body["scope"] = scope

    response = client.post(f"/integrations/{provider}/credentials", json=body)

    assert response.status_code == 400
    create.assert_not_awaited()


@pytest.mark.parametrize(
    "provider, scope",
    [
        ("smtp", "smtp://smtp.example.com:587"),
        ("database", "postgresql://db.example.com:5432"),
        ("database", "mysql://db.example.com"),
    ],
)
def test_create_login_with_a_scope_stores_it(
    monkeypatch: pytest.MonkeyPatch, provider: str, scope: str
):
    create = AsyncMock()
    monkeypatch.setattr(integrations_mod.creds_manager, "create", create)

    response = client.post(
        f"/integrations/{provider}/credentials",
        json={
            "type": "user_password",
            "username": "u",
            "password": "p",
            "title": "t",
            "scope": scope,
        },
    )

    assert response.status_code == 201
    stored = create.await_args.args[1]
    assert stored.provider == provider
    assert stored.scope == scope
