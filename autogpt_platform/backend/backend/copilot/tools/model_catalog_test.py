"""Exercise discovery through settlement via the native model tools."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from prometheus_client import REGISTRY

from backend.blocks.fal._auth import TEST_CREDENTIALS
from backend.copilot.capabilities.dispatch import resolve_tool_dispatch
from backend.copilot.capabilities.index import CapabilityIndex
from backend.copilot.capabilities.registry import build_entries
from backend.copilot.context import set_execution_context
from backend.copilot.gate.policy import Effect
from backend.copilot.model_catalog import media, settlement
from backend.copilot.permissions import (
    UNGRANTED_ROUTINE_DENIED_TOOLS,
    CopilotPermissions,
    routine_disabled_tools,
)
from backend.copilot.tools import TOOL_GROUPS, TOOL_REGISTRY, execute_tool
from backend.integrations.credentials_store import (
    replicate_credentials,
)

from ._model_catalog_fixtures import INPUT_SCHEMA, INPUTS, MODEL, OUTPUT_SCHEMA, PREPARE
from ._model_catalog_fixtures import catalog_service as catalog_service
from ._test_data import make_session

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture
def chat_call(service, monkeypatch):
    monkeypatch.setattr(
        "backend.copilot.tools.track_tool_called", lambda **kwargs: None
    )
    monkeypatch.setattr("backend.copilot.gate.gate_mode", AsyncMock(return_value="off"))
    monkeypatch.setattr(
        "backend.copilot.gate.reads.screen_mode", AsyncMock(return_value="off")
    )

    async def call(**args):
        result = await execute_tool(
            "run_capability",
            {"id": f"tool:{service.tool.name}", "input": args},
            "user",
            service.session,
            "native-tool-call",
            disabled_groups=[],
            disabled_tools=[],
        )
        assert result.toolName == service.tool.name
        output = json.loads(result.output)
        return output["result"] if output["type"] == "model_result" else output

    yield call
    set_execution_context(None, None)


@pytest.mark.parametrize("expert_id", [None, "video-expert"])
async def test_chat_discovers_quotes_runs_and_recovers_video(
    service, chat_call, expert_id
):
    service.session.expert_id = expert_id
    set_execution_context("user", service.session)
    assert (await chat_call(action="search", query="video"))["models"][0][
        "model"
    ] == MODEL
    description = await chat_call(action="describe", model_id=MODEL)
    assert (
        description["inputs"] == INPUT_SCHEMA
        and description["outputs"] == OUTPUT_SCHEMA
    )
    quote = await chat_call(**PREPARE)
    assert quote["credits"] == 21 and service.wallet.paid == 0
    token = quote["request_id"]
    assert (await chat_call(action="run", request_id=token))["status"] == "pending"
    assert (await chat_call(action="status", request_id=token))["status"] == "pending"
    assert (await chat_call(action="run", request_id=token))["type"] == "error"
    assert service.submissions == [INPUTS] and service.wallet.debits == [21]
    service.state = "COMPLETED"
    result = await chat_call(action="status", request_id=token)
    assert result["files"] == ["workspace://movie.mp4"]
    assert result["data"] == {"video": {"url": "workspace://movie.mp4"}, "seed": 123}
    assert await chat_call(action="status", request_id=token) == result
    service.stored.assert_awaited_once()
    assert service.wallet.debits == [21, -6] and result["credits_charged"] == 15


@pytest.mark.parametrize("provider", ["fal", "replicate"])
async def test_workflow_cannot_run_models_even_with_an_expert(
    service, chat_call, provider
):
    from backend.blocks.autopilot import _workflow_permissions

    service.provider = provider
    service.session.metadata.origin = "automation"
    service.session.metadata.text_only_result = True
    set_execution_context("user", service.session, permissions=CopilotPermissions())
    result = await chat_call(action="run", request_id="0" * 32)
    assert "connected expert routine" in result["message"]
    assert not service.submissions and not service.wallet.debits
    for policy in (
        None,
        CopilotPermissions(tools=[service.tool.name], tools_exclude=False),
    ):
        permissions = _workflow_permissions(policy)
        assert not permissions.effective_allowed_tools(
            frozenset({"fal_models", "replicate_models"})
        )


async def test_granted_routine_can_run_models(service, chat_call):
    service.session.metadata.origin = "automation"
    permissions = CopilotPermissions(tools=list(routine_disabled_tools(granted=True)))
    set_execution_context("user", service.session, permissions=permissions)
    token = (await chat_call(**PREPARE))["request_id"]
    assert (await chat_call(action="run", request_id=token))["status"] == "pending"
    assert service.wallet.debits == [21]


async def test_prepare_binds_nested_references_and_reports_missing_files(
    service, chat_call, monkeypatch
):
    resolve = AsyncMock(return_value=INPUTS["prompt"])
    monkeypatch.setattr("backend.copilot.sdk.file_ref.resolve_file_ref", resolve)
    monkeypatch.setattr(
        "backend.copilot.sdk.file_ref._infer_format_from_workspace",
        AsyncMock(return_value=None),
    )
    args = {
        **PREPARE,
        "inputs": {**INPUTS, "prompt": "@@agptfile:workspace://prompt.txt"},
    }
    assert (await chat_call(**args))["status"] == "prepared"
    resolve.assert_awaited_once()
    resolve.side_effect = ValueError("missing")
    assert "could not be read" in (await chat_call(**args))["message"]
    service.credential = TEST_CREDENTIALS
    args["inputs"]["prompt"] = "Literal @@agptfile: marker"
    assert (await chat_call(**args))["status"] == "prepared"


async def test_ungranted_routine_cannot_dispatch_a_paid_run(service, chat_call):
    token = (await chat_call(**PREPARE))["request_id"]
    permissions = CopilotPermissions(tools=list(UNGRANTED_ROUTINE_DENIED_TOOLS))
    set_execution_context("user", service.session, permissions=permissions)
    result = await chat_call(action="run", request_id=token)
    assert result["error"] == "tool_disabled"
    assert not service.submissions and not service.wallet.debits


async def test_expert_spend_approval_precedes_wallet_debit(
    service, chat_call, monkeypatch
):
    token = (await chat_call(**PREPARE))["request_id"]
    service.approval.return_value = SimpleNamespace(headline="Spending limit reached")
    review = AsyncMock(return_value="review-id")
    monkeypatch.setattr(
        "backend.copilot.tools.helpers.spend_approval_db",
        lambda: SimpleNamespace(
            spend_approval_required=service.approval, open_chat_spend_review=review
        ),
    )
    result = await chat_call(action="run", request_id=token)
    assert result["type"] == "review_required" and result["review_id"] == "review-id"
    assert not service.wallet.debits and not service.submissions


async def test_dry_run_and_denied_provider_cannot_send_inputs(service, chat_call):
    service.session.metadata.dry_run = True
    assert (await chat_call(**PREPARE))["type"] == "error"
    service.session.metadata.dry_run = False
    set_execution_context(
        "user", service.session, permissions=CopilotPermissions(providers=["fal"])
    )
    assert (await chat_call(**PREPARE))["type"] == "error"
    assert not service.wallet.debits and not service.submissions


async def test_invalid_requests_never_reach_generation(service):
    for bad in [{"duration": 2}, {"typo": True}, {"settings": {"audio": 3}}]:
        assert "error" in await service.run(**{**PREPARE, "inputs": {**INPUTS, **bad}})
    assert "error" in await service.run(action="run", request_id="500." + "a" * 32)
    service.confidence = "estimated"
    assert "error" in await service.run(**PREPARE)
    assert not service.submissions and not service.wallet.debits


async def test_insufficient_balance_or_changed_price(service):
    token = (await service.run(**PREPARE))["request_id"]
    service.wallet.balance = 20
    assert (
        "Insufficient" in (await service.run(action="run", request_id=token))["error"]
    )
    service.wallet.balance = 100
    service.price = "0.50"
    assert "error" in await service.run(action="run", request_id=token)
    assert not service.submissions and service.wallet.paid == 0


async def test_failure_returns_credits_once(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "FAILED"
    service.billed = "0"
    for _ in range(2):
        assert (await service.run(action="status", request_id=token))[
            "credits_charged"
        ] == 0
    assert service.wallet.debits == [21, -21]


async def test_missing_connection_offers_setup_without_dispatch(
    service, chat_call, monkeypatch
):
    service.session.expert_id = None
    monkeypatch.setattr(
        "backend.copilot.tools.model_catalog.match_credentials_to_requirements",
        AsyncMock(return_value=({}, [])),
    )
    result = await chat_call(action="search", query="video")
    assert result["type"] == "setup_requirements"
    assert result["setup_info"]["user_readiness"]["missing_credentials"]["credentials"]
    assert not service.wallet.debits and not service.submissions


async def test_personal_key_cannot_reuse_a_platform_quote(service):
    token = (await service.run(**PREPARE))["request_id"]
    service.credential = TEST_CREDENTIALS
    assert "error" in await service.run(action="run", request_id=token)
    service.confidence = "unknown"
    quote = await service.run(**PREPARE)
    assert quote["credits"] == 0
    run = {"action": "run", "request_id": quote["request_id"]}
    subject = await service.tool.gate_subject("user", service.session, run)
    assert subject.effect == Effect.EXTERNAL and "bill" in subject.reason
    await service.run(**run)
    assert service.submissions == [INPUTS] and not service.wallet.debits


async def test_personal_fal_prepare_cannot_switch_to_external_pricing(
    service, monkeypatch
):
    platform = service.credential
    service.credential = TEST_CREDENTIALS
    bound = await service.tool.bind_args("user", service.session, PREPARE)
    subject = await service.tool.gate_subject("user", service.session, bound)
    assert subject.effect == Effect.WORKSPACE
    assert (await service.run(**bound))["payment"] == "personal key"
    service.credential = platform
    respond = Mock()
    monkeypatch.setattr(service, "respond", respond)
    assert "connection changed" in (await service.run(**bound))["error"]
    respond.assert_not_called()


@pytest.mark.parametrize("status", [401, 403])
async def test_search_access_errors_point_to_connection(service, monkeypatch, status):
    monkeypatch.setattr(service, "respond", lambda request: httpx.Response(status))
    error = (await service.run(action="search", query="video"))["error"]
    assert "connection" in error and str(status) in error and "resubmit" not in error


@pytest.mark.parametrize("provider", ["fal", "replicate"])
async def test_failed_prediction_returns_a_short_redacted_reason(
    service, monkeypatch, provider
):
    if provider == "replicate":
        service.provider = provider
        service.credential = replicate_credentials
        args = {
            "action": "prepare",
            "model_id": "test/images",
            "inputs": {"num_outputs": 3},
        }
    else:
        args = PREPARE
    token = (await service.run(**args))["request_id"]
    await service.run(action="run", request_id=token)
    respond = service.respond

    def failed(request):
        if request.url.path.endswith(("/status", "/predictions/xyz")):
            message = "Invalid\nresolution for sample@example.org " + "x " * 200
            return (
                {"status": "FAILED", "error": {"message": message}}
                if provider == "fal"
                else {"status": "failed", "error": message}
            )
        return respond(request)

    monkeypatch.setattr(service, "respond", failed)
    await service.reconcile()
    result = await service.run(action="status", request_id=token)
    assert result["status"] == "failed"
    reason = result["failure_reason"]
    assert (
        reason.startswith("Invalid resolution") and "sample@example.org" not in reason
    )
    assert len(reason) <= 200


async def test_replicate_prices_output_count_and_rejects_unknown_units(
    service, chat_call
):
    service.provider = "replicate"
    service.credential = replicate_credentials
    model = (await chat_call(action="search", query="images"))["models"][0]["model"]
    args = {"action": "prepare", "model_id": model, "inputs": {"num_outputs": 3}}
    service.metric = "gpu_seconds"
    description = await chat_call(action="describe", model_id=model)
    assert "personal Replicate key" in description["pricing_notice"]
    assert (await chat_call(**args))["type"] == "error"
    service.metric = "image_output_count"
    quote = await chat_call(**args)
    assert quote["credits"] == 2
    await chat_call(action="run", request_id=quote["request_id"])
    result = await chat_call(action="status", request_id=quote["request_id"])
    assert len(result["files"]) == 3
    assert service.wallet.debits == [2]
    assert len(service.submissions) == 1
    assert service.submissions[0]["version"] == "version"
    assert service.submissions[0]["input"] == {"num_outputs": 3}
    assert service.submissions[0]["webhook_events_filter"] == ["completed"]


async def test_background_refund_survives_interrupted_chat(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    await service.reconcile()
    assert service.wallet.paid == 21
    service.state = "FAILED"
    service.billed = "0"
    await service.reconcile()
    await service.reconcile()
    assert service.wallet.debits == [21, -21]
    assert (await service.run(action="status", request_id=token))[
        "credits_charged"
    ] == 0
    assert service.wallet.paid == 0


async def test_background_charge_does_not_consume_the_result(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    await service.reconcile()
    assert service.wallet.debits == [21, -6]
    service.stored.assert_awaited_once()
    result = await service.run(action="status", request_id=token)
    assert result["credits_charged"] == 15 and result["files"] == [
        "workspace://movie.mp4"
    ]
    assert service.wallet.paid == 15


async def test_expert_search_finds_both_catalogs_outside_the_builder():
    index = CapabilityIndex(build_entries(TOOL_REGISTRY, TOOL_GROUPS))
    denied = CopilotPermissions(tools=list(UNGRANTED_ROUTINE_DENIED_TOOLS))
    for provider in ("fal", "replicate"):
        name = f"{provider}_models"
        query = f"{provider} model catalog"
        assert name in index.search(query, context="direct").names
        assert name not in index.search(query, context="graph").names
        assert name not in index.search(query, permissions=denied).names
        args = {"id": f"tool:{name}", "input": {"action": "search", "query": "video"}}
        dispatch = resolve_tool_dispatch("run_capability", args)
        assert dispatch and dispatch.tool is TOOL_REGISTRY[name]
        assert dispatch.args == args["input"]
        assert (
            resolve_tool_dispatch("run_capability", dict(args, validate_only=True))
            is None
        )


async def test_simultaneous_run_calls_only_debit_once(service, monkeypatch):
    token = (await service.run(**PREPARE))["request_id"]
    spend = service.wallet.spend_credits
    started = asyncio.Event()
    resume = asyncio.Event()

    async def hold(**kwargs):
        started.set()
        await resume.wait()
        return await spend(**kwargs)

    monkeypatch.setattr(service.wallet, "spend_credits", hold)
    async with asyncio.timeout(10), asyncio.TaskGroup() as group:
        task = group.create_task(service.run(action="run", request_id=token))
        try:
            await started.wait()
            assert "error" in await service.run(action="run", request_id=token)
        finally:
            resume.set()
        await task
    assert service.wallet.debits == [21]
    assert len(service.submissions) == 1


async def test_quote_expired_while_awaiting_approval_can_be_prepared_again(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.store.flushdb()
    result = await service.run(action="run", request_id=token)
    assert "prepare again" in result["error"]
    assert not service.submissions and not service.wallet.debits
    assert (await service.run(**PREPARE))["request_id"] != token


async def test_request_cannot_be_replayed_from_another_expert_or_chat(service):
    token = (await service.run(**PREPARE))["request_id"]
    service.approval.assert_not_awaited()
    for session in (
        service.session.model_copy(update={"expert_id": "other-expert"}),
        make_session(user_id="user", expert_id="video-expert"),
    ):
        service.session = session
        result = await service.run(action="run", request_id=token)
        assert "Unknown or expired request in this chat" in result["error"]
    assert not service.submissions and not service.wallet.debits


async def test_late_fal_bill_only_returns_the_difference(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    service.billed = None
    first = await service.run(action="status", request_id=token)
    assert first["credits_reserved"] == 21 and service.wallet.paid == 21
    service.billed = "0.06"
    await service.reconcile()
    last = await service.run(action="status", request_id=token)
    assert last["credits_charged"] == 9 and service.wallet.debits == [21, -12]
    service.stored.assert_awaited_once()


async def test_fal_cannot_spend_more_than_the_quote(service, caplog):
    metric = "model_catalog_fal_quote_overages_total"
    before = REGISTRY.get_sample_value(metric) or 0
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    service.billed = "0.15"
    assert (await service.run(action="status", request_id=token))[
        "credits_charged"
    ] == 21
    assert service.wallet.debits == [21]
    await service.run(action="status", request_id=token)
    assert REGISTRY.get_sample_value(metric) == before + 1
    assert f"model={MODEL} quote_usd=0.14 billed_usd=0.15" in caplog.text


async def test_lost_submission_response_is_never_retried(service, monkeypatch):
    token = (await service.run(**PREPARE))["request_id"]
    respond = service.respond

    def lost(request):
        result = respond(request)
        if request.url.path == "/" + MODEL:
            raise TimeoutError("Lost response")
        return result

    monkeypatch.setattr(service, "respond", lost)
    assert "error" in await service.run(action="run", request_id=token)
    assert "error" in await service.run(action="run", request_id=token)
    result = await service.run(action="status", request_id=token)
    assert result["status"] == "unconfirmed"
    assert result["credits_reserved"] == 21
    await service.reconcile()
    assert REGISTRY.get_sample_value("model_catalog_stale_dispatches") == 0
    monkeypatch.setattr(settlement, "STALE_DISPATCH_SECONDS", 0)
    monkeypatch.setattr(settlement, "REFUND_RECHECK_SECONDS", 0)
    lookup = AsyncMock(return_value=False)
    monkeypatch.setattr(service.wallet, "model_refund_committed", lookup, raising=False)
    await service.reconcile()
    lookup.assert_awaited_once()
    assert (await service.run(action="status", request_id=token))[
        "credits_reserved"
    ] == 21
    assert REGISTRY.get_sample_value("model_catalog_stale_dispatches") == 1
    assert service.wallet.paid == 21 and len(service.submissions) == 1


async def test_oversized_combined_files_are_rejected_before_pricing(
    service, monkeypatch
):
    monkeypatch.setattr(media, "MAX_FILE_SIZE_BYTES", 80)
    monkeypatch.setitem(INPUT_SCHEMA["properties"], "images", {"type": "array"})
    service.stored.return_value = "data:image/png;base64," + "YQ==" * 10
    result = await service.run(
        **{
            **PREPARE,
            "inputs": {**INPUTS, "images": ["workspace://a", "workspace://b"]},
        }
    )
    assert "combined model inputs" in result["error"]
    assert not service.submissions and not service.wallet.debits


async def test_a_changed_workspace_file_invalidates_the_request(service, monkeypatch):
    service.credential = TEST_CREDENTIALS
    monkeypatch.setitem(INPUT_SCHEMA["properties"], "image_url", {"type": "string"})
    service.stored.side_effect = [
        "data:image/png;base64,YQ==",
        "data:image/png;base64,Yg==",
    ]
    quote = await service.run(
        action="prepare",
        model_id=MODEL,
        inputs={**INPUTS, "image_url": "workspace://portrait.png"},
    )
    assert "error" in await service.run(action="run", request_id=quote["request_id"])
    assert not service.submissions


async def test_model_refund_retries_use_the_same_wallet_transaction(monkeypatch):
    from prisma.errors import UniqueViolationError

    from backend.data.credit import UsageTransactionMetadata, UserCredit

    wallet = UserCredit()
    metadata = UsageTransactionMetadata(
        reason="renamed label",
        reservation_action="refund",
        chat_session_id="chat",
        node_exec_id="accepted",
    )
    transactions = AsyncMock(
        side_effect=[
            (100, "tx"),
            UniqueViolationError({"error": "duplicate", "user_facing_error": {}}),
        ]
    )
    monkeypatch.setattr(wallet, "_add_transaction", transactions)
    monkeypatch.setattr(wallet, "_auto_top_up_after_spend", AsyncMock())
    monkeypatch.setattr(wallet, "_get_credits", AsyncMock(return_value=(100, None)))
    for _ in range(2):
        assert await wallet.spend_credits("user", -21, metadata) == 100
    first, second = transactions.await_args_list
    assert first.kwargs["transaction_key"]
    assert first.kwargs["transaction_key"] == second.kwargs["transaction_key"]


async def test_schema_property_names_and_composed_media_containers(
    service, monkeypatch
):
    service.credential = TEST_CREDENTIALS
    container = {
        "anyOf": [
            {"type": "array", "items": {"type": "string", "format": "uri"}},
            {"type": "null"},
        ]
    }
    props = INPUT_SCHEMA["properties"]
    monkeypatch.setitem(props, "references", container)
    monkeypatch.setitem(props, "examples", {"type": "string", "example": "annotation"})
    monkeypatch.setitem(
        INPUT_SCHEMA, "required", [*INPUT_SCHEMA["required"], "examples"]
    )
    monkeypatch.setitem(
        OUTPUT_SCHEMA,
        "allOf",
        [{"type": "object", "properties": {"attachments": container}}],
    )
    assert "error" in await service.run(**PREPARE)
    inputs = {**INPUTS, "examples": "real input", "references": ["workspace://source"]}
    service.stored.side_effect = [
        "https://example.org/in",
        "https://example.org/in",
        "workspace://result",
    ]
    token = (await service.run(**{**PREPARE, "inputs": inputs}))["request_id"]
    await service.run(action="run", request_id=token)
    assert service.submissions == [{**inputs, "references": ["https://example.org/in"]}]
    service.state = "COMPLETED"
    respond = service.respond

    def external(request):
        if request.url.path.endswith("/requests/abc"):
            return {"attachments": ["https://example.org/out"]}
        return respond(request)

    monkeypatch.setattr(service, "respond", external)
    result = await service.run(action="status", request_id=token)
    assert result["data"] == {"attachments": ["workspace://result"]}
