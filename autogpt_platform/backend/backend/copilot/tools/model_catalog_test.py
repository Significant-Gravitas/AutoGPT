"""Exercise discovery through settlement via the same block runner as an expert."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from cryptography.fernet import Fernet

from backend.blocks import get_block
from backend.blocks.fal._auth import TEST_CREDENTIALS
from backend.blocks.model_catalog import jobs, media
from backend.blocks.model_catalog.blocks import (
    FalModelCatalogBlock,
    ReplicateModelCatalogBlock,
)
from backend.copilot import model_billing
from backend.copilot.capabilities.index import CapabilityIndex
from backend.copilot.capabilities.registry import build_entries
from backend.copilot.capabilities.sources.blocks import _block_entry
from backend.copilot.tools import TOOL_GROUPS, TOOL_REGISTRY
from backend.integrations.credentials_store import (
    fal_credentials,
    replicate_credentials,
)
from backend.util import encryption

from . import helpers
from ._test_data import make_session
from .block_run_billing_test import _meta, _Wallet
from .models import BlockOutputResponse, ErrorResponse
from .run_block import RunBlockTool

pytestmark = pytest.mark.asyncio(loop_scope="session")
MODEL = "fal-ai/video/v1"
INPUTS = {"prompt": "a whale", "duration": 4, "settings": {"audio": True}}
INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string"},
        "duration": {"type": "integer", "enum": [4, 8]},
        "settings": {"type": "object", "properties": {"audio": {"type": "boolean"}}},
    },
    "required": ["prompt", "duration"],
}
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "video": {
            "type": "object",
            "properties": {"url": {"type": "string", "format": "uri"}},
        }
    },
}
PREPARE = {"action": "prepare", "model_id": MODEL, "inputs": INPUTS}


class Store(dict):
    def lock(self, key, **kwargs):
        async def acquire():
            return await self.set(key, 1, ex=300, nx=True)

        return AsyncMock(
            acquire=acquire, release=AsyncMock(side_effect=lambda: self.pop(key, None))
        )

    async def zadd(self, name, mapping):
        self.setdefault(name, {}).update(mapping)

    async def zrem(self, name, key):
        self[name].pop(key, None)

    async def zrangebyscore(self, name, low, high, **kwargs):
        return list(self.setdefault(name, {}))

    async def get(self, key):
        return super().get(key)

    async def set(self, key, value, ex, nx=False):
        if nx and key in self:
            return False
        self[key] = value
        return True

    async def delete(self, key):
        self.pop(key, None)


def _content(name):
    return {
        "content": {
            "application/json": {"schema": {"$ref": "#/components/schemas/" + name}}
        }
    }


class Service:
    def __init__(self):
        self.wallet = _Wallet(1000)
        self.session = make_session(user_id="user", expert_id="video-expert")
        self.submissions = []
        self.price = "0.14"
        self.billed = "0.10"
        self.confidence = "exact"
        self.state = "IN_QUEUE"
        self.stored = AsyncMock(return_value="workspace://movie.mp4")
        self.store = Store()
        self.credential = fal_credentials
        self.block = FalModelCatalogBlock
        self.metric = "image_output_count"

    async def run(self, **data):
        response = await RunBlockTool()._execute(
            user_id="user",
            session=self.session,
            block_id=self.block().id,
            input_data=data,
        )
        if isinstance(response, ErrorResponse):
            return {"error": response.message}
        assert isinstance(response, BlockOutputResponse)
        return response.outputs["result"][0]

    def respond(self, request: httpx.Request):
        path = request.url.path
        if path == "/v1/models":
            document = {
                "paths": {
                    "/"
                    + MODEL: {
                        "post": {
                            "requestBody": _content("Input"),
                            "responses": {"200": _content("QueueStatus")},
                        }
                    },
                    "/"
                    + MODEL
                    + "/requests/{request_id}": {
                        "get": {"responses": {"200": _content("Output")}}
                    },
                },
                "components": {
                    "schemas": {"Input": INPUT_SCHEMA, "Output": OUTPUT_SCHEMA}
                },
            }
            return {
                "models": [
                    {
                        "endpoint_id": MODEL,
                        "metadata": {"status": "active"},
                        "openapi": document,
                    }
                ]
            }
        if path == "/v1/models/pricing/estimate":
            assert request.url.params["expand"] == "account_pricing"
            assert json.loads(request.content)["items"] == [
                {"endpoint_id": MODEL, "input": INPUTS}
            ]
            return {
                "pricing": "account",
                "currency": "USD",
                "confidence": self.confidence,
                "status": "complete",
                "items": [{"endpoint_id": MODEL, "status": "complete"}],
                "cost_total": self.price,
            }
        if path == "/" + MODEL:
            self.submissions.append(json.loads(request.content))
            return {"request_id": "abc"}
        if path == "/fal-ai/video/requests/abc/status":
            return {"status": self.state}
        if path == "/fal-ai/video/requests/abc":
            return {"video": {"url": "https://cdn.fal.media/movie.mp4"}, "seed": 123}
        if path == "/v1/models/billing-events":
            return {
                "billing_events": (
                    [
                        {
                            "request_id": "abc",
                            "endpoint_id": MODEL,
                            "cost_total": self.billed,
                        }
                    ]
                    if self.state == "COMPLETED" and self.billed is not None
                    else []
                )
            }
        model = {
            "owner": "test",
            "name": "images",
            "visibility": "public",
            "latest_version": {
                "id": "version",
                "openapi_schema": {
                    "components": {
                        "schemas": {
                            "Input": {
                                "properties": {"num_outputs": {"type": "integer"}}
                            },
                            "Output": {
                                "type": "array",
                                "items": {"type": "string", "format": "uri"},
                            },
                        }
                    }
                },
            },
        }
        if path == "/v1/search":
            return {"models": [{"model": model, "metadata": {}}]}
        if path == "/v1/models/test/images":
            return model
        if path == "/test/images":
            assert "authorization" not in request.headers
            props = {
                "modelName": "test/images",
                "billingConfig": {
                    "current_tiers": [
                        {
                            "criteria": [],
                            "prices": [
                                {
                                    "price": "$3",
                                    "type": "per-unit",
                                    "title": "per thousand output images",
                                    "metric": self.metric,
                                }
                            ],
                        }
                    ]
                },
            }
            return httpx.Response(
                200,
                text='<script type="application/json">'
                + json.dumps(props)
                + "</script>",
            )
        if path == "/v1/models/test/images/predictions":
            self.submissions.append(json.loads(request.content))
            return {"id": "xyz"}
        if path == "/v1/predictions/xyz":
            return {
                "status": "succeeded",
                "output": [
                    "https://replicate.delivery/1",
                    "https://replicate.delivery/2",
                    "https://replicate.delivery/3",
                ],
            }
        raise AssertionError(request.url)


@pytest.fixture
def service(monkeypatch):
    service = Service()

    async def match(user_id, requirements, expert_id, session_id, optional_fields):
        assert expert_id == service.session.expert_id
        return {"credentials": _meta(service.credential)}, []

    monkeypatch.setattr(helpers, "match_credentials_to_requirements", match)
    monkeypatch.setattr(
        helpers,
        "IntegrationCredentialsManager",
        lambda: MagicMock(get=AsyncMock(return_value=service.credential)),
    )
    monkeypatch.setattr(
        helpers,
        "workspace_db",
        lambda: MagicMock(
            get_or_create_workspace=AsyncMock(return_value=MagicMock(id="ws"))
        ),
    )
    monkeypatch.setattr(
        helpers,
        "user_db",
        lambda: MagicMock(
            get_user_by_id=AsyncMock(return_value=MagicMock(timezone="UTC"))
        ),
    )
    monkeypatch.setattr(helpers, "credit_db", lambda: service.wallet)
    service.approval = AsyncMock(return_value=None)
    monkeypatch.setattr(
        helpers,
        "spend_approval_db",
        lambda: MagicMock(spend_approval_required=service.approval),
    )
    monkeypatch.setattr(helpers, "charge_credits", AsyncMock())
    monkeypatch.setattr(helpers, "add_weekly_spend", AsyncMock())
    monkeypatch.setattr(model_billing, "add_weekly_spend", AsyncMock())
    monkeypatch.setattr(model_billing, "credit_db", lambda: service.wallet)
    monkeypatch.setattr(jobs, "get_redis_async", AsyncMock(return_value=service.store))
    monkeypatch.setattr(encryption, "ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(media, "store_media_file", service.stored)

    async def handle(self, request):
        data = service.respond(request)
        return (
            data if isinstance(data, httpx.Response) else httpx.Response(200, json=data)
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    return service


async def test_expert_discovers_quotes_runs_and_recovers_video(service):
    entry = _block_entry(service.block())
    assert entry.context == "direct" and get_block(entry.id.split(":")[1])
    assert (await service.run(action="search", query="video"))["models"][0][
        "model"
    ] == MODEL
    description = await service.run(action="describe", model_id=MODEL)
    assert (
        description["inputs"] == INPUT_SCHEMA
        and description["outputs"] == OUTPUT_SCHEMA
    )
    quote = await service.run(**PREPARE)
    assert quote["credits"] == 21 and service.wallet.paid == 0
    token = quote["request_id"]
    assert (await service.run(action="run", request_id=token))["status"] == "pending"
    assert (await service.run(action="status", request_id=token))["status"] == "pending"
    assert "error" in await service.run(action="run", request_id=token)
    assert service.submissions == [INPUTS] and service.wallet.debits == [21]
    service.state = "COMPLETED"
    result = await service.run(action="status", request_id=token)
    assert result["files"] == ["workspace://movie.mp4"]
    assert result["data"] == {"video": {"url": "workspace://movie.mp4"}, "seed": 123}
    assert await service.run(action="status", request_id=token) == result
    service.stored.assert_awaited_once()
    assert service.wallet.debits == [21, -6] and result["credits_charged"] == 15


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
    for _ in range(2):
        assert (await service.run(action="status", request_id=token))[
            "credits_charged"
        ] == 0
    assert service.wallet.debits == [21, -21]


async def test_personal_key_cannot_reuse_a_platform_quote(service):
    token = (await service.run(**PREPARE))["request_id"]
    service.credential = TEST_CREDENTIALS
    assert "error" in await service.run(action="run", request_id=token)
    service.confidence = "unknown"
    quote = await service.run(**PREPARE)
    assert quote["credits"] == 0
    await service.run(action="run", request_id=quote["request_id"])
    assert service.submissions == [INPUTS] and not service.wallet.debits


async def test_replicate_prices_output_count_and_rejects_unknown_units(service):
    service.block = ReplicateModelCatalogBlock
    service.credential = replicate_credentials
    model = (await service.run(action="search", query="images"))["models"][0]["model"]
    args = {"action": "prepare", "model_id": model, "inputs": {"num_outputs": 3}}
    service.metric = "gpu_seconds"
    assert "error" in await service.run(**args)
    service.metric = "image_output_count"
    quote = await service.run(**args)
    assert quote["credits"] == 2
    await service.run(action="run", request_id=quote["request_id"])
    result = await service.run(action="status", request_id=quote["request_id"])
    assert len(result["files"]) == 3
    assert service.wallet.debits == [2]
    assert service.submissions == [{"input": {"num_outputs": 3}}]


async def test_background_refund_survives_interrupted_chat(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    await model_billing.settle_pending_runs()
    assert service.wallet.paid == 21
    service.state = "FAILED"
    await model_billing.settle_pending_runs()
    await model_billing.settle_pending_runs()
    assert service.wallet.debits == [21, -21]
    assert (await service.run(action="status", request_id=token))[
        "credits_charged"
    ] == 0
    assert service.wallet.paid == 0


async def test_background_charge_does_not_consume_the_result(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    await model_billing.settle_pending_runs()
    assert service.wallet.debits == [21, -6]
    service.stored.assert_not_awaited()
    result = await service.run(action="status", request_id=token)
    assert result["credits_charged"] == 15 and result["files"] == [
        "workspace://movie.mp4"
    ]
    assert service.wallet.paid == 15


async def test_expert_search_finds_both_catalogs_outside_the_builder():
    index = CapabilityIndex(build_entries(TOOL_REGISTRY, TOOL_GROUPS))
    for block in (FalModelCatalogBlock(), ReplicateModelCatalogBlock()):
        query = f"{block.provider} model catalog"
        assert block.name in index.search(query, context="direct").names
        assert block.name not in index.search(query, context="graph").names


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
    async with asyncio.timeout(10):
        task = asyncio.create_task(service.run(action="run", request_id=token))
        await started.wait()
        try:
            assert "error" in await service.run(action="run", request_id=token)
        finally:
            resume.set()
            await task
    assert service.wallet.debits == [21]
    assert len(service.submissions) == 1


async def test_request_cannot_be_replayed_from_another_expert_or_chat(service):
    token = (await service.run(**PREPARE))["request_id"]
    service.approval.assert_not_awaited()
    service.session.expert_id = "other-expert"
    assert "error" in await service.run(action="run", request_id=token)
    service.session = make_session(user_id="user", expert_id="video-expert")
    assert "error" in await service.run(action="run", request_id=token)
    assert not service.submissions and not service.wallet.debits


async def test_late_fal_bill_only_returns_the_difference(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    service.billed = None
    first = await service.run(action="status", request_id=token)
    assert first["credits_reserved"] == 21 and service.wallet.paid == 21
    service.billed = "0.06"
    await model_billing.settle_pending_runs()
    last = await service.run(action="status", request_id=token)
    assert last["credits_charged"] == 9 and service.wallet.debits == [21, -12]
    service.stored.assert_awaited_once()


async def test_fal_cannot_spend_more_than_the_quote(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    service.billed = "0.15"
    assert (await service.run(action="status", request_id=token))[
        "credits_charged"
    ] == 21
    assert service.wallet.debits == [21]


async def test_lost_submission_response_is_never_retried(service, monkeypatch):
    token = (await service.run(**PREPARE))["request_id"]
    respond = service.respond

    def lost(request):
        result = respond(request)
        if request.url.path == "/" + MODEL:
            raise httpx.ReadTimeout("Lost response", request=request)
        return result

    monkeypatch.setattr(service, "respond", lost)
    assert "error" in await service.run(action="run", request_id=token)
    assert "error" in await service.run(action="run", request_id=token)
    result = await service.run(action="status", request_id=token)
    assert result["status"] == "unconfirmed"
    assert service.wallet.paid == 0 and len(service.submissions) == 1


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
        reason="copilot_model_refund", chat_session_id="chat", node_exec_id="accepted"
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
