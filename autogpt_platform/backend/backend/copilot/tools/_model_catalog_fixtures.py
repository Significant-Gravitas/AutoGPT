"""Exercise discovery through settlement via the same block runner as an expert."""

import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from cryptography.fernet import Fernet
from fakeredis.aioredis import FakeRedis

from backend.blocks.model_catalog import (
    handoff,
    jobs,
    media,
    providers,
    reservations,
    settlement,
)
from backend.blocks.model_catalog.blocks import (
    FalModelCatalogBlock,
)
from backend.copilot import model_billing
from backend.data import expert_spend
from backend.integrations.credentials_store import (
    fal_credentials,
)
from backend.util import encryption
from backend.util.request import Requests, Response

from . import helpers
from ._test_data import make_session
from .block_run_billing_test import _meta, _Wallet
from .models import BlockOutputResponse, ErrorResponse
from .run_block import RunBlockTool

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


def _content(name):
    return {
        "content": {
            "application/json": {"schema": {"$ref": "#/components/schemas/" + name}}
        }
    }


class Service:
    def __init__(self):
        self.callback_base = "https://platform.example"
        self.wallet = _Wallet(1000)
        self.approval = AsyncMock(return_value=None)
        self.session = make_session(user_id="user", expert_id="video-expert")
        self.submissions = []
        self.price = "0.14"
        self.billed = "0.10"
        self.confidence = "exact"
        self.state = "IN_QUEUE"
        self.stored = AsyncMock(return_value="workspace://movie.mp4")
        self.store = FakeRedis(decode_responses=True)
        self.credential = fal_credentials
        self.block = FalModelCatalogBlock
        self.metric = "image_output_count"

    async def reconcile(self):
        for key in await self.store.zrange(jobs.PENDING, 0, -1):
            assert isinstance(key, str)
            await self.store.zadd(jobs.PENDING, {key: 0})
        await model_billing.settle_pending_runs()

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
                "has_more": False,
                "billing_events": (
                    [
                        {
                            "request_id": "abc",
                            "endpoint_id": MODEL,
                            "cost_total": self.billed,
                        }
                    ]
                    if self.billed is not None
                    else []
                ),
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
                                "properties": {
                                    "num_outputs": {"type": "integer"},
                                    "duration": {"type": "integer"},
                                    "video": {"type": "string"},
                                    "audio_url": {"type": "string"},
                                    "reference_files": {"type": "array"},
                                    "source": {"type": "string"},
                                    "voice": {"type": "string", "format": "uri"},
                                    "video_codec": {"type": "string"},
                                    "audio_format": {
                                        "type": "string",
                                        "default": "wav",
                                    },
                                }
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
                                    "price": (
                                        "$0.05"
                                        if self.metric.endswith("_duration_seconds")
                                        else "$3"
                                    ),
                                    "type": "per-unit",
                                    "title": (
                                        "per second of output video"
                                        if self.metric.endswith("_duration_seconds")
                                        else "per thousand output images"
                                    ),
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
        if path == "/v1/predictions":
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


@pytest.fixture(name="service")
async def catalog_service(monkeypatch):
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
    monkeypatch.setattr(
        helpers,
        "spend_approval_db",
        lambda: MagicMock(spend_approval_required=service.approval),
    )
    monkeypatch.setattr(helpers, "charge_credits", AsyncMock())
    monkeypatch.setattr(
        helpers, "metered_expert_id", AsyncMock(return_value="video-expert")
    )
    monkeypatch.setattr(
        expert_spend, "get_redis_async", AsyncMock(return_value=service.store)
    )
    monkeypatch.setattr(
        model_billing,
        "Settings",
        lambda: MagicMock(config=MagicMock(enable_credit=True)),
    )
    monkeypatch.setattr(model_billing, "credit_db", lambda: service.wallet)
    monkeypatch.setattr(
        handoff,
        "Settings",
        lambda: MagicMock(config=MagicMock(platform_base_url=service.callback_base)),
    )
    for module in (handoff, jobs, reservations, settlement):
        monkeypatch.setattr(
            module, "get_redis_async", AsyncMock(return_value=service.store)
        )
    monkeypatch.setattr(encryption, "ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(media, "store_media_file", service.stored)

    clock = MagicMock()
    clock.now.return_value = datetime(2026, 1, 7, 12, tzinfo=timezone.utc)
    monkeypatch.setattr(expert_spend, "datetime", clock)

    class CatalogRequests(Requests):
        async def request(self, method, url, **kwargs):
            assert (
                kwargs.pop("allow_redirects") is False and self.retry_max_attempts == 1
            )
            kwargs.pop("timeout")
            request = httpx.Request(method, url, **kwargs)
            data = service.respond(request)
            response = (
                data
                if isinstance(data, httpx.Response)
                else httpx.Response(200, json=data)
            )
            wrapped = Response(
                response=MagicMock(
                    status=response.status_code,
                    headers=response.headers,
                    reason=response.reason_phrase,
                ),
                url=url,
                body=response.content,
            )
            wrapped.raise_for_status()
            return wrapped

    monkeypatch.setattr(providers, "Requests", CatalogRequests)
    try:
        yield service
    finally:
        await service.store.aclose()
