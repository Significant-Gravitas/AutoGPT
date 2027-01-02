"""Unit tests for the PostOnce client and blocks.

Complements the ``test_mock`` harness in each block (run by
``test_available_blocks``) with the client's URLs, headers and error handling,
and the request body Create Post builds.
"""

import asyncio
import json
import runpy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest import mock

import aiohttp
import pytest

from backend.blocks.postonce._api import (
    API_V1,
    PostOnceAPIError,
    PostOnceClient,
    PostOnceUnknownOutcomeError,
)
from backend.blocks.postonce.accounts import SAMPLE_ACCOUNTS, PostOnceListAccountsBlock
from backend.blocks.postonce.analytics import (
    SAMPLE_ANALYTICS,
    PostOnceGetPostAnalyticsBlock,
)
from backend.blocks.postonce.create_post import PostOnceCreatePostBlock, build_payload
from backend.data.execution import ExecutionContext
from backend.sdk import APIKeyCredentials, SecretStr
from backend.sdk.registry import AutoRegistry

CREDENTIALS = APIKeyCredentials(
    id="0b4f7c1e-8a2d-4e5f-9c3b-6d1a2e3f4b5c",
    provider="postonce",
    api_key=SecretStr("mock-postonce-api-key"),
    title="Mock PostOnce API key",
    expires_at=None,
)
CREDENTIALS_INPUT = {
    "provider": CREDENTIALS.provider,
    "id": CREDENTIALS.id,
    "type": CREDENTIALS.type,
    "title": CREDENTIALS.title,
}


class FakeResponse:
    def __init__(self, status: int, body: Any):
        self.status = status
        self.ok = status < 400
        self._body = body
        self.content = json.dumps(body).encode()

    def json(self) -> Any:
        return self._body

    def text(self) -> str:
        return self.content.decode()


def client_with(response: FakeResponse) -> tuple[PostOnceClient, mock.AsyncMock]:
    client = PostOnceClient(CREDENTIALS)
    request = mock.AsyncMock(return_value=response)
    client.reads.request = request
    client.writes.request = request
    return client, request


async def collect(block, input_data) -> dict[str, Any]:
    return {
        name: value
        async for name, value in block.run(input_data, credentials=CREDENTIALS)
    }


def test_provider_takes_user_api_keys_only(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("POSTONCE_API_KEY", "server-key-must-not-be-shared")
    monkeypatch.setattr(AutoRegistry, "_providers", {})
    monkeypatch.setattr(AutoRegistry, "_default_credentials", [])
    monkeypatch.setattr(AutoRegistry, "_api_key_mappings", {})

    runpy.run_path(str(Path(__file__).with_name("_config.py")))

    provider = AutoRegistry.get_provider("postonce")
    assert provider is not None
    assert provider.supported_auth_types == {"api_key"}
    assert AutoRegistry.get_all_credentials() == []


@pytest.mark.asyncio
async def test_list_accounts_uses_bearer_auth_and_unwraps_data():
    client, request = client_with(FakeResponse(200, {"data": SAMPLE_ACCOUNTS}))
    assert await client.list_accounts() == SAMPLE_ACCOUNTS
    assert request.call_args.args == ("GET", f"{API_V1}/accounts")
    assert client.reads.extra_headers == {
        "Authorization": f"Bearer {CREDENTIALS.api_key.get_secret_value()}"
    }


@pytest.mark.asyncio
async def test_create_post_sends_idempotency_key_once():
    client, request = client_with(FakeResponse(201, {"data": {"id": "p1"}}))
    assert await client.create_post({"targets": []}, "key-1") == {"id": "p1"}
    assert request.call_args.args == ("POST", f"{API_V1}/posts")
    assert request.call_args.kwargs["headers"] == {"Idempotency-Key": "key-1"}


@pytest.mark.asyncio
async def test_create_post_is_sent_once_on_the_write_client():
    client = PostOnceClient(CREDENTIALS)
    reads = mock.AsyncMock(return_value=FakeResponse(200, {"data": {}}))
    writes = mock.AsyncMock(return_value=FakeResponse(503, {}))
    client.reads._request = reads
    client.writes._request = writes
    with pytest.raises(PostOnceAPIError):
        await client.create_post({"targets": []})
    writes.assert_awaited_once()
    reads.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_object_success_body_raises():
    client, _ = client_with(FakeResponse(200, ["not", "an", "object"]))
    with pytest.raises(PostOnceAPIError, match="unexpected success body"):
        await client.get_post("p1")


@pytest.mark.asyncio
async def test_non_object_success_body_on_create_is_an_unknown_outcome():
    client, request = client_with(FakeResponse(201, ["not", "an", "object"]))
    with pytest.raises(PostOnceUnknownOutcomeError, match="before retrying"):
        await client.create_post({"targets": []})
    request.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call, method, path",
    [
        ("get_post", "GET", "/posts/p1"),
        ("cancel_post", "POST", "/posts/p1/cancel"),
        ("get_post_analytics", "GET", "/posts/p1/analytics"),
    ],
)
async def test_post_routes(call: str, method: str, path: str):
    client, request = client_with(FakeResponse(200, {"data": {"id": "p1"}}))
    assert await getattr(client, call)("p1") == {"id": "p1"}
    assert request.call_args.args == (method, f"{API_V1}{path}")


@pytest.mark.asyncio
async def test_post_id_is_escaped_into_one_path_segment():
    client, request = client_with(FakeResponse(200, {"data": {"id": "x"}}))
    await client.cancel_post("p1/publish?")
    assert request.call_args.args == ("POST", f"{API_V1}/posts/p1%2Fpublish%3F/cancel")


@pytest.mark.asyncio
@pytest.mark.parametrize("post_id", [" ", ".", ".."])
async def test_empty_or_dot_post_id_is_rejected(post_id: str):
    client, request = client_with(FakeResponse(200, {"data": {}}))
    with pytest.raises(ValueError, match="post ID"):
        await client.cancel_post(post_id)
    request.assert_not_awaited()


@pytest.mark.asyncio
async def test_write_5xx_is_an_unknown_outcome():
    client, _ = client_with(FakeResponse(502, {}))
    with pytest.raises(PostOnceUnknownOutcomeError, match="before retrying") as error:
        await client.create_post({"targets": []})
    assert error.value.status == 502


@pytest.mark.asyncio
async def test_write_without_a_response_is_an_unknown_outcome():
    client, request = client_with(FakeResponse(200, {}))
    request.side_effect = aiohttp.ServerDisconnectedError()
    with pytest.raises(PostOnceUnknownOutcomeError, match="before retrying"):
        await client.create_post({"targets": []})


@pytest.mark.asyncio
async def test_write_timeout_names_the_timeout():
    client, request = client_with(FakeResponse(200, {}))
    request.side_effect = asyncio.TimeoutError()
    with pytest.raises(PostOnceUnknownOutcomeError, match=r"no response: TimeoutError"):
        await client.create_post({"targets": []})


@pytest.mark.asyncio
async def test_read_5xx_is_a_plain_error():
    client, _ = client_with(FakeResponse(502, {}))
    with pytest.raises(PostOnceAPIError) as error:
        await client.get_post("p1")
    assert not isinstance(error.value, PostOnceUnknownOutcomeError)


@pytest.mark.asyncio
async def test_api_error_carries_code_message_and_hint():
    body = {
        "error": {
            "code": "invalid_target",
            "message": "Account acc_9 is not connected.",
            "hint": "Reconnect it in PostOnce.",
        }
    }
    client, _ = client_with(FakeResponse(400, body))
    with pytest.raises(PostOnceAPIError) as error:
        await client.create_post({"targets": [{"account_id": "acc_9"}]})
    assert error.value.status == 400
    assert str(error.value) == (
        "PostOnce returned HTTP 400 (invalid_target): Account acc_9 is not "
        "connected. Reconnect it in PostOnce."
    )


def test_payload_maps_targets_media_and_schedule():
    publish_at = datetime(2030, 4, 1, 16, 0, tzinfo=timezone(timedelta(hours=2)))
    payload = build_payload(
        PostOnceCreatePostBlock.Input.model_validate(
            {
                "credentials": CREDENTIALS_INPUT,
                "account_ids": ["acc_1", "acc_2"],
                "content": "Hello",
                "media_urls": ["https://cdn.example.com/a.png"],
                "publish_at": publish_at,
                "content_overrides": {"acc_2": "Hi X"},
                "platform_options": {"acc_1": {"title": "Launch"}},
                "external_id": "launch-001",
            }
        )
    )
    assert payload == {
        "content": "Hello",
        "targets": [
            {"account_id": "acc_1", "platform_options": {"title": "Launch"}},
            {"account_id": "acc_2", "content_override": "Hi X"},
        ],
        "media": [{"url": "https://cdn.example.com/a.png"}],
        "publish_at": "2030-04-01T14:00:00Z",
        "external_id": "launch-001",
    }


def test_naive_publish_at_is_read_in_the_user_time_zone():
    input_data = PostOnceCreatePostBlock.Input.model_validate(
        {
            "credentials": CREDENTIALS_INPUT,
            "account_ids": ["acc_1"],
            "content": "Hello",
            "publish_at": "2030-04-01T14:00",
        }
    )
    assert build_payload(input_data, "Asia/Tokyo")["publish_at"] == (
        "2030-04-01T05:00:00Z"
    )
    assert build_payload(input_data)["publish_at"] == "2030-04-01T14:00:00Z"


def test_main_create_post_fields_are_not_advanced():
    fields = PostOnceCreatePostBlock.Input.model_json_schema()["properties"]
    for name in ("content", "media_urls", "publish_at"):
        assert fields[name].get("advanced") is False, name


@pytest.mark.parametrize(
    "key, node_exec_id, sent",
    [
        ("", "node-exec-1", "node-exec-1"),
        ("mine", "node-exec-1", "mine"),
        ("", None, ""),
    ],
)
@pytest.mark.asyncio
async def test_create_post_keys_on_the_node_run_by_default(
    key: str, node_exec_id: str | None, sent: str
):
    block = PostOnceCreatePostBlock()
    create = mock.AsyncMock(return_value={"id": "p1", "status": "scheduled"})
    input_data = PostOnceCreatePostBlock.Input.model_validate(
        {
            "credentials": CREDENTIALS_INPUT,
            "account_ids": ["acc_1"],
            "content": "Hello",
            "idempotency_key": key,
        }
    )
    with mock.patch.object(block, "_create", create):
        async for _ in block.run(
            input_data,
            credentials=CREDENTIALS,
            execution_context=ExecutionContext(node_exec_id=node_exec_id),
        ):
            pass
    assert create.call_args.args[2] == sent


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"content_overrides": {"acc_9": "x"}}, "not in account_ids: acc_9"),
        ({"content": " "}, "content or at least one media URL"),
    ],
)
def test_payload_rejects_bad_input(fields: dict, message: str):
    input_data = PostOnceCreatePostBlock.Input.model_validate(
        {
            "credentials": CREDENTIALS_INPUT,
            "account_ids": ["acc_1"],
            "content": "Hello",
            **fields,
        }
    )
    with pytest.raises(ValueError, match=message):
        build_payload(input_data)


@pytest.mark.asyncio
async def test_list_accounts_block_filters_inactive_accounts():
    block = PostOnceListAccountsBlock()
    with mock.patch.object(
        block, "_list", mock.AsyncMock(return_value=SAMPLE_ACCOUNTS)
    ):
        outputs = await collect(
            block,
            PostOnceListAccountsBlock.Input.model_validate(
                {"credentials": CREDENTIALS_INPUT}
            ),
        )
    assert outputs["account_ids"] == ["acc_1", "acc_3"]


@pytest.mark.asyncio
async def test_analytics_block_treats_missing_metrics_as_zero():
    block = PostOnceGetPostAnalyticsBlock()
    with mock.patch.object(
        block, "_analytics", mock.AsyncMock(return_value=SAMPLE_ANALYTICS)
    ):
        outputs = await collect(
            block,
            PostOnceGetPostAnalyticsBlock.Input.model_validate(
                {"credentials": CREDENTIALS_INPUT, "post_id": "p1"}
            ),
        )
    assert (outputs["views"], outputs["shares"], outputs["saves"]) == (1500, 4, 0)
