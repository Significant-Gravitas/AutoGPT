"""Unit tests for the Famulor API client's request shaping and error handling."""

from typing import Any, Optional
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr

from backend.blocks.famulor._api import (
    API_ROOT,
    FamulorAPIError,
    FamulorClient,
    clamp_page,
    normalize_variables,
    require_e164,
    transcript_text,
    unwrap,
)
from backend.blocks.famulor._testdata import TEST_ASSISTANT_ID, TEST_CALL_ID
from backend.blocks.famulor._types import CallDirection, CallStatus
from backend.data.model import APIKeyCredentials


def _credentials() -> APIKeyCredentials:
    return APIKeyCredentials(
        id="01234567-89ab-cdef-0123-456789abcdef",
        provider="famulor",
        api_key=SecretStr("fam_test_key"),
        title="Test key",
        expires_at=None,
    )


class _FakeResponse:
    def __init__(self, status: int = 200, payload: Any = None, body: str = ""):
        import json

        self.status = status
        self._body = body or ("" if payload is None else json.dumps(payload))

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def text(self) -> str:
        return self._body


def _client_with(response: _FakeResponse) -> tuple[FamulorClient, AsyncMock]:
    client = FamulorClient(_credentials())
    request = AsyncMock(return_value=response)
    requests: Any = client.requests
    requests.request = request
    single: Any = client.single_shot
    single.request = request
    return client, request


def _sent(request: AsyncMock) -> tuple[str, str, dict[str, Any], Optional[dict]]:
    method, url = request.await_args.args
    kwargs = request.await_args.kwargs
    return method, url, kwargs.get("params") or {}, kwargs.get("json")


class TestAuthAndHost:
    def test_bearer_header_and_fixed_host(self):
        client = FamulorClient(_credentials())
        assert client.requests.extra_headers is not None
        assert client.requests.extra_headers["Authorization"] == "Bearer fam_test_key"
        assert client.requests.trusted_origins == ["app.famulor.io"]
        assert API_ROOT == "https://app.famulor.io/api/v1"

    def test_create_call_client_never_retries(self):
        client = FamulorClient(_credentials())
        assert client.single_shot.retry_max_attempts == 1


class TestListAssistants:
    async def test_pagination_and_total(self):
        client, request = _client_with(
            _FakeResponse(
                payload={
                    "data": [{"id": TEST_ASSISTANT_ID, "name": "A", "extra": 1}],
                    "meta": {"pagination": {"limit": 10, "offset": 0, "total": 7}},
                }
            )
        )
        items, total = await client.list_assistants(limit=10, offset=0)
        method, url, params, body = _sent(request)
        assert (method, url) == ("GET", f"{API_ROOT}/assistants")
        assert params == {"limit": 10, "offset": 0}
        assert body is None
        assert [a.id for a in items] == [TEST_ASSISTANT_ID]
        assert total == 7

    async def test_limit_is_clamped(self):
        client, request = _client_with(_FakeResponse(payload={"data": []}))
        await client.list_assistants(limit=999, offset=-3)
        assert _sent(request)[2] == {"limit": 200, "offset": 0}


class TestListCalls:
    async def test_filters_are_sent_and_empty_ones_dropped(self):
        client, request = _client_with(_FakeResponse(payload={"data": []}))
        await client.list_calls(
            assistant_id=TEST_ASSISTANT_ID,
            status=CallStatus.COMPLETED,
            direction=CallDirection.OUTBOUND,
            created_from="2026-12-01T00:00:00Z",
        )
        params = _sent(request)[2]
        assert params == {
            "assistant_id": TEST_ASSISTANT_ID,
            "status": "completed",
            "direction": "outbound",
            "from": "2026-12-01T00:00:00Z",
            "limit": 50,
            "offset": 0,
        }

    async def test_bad_assistant_id_is_refused_before_any_request(self):
        client, request = _client_with(_FakeResponse(payload={"data": []}))
        with pytest.raises(ValueError, match="UUID"):
            await client.list_calls(assistant_id="not-a-uuid")
        request.assert_not_awaited()


class TestGetCall:
    async def test_returns_call_and_structured_transcript(self):
        client, request = _client_with(
            _FakeResponse(
                payload={
                    "data": {
                        "id": TEST_CALL_ID,
                        "status": "completed",
                        "duration_sec": 42,
                        "structured_transcript": "assistant: Hi\nuser: Hello",
                    }
                }
            )
        )
        call, transcript = await client.get_call(TEST_CALL_ID)
        assert _sent(request)[1] == f"{API_ROOT}/calls/{TEST_CALL_ID}"
        assert call.status == "completed"
        assert call.duration_sec == 42
        assert transcript == "assistant: Hi\nuser: Hello"


class TestCreateCall:
    async def test_body_shape(self):
        client, request = _client_with(
            _FakeResponse(
                status=201, payload={"data": {"id": TEST_CALL_ID, "status": "queued"}}
            )
        )
        started = await client.create_call(
            assistant_id=TEST_ASSISTANT_ID,
            to_number="+49 30 654321",
            variables={"name": "Anna", "vip": True},
        )
        method, url, _, body = _sent(request)
        assert (method, url) == ("POST", f"{API_ROOT}/calls")
        assert body == {
            "assistant_id": TEST_ASSISTANT_ID,
            "to_number": "+4930654321",
            "variables": {"name": "Anna", "vip": True},
        }
        assert request.await_args.kwargs["allow_redirects"] is False
        assert started.call_id == TEST_CALL_ID
        assert started.queued is False

    async def test_queued_202(self):
        client, _ = _client_with(
            _FakeResponse(
                status=202,
                payload={"data": {"queued": True, "scheduled_callback_id": "cb-1"}},
            )
        )
        started = await client.create_call(
            assistant_id=TEST_ASSISTANT_ID,
            to_number="+4930654321",
            wait_for_capacity=True,
        )
        assert started.queued is True
        assert started.scheduled_callback_id == "cb-1"
        assert started.call_id == ""

    async def test_caller_id_with_wait_for_capacity_is_refused(self):
        client, request = _client_with(_FakeResponse(payload={"data": {}}))
        with pytest.raises(ValueError, match="assigned number"):
            await client.create_call(
                assistant_id=TEST_ASSISTANT_ID,
                to_number="+4930654321",
                phone_number_id="11111111-2222-4333-8444-555555555555",
                wait_for_capacity=True,
            )
        request.assert_not_awaited()

    async def test_invalid_number_is_refused_before_any_request(self):
        client, request = _client_with(_FakeResponse(payload={"data": {}}))
        with pytest.raises(ValueError, match="E.164"):
            await client.create_call(assistant_id=TEST_ASSISTANT_ID, to_number="0301")
        request.assert_not_awaited()


class TestErrors:
    def test_api_error_envelope(self):
        with pytest.raises(FamulorAPIError) as info:
            unwrap(
                _FakeResponse(
                    status=403,
                    payload={
                        "error": {
                            "code": "api_access_required",
                            "message": "Your plan does not include API access.",
                        }
                    },
                )
            )
        assert info.value.status == 403
        assert info.value.code == "api_access_required"
        assert "plan does not include API access" in str(info.value)

    def test_error_message_never_contains_the_key(self):
        with pytest.raises(FamulorAPIError) as info:
            unwrap(_FakeResponse(status=401, body=""))
        assert "fam_" not in str(info.value)
        assert info.value.code == "unauthorized"

    def test_2xx_without_envelope(self):
        with pytest.raises(RuntimeError, match="envelope"):
            unwrap(_FakeResponse(status=200, body="<html>"))


class TestHelpers:
    def test_clamp_page(self):
        assert clamp_page(0, -1) == (1, 0)
        assert clamp_page(500, 5) == (200, 5)

    def test_e164(self):
        assert require_e164(" +4930123456 ") == "+4930123456"
        with pytest.raises(ValueError):
            require_e164("030123456")
        # Arabic-Indic digits are Unicode decimals but not E.164.
        with pytest.raises(ValueError, match="E.164"):
            require_e164("+49\u0663\u0660\u0661\u0662\u0663\u0664\u0665\u0666")

    def test_variables_reject_nested_and_long_values(self):
        assert normalize_variables({"a": 1, "b": "x"}) == {"a": 1, "b": "x"}
        with pytest.raises(ValueError, match="string, number or boolean"):
            normalize_variables({"a": {"nested": 1}})
        with pytest.raises(ValueError, match="longer than"):
            normalize_variables({"a": "x" * 2001})

    def test_transcript_falls_back_to_items(self):
        call = {
            "transcript": {
                "items": [
                    {"role": "assistant", "content": "Hello"},
                    {"type": "function_call", "name": "book"},
                    {"role": "user", "content": [{"text": "Hi"}, "there"]},
                ]
            }
        }
        assert transcript_text(call) == "assistant: Hello\nuser: Hi there"
        assert transcript_text({"transcript": None}) == ""
