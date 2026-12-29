import asyncio
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from aiohttp import ClientSession
from openai import (
    AsyncOpenAI,
    AuthenticationError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
from pydantic import SecretStr

from backend.copilot.provider_failure import ProviderFailureKind
from backend.copilot.rate_limit import UserPaywalledError
from backend.copilot.sdk import codex_compat_gateway as gateway_module
from backend.copilot.sdk.codex_compat_gateway import (
    CodexAnthropicGateway,
    _Conversation,
    _Failed,
    _TextDelta,
    gateway_for_lease,
)
from backend.data.model import OAuth2Credentials
from backend.integrations.codex.http_session import CodexHttpSession
from backend.integrations.codex.models import CodexInvocationResult
from backend.integrations.codex.transport import (
    CodexCredentialIntegrityError,
    CodexCredentialLease,
    CodexTransportError,
    CodexTransportOverloadedError,
)

_RESETS_AT = 1788452827


def _spent_quota(_request: httpx.Request) -> httpx.Response:
    """What ChatGPT answers once a subscription's quota is spent."""
    return httpx.Response(
        429,
        headers={
            "x-codex-primary-used-percent": "100",
            "x-codex-primary-window-minutes": "300",
            "x-codex-primary-reset-at": "1788400000",
        },
        json={
            "error": {
                "type": "usage_limit_reached",
                "message": "The usage limit has been reached",
                "resets_at": _RESETS_AT,
            }
        },
    )


def _api_error(cls: type, status: int, body: object = None) -> Exception:
    request = httpx.Request("POST", "https://chatgpt.test/responses")
    return cls(
        f"Error code: {status}",
        response=httpx.Response(status, request=request),
        body=body,
    )


def _gateway() -> CodexAnthropicGateway:
    return CodexAnthropicGateway(
        agent_session=object(),  # type: ignore[arg-type]
        model="gpt-5.6-luna",
        transport=object(),  # type: ignore[arg-type]
    )


class TestTheGatewayNamesItsFailures:
    """A blanket 502 tells the CLI to try again. Most failures cannot."""

    @pytest.mark.parametrize(
        "exc, status, kind",
        [
            (
                CodexCredentialIntegrityError("bad"),
                401,
                ProviderFailureKind.INVALID_CREDENTIAL,
            ),
            (CodexTransportOverloadedError("busy"), 503, ProviderFailureKind.TRANSIENT),
        ],
    )
    def test_a_named_failure_gets_a_status_that_means_something(
        self, exc, status, kind
    ) -> None:
        gw = _gateway()
        response = gw._failure_response(_Failed(error=exc))
        assert response.status == status
        assert gw.last_failure is not None
        assert gw.last_failure.kind is kind

    def test_an_unrecognised_failure_keeps_the_honest_generic(self) -> None:
        # A wrong specific status would be worse than a generic one.
        gw = _gateway()
        response = gw._failure_response(_Failed(error=CodexTransportError("?")))
        assert response.status == 502
        assert gw.last_failure is None

    @pytest.mark.parametrize(
        "exc",
        [
            _api_error(RateLimitError, 429, {"type": "usage_limit_reached"}),
            _api_error(AuthenticationError, 401),
            CodexCredentialIntegrityError("bad"),
            _api_error(PermissionDeniedError, 403),
            _api_error(NotFoundError, 404),
            UserPaywalledError(),
        ],
        ids=lambda exc: type(exc).__name__,
    )
    def test_the_cli_is_told_not_to_ask_again_for_what_no_retry_clears(
        self, exc: Exception
    ) -> None:
        # The CLI retries a 401 or a 429 ten times unless told not to.
        gw = _gateway()
        response = gw._failure_response(_Failed(error=exc))
        assert gw.last_failure is not None
        assert not gw.last_failure.retryable
        assert response.headers.get("x-should-retry") == "false"

    @pytest.mark.parametrize(
        "exc",
        [
            CodexTransportOverloadedError("busy"),
            _api_error(RateLimitError, 429, {"type": "rate_limit_exceeded"}),
            CodexTransportError("?"),
        ],
        ids=["overloaded", "short-rate-limit", "unnamed"],
    )
    def test_a_failure_that_may_pass_leaves_the_cli_its_own_retries(
        self, exc: Exception
    ) -> None:
        response = _gateway()._failure_response(_Failed(error=exc))
        assert "x-should-retry" not in response.headers

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc, level",
        [
            # The person's own state, not ours: Sentry files every ERROR.
            (
                _api_error(RateLimitError, 429, {"type": "usage_limit_reached"}),
                "WARNING",
            ),
            (_api_error(AuthenticationError, 401), "ERROR"),
            (CodexTransportError("?"), "ERROR"),
        ],
        ids=["spent-quota", "expired-login", "unnamed"],
    )
    async def test_only_a_spent_quota_is_logged_below_error(
        self, exc: Exception, level: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        session = MagicMock()
        session.invoke = AsyncMock(side_effect=exc)
        gw = CodexAnthropicGateway(agent_session=session, model="gpt-5.6-luna")
        conversation = _Conversation(id="conversation-1")

        with caplog.at_level(logging.WARNING):
            await gw._run_conversation(conversation, session, MagicMock(), [], {})

        assert [r.levelname for r in caplog.records] == [level]

    @pytest.mark.asyncio
    async def test_the_clis_fallback_without_a_stream_is_answered_the_same(
        self,
    ) -> None:
        # The CLI asks again without a stream when a stream fails (a 404 does
        # it); a generic 502 there would bring back its ten retries.
        session = MagicMock()
        session.invoke = AsyncMock(side_effect=_api_error(NotFoundError, 404))
        async with CodexAnthropicGateway(
            agent_session=session, model="gpt-5.6-terra"
        ) as gateway:
            async with ClientSession() as client:
                response = await client.post(
                    f"{gateway.base_url}/v1/messages",
                    headers={"Authorization": f"Bearer {gateway.auth_token}"},
                    json={
                        "stream": False,
                        "messages": [{"role": "user", "content": "hello"}],
                    },
                )
                await response.read()

        assert response.status == 404
        assert response.headers["x-should-retry"] == "false"
        assert gateway.last_failure is not None
        assert gateway.last_failure.kind is ProviderFailureKind.MODEL_UNAVAILABLE

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [True, False], ids=["stream", "no-stream"])
    async def test_a_later_answer_clears_a_failure_named_earlier(
        self, stream: bool
    ) -> None:
        # The service stops a turn on what this holds, so a request that has
        # since been answered must not stop it.
        session = MagicMock()
        session.invoke = AsyncMock(
            side_effect=[
                _api_error(AuthenticationError, 401),
                CodexInvocationResult(
                    response_id="r", final_response="hi", status="completed"
                ),
            ]
        )
        async with CodexAnthropicGateway(
            agent_session=session, model="gpt-5.6-terra"
        ) as gateway:
            async with ClientSession() as client:
                for expected in (ProviderFailureKind.AUTH_EXPIRED, None):
                    response = await client.post(
                        f"{gateway.base_url}/v1/messages",
                        headers={"Authorization": f"Bearer {gateway.auth_token}"},
                        json={
                            "stream": stream,
                            "messages": [{"role": "user", "content": "hello"}],
                        },
                    )
                    await response.read()
                    failure = gateway.last_failure
                    assert (failure.kind if failure else None) is expected

    @pytest.mark.asyncio
    async def test_a_new_request_clears_a_failure_named_for_an_earlier_one(
        self,
    ) -> None:
        # A failure the CLI swallowed, such as a side request's, must not stop
        # the turn once another request is under way: while the second one is
        # still waiting on ChatGPT, nothing it could fail with is known yet.
        calls = 0
        second_started = asyncio.Event()
        release = asyncio.Event()

        async def invoke(*_args: object, **_kwargs: object) -> CodexInvocationResult:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise _api_error(NotFoundError, 404)
            second_started.set()
            await release.wait()
            return CodexInvocationResult(
                response_id="r", final_response="hi", status="completed"
            )

        session = MagicMock()
        session.invoke = AsyncMock(side_effect=invoke)
        async with CodexAnthropicGateway(
            agent_session=session, model="gpt-5.6-terra"
        ) as gateway:
            async with ClientSession() as client:

                async def send(content: str) -> None:
                    response = await client.post(
                        f"{gateway.base_url}/v1/messages",
                        headers={"Authorization": f"Bearer {gateway.auth_token}"},
                        json={
                            "stream": True,
                            "messages": [{"role": "user", "content": content}],
                        },
                    )
                    await response.read()

                await send("side request")
                failure = gateway.last_failure
                assert failure is not None
                assert failure.kind is ProviderFailureKind.MODEL_UNAVAILABLE

                second = asyncio.create_task(send("the turn"))
                try:
                    async with asyncio.timeout(5):
                        await second_started.wait()
                    assert gateway.last_failure is None
                finally:
                    release.set()
                    async with asyncio.timeout(5):
                        await second

    @pytest.mark.asyncio
    async def test_a_request_is_answered_even_if_naming_its_failure_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Naming the failure for the log runs after the conversation has
        # failed; whatever goes wrong there, the request waiting on that
        # conversation must still be answered rather than left hanging.
        real_classify = gateway_module.classify_provider_failure
        calls = 0

        def classify_raising_first(*args: Any, **kwargs: Any):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ValueError("year 58901 is out of range")
            return real_classify(*args, **kwargs)

        monkeypatch.setattr(
            gateway_module, "classify_provider_failure", classify_raising_first
        )
        session = MagicMock()
        session.invoke = AsyncMock(side_effect=_api_error(AuthenticationError, 401))
        async with CodexAnthropicGateway(
            agent_session=session, model="gpt-5.6-terra"
        ) as gateway:
            async with ClientSession() as client:
                async with asyncio.timeout(10):
                    response = await client.post(
                        f"{gateway.base_url}/v1/messages",
                        headers={"Authorization": f"Bearer {gateway.auth_token}"},
                        json={
                            "stream": True,
                            "messages": [{"role": "user", "content": "hello"}],
                        },
                    )
                    await response.read()
        assert response.status == 401

    def test_the_failure_is_left_where_the_service_layer_can_read_it(self) -> None:
        # By the time this reaches the CLI it is a status and a sentence;
        # the typed exception only exists inside the gateway.
        gw = _gateway()
        assert gw.last_failure is None
        gw._failure_response(_Failed(error=CodexCredentialIntegrityError("bad")))
        assert gw.last_failure is not None
        assert gw.last_failure.auth_provider == "codex"

    @pytest.mark.asyncio
    async def test_a_midstream_failure_is_classified_for_the_service(self) -> None:
        gw = _gateway()
        conversation = _Conversation(id="conversation-1")
        await conversation.queue.put(
            _Failed(error=CodexCredentialIntegrityError("expired credential"))
        )
        response = MagicMock()
        response.write = AsyncMock()

        await gw._write_boundary(response, conversation, _TextDelta(text="partial"))

        assert gw.last_failure is not None
        assert gw.last_failure.kind is ProviderFailureKind.INVALID_CREDENTIAL
        wire = b"".join(call.args[0] for call in response.write.await_args_list)
        assert b'"type":"invalid_credential"' in wire


class TestASpentChatGPTQuota:
    """The switch offer needs the account; the limit card needs the reset.

    Without the account the client hides every ChatGPT connection, since it
    cannot tell which one refused, and drops the offer on reload. Without the
    reset it can only say "wait", not for how long.
    """

    @pytest.mark.asyncio
    async def test_names_the_account_and_when_it_lifts(self) -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_spent_quota)
        ) as http:
            session = CodexHttpSession(
                OAuth2Credentials(
                    provider="codex",
                    title="ChatGPT",
                    access_token=SecretStr("access"),
                    scopes=[],
                ),
                turn_timeout_seconds=30,
                tool_timeout_seconds=5,
                client=AsyncOpenAI(
                    api_key="test",
                    base_url="https://chatgpt.test",
                    http_client=http,
                    max_retries=0,
                ),
            )
            async with CodexAnthropicGateway(
                agent_session=session,
                credential_id="cred-chatgpt-2",
                model="gpt-5.6-terra",
            ) as gateway:
                async with ClientSession() as client:
                    response = await client.post(
                        f"{gateway.base_url}/v1/messages",
                        headers={"Authorization": f"Bearer {gateway.auth_token}"},
                        json={
                            "stream": True,
                            "messages": [{"role": "user", "content": "hello"}],
                        },
                    )
                    await response.read()

        assert response.status == 429
        assert response.headers["x-should-retry"] == "false"
        failure = gateway.last_failure
        assert failure is not None
        assert failure.kind is ProviderFailureKind.USAGE_LIMIT
        part = failure.as_part()
        assert part["authProvider"] == "codex"
        assert part["credentialId"] == "cred-chatgpt-2"
        assert part["resetsAt"] == _RESETS_AT
        # In the person's terms, not the raw 429 body.
        assert "Thursday 3 September at 16:27 UTC" in part["message"]
        assert "usage_limit_reached" not in part["message"]

    def test_a_gateway_built_for_a_lease_names_its_account(self) -> None:
        # The service builds the gateway from the lease as an agent session,
        # which carries no credential of its own to name.
        credentials = OAuth2Credentials(
            id="cred-chatgpt-1",
            provider="codex",
            title="ChatGPT",
            access_token=SecretStr("access"),
            scopes=[],
        )
        gateway = gateway_for_lease(
            CodexCredentialLease(credentials, MagicMock()),
            model="gpt-5.6-terra",
            effort="high",
        )
        limit = RateLimitError(
            "usage limit",
            response=httpx.Response(
                429, request=httpx.Request("POST", "https://chatgpt.test")
            ),
            body=None,
        )

        gateway._failure_response(_Failed(error=limit))

        assert gateway.last_failure is not None
        assert gateway.last_failure.credential_id == "cred-chatgpt-1"
