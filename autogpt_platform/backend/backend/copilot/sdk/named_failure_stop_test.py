"""A failure the Codex gateway named, and no retry can clear, ends the turn.

By the time it reaches the CLI's error text, a spent ChatGPT quota or an
expired login reads like a passing glitch, a 429 or "rate limit", and the
turn used to relaunch the CLI to ask again. Each test runs
``stream_chat_completion_sdk`` for real against a scripted CLI, with the real
gateway naming the failure as it answers the CLI's request.
"""

import contextlib
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock
from claude_agent_sdk.types import AssistantMessageError
from openai import (
    AuthenticationError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
from pydantic import SecretStr

from backend.copilot.constants import COPILOT_ERROR_PREFIX
from backend.copilot.markers import provider_failure_of
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.rate_limit import UserPaywalledError
from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamError,
    StreamProviderFailure,
    StreamStatus,
    StreamTextDelta,
)
from backend.copilot.sdk import service as sdk_service
from backend.copilot.sdk.codex_compat_gateway import CodexAnthropicGateway, _Failed
from backend.data.model import OAuth2Credentials
from backend.integrations.codex.transport import (
    CodexCredentialIntegrityError,
    CodexCredentialLease,
)

from .retry_scenarios_test import _make_sdk_patches

_SVC = "backend.copilot.sdk.service"
_MODEL = "gpt-5.6-terra"
_CREDENTIAL_ID = "cred-chatgpt-1"
_RESETS_AT = 1796587534

Step = AssistantMessage | ResultMessage | Callable[[], None]


def _api_error(cls: type, status: int, body: object = None) -> Exception:
    request = httpx.Request("POST", "https://chatgpt.com/backend-api/codex/responses")
    return cls(
        f"Error code: {status}",
        response=httpx.Response(status, request=request),
        body=body,
    )


_SPENT_QUOTA = _api_error(
    RateLimitError,
    429,
    {"type": "usage_limit_reached", "resets_at": _RESETS_AT},
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal, cli_reports",
    # The CLI's own words for each, as its error category says them.
    [
        pytest.param(
            _SPENT_QUOTA,
            ("rate_limit", "API Error: Request rejected (429)"),
            id="usage",
        ),
        pytest.param(
            _api_error(AuthenticationError, 401),
            ("authentication_failed", "API Error: 401 Unauthorized"),
            id="auth_expired",
        ),
        pytest.param(
            CodexCredentialIntegrityError("bad"),
            ("authentication_failed", "API Error: 401 Unauthorized"),
            id="invalid_credential",
        ),
        pytest.param(
            _api_error(PermissionDeniedError, 403),
            ("invalid_request", "API Error: 403 Forbidden"),
            id="policy_denied",
        ),
        pytest.param(
            _api_error(NotFoundError, 404),
            ("invalid_request", "API Error: 404 Not Found"),
            id="model_unavailable",
        ),
        pytest.param(
            UserPaywalledError("A plan is required"),
            ("billing_error", "API Error: 402 Payment Required"),
            id="entitlement_required",
        ),
    ],
)
async def test_a_failure_no_retry_clears_ends_the_turn_as_itself(
    refusal: Exception, cli_reports: tuple[str, str]
) -> None:
    turn = _Turn()
    category, text = cli_reports

    await turn.run([[turn.gateway_refuses(refusal), _api_error_reply(category, text)]])

    assert len(turn.launched) == 1
    assert not _retry_notices(turn.events)
    named = turn.gateway.last_failure
    assert named is not None and not named.retryable
    _assert_told_as_itself(turn, named.as_part())


@pytest.mark.asyncio
async def test_a_failure_the_cli_raises_ends_the_turn_as_the_gateways() -> None:
    """However the attempt surfaces it, no retry and no compaction."""
    turn = _Turn()

    def cli_exits() -> None:
        raise RuntimeError("Command failed with exit code 1: 429 rate limit")

    await turn.run([[turn.gateway_refuses(_SPENT_QUOTA), cli_exits]])

    assert len(turn.launched) == 1
    named = turn.gateway.last_failure
    assert named is not None
    _assert_told_as_itself(turn, named.as_part())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal",
    [
        pytest.param(_api_error(InternalServerError, 503), id="overloaded"),
        pytest.param(
            _api_error(RateLimitError, 429, {"type": "rate_limit_exceeded"}),
            id="short-rate-limit",
        ),
    ],
)
async def test_a_passing_failure_is_still_retried(refusal: Exception) -> None:
    turn = _Turn()
    failed = [turn.gateway_refuses(refusal), _api_error_reply("rate_limit", "429")]

    await turn.run([failed, _reply()])

    assert len(turn.launched) == 2
    assert _retry_notices(turn.events)
    assert not [e for e in turn.events if isinstance(e, StreamError)]
    assert [e for e in turn.events if isinstance(e, StreamTextDelta)]


def _assert_told_as_itself(turn: "_Turn", envelope: dict[str, Any]) -> None:
    """Named live and on reload, with no Try Again that cannot work."""
    errors = [e for e in turn.events if isinstance(e, StreamError)]
    envelopes = [e for e in turn.events if isinstance(e, StreamProviderFailure)]
    assert [e.code for e in errors] == [envelope["kind"]]
    assert [e.failure for e in envelopes] == [envelope]
    assert turn.events.index(envelopes[0]) < turn.events.index(errors[0])
    assert errors[0].errorText == envelope["message"]
    marker = turn.session.messages[-1]
    assert marker.content == f"{COPILOT_ERROR_PREFIX} {envelope['message']}"
    assert provider_failure_of(marker) == envelope


class _Turn:
    """One Codex turn on a scripted CLI, behind a real gateway that names
    each failure as it answers the CLI's request."""

    def __init__(self) -> None:
        self.gateway = CodexAnthropicGateway(
            agent_session=MagicMock(), credential_id=_CREDENTIAL_ID, model=_MODEL
        )
        self.session = ChatSession(
            session_id="named-failure-session",
            user_id="test-user",
            usage=[],
            started_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            messages=[ChatMessage(role="user", content="hello")],
            title="Named failures",
        )
        self.launched: list[Any] = []
        self.events: list[StreamBaseResponse] = []
        self._scripts: list[list[Step]] = []

    def gateway_refuses(self, error: BaseException) -> Callable[[], None]:
        """A step: the gateway answers the CLI's request with ``error``."""
        return lambda: self._refuse(error)

    def _refuse(self, error: BaseException) -> None:
        self.gateway._failure_response(_Failed(error=error))

    async def run(self, scripts: list[list[Step]]) -> None:
        self._scripts = scripts
        lease = CodexCredentialLease(
            OAuth2Credentials(
                id=_CREDENTIAL_ID,
                provider="codex",
                title="ChatGPT",
                access_token=SecretStr("test"),
                scopes=[],
            ),
            MagicMock(),
        )
        with contextlib.ExitStack() as stack:
            for target, kwargs in _make_sdk_patches(
                self.session,
                original_transcript="",
                compacted_transcript=None,
                client_side_effect=self._launch,
            ):
                stack.enter_context(patch(target, **kwargs))
            for name, value in (
                ("inject_user_context", None),
                ("build_session_context", ""),
                ("first_message_expert_context", ""),
                ("build_skills_update_notice", None),
                ("capture_chat_turn", None),
                ("resolve_codex_model_route", (_MODEL, None, "env")),
            ):
                stack.enter_context(
                    patch(f"{_SVC}.{name}", new_callable=AsyncMock, return_value=value)
                )
            stack.enter_context(
                patch(f"{_SVC}.resolve_answered", new=_no_answered_cards)
            )
            stack.enter_context(
                patch(f"{_SVC}.gateway_for_lease", return_value=self.gateway)
            )
            stack.enter_context(
                patch(f"{_SVC}._compute_transient_backoff", return_value=0)
            )
            stream = sdk_service.stream_chat_completion_sdk(
                session_id=self.session.session_id,
                message="hello",
                is_user_message=True,
                user_id=self.session.user_id,
                session=self.session,
                credential_lease=lease,
            )
            async for event in stream:
                self.events.append(event)
            await stream.aclose()

    def _launch(self, *_: Any, options: Any, **__: Any) -> AsyncMock:
        script = self._scripts[min(len(self.launched), len(self._scripts) - 1)]
        self.launched.append(options)

        async def receive() -> AsyncIterator[AssistantMessage | ResultMessage]:
            for step in script:
                if callable(step):
                    step()
                else:
                    yield step

        client = MagicMock()
        client.query = AsyncMock()
        client.receive_response = receive
        context = AsyncMock()
        context.__aenter__.return_value = client
        context.__aexit__.return_value = None
        return context


def _api_error_reply(category: AssistantMessageError, text: str) -> AssistantMessage:
    """How the bundled CLI reports an API error once it stops retrying."""
    return AssistantMessage(
        content=[TextBlock(text=text)], model=_MODEL, error=category
    )


def _reply() -> list[Step]:
    return [
        AssistantMessage(content=[TextBlock(text="Hello there")], model=_MODEL),
        ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=False,
            num_turns=1,
            session_id="named-failure-session",
            usage={"input_tokens": 10, "output_tokens": 5},
            total_cost_usd=0.0,
            result="Hello there",
        ),
    ]


async def _no_answered_cards(*_: Any, **__: Any) -> AsyncIterator[Any]:
    return
    yield


def _retry_notices(events: list[StreamBaseResponse]) -> list[str]:
    """The "retrying in Ns" notices the person saw."""
    return [
        e.message
        for e in events
        if isinstance(e, StreamStatus) and "retrying" in e.message
    ]
