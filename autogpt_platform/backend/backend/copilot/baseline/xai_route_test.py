"""A chat on the user's own xAI key runs on xAI and nothing else.

Its requests carry the user's key to xAI's host, its usage is logged as theirs
and charged to no plan, and without a key it stops instead of falling back to a
model the platform pays for.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Iterator
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_mock
from openai import (
    APIStatusError,
    BadRequestError,
    PermissionDeniedError,
    RateLimitError,
)
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta
from pydantic import SecretStr

from backend.copilot.baseline import service
from backend.copilot.context import set_execution_context
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.model_router import ResolvedModel
from backend.copilot.provider_failure import ProviderFailureKind, classify
from backend.copilot.response_model import StreamError, StreamStatus
from backend.data.model import APIKeyCredentials


class _Stream:
    async def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        base = {
            "id": "c",
            "created": 0,
            "model": "grok",
            "object": "chat.completion.chunk",
        }
        yield ChatCompletionChunk(
            choices=[Choice(index=0, delta=ChoiceDelta(content="Hi"))], **base
        )
        yield ChatCompletionChunk(
            choices=[],
            usage=CompletionUsage(
                prompt_tokens=120, completion_tokens=7, total_tokens=127
            ),
            **base,
        )

    async def close(self) -> None:
        pass


async def _no_answered_cards(*_: object, **__: object) -> AsyncIterator[StreamStatus]:
    return
    yield


@pytest.fixture
def turn_io(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, MagicMock]]:
    monkeypatch.setattr(
        service,
        "config",
        service.config.model_copy(
            update={"use_e2b_sandbox": False, "use_local": False}
        ),
    )
    for name, value in {
        "drain_pending_safe": [],
        "drain_pending_messages": [],
        "resolve_model_route": ResolvedModel(
            model="anthropic/claude-sonnet-4-6", source="env"
        ),
        "_build_system_prompt": ("System prompt", None),
        "download_transcript": None,
        "build_skills_update_notice": "",
        "inject_user_context": "hello",
        "active_mode": None,
        "_fetch_graphiti_context": "",
        "enqueue_conversation_turn": None,
        "persist_and_record_usage": None,
        "upsert_chat_session": None,
    }.items():
        monkeypatch.setattr(service, name, AsyncMock(return_value=value))
    monkeypatch.setattr(service, "resolve_answered", _no_answered_cards)
    mocks = {
        "platform_client": MagicMock(),
        "xai_client": MagicMock(),
        "call": AsyncMock(return_value=_Stream()),
        "usage": service.persist_and_record_usage,
    }
    mocks["xai_client"].return_value.close = AsyncMock()
    monkeypatch.setattr(service, "_get_main_client", mocks["platform_client"])
    monkeypatch.setattr(service, "xai_client", mocks["xai_client"])
    monkeypatch.setattr(service, "call_provider_stream", mocks["call"])
    try:
        yield mocks
    finally:
        set_execution_context(None, None)


def _key() -> APIKeyCredentials:
    return APIKeyCredentials(
        id="cred-xai", provider="xai", api_key=SecretStr("xai-key"), title="k"
    )


async def _run_turn(**kwargs: object) -> list[object]:
    session = ChatSession.new(
        "user-1",
        dry_run=False,
        llm_auth_provider="xai",
        llm_credential_id="cred-xai",
    )
    session.title = "Existing task"
    session.messages.append(ChatMessage(role="user", content="hello"))
    async with asyncio.timeout(10):
        return [
            event
            async for event in service.stream_chat_completion_baseline(
                session.session_id,
                user_id="user-1",
                session=session,
                is_user_message=False,
                **kwargs,
            )
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("tier, model", [(None, "grok-4.3"), ("advanced", "grok-4.7")])
async def test_the_turn_goes_to_xai_on_the_users_key(
    turn_io: dict[str, MagicMock], tier: str | None, model: str
) -> None:
    key = _key()

    events = await _run_turn(xai_credentials=key, model=tier)

    assert not [e for e in events if isinstance(e, StreamError)]
    # One for the history summary and one for the reply, both on this key.
    session_id = turn_io["usage"].await_args.kwargs["session"].session_id
    assert [c.args for c in turn_io["xai_client"].call_args_list] == [
        (key, session_id),
        (key, session_id),
    ]
    turn_io["xai_client"].return_value.__aexit__.assert_awaited_once()
    turn_io["platform_client"].assert_not_called()
    sent = turn_io["call"].await_args.kwargs
    assert sent["client"] is turn_io["xai_client"].return_value
    assert sent["model"] == model
    # None of OpenRouter's or Anthropic's request extensions.
    assert sent["extra_body"] == {}
    assert sent["stream_options"] == {"include_usage": True}
    turn_io["xai_client"].return_value.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_usage_is_logged_as_the_users_and_charged_to_no_plan(
    turn_io: dict[str, MagicMock],
) -> None:
    await _run_turn(xai_credentials=_key())

    logged = turn_io["usage"].await_args.kwargs
    assert logged["provider"] == "xai"
    assert logged["model"] == "grok-4.3"
    assert (logged["prompt_tokens"], logged["completion_tokens"]) == (120, 7)
    assert logged["cost_usd"] is None
    assert logged["charge_plan"] is False
    assert logged["credential_id_override"] == "cred-xai"
    assert logged["extra_metadata"] == {"billing_mode": "user_subscription"}


@pytest.mark.asyncio
async def test_without_a_key_the_turn_stops_before_any_model_is_called(
    turn_io: dict[str, MagicMock],
) -> None:
    events = await _run_turn()

    [error] = [e for e in events if isinstance(e, StreamError)]
    assert error.code == "xai_credential_required"
    turn_io["call"].assert_not_awaited()
    turn_io["platform_client"].assert_not_called()


@pytest.mark.parametrize(
    "cls, status, body, said",
    [
        (BadRequestError, 400, "Incorrect API key provided", "rejected your API key"),
        (PermissionDeniedError, 403, "blocked", "isn't permitted"),
        (RateLimitError, 429, "slow down", "rate limiting your API key"),
    ],
)
def test_an_xai_refusal_is_said_in_words(
    cls: type[APIStatusError], status: int, body: str, said: str
) -> None:
    request = httpx.Request("POST", "https://api.grok.com/v1/chat/completions")
    error = cls("boom", response=httpx.Response(status, request=request), body=body)

    assert said in service._humanize_baseline_error(error, "xai")


@pytest.mark.asyncio
async def test_the_refusal_is_still_said_when_it_cannot_be_saved(
    turn_io: dict[str, MagicMock], mocker: pytest_mock.MockerFixture
) -> None:
    mocker.patch.object(
        service, "upsert_chat_session", AsyncMock(side_effect=ConnectionError)
    )

    events = await _run_turn()

    [error] = [e for e in events if isinstance(e, StreamError)]
    assert error.code == "xai_credential_required"


@pytest.mark.parametrize(
    "cls, status", [(PermissionDeniedError, 403), (RateLimitError, 429)]
)
def test_spent_xai_credits_are_said_to_be_spent(
    cls: type[APIStatusError], status: int
) -> None:
    request = httpx.Request("POST", "https://api.grok.com/v1/chat/completions")
    error = cls(
        "boom",
        response=httpx.Response(status, request=request),
        body={"error": "Your team has used all available credits."},
    )

    assert "out of credits" in service._humanize_baseline_error(error, "xai")
    failure = classify(error, auth_provider="xai")
    assert failure is not None
    assert failure.kind == ProviderFailureKind.USAGE_LIMIT


_CREDITS = (
    "Your team t-1 has either used all available credits or reached its "
    "monthly spending limit. To continue making API requests, please purchase "
    "more credits or raise your spending limit."
)


@pytest.mark.parametrize(
    "body",
    [_CREDITS, {"code": "permission-denied", "error": _CREDITS}],
)
def test_xai_credit_errors_are_passed_through(body: object) -> None:
    request = httpx.Request("POST", "https://api.grok.com/v1/chat/completions")
    error = PermissionDeniedError(
        "boom", response=httpx.Response(403, request=request), body=body
    )

    said = service._humanize_baseline_error(error, "xai")

    assert said.startswith("Your xAI account is out of credits")
    assert said.endswith(f"xAI said: “{_CREDITS}”")


@pytest.mark.parametrize(
    "seconds, said", [("1", "1 second"), ("30", "30 seconds"), ("7200", "2 hours")]
)
def test_the_wait_xai_asks_for_is_passed_on(seconds: str, said: str) -> None:
    request = httpx.Request("POST", "https://api.grok.com/v1/chat/completions")
    response = httpx.Response(429, headers={"retry-after": seconds}, request=request)
    error = RateLimitError("boom", response=response, body="Too many requests")

    message = service._humanize_baseline_error(error, "xai")

    assert f"Try again in about {said}." in message
    assert message.endswith("xAI said: “Too many requests”")


@pytest.mark.asyncio
async def test_a_chats_requests_carry_its_id_so_xai_can_cache_its_prompt(
    turn_io: dict[str, MagicMock],
) -> None:
    await _run_turn(xai_credentials=_key())

    session_id = turn_io["usage"].await_args.kwargs["session"].session_id
    turn_io["xai_client"].assert_called_with(_key(), session_id)


@pytest.mark.asyncio
async def test_usage_is_still_logged_when_the_client_will_not_close(
    turn_io: dict[str, MagicMock],
) -> None:
    turn_io["xai_client"].return_value.close.side_effect = RuntimeError("closing")

    await _run_turn(xai_credentials=_key())

    turn_io["usage"].assert_awaited_once()


@pytest.mark.asyncio
async def test_history_is_compacted_below_xais_long_context_price(
    mocker: pytest_mock.MockerFixture,
) -> None:
    compress = mocker.patch.object(
        service, "compress_context", AsyncMock(side_effect=ValueError("stop here"))
    )
    messages = [ChatMessage(role="user", content=str(i)) for i in range(3)]

    with contextlib.suppress(ValueError):
        await service._compress_session_messages(messages, "grok-4.3", MagicMock())

    assert compress.await_args_list[0].kwargs["target_tokens"] == (
        service.compaction_target_for_window(180_000)
    )


def test_a_team_with_no_credits_at_all_is_told_it_is_out_of_credits() -> None:
    body = {
        "error": "Your newly created team doesn't have any credits or licenses yet."
    }
    error = PermissionDeniedError(
        "403",
        response=httpx.Response(403, request=httpx.Request("POST", "https://x")),
        body=body,
    )

    assert "out of credits" in service._humanize_baseline_error(error, "xai")
