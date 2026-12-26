"""Tests for ``util.llm.providers.call_provider``.

These tests mock each provider's SDK at its construction point so the
test suite never makes a real network call. The goal is to lock in
that ``call_provider`` dispatches to the right SDK with the right
arguments, and that the normalized ``ProviderResponse`` carries the
fields each provider exposes.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import gzip
import json
import socket
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Literal, Self
from unittest.mock import AsyncMock, MagicMock, patch

import anthropic
import httpx
import openai
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from pydantic import ValidationError

from backend.data.llm_registry.catalog import get_catalog
from backend.util import egress_proxy
from backend.util.llm import providers as providers_mod
from backend.util.llm.http_attempts import record_http_request, record_http_response
from backend.util.llm.providers import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    FAST_FAIL_TIMEOUT_SECONDS,
    NO_REASONING_MAX_TOKENS,
    SMALL_CALL_REASONING_FLOOR,
    ProviderResponse,
    _anthropic_accepts_temperature,
    _is_temperature_deprecation_error,
    anthropic_accepts_forced_tool_choice,
    call_provider,
    call_provider_openai_compat_sync,
    is_forced_tool_choice_rejection,
    request_timeout,
    small_call_anthropic_thinking,
    small_call_openai_reasoning,
    small_call_reasoning,
)
from backend.util.request import ResponseTooLargeError, parse_url
from backend.util.settings import Config, Settings


def _msg(role: str, content: str) -> dict:
    return {"role": role, "content": content}


# ---------------------------------------------------------------------------
# Execution mode gating
# ---------------------------------------------------------------------------


class TestExecutionModeStubs:
    """Flex mode + batch-on-non-Anthropic raise NotImplementedError until
    later steps land. Pinning this keeps the contract honest: callers
    that opt in early get a loud failure, not silent fallback to sync.

    Anthropic batch lands in Step 4 (this commit) — see
    ``TestBatchSubmission`` below for its tests.
    """

    @pytest.mark.asyncio
    async def test_batch_mode_on_openai_raises_not_implemented(self):
        with pytest.raises(NotImplementedError, match="OpenAI batch"):
            await call_provider(
                provider="openai",
                model="gpt-4o",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                execution_mode="batch",
                custom_id="probe",
            )

    @pytest.mark.asyncio
    async def test_batch_mode_on_groq_raises_not_implemented(self):
        with pytest.raises(NotImplementedError, match="provider='anthropic'"):
            await call_provider(
                provider="groq",
                model="mixtral",
                api_key="x",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                execution_mode="batch",
                custom_id="probe",
            )

    @pytest.mark.asyncio
    async def test_batch_mode_requires_custom_id(self):
        with pytest.raises(ValueError, match="custom_id"):
            await call_provider(
                provider="anthropic",
                model="claude-sonnet-4-6",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                execution_mode="batch",
            )

    @pytest.mark.asyncio
    async def test_flex_mode_passes_service_tier_to_openai_responses(self):
        """OpenAI native exposes ``service_tier="flex"`` via the Responses
        API. The helper must inject it via ``extra_body`` so the SDK
        forwards it on payloads even on SDK versions that don't surface
        ``service_tier`` as a typed kwarg."""
        from backend.util.llm.providers import _call_openai_responses

        captured: dict[str, object] = {}

        class _StubResponses:
            async def create(self, **kwargs):
                captured.update(kwargs)
                resp = MagicMock()
                resp.output = []
                resp.usage = MagicMock(input_tokens=1, output_tokens=1)
                return resp

        class _StubClient:
            def __init__(self, *args, **kwargs):
                self.responses = _StubResponses()

        with patch(
            "backend.util.llm.providers.openai.AsyncOpenAI", new=_StubClient
        ), patch(
            "backend.util.llm.providers.extract_responses_content",
            return_value="",
        ), patch(
            "backend.util.llm.providers.extract_responses_tool_calls",
            return_value=[],
        ), patch(
            "backend.util.llm.providers.extract_responses_usage",
            return_value=(1, 1),
        ), patch(
            "backend.util.llm.providers.extract_responses_reasoning",
            return_value=None,
        ):
            await _call_openai_responses(
                model="gpt-4o",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                temperature=None,
                tools=None,
                force_json_output=False,
                parallel_tool_calls=False,
                timeout_seconds=30.0,
                service_tier="flex",
            )

        assert captured.get("extra_body") == {"service_tier": "flex"}

    @pytest.mark.asyncio
    async def test_no_service_tier_passes_none_extra_body_not_omit_sentinel(self):
        """Sentry AUTOGPT-SERVER-99S: ``extra_body=openai.omit`` crashes the
        real SDK — ``make_request_options`` only checks ``is not None``, so
        the Omit sentinel lands in ``options.extra_json`` and
        ``_merge_mappings`` raises ``TypeError: 'Omit' object is not a
        mapping`` on EVERY plain OpenAI Responses call (no service_tier).
        ``omit`` is only valid for typed params; ``extra_body``'s absent
        value is ``None``."""
        from backend.util.llm.providers import _call_openai_responses

        captured: dict[str, object] = {}

        class _StubResponses:
            async def create(self, **kwargs):
                captured.update(kwargs)
                resp = MagicMock()
                resp.output = []
                resp.usage = MagicMock(input_tokens=1, output_tokens=1)
                return resp

        class _StubClient:
            def __init__(self, *args, **kwargs):
                self.responses = _StubResponses()

        with patch(
            "backend.util.llm.providers.openai.AsyncOpenAI", new=_StubClient
        ), patch(
            "backend.util.llm.providers.extract_responses_content",
            return_value="",
        ), patch(
            "backend.util.llm.providers.extract_responses_tool_calls",
            return_value=[],
        ), patch(
            "backend.util.llm.providers.extract_responses_usage",
            return_value=(1, 1),
        ), patch(
            "backend.util.llm.providers.extract_responses_reasoning",
            return_value=None,
        ):
            await _call_openai_responses(
                model="gpt-4o",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                temperature=None,
                tools=None,
                force_json_output=False,
                parallel_tool_calls=False,
                timeout_seconds=30.0,
                service_tier=None,
            )

        assert captured.get("extra_body") is None

    @pytest.mark.asyncio
    async def test_flex_mode_passes_service_tier_via_openrouter_extra_body(
        self,
    ):
        """OpenRouter forwards ``service_tier`` to OpenAI/Google upstreams
        via ``extra_body``. The merge with the OpenRouter-extras
        ``usage.include`` block must keep both keys — neither overrides
        the other."""
        from backend.util.llm.providers import _call_openai_compat

        captured: dict[str, object] = {}

        class _StubCompletions:
            async def create(self, **kwargs):
                captured.update(kwargs)
                msg = MagicMock()
                msg.content = ""
                choice = MagicMock()
                choice.message = msg
                choice.finish_reason = "stop"
                resp = MagicMock()
                resp.choices = [choice]
                resp.usage = MagicMock(prompt_tokens=1, completion_tokens=1)
                return resp

        class _StubClient:
            def __init__(self, *args, **kwargs):
                self.chat = SimpleNamespace(completions=_StubCompletions())

        with patch(
            "backend.util.llm.providers.openai.AsyncOpenAI", new=_StubClient
        ), patch(
            "backend.util.llm.providers._extract_openai_compat_cache_tokens",
            return_value=(0, 0),
        ), patch(
            "backend.util.llm.providers.extract_openai_tool_calls",
            return_value=None,
        ), patch(
            "backend.util.llm.providers.extract_openai_reasoning",
            return_value=None,
        ), patch(
            "backend.util.llm.providers.extract_openrouter_cost",
            return_value=None,
        ):
            await _call_openai_compat(
                base_url="https://openrouter.ai/api/v1",
                model="openai/gpt-4o",
                api_key="ork-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                temperature=None,
                tools=None,
                force_json_output=False,
                parallel_tool_calls=False,
                timeout_seconds=30.0,
                include_openrouter_extras=True,
                service_tier="flex",
            )

        extra_body = captured.get("extra_body")
        assert isinstance(extra_body, dict)
        assert extra_body.get("service_tier") == "flex"
        # OpenRouter cost-include must survive the merge — losing it
        # silently disables cost-based rate limiting on flex turns.
        assert extra_body.get("usage") == {"include": True}

    @pytest.mark.asyncio
    async def test_flex_mode_falls_through_to_sync_for_unsupported_provider(
        self, caplog
    ):
        """Anthropic + Groq + the open-weight gateways have no flex tier.
        Callers must get a sync execution instead of a hard error, with
        a log line so the dashboard can surface the silent fallback."""
        sync_mock = AsyncMock(
            return_value=MagicMock(
                content="ok",
                prompt_tokens=1,
                completion_tokens=1,
            )
        )
        with patch(
            "backend.util.llm.providers._dispatch_sync", new=sync_mock
        ), caplog.at_level("WARNING"):
            await call_provider(
                provider="anthropic",
                model="claude-sonnet-4-6",
                api_key="sk-ant-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                execution_mode="flex",
            )
        sync_mock.assert_awaited_once()
        assert sync_mock.call_args.kwargs.get("service_tier") is None
        assert any(
            "execution_mode='flex' requested for provider=anthropic" in rec.message
            for rec in caplog.records
        )


# ---------------------------------------------------------------------------
# Unsupported provider
# ---------------------------------------------------------------------------


class TestUnsupportedProvider:
    @pytest.mark.asyncio
    async def test_raises_value_error_with_provider_name(self):
        with pytest.raises(ValueError, match="Unsupported LLM provider"):
            await call_provider(
                provider="made_up_provider",  # type: ignore[arg-type]
                model="x",
                api_key="x",
                messages=[_msg("user", "hi")],
                max_tokens=10,
            )


# ---------------------------------------------------------------------------
# OpenAI Responses API
# ---------------------------------------------------------------------------


class TestOpenAIResponses:
    @pytest.mark.asyncio
    async def test_dispatches_to_openai_responses_create(self):
        fake_response = SimpleNamespace()  # extractors are also mocked

        async_create = AsyncMock(return_value=fake_response)
        fake_client = SimpleNamespace(responses=SimpleNamespace(create=async_create))

        with (
            patch(
                "backend.util.llm.providers.openai.AsyncOpenAI",
                return_value=fake_client,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_tool_calls",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_content",
                return_value="hello world",
            ),
            patch(
                "backend.util.llm.providers.extract_responses_reasoning",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_usage",
                return_value=(11, 22),
            ),
        ):
            result = await call_provider(
                provider="openai",
                model="gpt-4o",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=1000,
            )

        assert isinstance(result, ProviderResponse)
        assert result.content == "hello world"
        assert result.prompt_tokens == 11
        assert result.completion_tokens == 22
        async_create.assert_awaited_once()
        kwargs = async_create.call_args.kwargs
        assert kwargs["model"] == "gpt-4o"
        assert kwargs["max_output_tokens"] == 1000
        assert kwargs["store"] is False

    @pytest.mark.asyncio
    async def test_requests_encrypted_reasoning_content_with_store_false(self):
        """Reasoning models (gpt-5*, o3*) emit ``reasoning`` items that the
        orchestrator re-inlines verbatim on the next turn. With ``store=False``
        those items are not persisted on OpenAI's servers, so re-sending them
        by id 404s ("Item with id 'rs_...' not found"). The fix keeps
        ``store=False`` but asks OpenAI to return the reasoning items'
        ``encrypted_content`` so they can be replayed inline on the next call.

        See OPEN-3187.
        """
        fake_response = SimpleNamespace()  # extractors are also mocked

        async_create = AsyncMock(return_value=fake_response)
        fake_client = SimpleNamespace(responses=SimpleNamespace(create=async_create))

        with (
            patch(
                "backend.util.llm.providers.openai.AsyncOpenAI",
                return_value=fake_client,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_tool_calls",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_content",
                return_value="hello world",
            ),
            patch(
                "backend.util.llm.providers.extract_responses_reasoning",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_usage",
                return_value=(11, 22),
            ),
        ):
            await call_provider(
                provider="openai",
                model="gpt-5-2025-08-07",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=100,
            )

        kwargs = async_create.call_args.kwargs
        # store must stay False — state is replayed client-side, never
        # persisted on OpenAI's servers.
        assert kwargs["store"] is False
        # The encrypted blob is what lets a store=false reasoning item be
        # replayed inline on the next turn instead of looked up by id.
        assert "reasoning.encrypted_content" in kwargs["include"]


# ---------------------------------------------------------------------------
# Anthropic Messages API
# ---------------------------------------------------------------------------


class TestAnthropicMessages:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "answer, expected",
        [
            (anthropic.types.TextBlock(type="text", text="ok"), "ok"),
            (
                anthropic.types.ToolUseBlock(
                    type="tool_use", id="tool-1", name="answer", input={"value": 42}
                ),
                "answer",
            ),
        ],
    )
    async def test_preserves_response_after_thinking(self, answer, expected):
        response = anthropic.types.Message(
            id="msg-1",
            type="message",
            role="assistant",
            model="claude-opus-5",
            content=[
                anthropic.types.ThinkingBlock(
                    type="thinking", thinking="reasoning", signature="signature"
                ),
                answer,
            ],
            stop_reason="tool_use" if answer.type == "tool_use" else "end_turn",
            usage=anthropic.types.Usage(input_tokens=5, output_tokens=7),
        )
        async_create = AsyncMock(return_value=response)
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=SimpleNamespace(messages=SimpleNamespace(create=async_create)),
        ):
            result = await call_provider(
                provider="anthropic",
                model="claude-opus-5",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=200,
            )
        assert isinstance(result, ProviderResponse)
        assert result.content == expected
        assert result.stop_reason == response.stop_reason
        assert result.reasoning == "reasoning"
        assert result.completion_tokens == 7
        if answer.type == "tool_use":
            assert result.tool_calls is not None
            assert result.tool_calls[0].function.arguments == '{"value": 42}'

    @pytest.mark.asyncio
    async def test_dispatches_to_anthropic_messages_create_and_normalizes_usage(
        self,
    ):
        fake_usage = SimpleNamespace(
            input_tokens=5,
            output_tokens=7,
            cache_read_input_tokens=3,
            cache_creation_input_tokens=2,
        )
        fake_text_block = SimpleNamespace(type="text", text="ok")
        fake_response = SimpleNamespace(
            content=[fake_text_block],
            usage=fake_usage,
            stop_reason="end_turn",
        )

        async_create = AsyncMock(return_value=fake_response)
        fake_client = SimpleNamespace(messages=SimpleNamespace(create=async_create))

        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            result = await call_provider(
                provider="anthropic",
                model="claude-sonnet-4-6",
                api_key="sk-test",
                messages=[
                    _msg("system", "you are helpful"),
                    _msg("user", "hi"),
                ],
                max_tokens=2000,
                temperature=0.3,
            )

        assert isinstance(result, ProviderResponse)
        assert result.content == "ok"
        assert result.prompt_tokens == 5
        assert result.completion_tokens == 7
        assert result.cache_read_tokens == 3
        assert result.cache_creation_tokens == 2

        kwargs = async_create.call_args.kwargs
        assert kwargs["model"] == "claude-sonnet-4-6"
        assert kwargs["max_tokens"] == 2000
        assert kwargs["temperature"] == 0.3
        # System prompt wrapped in a cache-controlled text block.
        assert isinstance(kwargs["system"], list)
        assert kwargs["system"][0]["text"] == "you are helpful"
        assert kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}

    @pytest.mark.asyncio
    async def test_omits_system_field_for_whitespace_only_prompt(self):
        """Anthropic rejects empty text blocks (HTTP 400). For
        whitespace-only system content we must omit the field entirely."""
        fake_usage = SimpleNamespace(input_tokens=1, output_tokens=1)
        fake_response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="x")],
            usage=fake_usage,
            stop_reason="end_turn",
        )
        async_create = AsyncMock(return_value=fake_response)
        fake_client = SimpleNamespace(messages=SimpleNamespace(create=async_create))
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            await call_provider(
                provider="anthropic",
                model="claude-sonnet-4-6",
                api_key="sk-test",
                messages=[_msg("system", "   "), _msg("user", "hi")],
                max_tokens=10,
            )
        assert "system" not in async_create.call_args.kwargs

    @pytest.mark.asyncio
    async def test_passes_tool_choice_when_provided(self):
        """Tool-use forced output relies on tool_choice making it into
        create_kwargs. If this is dropped, the model is free to emit prose."""
        fake_response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="x")],
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            stop_reason="end_turn",
        )
        async_create = AsyncMock(return_value=fake_response)
        fake_client = SimpleNamespace(messages=SimpleNamespace(create=async_create))
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            await call_provider(
                provider="anthropic",
                model="claude-sonnet-4-6",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                tool_choice={"type": "tool", "name": "submit_dream_ops"},
            )
        assert async_create.call_args.kwargs["tool_choice"] == {
            "type": "tool",
            "name": "submit_dream_ops",
        }

    @pytest.mark.asyncio
    async def test_raises_when_content_empty(self):
        fake_response = SimpleNamespace(
            content=[],
            usage=SimpleNamespace(input_tokens=1, output_tokens=0),
            stop_reason="end_turn",
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=SimpleNamespace(
                messages=SimpleNamespace(create=AsyncMock(return_value=fake_response))
            ),
        ):
            with pytest.raises(ValueError, match="No content"):
                await call_provider(
                    provider="anthropic",
                    model="claude-sonnet-4-6",
                    api_key="sk-test",
                    messages=[_msg("user", "hi")],
                    max_tokens=10,
                )


# ---------------------------------------------------------------------------
# Groq
# ---------------------------------------------------------------------------


class TestGroq:
    @pytest.mark.asyncio
    async def test_rejects_tools_param(self):
        """Groq SDK doesn't support tool calling; pin the error so we
        don't silently strip tools and surprise callers."""
        with pytest.raises(ValueError, match="Groq does not support tools"):
            await call_provider(
                provider="groq",
                model="mixtral-8x7b",
                api_key="x",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                tools=[{"name": "x", "parameters": {}}],
            )

    @pytest.mark.asyncio
    async def test_dispatches_with_response_format_when_force_json(self):
        fake_usage = SimpleNamespace(prompt_tokens=4, completion_tokens=6)
        fake_message = SimpleNamespace(content="{}")
        fake_choice = SimpleNamespace(message=fake_message)
        fake_response = SimpleNamespace(choices=[fake_choice], usage=fake_usage)
        async_create = AsyncMock(return_value=fake_response)
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=async_create))
        )
        with patch(
            "groq.AsyncGroq",
            return_value=fake_client,
        ):
            result = await call_provider(
                provider="groq",
                model="mixtral-8x7b",
                api_key="x",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                force_json_output=True,
            )

        assert result.content == "{}"
        assert result.prompt_tokens == 4
        assert result.completion_tokens == 6
        kwargs = async_create.call_args.kwargs
        assert kwargs["response_format"] == {"type": "json_object"}


# ---------------------------------------------------------------------------
# OpenAI-compat (OpenRouter, Llama API, AI/ML, v0)
# ---------------------------------------------------------------------------


def _fake_openai_chat_response(
    content: str,
    prompt: int,
    completion: int,
    *,
    cost: float | None = None,
    finish_reason: str = "stop",
) -> SimpleNamespace:
    usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        model_extra={"cost": cost} if cost is not None else None,
    )
    message = SimpleNamespace(content=content, tool_calls=None)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


class TestOpenRouter:
    @pytest.mark.asyncio
    async def test_dispatches_with_openrouter_extras(self):
        fake_response = _fake_openai_chat_response(
            "hello", prompt=10, completion=5, cost=0.0123
        )
        async_create = AsyncMock(return_value=fake_response)
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=async_create))
        )
        with (
            patch(
                "backend.util.llm.providers.openai.AsyncOpenAI",
                return_value=fake_client,
            ),
            patch(
                "backend.util.llm.providers.extract_openai_reasoning",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_openai_tool_calls",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_openrouter_cost",
                return_value=0.0123,
            ),
        ):
            result = await call_provider(
                provider="open_router",
                model="anthropic/claude-sonnet-4-6",
                api_key="sk-or-test",
                messages=[_msg("user", "hi")],
                max_tokens=100,
            )

        assert result.content == "hello"
        assert result.cost_usd == 0.0123
        kwargs = async_create.call_args.kwargs
        # OpenRouter-specific extras must be present so the response
        # carries cost data.
        assert kwargs["extra_body"] == {"usage": {"include": True}}
        assert "HTTP-Referer" in kwargs["extra_headers"]


def _compat_client(create, base_url: str = "https://api.openai.com/v1/"):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        base_url=httpx.URL(base_url),
    )


class TestSmallCallNativeReasoning:
    """On the native OpenAI and Anthropic paths, a small call asks each model
    that reasons or thinks by default for its least reasoning. Reasoning counts against
    the cap, so without it AI Condition's 16-token call can come back empty. A
    model with no entry gets room to reason instead."""

    @pytest.mark.parametrize(
        ("model", "max_tokens", "expected"),
        [
            ("gpt-6-luna", 16, ({"effort": "none"}, 16)),
            ("gpt-6.1-terra", 16, ({"effort": "none"}, 16)),
            (
                "gpt-5.6-sol",
                NO_REASONING_MAX_TOKENS,
                ({"effort": "none"}, NO_REASONING_MAX_TOKENS),
            ),
            # Rejects none and minimal: low, with room to reason first.
            ("gpt-6.1-sol", 16, ({"effort": "low"}, SMALL_CALL_REASONING_FLOOR)),
            ("gpt-6.2-sol", 16, ({"effort": "low"}, SMALL_CALL_REASONING_FLOOR)),
            # A bigger call keeps the model's default effort.
            (
                "gpt-6.1-sol",
                NO_REASONING_MAX_TOKENS + 1,
                (None, NO_REASONING_MAX_TOKENS + 1),
            ),
            # A model with no entry keeps its own effort, with room to reason.
            ("gpt-6.3-astra", 16, (None, SMALL_CALL_REASONING_FLOOR)),
            ("gpt-7-new", NO_REASONING_MAX_TOKENS, (None, SMALL_CALL_REASONING_FLOOR)),
            # Effort defaults to none: sent nothing, and keeps its cap, dated
            # or not.
            ("gpt-5.4-2026-03-05", 16, (None, 16)),
            ("gpt-5.4", 16, (None, 16)),
            ("gpt-5.4-mini-2026-03-17", 16, (None, 16)),
            ("gpt-4o", 16, (None, 16)),
            ("gpt-4.1-mini-2025-04-14", 16, (None, 16)),
            # A dated snapshot asks for the least effort its model takes.
            (
                "gpt-6.1-sol-2026-11-20",
                16,
                ({"effort": "low"}, SMALL_CALL_REASONING_FLOOR),
            ),
        ],
    )
    def test_openai_least_effort_per_model(
        self, model: str, max_tokens: int, expected: tuple
    ):
        assert small_call_openai_reasoning(model, max_tokens) == expected

    @pytest.mark.parametrize(
        ("ceiling", "cap"), [(288, 288), (100_000, SMALL_CALL_REASONING_FLOOR)]
    )
    def test_the_openai_floor_stays_inside_the_window(self, ceiling: int, cap: int):
        assert small_call_openai_reasoning("gpt-6.1-sol", 16, ceiling) == (
            {"effort": "low"},
            cap,
        )
        assert small_call_openai_reasoning("gpt-6.3-astra", 16, ceiling) == (
            None,
            cap,
        )

    def test_every_enabled_model_has_room_for_the_floor(self):
        """Callers that pass no ceiling send the floor as it is, so a model that
        can't write that much would refuse the call."""
        too_small = [
            m.slug
            for m in get_catalog().models
            if m.is_enabled
            and m.provider in ("openai", "anthropic", "open_router")
            and m.max_output_tokens is not None
            and m.max_output_tokens < SMALL_CALL_REASONING_FLOOR
        ]
        assert not too_small

    @pytest.mark.parametrize(
        ("model", "max_tokens", "expected"),
        [
            # Opus 5, Sonnet 5 and Haiku 5.5 could turn thinking off, but then
            # reason in the answer: low effort, with room to think first.
            (
                "claude-opus-5",
                16,
                ({"output_config": {"effort": "low"}}, SMALL_CALL_REASONING_FLOOR),
            ),
            (
                "claude-sonnet-5",
                16,
                ({"output_config": {"effort": "low"}}, SMALL_CALL_REASONING_FLOOR),
            ),
            (
                "claude-haiku-5-5",
                16,
                ({"output_config": {"effort": "low"}}, SMALL_CALL_REASONING_FLOOR),
            ),
            (
                "claude-sonnet-5-5",
                16,
                ({"thinking": {"type": "between_tools"}}, 16),
            ),
            (
                "anthropic/claude-sonnet-5-5",
                NO_REASONING_MAX_TOKENS,
                ({"thinking": {"type": "between_tools"}}, NO_REASONING_MAX_TOKENS),
            ),
            # Thinking can't be turned off: low effort, with room to think first.
            (
                "claude-opus-5-5",
                16,
                ({"output_config": {"effort": "low"}}, SMALL_CALL_REASONING_FLOOR),
            ),
            (
                "claude-fable-5-1",
                NO_REASONING_MAX_TOKENS,
                ({"output_config": {"effort": "low"}}, SMALL_CALL_REASONING_FLOOR),
            ),
            (
                "claude-fable-5-2",
                16,
                ({"output_config": {"effort": "low"}}, SMALL_CALL_REASONING_FLOOR),
            ),
            # A dated snapshot or a dotted name thinks like the model itself.
            (
                "claude-opus-5-5-20270115",
                16,
                ({"output_config": {"effort": "low"}}, SMALL_CALL_REASONING_FLOOR),
            ),
            (
                "anthropic/claude-haiku-5.5",
                16,
                ({"output_config": {"effort": "low"}}, SMALL_CALL_REASONING_FLOOR),
            ),
            # A bigger call keeps the model's default thinking and effort.
            (
                "claude-sonnet-5-5",
                NO_REASONING_MAX_TOKENS + 1,
                ({}, NO_REASONING_MAX_TOKENS + 1),
            ),
            (
                "claude-opus-5-5",
                NO_REASONING_MAX_TOKENS + 1,
                ({}, NO_REASONING_MAX_TOKENS + 1),
            ),
            # Thinking can't be turned off: low effort, with room to think first.
            (
                "claude-sonnet-5-6",
                16,
                ({"output_config": {"effort": "low"}}, SMALL_CALL_REASONING_FLOOR),
            ),
            # Doesn't think unless asked: sent nothing, and keeps its cap.
            ("claude-sonnet-4-6", 16, ({}, 16)),
            ("claude-opus-4-5-20251101", 16, ({}, 16)),
            # No entry: sent nothing, with room to think if it does.
            ("claude-opus-6", 16, ({}, SMALL_CALL_REASONING_FLOOR)),
            (
                "claude-opus-6",
                NO_REASONING_MAX_TOKENS,
                ({}, SMALL_CALL_REASONING_FLOOR),
            ),
        ],
    )
    def test_anthropic_thinking_per_model(
        self, model: str, max_tokens: int, expected: tuple
    ):
        assert small_call_anthropic_thinking(model, max_tokens) == expected

    @pytest.mark.parametrize(
        ("ceiling", "cap"), [(288, 288), (100_000, SMALL_CALL_REASONING_FLOOR)]
    )
    def test_the_anthropic_floor_stays_inside_the_window(self, ceiling: int, cap: int):
        assert small_call_anthropic_thinking("claude-opus-5-5", 16, ceiling) == (
            {"output_config": {"effort": "low"}},
            cap,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "reasoning", "cap"),
        [
            ("gpt-6.1-sol", {"effort": "low"}, SMALL_CALL_REASONING_FLOOR),
            ("gpt-6-luna", {"effort": "none"}, 16),
            ("gpt-7-new", None, SMALL_CALL_REASONING_FLOOR),
            ("gpt-4o", None, 16),
        ],
    )
    async def test_the_openai_request_carries_it(
        self, model: str, reasoning: dict | None, cap: int
    ):
        async_create = AsyncMock(return_value=SimpleNamespace())
        fake_client = SimpleNamespace(responses=SimpleNamespace(create=async_create))
        with (
            patch(
                "backend.util.llm.providers.openai.AsyncOpenAI",
                return_value=fake_client,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_tool_calls",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_content",
                return_value="true",
            ),
            patch(
                "backend.util.llm.providers.extract_responses_reasoning",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_usage",
                return_value=(10, 1),
            ),
        ):
            await call_provider(
                provider="openai",
                model=model,
                api_key="sk-test",
                messages=[_msg("user", "true or false?")],
                max_tokens=16,
            )

        kwargs = async_create.call_args.kwargs
        assert kwargs["max_output_tokens"] == cap
        if reasoning is None:
            assert kwargs["reasoning"] is openai.omit
        else:
            assert kwargs["reasoning"] == reasoning

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "ceiling", "fields", "cap"),
        [
            ("claude-sonnet-5-5", None, {"thinking": {"type": "between_tools"}}, 16),
            (
                "claude-haiku-5-5",
                None,
                {"output_config": {"effort": "low"}},
                SMALL_CALL_REASONING_FLOOR,
            ),
            (
                "claude-opus-5-5",
                None,
                {"output_config": {"effort": "low"}},
                SMALL_CALL_REASONING_FLOOR,
            ),
            # Near a full context window the floor can't pass the room left.
            ("claude-opus-5-5", 288, {"output_config": {"effort": "low"}}, 288),
            ("claude-sonnet-4-6", None, {}, 16),
            ("claude-opus-6", None, {}, SMALL_CALL_REASONING_FLOOR),
            ("claude-opus-6", 288, {}, 288),
        ],
    )
    async def test_the_anthropic_request_carries_it(
        self, model: str, ceiling: int | None, fields: dict, cap: int
    ):
        async_create = AsyncMock(
            return_value=SimpleNamespace(
                content=[SimpleNamespace(type="text", text="true")],
                usage=SimpleNamespace(
                    input_tokens=10,
                    output_tokens=1,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                ),
                stop_reason="end_turn",
            )
        )
        fake_client = SimpleNamespace(messages=SimpleNamespace(create=async_create))
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            await call_provider(
                provider="anthropic",
                model=model,
                api_key="sk-test",
                messages=[_msg("user", "true or false?")],
                max_tokens=16,
                max_tokens_ceiling=ceiling,
            )

        kwargs = async_create.call_args.kwargs
        assert kwargs["max_tokens"] == cap
        assert {k: kwargs[k] for k in ("thinking", "output_config") if k in kwargs} == (
            fields
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("ceiling", "cap"), [(288, 288), (100_000, SMALL_CALL_REASONING_FLOOR)]
    )
    async def test_the_anthropic_request_floor_stays_inside_the_window(
        self, ceiling: int, cap: int
    ):
        async_create = AsyncMock(
            return_value=SimpleNamespace(
                content=[SimpleNamespace(type="text", text="true")],
                usage=SimpleNamespace(
                    input_tokens=10,
                    output_tokens=1,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                ),
                stop_reason="end_turn",
            )
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=SimpleNamespace(messages=SimpleNamespace(create=async_create)),
        ):
            await call_provider(
                provider="anthropic",
                model="claude-sonnet-5-6",
                api_key="sk-test",
                messages=[_msg("user", "true or false?")],
                max_tokens=16,
                max_tokens_ceiling=ceiling,
            )

        assert async_create.call_args.kwargs["max_tokens"] == cap


def _wire_body(model: str, controls: dict) -> bytes:
    if model.startswith("claude"):
        body = {
            "max_tokens": controls.pop("max_tokens", 16),
            "messages": [{"role": "user", "content": "true or false?"}],
            "model": model,
            **controls,
        }
    else:
        body = {
            "include": ["reasoning.encrypted_content"],
            "input": [{"role": "user", "content": "true or false?"}],
            "max_output_tokens": controls.pop("max_output_tokens", 16),
            "model": model,
            **controls,
            "store": False,
        }
    return json.dumps(body, separators=(",", ":")).encode()


class TestSmallCallWireRequest:
    """The exact request body the real SDK clients send for each replacement on
    a 16-token call, as AI Condition makes it."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("provider", "model", "controls"),
        [
            ("openai", "gpt-6-luna", {"reasoning": {"effort": "none"}}),
            ("openai", "gpt-6.1-terra", {"reasoning": {"effort": "none"}}),
            ("openai", "gpt-5.6-sol", {"reasoning": {"effort": "none"}}),
            (
                "openai",
                "gpt-6.1-sol",
                {
                    "max_output_tokens": SMALL_CALL_REASONING_FLOOR,
                    "reasoning": {"effort": "low"},
                },
            ),
            ("anthropic", "claude-sonnet-5-5", {"thinking": {"type": "between_tools"}}),
            *(
                (
                    "anthropic",
                    model,
                    {
                        "max_tokens": SMALL_CALL_REASONING_FLOOR,
                        "output_config": {"effort": "low"},
                    },
                )
                for model in (
                    "claude-opus-5",
                    "claude-sonnet-5",
                    "claude-haiku-5-5",
                    "claude-opus-5-5",
                    "claude-opus-5-6",
                    "claude-sonnet-5-6",
                    "claude-fable-5-1",
                    "claude-fable-5-2",
                )
            ),
        ],
    )
    async def test_the_request_body_on_the_wire(
        self, provider: Literal["openai", "anthropic"], model: str, controls: dict
    ):
        sent: list[bytes] = []

        def reply(request: httpx.Request) -> httpx.Response:
            sent.append(request.content)
            if provider == "anthropic":
                return httpx.Response(
                    200,
                    json={
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [{"type": "text", "text": "true"}],
                        "stop_reason": "end_turn",
                        "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 1},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": "resp_1",
                    "object": "response",
                    "created_at": 0,
                    "model": model,
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_1",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "true",
                                    "annotations": [],
                                }
                            ],
                        }
                    ],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 1,
                        "total_tokens": 11,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens_details": {"reasoning_tokens": 0},
                    },
                    "parallel_tool_calls": False,
                    "tool_choice": "auto",
                    "tools": [],
                },
            )

        # The provider passes its own attempt-logging client; this one replaces it.
        real_openai, real_anthropic = openai.AsyncOpenAI, anthropic.AsyncAnthropic
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            with (
                patch(
                    "backend.util.llm.providers.openai.AsyncOpenAI",
                    lambda **kw: real_openai(**{**kw, "http_client": client}),
                ),
                patch(
                    "backend.util.llm.providers.anthropic.AsyncAnthropic",
                    lambda **kw: real_anthropic(**{**kw, "http_client": client}),
                ),
            ):
                await call_provider(
                    provider=provider,
                    model=model,
                    api_key="sk-test",
                    messages=[_msg("user", "true or false?")],
                    max_tokens=16,
                )

        assert sent == [_wire_body(model, dict(controls))]


class TestSmallCallReasoning:
    """A model's reasoning on OpenRouter counts against ``max_tokens``, so a
    small call on a model that reasons by default asks for its least: none on
    Claude 5, the least effort plus a raised cap on a model in the table. A
    model with no entry keeps its own reasoning, with the raised cap. Bigger
    calls go as they are."""

    @pytest.mark.parametrize(
        ("model", "max_tokens", "off"),
        [
            ("anthropic/claude-haiku-5.5", 16, True),
            ("claude-haiku-5-5", NO_REASONING_MAX_TOKENS, True),
            ("anthropic/claude-sonnet-5", 1024, False),
            ("anthropic/claude-haiku-5.5", NO_REASONING_MAX_TOKENS + 1, False),
            ("anthropic/claude-opus-6", 200, False),
            ("openai/gpt-7-new", 16, False),
        ],
    )
    def test_only_a_small_claude_5_call_turns_reasoning_off(
        self, model: str, max_tokens: int, off: bool
    ):
        if off:
            expected = ({"reasoning": {"enabled": False}}, max_tokens)
        elif max_tokens <= NO_REASONING_MAX_TOKENS:
            expected = ({}, SMALL_CALL_REASONING_FLOOR)
        else:
            expected = ({}, max_tokens)
        assert small_call_reasoning(model, max_tokens) == expected

    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-haiku-4-5",
            "anthropic/claude-sonnet-4.6",
            "anthropic/claude-opus-4.7:nitro",
            "openai/gpt-4o",
            "openai/gpt-4o-mini",
            "openai/gpt-4.1-mini-2025-04-14",
        ],
    )
    def test_a_model_the_native_tables_list_as_not_reasoning_keeps_its_cap(
        self, model: str
    ):
        assert small_call_reasoning(model, 16) == ({}, 16)
        assert small_call_reasoning(model, 200) == ({}, 200)

    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-opus-5-5",
            "anthropic/claude-opus-5.6",
            "anthropic/claude-sonnet-5.6",
            "anthropic/claude-sonnet-5.6:nitro",
        ],
    )
    def test_a_claude_that_always_thinks_gets_low_effort_and_the_floor(
        self, model: str
    ):
        low = {"reasoning": {"effort": "low"}}
        assert small_call_reasoning(model, 16) == (low, SMALL_CALL_REASONING_FLOOR)
        assert small_call_reasoning(model, 16, 288) == (low, 288)
        above = NO_REASONING_MAX_TOKENS + 1
        assert small_call_reasoning(model, above) == ({}, above)

    @pytest.mark.parametrize(
        ("max_tokens", "expected"),
        [
            # AI Condition's call: low effort, and room for the reasoning.
            (16, ({"reasoning": {"effort": "low"}}, SMALL_CALL_REASONING_FLOOR)),
            (
                NO_REASONING_MAX_TOKENS,
                ({"reasoning": {"effort": "low"}}, SMALL_CALL_REASONING_FLOOR),
            ),
            # A normal-size call keeps the model's own reasoning and its cap.
            (NO_REASONING_MAX_TOKENS + 1, ({}, NO_REASONING_MAX_TOKENS + 1)),
            (8192, ({}, 8192)),
        ],
    )
    def test_a_small_mistral_large_4_call_reasons_at_low_effort(
        self, max_tokens: int, expected: tuple
    ):
        assert small_call_reasoning("mistralai/mistral-large-4-0", max_tokens) == (
            expected
        )

    @pytest.mark.parametrize(
        ("ceiling", "cap"),
        [
            # A near-full prompt left 288 tokens: the floor can't go past them.
            (288, 288),
            (1, 16),
            # A short prompt leaves plenty: the full floor.
            (100_000, SMALL_CALL_REASONING_FLOOR),
            (None, SMALL_CALL_REASONING_FLOOR),
        ],
    )
    def test_the_floor_stays_inside_the_window(self, ceiling: int | None, cap: int):
        assert small_call_reasoning("mistralai/mistral-large-4-0", 16, ceiling) == (
            {"reasoning": {"effort": "low"}},
            cap,
        )

    def test_a_routing_variant_reasons_like_its_model(self):
        assert small_call_reasoning("mistralai/mistral-large-4-0:nitro", 16) == (
            {"reasoning": {"effort": "low"}},
            SMALL_CALL_REASONING_FLOOR,
        )

    @pytest.mark.parametrize("effort", ["low", "none"])
    def test_the_floor_applies_only_to_a_model_that_still_reasons(self, effort: str):
        with patch.dict(
            "backend.util.llm.providers._OPENROUTER_LEAST_REASONING_EFFORT",
            {"vendor/new-reasoner": effort},
        ):
            body, cap = small_call_reasoning("vendor/new-reasoner", 16)
        assert body == {"reasoning": {"effort": effort}}
        assert cap == (16 if effort == "none" else SMALL_CALL_REASONING_FLOOR)

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            # Must reason: its lowest effort, and room for the reasoning.
            (
                "google/gemini-3.8-flash",
                ({"reasoning": {"effort": "low"}}, SMALL_CALL_REASONING_FLOOR),
            ),
            (
                "meta/muse-ember",
                ({"reasoning": {"effort": "minimal"}}, SMALL_CALL_REASONING_FLOOR),
            ),
            (
                "sakana/fugu-ultra-v2",
                ({"reasoning": {"effort": "high"}}, SMALL_CALL_REASONING_FLOOR),
            ),
            # Must reason and takes no effort: only the room.
            ("deepseek/deepseek-r1-0528", ({}, SMALL_CALL_REASONING_FLOOR)),
            # Optional, and takes ``none``: no reasoning, so no room needed.
            ("deepseek/deepseek-v4.1-flash", ({"reasoning": {"effort": "none"}}, 16)),
            # Optional with no effort levels: turned off.
            ("z-ai/glm-5", ({"reasoning": {"enabled": False}}, 16)),
            # Doesn't reason unless asked: sent as it is.
            ("google/gemini-3-flash-preview", ({}, 16)),
            # No entry: its own reasoning, with room for it.
            ("vendor/brand-new-model", ({}, SMALL_CALL_REASONING_FLOOR)),
        ],
    )
    def test_ai_conditions_call_asks_each_model_for_its_least_reasoning(
        self, model: str, expected: tuple
    ):
        assert small_call_reasoning(model, 16) == expected

    @pytest.mark.parametrize(("ceiling", "cap"), [(288, 288), (1, 16)])
    def test_a_model_with_no_entry_stays_inside_the_window(
        self, ceiling: int, cap: int
    ):
        assert small_call_reasoning("vendor/brand-new-model", 16, ceiling) == (
            {},
            cap,
        )

    @pytest.mark.asyncio
    async def test_call_provider_sends_it_on_openrouter(self):
        async_create = AsyncMock(
            return_value=_fake_openai_chat_response("{}", prompt=1, completion=1)
        )
        with (
            patch(
                "backend.util.llm.providers.openai.AsyncOpenAI",
                return_value=_compat_client(async_create),
            ),
            patch(
                "backend.util.llm.providers.extract_openai_reasoning", return_value=None
            ),
            patch(
                "backend.util.llm.providers.extract_openai_tool_calls",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_openrouter_cost", return_value=None
            ),
        ):
            await call_provider(
                provider="open_router",
                model="anthropic/claude-haiku-5.5",
                api_key="sk-or-test",
                messages=[_msg("user", "hi")],
                max_tokens=200,
            )

        assert async_create.call_args.kwargs["extra_body"] == {
            "usage": {"include": True},
            "reasoning": {"enabled": False},
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("max_tokens", "extra", "sent_cap"),
        [
            (16, {"reasoning": {"effort": "low"}}, SMALL_CALL_REASONING_FLOOR),
            (4096, {}, 4096),
        ],
    )
    async def test_call_provider_sends_mistral_large_4_its_effort_and_cap(
        self, max_tokens: int, extra: dict, sent_cap: int
    ):
        async_create = AsyncMock(
            return_value=_fake_openai_chat_response("true", prompt=1, completion=81)
        )
        with (
            patch(
                "backend.util.llm.providers.openai.AsyncOpenAI",
                return_value=_compat_client(async_create),
            ),
            patch(
                "backend.util.llm.providers.extract_openai_reasoning", return_value=None
            ),
            patch(
                "backend.util.llm.providers.extract_openai_tool_calls",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_openrouter_cost", return_value=None
            ),
        ):
            result = await call_provider(
                provider="open_router",
                model="mistralai/mistral-large-4-0",
                api_key="sk-or-test",
                messages=[_msg("user", "true or false?")],
                max_tokens=max_tokens,
            )

        sent = async_create.call_args.kwargs
        assert sent["extra_body"] == {"usage": {"include": True}, **extra}
        assert sent["max_tokens"] == sent_cap
        assert result.content == "true"

    @pytest.mark.asyncio
    async def test_an_answer_cut_off_at_the_cap_reports_max_tokens(self):
        # ``structured_complete`` raises "truncated at max_tokens" on this; with
        # no stop reason the cut-off JSON read as "non-JSON content" instead.
        async_create = AsyncMock(
            return_value=_fake_openai_chat_response(
                '{"verdict": "ok", "rea',
                prompt=1,
                completion=400,
                finish_reason="length",
            )
        )
        with (
            patch(
                "backend.util.llm.providers.openai.AsyncOpenAI",
                return_value=_compat_client(async_create),
            ),
            patch(
                "backend.util.llm.providers.extract_openai_reasoning", return_value=None
            ),
            patch(
                "backend.util.llm.providers.extract_openai_tool_calls",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_openrouter_cost", return_value=None
            ),
        ):
            result = await call_provider(
                provider="open_router",
                model="anthropic/claude-haiku-5.5",
                api_key="sk-or-test",
                messages=[_msg("user", "hi")],
                max_tokens=400,
            )

        assert result.stop_reason == "max_tokens"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "base_url", "expected", "cap"),
        [
            (
                "anthropic/claude-haiku-5.5",
                "https://openrouter.ai/api/v1",
                {"usage": {"include": True}, "reasoning": {"enabled": False}},
                20,
            ),
            # Anthropic's own OpenAI-compatible endpoint has no such field.
            (
                "anthropic/claude-haiku-5.5",
                "https://api.anthropic.com/v1/",
                {"usage": {"include": True}},
                20,
            ),
            # Nor does Mistral's, and its cap stays as asked.
            (
                "mistralai/mistral-large-4-0",
                "https://api.mistral.ai/v1/",
                {"usage": {"include": True}},
                20,
            ),
        ],
    )
    async def test_the_sync_helper_sends_it_only_to_openrouter(
        self, model: str, base_url: str, expected: dict, cap: int
    ):
        async_create = AsyncMock(
            return_value=_fake_openai_chat_response("ok", prompt=1, completion=1)
        )
        await call_provider_openai_compat_sync(
            model=model,
            messages=[_msg("user", "hi")],
            max_tokens=20,
            client=_compat_client(async_create, base_url),
            extra_body={"usage": {"include": True}},
        )

        sent = async_create.call_args.kwargs
        assert sent["extra_body"] == expected
        assert sent["max_tokens"] == cap

    @pytest.mark.asyncio
    async def test_the_sync_helper_raises_mistral_large_4s_small_cap(self):
        async_create = AsyncMock(
            return_value=_fake_openai_chat_response("ok", prompt=1, completion=1)
        )
        await call_provider_openai_compat_sync(
            model="mistralai/mistral-large-4-0",
            messages=[_msg("user", "hi")],
            max_tokens=20,
            client=_compat_client(async_create, "https://openrouter.ai/api/v1"),
        )

        sent = async_create.call_args.kwargs
        assert sent["extra_body"] == {"reasoning": {"effort": "low"}}
        assert sent["max_tokens"] == SMALL_CALL_REASONING_FLOOR


class TestLlamaAPI:
    @pytest.mark.asyncio
    async def test_omits_openrouter_extras(self):
        fake_response = _fake_openai_chat_response("x", prompt=1, completion=1)
        async_create = AsyncMock(return_value=fake_response)
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=async_create))
        )
        with (
            patch(
                "backend.util.llm.providers.openai.AsyncOpenAI",
                return_value=fake_client,
            ),
            patch(
                "backend.util.llm.providers.extract_openai_reasoning",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_openai_tool_calls",
                return_value=None,
            ),
        ):
            await call_provider(
                provider="llama_api",
                model="llama-3-70b",
                api_key="x",
                messages=[_msg("user", "hi")],
                max_tokens=10,
            )
        kwargs = async_create.call_args.kwargs
        # Llama API path doesn't ask for openrouter cost extras
        assert "extra_body" not in kwargs


class TestAIMLAPI:
    @pytest.mark.asyncio
    async def test_dispatches_with_default_headers(self):
        fake_response = _fake_openai_chat_response("x", prompt=1, completion=1)
        async_create = AsyncMock(return_value=fake_response)
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=async_create))
        )
        constructor = MagicMock(return_value=fake_client)
        with (
            patch(
                "backend.util.llm.providers.openai.AsyncOpenAI",
                constructor,
            ),
            patch(
                "backend.util.llm.providers.extract_openai_reasoning",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_openai_tool_calls",
                return_value=None,
            ),
        ):
            await call_provider(
                provider="aiml_api",
                model="anything",
                api_key="x",
                messages=[_msg("user", "hi")],
                max_tokens=10,
            )
        # AI/ML expects branded headers on the client construction.
        ctor_kwargs = constructor.call_args.kwargs
        assert ctor_kwargs["default_headers"]["X-Project"] == "AutoGPT"
        # AI/ML API is served under /v1 (the /v2 host does not exist).
        assert ctor_kwargs["base_url"] == "https://api.aimlapi.com/v1"
        # Attribution headers identify agent-originated traffic to the provider.
        assert ctor_kwargs["default_headers"]["X-AIMLAPI-Source"] == "agent/autogpt"
        assert (
            ctor_kwargs["default_headers"]["X-AIMLAPI-Partner-ID"]
            == "part_T70zDIEvQLKSMzMQ7asjdtKR"
        )


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_chat_base_url_cache():
    """The ChatConfig.base_url read is memoized module-wide; clear it so
    each test's patched ``backend.copilot.config.ChatConfig`` is the one
    actually constructed."""
    from backend.util.llm.providers import _read_chat_config_base_url

    _read_chat_config_base_url.cache_clear()
    yield
    _read_chat_config_base_url.cache_clear()


def _fake_ollama_chat_client(
    captured: dict,
    *,
    content: str = "ok",
    prompt_eval_count: int | None = 7,
    eval_count: int | None = 9,
) -> SimpleNamespace:
    """Fake ``ollama.AsyncClient`` exposing a ``chat`` coroutine that
    records its kwargs and returns a ChatResponse-shaped object."""

    async def chat(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            message=SimpleNamespace(content=content),
            prompt_eval_count=prompt_eval_count,
            eval_count=eval_count,
        )

    return SimpleNamespace(chat=chat)


async def _checked_as_trusted(url: str, trusted_hostnames=None):
    """Stand-in for ``validate_url_host`` that skips DNS and reports the
    host as trusted."""
    return parse_url(url), True, []


@contextmanager
def _patched_ollama_dispatch(
    captured: dict,
    *,
    content: str = "ok",
    chat_base_url: str | None = None,
):
    """Patch set for an Ollama dispatch test: mocked SSRF validation that
    reports the host as trusted, a stubbed copilot ``ChatConfig`` (so no real
    settings load happens), and a fake ``ollama.AsyncClient``. Yields
    ``(validate_mock, client_ctor_mock)``."""
    validate_mock = AsyncMock(side_effect=_checked_as_trusted)
    client_ctor = MagicMock(
        return_value=_fake_ollama_chat_client(captured, content=content)
    )
    with (
        patch("backend.util.llm.providers.validate_url_host", new=validate_mock),
        patch(
            "backend.copilot.config.ChatConfig",
            return_value=SimpleNamespace(base_url=chat_base_url),
        ),
        patch("backend.util.llm.providers.ollama.AsyncClient", new=client_ctor),
    ):
        yield validate_mock, client_ctor


class TestOllama:
    @pytest.mark.asyncio
    async def test_rejects_tools_param(self):
        with pytest.raises(ValueError, match="Ollama does not support tools"):
            await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                tools=[{"name": "x"}],
            )

    @pytest.mark.asyncio
    async def test_dispatches_via_chat_api_with_structured_messages(self):
        """The dream prompts carry a real system + user conversation;
        flattening them into a repr'd ``generate`` prompt fed the model
        bracketed Python list syntax instead of a chat. The message list
        must reach the chat API intact, roles included."""
        captured: dict = {}
        with _patched_ollama_dispatch(captured):
            await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[
                    _msg("system", "you are a memory consolidator"),
                    _msg("user", "consolidate these transcripts"),
                ],
                max_tokens=4096,
            )
        assert captured["messages"] == [
            {"role": "system", "content": "you are a memory consolidator"},
            {"role": "user", "content": "consolidate these transcripts"},
        ]
        assert captured["stream"] is False

    @pytest.mark.asyncio
    async def test_rejects_non_base64_images_before_constructing_client(self):
        with _patched_ollama_dispatch({}) as (_, ctor), pytest.raises(
            ValueError, match="base64-encoded image data"
        ):
            await call_provider(
                provider="ollama",
                model="llava",
                api_key="",
                messages=[
                    {"role": "user", "content": "describe", "images": [__file__]}
                ],
                max_tokens=10,
            )

        ctor.assert_not_called()

    @pytest.mark.asyncio
    async def test_decodes_base64_images_before_calling_sdk(self):
        captured: dict = {}
        with _patched_ollama_dispatch(captured):
            await call_provider(
                provider="ollama",
                model="llava",
                api_key="",
                messages=[
                    {
                        "role": "user",
                        "content": "describe",
                        "images": ["aW1hZ2UtYnl0ZXM="],
                    }
                ],
                max_tokens=10,
            )

        assert captured["messages"][0]["images"] == [b"image-bytes"]

    @pytest.mark.asyncio
    async def test_accepts_line_wrapped_base64_images(self):
        image = bytes(range(256)) * 2
        wrapped = base64.encodebytes(image).decode()
        assert "\n" in wrapped
        captured: dict = {}
        with _patched_ollama_dispatch(captured):
            await call_provider(
                provider="ollama",
                model="llava",
                api_key="",
                messages=[{"role": "user", "content": "describe", "images": [wrapped]}],
                max_tokens=10,
            )

        assert captured["messages"][0]["images"] == [image]

    @pytest.mark.asyncio
    async def test_accepts_tuple_of_base64_images(self):
        captured: dict = {}
        with _patched_ollama_dispatch(captured):
            await call_provider(
                provider="ollama",
                model="llava",
                api_key="",
                messages=[
                    {
                        "role": "user",
                        "content": "describe",
                        "images": ("aW1hZ2UtYnl0ZXM=",),
                    }
                ],
                max_tokens=10,
            )

        assert captured["messages"][0]["images"] == [b"image-bytes"]

    @pytest.mark.asyncio
    async def test_force_json_output_requests_json_format(self):
        """``structured_completion`` passes ``force_json_output=True`` for
        every dream phase and the dream docs promise forced JSON works on
        every transport — Ollama honors it via ``format="json"``."""
        captured: dict = {}
        with _patched_ollama_dispatch(captured, content="{}"):
            await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                force_json_output=True,
            )
        assert captured["format"] == "json"

    @pytest.mark.asyncio
    async def test_plain_completion_does_not_force_json_format(self):
        captured: dict = {}
        with _patched_ollama_dispatch(captured):
            await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[_msg("user", "hi")],
                max_tokens=10,
            )
        assert captured["format"] is None

    @pytest.mark.asyncio
    async def test_max_tokens_caps_output_via_num_predict_not_num_ctx(self):
        """``num_ctx`` is the INPUT context window — setting it from
        ``max_tokens`` silently truncated the consolidate/recombine
        prompts (whole transcripts + fact lists) at the output budget.
        The output cap belongs on ``num_predict``; ``num_ctx`` stays at
        the model default."""
        captured: dict = {}
        with _patched_ollama_dispatch(captured):
            await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[_msg("user", "hi")],
                max_tokens=4096,
            )
        assert captured["options"]["num_predict"] == 4096
        assert "num_ctx" not in captured["options"]

    @pytest.mark.asyncio
    async def test_normalizes_chat_response_into_provider_response(self):
        captured: dict = {}
        with _patched_ollama_dispatch(captured, content='{"facts": []}') as (_, ctor):
            result = await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                ollama_host="http://gpu-box:11434",
                timeout_seconds=42.0,
            )
        assert isinstance(result, ProviderResponse)
        assert result.content == '{"facts": []}'
        assert result.prompt_tokens == 7
        assert result.completion_tokens == 9
        ctor.assert_called_once()
        assert ctor.call_args.kwargs["host"] == "http://gpu-box:11434"
        assert ctor.call_args.kwargs["timeout"] == request_timeout(42.0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "ollama_host, expected",
        [
            ("gpu-box", "http://gpu-box:11434"),
            ("gpu-box:8080", "http://gpu-box:8080"),
            ("http://gpu-box", "http://gpu-box:80"),
            ("https://gpu-box/ollama", "https://gpu-box:443/ollama"),
            ("http:\\\\gpu-box", "http://gpu-box:80"),
        ],
    )
    async def test_the_checked_url_is_the_one_the_client_gets(
        self, ollama_host, expected
    ):
        """The SSRF check and the client see one URL, with the port Ollama's
        client would use spelled out: its own 11434 for a host with neither
        scheme nor port, otherwise the scheme's."""
        with _patched_ollama_dispatch({}) as (validate_mock, ctor):
            await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                ollama_host=ollama_host,
            )
        assert validate_mock.call_args.args[0] == expected
        assert ctor.call_args.kwargs["host"] == expected

    @pytest.mark.asyncio
    async def test_rejects_port_zero(self):
        # Ollama's client would read it as no port and connect elsewhere.
        with _patched_ollama_dispatch({}) as (_, ctor), pytest.raises(
            ValueError, match="invalid port"
        ):
            await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                ollama_host="gpu-box:0",
            )
        ctor.assert_not_called()


class TestOllamaTrustedHosts:
    """SSRF trust list for the Ollama dispatch. The host can be
    user-supplied (block input field) so it must be validated — but the
    allowlist has to include BOTH operator-set endpoints: the block
    layer's ``Config.ollama_host`` AND the copilot ``CHAT_BASE_URL``
    the dream pass routes through on the local transport. Trusting only
    the former made every local dream phase fail with a misleading
    'blocked IP' error whenever the two were configured differently."""

    @pytest.mark.asyncio
    async def test_trust_list_includes_chat_base_url_and_block_config_host(self):
        from backend.util.llm.providers import settings

        captured: dict = {}
        with _patched_ollama_dispatch(
            captured,
            chat_base_url="http://host.docker.internal:11434/v1",
        ) as (validate_mock, _):
            await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                ollama_host="http://host.docker.internal:11434",
            )
        validate_mock.assert_awaited_once()
        assert validate_mock.call_args.args[0] == "http://host.docker.internal:11434"
        assert validate_mock.call_args.kwargs["trusted_hostnames"] == [
            settings.config.ollama_host,
            "http://host.docker.internal:11434/v1",
        ]

    @pytest.mark.asyncio
    async def test_chat_config_failure_falls_back_to_block_config_trust_list(
        self, caplog
    ):
        """A misconfigured copilot ``ChatConfig`` (its validators raise at
        construction) must not take down block-layer Ollama calls — the
        trust list degrades to ``Config.ollama_host`` only."""
        from backend.util.llm.providers import settings

        captured: dict = {}
        validate_mock = AsyncMock(side_effect=_checked_as_trusted)
        with (
            patch(
                "backend.util.llm.providers.validate_url_host",
                new=validate_mock,
            ),
            patch(
                "backend.copilot.config.ChatConfig",
                side_effect=ValueError("misconfigured transport"),
            ),
            patch(
                "backend.util.llm.providers.ollama.AsyncClient",
                return_value=_fake_ollama_chat_client(captured),
            ),
            caplog.at_level("WARNING"),
        ):
            result = await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[_msg("user", "hi")],
                max_tokens=10,
            )
        assert isinstance(result, ProviderResponse)
        assert validate_mock.call_args.kwargs["trusted_hostnames"] == [
            settings.config.ollama_host
        ]
        assert any(
            "Could not read ChatConfig.base_url" in rec.message
            for rec in caplog.records
        )

    @pytest.mark.asyncio
    async def test_lan_host_matching_chat_base_url_passes_real_ssrf_check(self):
        """Regression for the local dream-pass failure: operator points
        ``CHAT_BASE_URL`` at a LAN GPU box (private IP) while the block
        layer's ``ollama_host`` stays at its localhost default. The real
        ``validate_url_host`` must accept the host via the trust match
        instead of rejecting the private IP."""
        captured: dict = {}
        client_ctor = MagicMock(return_value=_fake_ollama_chat_client(captured))
        with (
            patch(
                "backend.copilot.config.ChatConfig",
                return_value=SimpleNamespace(base_url="http://192.168.1.50:11434/v1"),
            ),
            patch("backend.util.llm.providers.ollama.AsyncClient", new=client_ctor),
        ):
            result = await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                ollama_host="http://192.168.1.50:11434",
            )
        assert isinstance(result, ProviderResponse)
        client_ctor.assert_called_once()

    @pytest.mark.asyncio
    async def test_chat_config_is_constructed_once_across_dispatches(self):
        """``ChatConfig`` is a pydantic-settings class with
        ``env_file=".env"`` — constructing it per dispatch meant dotenv
        disk I/O and repeated validator warnings on every Ollama call.
        The base_url read must be memoized after the first success while
        every dispatch still gets the cached value in its trust list."""
        captured: dict = {}
        validate_mock = AsyncMock(side_effect=_checked_as_trusted)
        chat_config_ctor = MagicMock(
            return_value=SimpleNamespace(
                base_url="http://host.docker.internal:11434/v1"
            )
        )
        with (
            patch("backend.util.llm.providers.validate_url_host", new=validate_mock),
            patch("backend.copilot.config.ChatConfig", new=chat_config_ctor),
            patch(
                "backend.util.llm.providers.ollama.AsyncClient",
                return_value=_fake_ollama_chat_client(captured),
            ),
        ):
            for _ in range(3):
                await call_provider(
                    provider="ollama",
                    model="llama3",
                    api_key="",
                    messages=[_msg("user", "hi")],
                    max_tokens=10,
                )
        chat_config_ctor.assert_called_once()
        assert validate_mock.await_count == 3
        for call in validate_mock.call_args_list:
            assert (
                "http://host.docker.internal:11434/v1"
                in call.kwargs["trusted_hostnames"]
            )

    @pytest.mark.asyncio
    async def test_chat_config_failure_is_not_cached_as_permanent_none(self):
        """A transient ``ChatConfig`` construction failure degrades that
        one dispatch to the block-layer trust list, but must not be
        memoized — once the config is fixed, the next dispatch picks up
        ``CHAT_BASE_URL`` again."""
        from backend.util.llm.providers import settings

        captured: dict = {}
        validate_mock = AsyncMock(side_effect=_checked_as_trusted)
        chat_config_ctor = MagicMock(
            side_effect=[
                ValueError("transient misconfiguration"),
                SimpleNamespace(base_url="http://192.168.1.50:11434/v1"),
            ]
        )
        with (
            patch("backend.util.llm.providers.validate_url_host", new=validate_mock),
            patch("backend.copilot.config.ChatConfig", new=chat_config_ctor),
            patch(
                "backend.util.llm.providers.ollama.AsyncClient",
                return_value=_fake_ollama_chat_client(captured),
            ),
        ):
            for _ in range(2):
                await call_provider(
                    provider="ollama",
                    model="llama3",
                    api_key="",
                    messages=[_msg("user", "hi")],
                    max_tokens=10,
                )
        first_call, second_call = validate_mock.call_args_list
        assert first_call.kwargs["trusted_hostnames"] == [settings.config.ollama_host]
        assert second_call.kwargs["trusted_hostnames"] == [
            settings.config.ollama_host,
            "http://192.168.1.50:11434/v1",
        ]

    @pytest.mark.asyncio
    async def test_unconfigured_private_host_is_still_rejected(self):
        """The widened trust list must not weaken the SSRF guard: a
        private-IP host that appears in NEITHER config value is rejected
        before any client is constructed."""
        client_ctor = MagicMock()
        with (
            patch(
                "backend.copilot.config.ChatConfig",
                return_value=SimpleNamespace(base_url=None),
            ),
            patch("backend.util.llm.providers.ollama.AsyncClient", new=client_ctor),
        ):
            with pytest.raises(ValueError, match="blocked or private IP"):
                await call_provider(
                    provider="ollama",
                    model="llama3",
                    api_key="",
                    messages=[_msg("user", "hi")],
                    max_tokens=10,
                    ollama_host="http://169.254.169.254:11434",
                )
        client_ctor.assert_not_called()


class _FakeOllama:
    """A loopback Ollama that answers a chat on any path, counting its requests
    and recording the last ``Authorization`` header, or redirects every request
    to ``redirect_to``."""

    def __init__(
        self,
        redirect_to: str | None = None,
        answer: web.Response | None = None,
    ) -> None:
        self.requests = 0
        self.authorization: str | None = None
        self.accept_encoding: str | None = None
        self.redirect_to = redirect_to
        self.answer = answer
        app = web.Application()
        app.router.add_post("/{path:.*}", self._chat)
        self.server = TestServer(app, host="127.0.0.1")

    async def __aenter__(self) -> Self:
        await self.server.start_server()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.server.close()

    @property
    def port(self) -> int:
        assert self.server.port is not None
        return self.server.port

    async def _chat(self, request: web.Request) -> web.Response:
        self.requests += 1
        self.authorization = request.headers.get("Authorization")
        self.accept_encoding = request.headers.get("Accept-Encoding")
        if self.redirect_to:
            return web.Response(status=307, headers={"Location": self.redirect_to})
        if self.answer is not None:
            return self.answer
        return web.json_response(
            {"model": "llama3", "message": {"role": "assistant", "content": "hi"}}
        )


def _fake_dns(
    monkeypatch: pytest.MonkeyPatch, answers: dict[str, list[str | None]]
) -> None:
    """Answer each name in *answers* with its next address in turn, the last
    one repeating; None means the name does not resolve. Other names resolve
    for real."""
    real_getaddrinfo = socket.getaddrinfo

    def getaddrinfo(host, port, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if name not in answers:
            return real_getaddrinfo(host, port, *args, **kwargs)
        queue = answers[name]
        address = queue.pop(0) if len(queue) > 1 else queue[0]
        if address is None:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port or 0)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


def _vet_as_public(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Let the egress proxy treat *name* as a public host that resolves to
    loopback, so a test server can stand in for it. Every other target still
    gets the proxy's real checks."""
    real_public_addresses = egress_proxy.public_addresses

    async def vetted(host: str) -> list[str]:
        if host == name:
            return ["127.0.0.1"]
        return await real_public_addresses(host)

    monkeypatch.setattr(egress_proxy, "public_addresses", vetted)


async def _ollama_chat(
    host: str, *, chat_base_url: str | None = None
) -> ProviderResponse:
    with patch(
        "backend.copilot.config.ChatConfig",
        return_value=SimpleNamespace(base_url=chat_base_url),
    ):
        result = await call_provider(
            provider="ollama",
            model="llama3",
            api_key="",
            messages=[_msg("user", "hi")],
            max_tokens=10,
            ollama_host=host,
            timeout_seconds=10.0,
        )
    assert isinstance(result, ProviderResponse)
    return result


class TestOllamaAnswerSize:
    """A user-supplied Ollama host decides what it answers, so the client asks
    for an uncompressed answer and stops reading one past its cap."""

    @pytest.mark.asyncio
    async def test_a_compressed_answer_is_refused(self, monkeypatch):
        body = gzip.compress(
            json.dumps(
                {"model": "llama3", "message": {"role": "assistant", "content": "hi"}}
            ).encode()
        )
        answer = web.Response(
            body=body,
            headers={"Content-Encoding": "gzip", "Content-Type": "application/json"},
        )
        async with _FakeOllama(answer=answer) as server:
            host = f"http://127.0.0.1:{server.port}"
            monkeypatch.setattr(providers_mod.settings.config, "ollama_host", host)
            with pytest.raises(ValueError, match="'gzip'-encoded body"):
                await _ollama_chat(host)
        assert server.accept_encoding == "identity"

    @pytest.mark.asyncio
    async def test_an_answer_past_the_cap_is_refused(self, monkeypatch):
        content = "x" * 2_000
        answer = web.json_response(
            {"model": "llama3", "message": {"role": "assistant", "content": content}}
        )
        monkeypatch.setattr(providers_mod, "_OLLAMA_MAX_RESPONSE_BYTES", 1_000)
        async with _FakeOllama(answer=answer) as server:
            host = f"http://127.0.0.1:{server.port}"
            monkeypatch.setattr(providers_mod.settings.config, "ollama_host", host)
            with pytest.raises(ResponseTooLargeError):
                await _ollama_chat(host)

    @pytest.mark.asyncio
    async def test_an_answer_within_the_cap_is_read(self, monkeypatch):
        monkeypatch.setattr(providers_mod, "_OLLAMA_MAX_RESPONSE_BYTES", 1_000)
        async with _FakeOllama() as server:
            host = f"http://127.0.0.1:{server.port}"
            monkeypatch.setattr(providers_mod.settings.config, "ollama_host", host)
            result = await _ollama_chat(host)
        assert result.content == "hi"


class TestOllamaEgress:
    """A user-supplied Ollama host passes the address check once, but
    ``ollama.AsyncClient`` resolves the name again when it connects and follows
    redirects. So untrusted hosts connect through the egress proxy, which
    checks every address it dials, and without the operator's API key;
    operator-configured hosts connect without the proxy. These use the real
    client, proxy and loopback servers: nothing between the check and the
    socket is mocked."""

    @pytest.mark.asyncio
    async def test_a_host_that_rebinds_after_the_check_never_reaches_it(
        self, monkeypatch
    ):
        async with _FakeOllama() as internal:
            _fake_dns(monkeypatch, {"rebind.test": ["93.184.216.34", "127.0.0.1"]})
            with pytest.raises(ConnectionError, match="Could not connect to Ollama"):
                await _ollama_chat(f"http://rebind.test:{internal.port}")
        assert internal.requests == 0

    @pytest.mark.asyncio
    async def test_a_redirect_to_an_internal_address_is_refused(self, monkeypatch):
        async with _FakeOllama() as internal:
            target = f"http://127.0.0.1:{internal.port}/api/chat"
            async with _FakeOllama(redirect_to=target) as public:
                _fake_dns(monkeypatch, {"public.test": ["93.184.216.34", "127.0.0.1"]})
                _vet_as_public(monkeypatch, "public.test")
                with pytest.raises(
                    ConnectionError, match="Could not connect to Ollama"
                ):
                    await _ollama_chat(f"http://public.test:{public.port}")
        assert public.requests == 1
        assert internal.requests == 0

    @pytest.mark.asyncio
    async def test_environment_proxy_settings_cannot_route_around_the_proxy(
        self, monkeypatch
    ):
        # A deployment's NO_PROXY usually exempts internal ranges; it must not
        # exempt a user's Ollama host from the egress proxy. Both spellings,
        # since a lowercase one wins where both are set.
        monkeypatch.setenv("NO_PROXY", "*")
        monkeypatch.setenv("no_proxy", "*")
        async with _FakeOllama() as internal:
            _fake_dns(monkeypatch, {"rebind.test": ["93.184.216.34", "127.0.0.1"]})
            with pytest.raises(ConnectionError, match="Could not connect to Ollama"):
                await _ollama_chat(f"http://rebind.test:{internal.port}")
        assert internal.requests == 0

    @pytest.mark.asyncio
    async def test_a_backslash_cannot_name_a_different_host_than_the_one_checked(
        self, monkeypatch
    ):
        # The check reads the backslash as a path separator and matches the
        # trusted host; Ollama's own parser would read everything before "@" as
        # a login and connect to the address after it.
        async with _FakeOllama() as trusted, _FakeOllama() as internal:
            monkeypatch.setattr(
                providers_mod.settings.config,
                "ollama_host",
                f"127.0.0.1:{trusted.port}",
            )
            result = await _ollama_chat(
                f"http://127.0.0.1:{trusted.port}\\@127.0.0.1:{internal.port}"
            )
        assert result.content == "hi"
        assert trusted.requests == 1
        assert internal.requests == 0

    @pytest.mark.asyncio
    async def test_an_untrusted_host_is_reached_through_the_proxy(self, monkeypatch):
        # After the check the name stops resolving, so only a connection the
        # proxy makes to the address it vetted can reach the server.
        async with _FakeOllama() as server:
            _fake_dns(monkeypatch, {"ollama.test": ["93.184.216.34", None]})
            _vet_as_public(monkeypatch, "ollama.test")
            result = await _ollama_chat(f"http://ollama.test:{server.port}")
        assert result.content == "hi"
        assert server.requests == 1

    @pytest.mark.asyncio
    async def test_the_operator_api_key_never_reaches_an_untrusted_host(
        self, monkeypatch
    ):
        monkeypatch.setenv("OLLAMA_API_KEY", "operator-key")
        async with _FakeOllama() as server:
            _fake_dns(monkeypatch, {"ollama.test": ["93.184.216.34"]})
            _vet_as_public(monkeypatch, "ollama.test")
            await _ollama_chat(f"http://ollama.test:{server.port}")
        assert server.requests == 1
        assert server.authorization is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "configured_host, chat_base_url",
        [
            pytest.param("https://127.0.0.1:{port}", None, id="other-scheme"),
            pytest.param("127.0.0.1", None, id="other-port"),
            pytest.param(
                "127.0.0.1:1", "http://127.0.0.1:{port}/api/v1", id="chat-endpoint"
            ),
        ],
    )
    async def test_a_trusted_host_that_is_not_the_configured_one_gets_no_key(
        self, monkeypatch, configured_host, chat_base_url
    ):
        # Each host here is trusted, so it is reached without the proxy, but
        # differs from the configured Ollama endpoint in scheme or port, or is
        # the copilot's chat endpoint.
        monkeypatch.setenv("OLLAMA_API_KEY", "operator-key")
        async with _FakeOllama() as server:
            monkeypatch.setattr(
                providers_mod.settings.config,
                "ollama_host",
                configured_host.format(port=server.port),
            )
            await _ollama_chat(
                f"http://127.0.0.1:{server.port}",
                chat_base_url=chat_base_url and chat_base_url.format(port=server.port),
            )
        assert server.requests == 1
        assert server.authorization is None

    @pytest.mark.asyncio
    async def test_a_trusted_host_is_reached_directly_with_the_operator_key(
        self, monkeypatch
    ):
        # Operator-configured hosts are usually loopback, which the proxy
        # refuses, so they must not be sent through it.
        monkeypatch.setenv("OLLAMA_API_KEY", "operator-key")
        async with _FakeOllama() as server:
            host = f"http://127.0.0.1:{server.port}"
            monkeypatch.setattr(providers_mod.settings.config, "ollama_host", host)
            monkeypatch.setattr(
                providers_mod,
                "egress_proxy_url",
                MagicMock(side_effect=AssertionError("trusted host was proxied")),
            )
            result = await _ollama_chat(host)
        assert result.content == "hi"
        assert server.requests == 1
        assert server.authorization == "Bearer operator-key"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "configured_host, url, keeps_key",
        [
            ("http://ollama.example", "http://ollama.example/api/chat", True),
            ("http://ollama.example", "http://OLLAMA.example:80/api/chat", True),
            ("http://ollama.example", "https://ollama.example/api/chat", False),
            ("http://ollama.example", "http://ollama.example:8080/api/chat", False),
            ("http://ollama.example", "http://ollama.example:0/api/chat", False),
            ("http://ollama.example", "http://other.example/api/chat", False),
            ("http://bücher.example", "http://xn--bcher-kva.example/api/chat", True),
            ("http://xn--bcher-kva.example", "http://bücher.example/api/chat", True),
            ("localhost:abc", "http://localhost/api/chat", False),
        ],
    )
    async def test_each_request_keeps_the_key_only_for_the_configured_origin(
        self, monkeypatch, configured_host, url, keeps_key
    ):
        monkeypatch.setattr(
            providers_mod.settings.config, "ollama_host", configured_host
        )
        request = httpx.Request(
            "POST", url, headers={"Authorization": "Bearer operator-key"}
        )
        await providers_mod._scope_ollama_key(request)
        assert ("authorization" in request.headers) is keeps_key

    @pytest.mark.asyncio
    async def test_a_redirect_from_the_configured_endpoint_does_not_carry_the_key(
        self, monkeypatch
    ):
        # httpx itself keeps the header on this redirect, from http to https
        # on the same host; only the request hook can drop it.
        monkeypatch.setenv("OLLAMA_API_KEY", "operator-key")
        monkeypatch.setattr(
            providers_mod.settings.config, "ollama_host", "http://ollama.example"
        )
        seen: list[tuple[str, str | None]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            seen.append((str(request.url), request.headers.get("authorization")))
            if request.url.scheme == "http":
                return httpx.Response(
                    307, headers={"Location": "https://ollama.example/api/chat"}
                )
            return httpx.Response(
                200,
                json={
                    "model": "llama3",
                    "message": {"role": "assistant", "content": "hi"},
                },
            )

        real_client = providers_mod.ollama.AsyncClient
        monkeypatch.setattr(
            providers_mod.ollama,
            "AsyncClient",
            lambda **kwargs: real_client(
                **kwargs, transport=httpx.MockTransport(respond)
            ),
        )
        await _ollama_chat("http://ollama.example")
        assert seen == [
            ("http://ollama.example/api/chat", "Bearer operator-key"),
            ("https://ollama.example/api/chat", None),
        ]

    @pytest.mark.asyncio
    async def test_the_configured_endpoint_s_client_also_scopes_the_key(self):
        with _patched_ollama_dispatch({}) as (_, ctor):
            await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                ollama_host=providers_mod.settings.config.ollama_host,
            )
        assert ctor.call_args.kwargs["event_hooks"] == {
            "request": [providers_mod._scope_ollama_key, record_http_request],
            "response": [record_http_response, providers_mod._bound_ollama_response],
        }


# ---------------------------------------------------------------------------
# Temperature threading
# ---------------------------------------------------------------------------


class TestTemperatureThreading:
    """The dream pass tunes temperature per phase (0.2 consolidate /
    0.9 recombine / 0.0 sanitize) on every transport. The dispatcher
    used to forward it only to Anthropic — every other provider
    silently ran at its default (~1.0), degrading memory-write quality
    with no error. Pin that each path forwards the caller's value, and
    that ``None`` keeps the field off the wire (some reasoning models
    reject ``temperature`` — the Anthropic-style guard applies
    everywhere)."""

    def _openai_compat_patches(self, async_create):
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=async_create))
        )
        return (
            patch(
                "backend.util.llm.providers.openai.AsyncOpenAI",
                return_value=fake_client,
            ),
            patch(
                "backend.util.llm.providers.extract_openai_reasoning",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_openai_tool_calls",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_openrouter_cost",
                return_value=None,
            ),
        )

    @pytest.mark.asyncio
    async def test_openrouter_receives_recombine_temperature(self):
        fake_response = _fake_openai_chat_response("x", prompt=1, completion=1)
        async_create = AsyncMock(return_value=fake_response)
        p1, p2, p3, p4 = self._openai_compat_patches(async_create)
        with p1, p2, p3, p4:
            await call_provider(
                provider="open_router",
                model="anthropic/claude-sonnet-4-6",
                api_key="sk-or-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                temperature=0.9,
            )
        assert async_create.call_args.kwargs["temperature"] == 0.9

    @pytest.mark.asyncio
    async def test_openrouter_omits_temperature_when_caller_unset(self):
        fake_response = _fake_openai_chat_response("x", prompt=1, completion=1)
        async_create = AsyncMock(return_value=fake_response)
        p1, p2, p3, p4 = self._openai_compat_patches(async_create)
        with p1, p2, p3, p4:
            await call_provider(
                provider="open_router",
                model="openai/o3",
                api_key="sk-or-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
            )
        assert "temperature" not in async_create.call_args.kwargs

    @pytest.mark.asyncio
    async def test_openai_responses_receives_consolidate_temperature(self):
        async_create = AsyncMock(return_value=SimpleNamespace())
        fake_client = SimpleNamespace(responses=SimpleNamespace(create=async_create))
        with (
            patch(
                "backend.util.llm.providers.openai.AsyncOpenAI",
                return_value=fake_client,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_tool_calls",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_content",
                return_value="ok",
            ),
            patch(
                "backend.util.llm.providers.extract_responses_reasoning",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_usage",
                return_value=(1, 1),
            ),
        ):
            await call_provider(
                provider="openai",
                model="gpt-4o",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                temperature=0.2,
            )
        assert async_create.call_args.kwargs["temperature"] == 0.2

    @pytest.mark.asyncio
    async def test_openai_responses_omits_temperature_when_caller_unset(self):
        """Reasoning models reject ``temperature`` — when the caller
        doesn't set one, the SDK must receive the omit sentinel so the
        field never reaches the wire."""
        import openai

        async_create = AsyncMock(return_value=SimpleNamespace())
        fake_client = SimpleNamespace(responses=SimpleNamespace(create=async_create))
        with (
            patch(
                "backend.util.llm.providers.openai.AsyncOpenAI",
                return_value=fake_client,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_tool_calls",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_content",
                return_value="ok",
            ),
            patch(
                "backend.util.llm.providers.extract_responses_reasoning",
                return_value=None,
            ),
            patch(
                "backend.util.llm.providers.extract_responses_usage",
                return_value=(1, 1),
            ),
        ):
            await call_provider(
                provider="openai",
                model="o3",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
            )
        assert async_create.call_args.kwargs["temperature"] is openai.omit

    @pytest.mark.asyncio
    async def test_groq_receives_zero_sanitize_temperature(self):
        """0.0 is falsy but explicitly set (the sanitize phase runs
        deterministic) — the None-guard must forward it, not drop it."""
        fake_usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1)
        fake_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="x"))],
            usage=fake_usage,
        )
        async_create = AsyncMock(return_value=fake_response)
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=async_create))
        )
        with patch("groq.AsyncGroq", return_value=fake_client):
            await call_provider(
                provider="groq",
                model="mixtral-8x7b",
                api_key="x",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                temperature=0.0,
            )
        assert async_create.call_args.kwargs["temperature"] == 0.0

    @pytest.mark.asyncio
    async def test_groq_omits_temperature_when_caller_unset(self):
        fake_usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1)
        fake_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="x"))],
            usage=fake_usage,
        )
        async_create = AsyncMock(return_value=fake_response)
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=async_create))
        )
        with patch("groq.AsyncGroq", return_value=fake_client):
            await call_provider(
                provider="groq",
                model="mixtral-8x7b",
                api_key="x",
                messages=[_msg("user", "hi")],
                max_tokens=10,
            )
        assert "temperature" not in async_create.call_args.kwargs

    @pytest.mark.asyncio
    async def test_ollama_receives_temperature_in_options(self):
        captured: dict = {}
        with _patched_ollama_dispatch(captured):
            await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                temperature=0.2,
            )
        assert captured["options"]["temperature"] == 0.2

    @pytest.mark.asyncio
    async def test_ollama_omits_temperature_when_caller_unset(self):
        captured: dict = {}
        with _patched_ollama_dispatch(captured):
            await call_provider(
                provider="ollama",
                model="llama3",
                api_key="",
                messages=[_msg("user", "hi")],
                max_tokens=10,
            )
        assert "temperature" not in captured["options"]


# ---------------------------------------------------------------------------
# Timeout
# ---------------------------------------------------------------------------


class TestTimeoutWrapping:
    @pytest.mark.asyncio
    async def test_timeout_raises_TimeoutError_with_provider_name(self):
        async def hang(*args, **kwargs):
            import asyncio as a

            await a.sleep(10)

        fake_client = SimpleNamespace(
            messages=SimpleNamespace(create=hang),
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            with pytest.raises(TimeoutError, match="anthropic/"):
                await call_provider(
                    provider="anthropic",
                    model="claude-sonnet-4-6",
                    api_key="x",
                    messages=[_msg("user", "hi")],
                    max_tokens=10,
                    timeout_seconds=0.05,
                )


# ---------------------------------------------------------------------------
# UTF-8 sanitization
# ---------------------------------------------------------------------------


class TestUtf8Sanitization:
    @pytest.mark.asyncio
    async def test_replaces_unpaired_surrogates_before_dispatch(self):
        """Caller hands us a message with an unpaired surrogate; we must
        sanitize before the SDK tries to UTF-8 encode the request body."""
        bad = "\ud800lol"  # unpaired high surrogate
        captured: dict = {}

        fake_response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            stop_reason="end_turn",
        )

        async def fake_create(**kwargs):
            captured["messages"] = kwargs["messages"]
            return fake_response

        fake_client = SimpleNamespace(
            messages=SimpleNamespace(create=fake_create),
        )
        msgs = [_msg("user", bad)]
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            await call_provider(
                provider="anthropic",
                model="claude-sonnet-4-6",
                api_key="x",
                messages=msgs,
                max_tokens=10,
            )
        sent = captured["messages"][0]["content"]
        # Sanitization replaces the surrogate; the suffix survives.
        assert "lol" in sent
        # Roundtrip through UTF-8 must succeed now.
        sent.encode("utf-8")


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


class TestTimeoutThreading:
    """Every SDK call site reached through ``call_provider`` must receive the
    bounded ``httpx.Timeout``.

    A site that silently loses it reverts to the SDK default. On Anthropic
    that is worse than slow: ``_calculate_nonstreaming_timeout`` raises
    ``ValueError("Streaming is required ...")`` above ~21333 max_tokens when
    no explicit timeout is passed, so high-``max_tokens`` calls hard-fail.
    """

    @staticmethod
    @contextlib.contextmanager
    def _sdk_site(kind: str, capture):
        """Install a fake client for one provider branch; `capture` sees the
        kwargs the SDK is called with."""
        if kind == "anthropic":
            response = SimpleNamespace(
                content=[SimpleNamespace(type="text", text="ok")],
                usage=SimpleNamespace(
                    input_tokens=1,
                    output_tokens=1,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                ),
                stop_reason="end_turn",
            )
            client = SimpleNamespace(messages=SimpleNamespace(create=capture(response)))
            with patch(
                "backend.util.llm.providers.anthropic.AsyncAnthropic",
                return_value=client,
            ):
                yield
        elif kind == "chat_completions":
            response = _fake_openai_chat_response("ok", prompt=1, completion=1)
            client = SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(create=capture(response))
                )
            )
            with patch("groq.AsyncGroq", return_value=client), patch(
                "backend.util.llm.providers.openai.AsyncOpenAI", return_value=client
            ):
                yield
        else:  # the default `openai` branch: Responses API + its extractors
            client = SimpleNamespace(
                responses=SimpleNamespace(create=capture(SimpleNamespace()))
            )
            with patch(
                "backend.util.llm.providers.openai.AsyncOpenAI", return_value=client
            ), patch(
                "backend.util.llm.providers.extract_responses_tool_calls",
                return_value=None,
            ), patch(
                "backend.util.llm.providers.extract_responses_content",
                return_value="ok",
            ), patch(
                "backend.util.llm.providers.extract_responses_reasoning",
                return_value=None,
            ), patch(
                "backend.util.llm.providers.extract_responses_usage",
                return_value=(1, 1),
            ):
                yield

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "kind, provider, model, api_key",
        [
            ("anthropic", "anthropic", "claude-sonnet-4-6", "sk-test"),
            ("chat_completions", "groq", "llama-3.3-70b", "gsk-test"),
            ("chat_completions", "open_router", "anthropic/claude-sonnet-4.6", "sk-or"),
            ("responses", "openai", "gpt-4.1", "sk-test"),
        ],
    )
    async def test_every_sdk_site_receives_the_bounded_timeout(
        self, kind, provider, model, api_key
    ):
        seen: dict = {}

        def capture(response):
            async def _create(**kwargs):
                seen.update(kwargs)
                return response

            return _create

        with self._sdk_site(kind, capture):
            await call_provider(
                provider=provider,
                model=model,
                api_key=api_key,
                messages=[_msg("user", "hi")],
                max_tokens=10,
                timeout_seconds=42.0,
            )
        assert seen["timeout"] == request_timeout(42.0)

    @pytest.mark.asyncio
    async def test_call_provider_omitted_timeout_resolves_at_call_time(
        self, monkeypatch
    ):
        """The headline configurability, on the PRIMARY dispatch path. Hardcoding
        the default back to 120 passed every other test in this file."""
        monkeypatch.setattr(providers_mod, "DEFAULT_REQUEST_TIMEOUT_SECONDS", 321.0)
        seen: dict = {}

        def capture(response):
            async def _create(**kwargs):
                seen.update(kwargs)
                return response

            return _create

        with self._sdk_site("responses", capture):
            await call_provider(
                provider="openai",
                model="gpt-4.1",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
            )
        assert seen["timeout"] == request_timeout(321.0)

    @pytest.mark.asyncio
    async def test_openai_compat_sync_helper_receives_bounded_timeout(self):
        captured: dict = {}

        async def capture(**kwargs):
            captured.update(kwargs)
            return _fake_openai_chat_response("ok", prompt=1, completion=1)

        fake_client = _compat_client(capture)
        await call_provider_openai_compat_sync(
            model="gpt-4.1",
            messages=[_msg("user", "hi")],
            max_tokens=10,
            client=fake_client,
            timeout_seconds=42.0,
        )
        assert captured["timeout"] == request_timeout(42.0)

    @pytest.mark.asyncio
    async def test_sync_helper_bounds_total_duration(self):
        """The httpx timeout is per ATTEMPT and the SDK retries on top of it,
        so the helper needs its own wall-clock bound like ``call_provider``."""

        async def hang(**kwargs):
            await asyncio.sleep(60)

        fake_client = _compat_client(hang)
        with pytest.raises(TimeoutError):
            await call_provider_openai_compat_sync(
                model="gpt-4.1",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                client=fake_client,
                timeout_seconds=0.2,
            )


class TestDefaults:
    def test_default_timeout_tracks_the_setting(self):
        assert (
            DEFAULT_REQUEST_TIMEOUT_SECONDS
            == Settings().config.llm_request_timeout_seconds
        )

    def test_shipped_default_is_600_seconds(self):
        # The constant above only proves the wiring; without this the shipped
        # SLA is pinned by nothing and can drift silently.
        assert Config.model_fields["llm_request_timeout_seconds"].default == 600

    @pytest.mark.parametrize("bad", [29, 1501])
    def test_timeout_outside_the_supported_band_is_rejected(self, bad):
        # Below 30 a healthy long call dies; above 1500 the deadline no longer
        # clears the per-node cap with margin, so the node timeout can fire
        # first and hide the provider/model error.
        with pytest.raises(ValidationError) as exc:
            Config(llm_request_timeout_seconds=bad)
        assert any(
            e["loc"] == ("llm_request_timeout_seconds",) for e in exc.value.errors()
        ), "a different field's validation error would otherwise green this"

    @pytest.mark.parametrize("ok", [30, 600, 1500])
    def test_supported_band_boundaries_are_accepted(self, ok):
        assert Config(llm_request_timeout_seconds=ok).llm_request_timeout_seconds == ok

    def test_block_and_provider_layers_share_one_deadline(self):
        # A call bounded at one layer and not the other is the drift that
        # routing both through one setting exists to prevent.
        # Function-scoped so this util-side module never imports blocks at
        # import time (see settings.py on the dependency direction).
        from backend.blocks.llm import LLM_REQUEST_TIMEOUT_SECONDS

        assert LLM_REQUEST_TIMEOUT_SECONDS == DEFAULT_REQUEST_TIMEOUT_SECONDS

    @pytest.mark.asyncio
    async def test_omitted_timeout_resolves_the_setting_at_call_time(self, monkeypatch):
        """The headline feature: the deadline follows the config field. Bound as
        a def-time default it would freeze, and this would still pass at the
        shipped value — so patch to a distinctive one."""
        monkeypatch.setattr(providers_mod, "DEFAULT_REQUEST_TIMEOUT_SECONDS", 123.0)
        captured: dict = {}

        async def capture(**kwargs):
            captured.update(kwargs)
            return _fake_openai_chat_response("ok", prompt=1, completion=1)

        fake_client = _compat_client(capture)
        await call_provider_openai_compat_sync(
            model="gpt-4.1",
            messages=[_msg("user", "hi")],
            max_tokens=10,
            client=fake_client,
        )
        assert captured["timeout"] == request_timeout(123.0)

    def test_request_timeout_pins_connect_and_budgets_the_rest(self):
        # No generation happens while a SYN goes unanswered, so connect is
        # pinned; read/write/pool carry the generation budget.
        t = request_timeout(DEFAULT_REQUEST_TIMEOUT_SECONDS)
        assert t.connect == FAST_FAIL_TIMEOUT_SECONDS
        assert t.read == DEFAULT_REQUEST_TIMEOUT_SECONDS
        assert t.write == DEFAULT_REQUEST_TIMEOUT_SECONDS
        # Queueing for a connection is not generation either.
        assert t.pool == FAST_FAIL_TIMEOUT_SECONDS


# ---------------------------------------------------------------------------
# Anthropic batch submission + poll + download
# ---------------------------------------------------------------------------


from backend.util.llm.providers import (  # noqa: E402
    BatchResultRow,
    BatchSubmissionRef,
    download_batch_results,
    poll_batch,
)


class TestBatchSubmission:
    @pytest.mark.asyncio
    async def test_submits_to_anthropic_batches_create(self):
        fake_batch = SimpleNamespace(id="msgbatch_abc123")
        async_create = AsyncMock(return_value=fake_batch)
        fake_client = SimpleNamespace(
            messages=SimpleNamespace(batches=SimpleNamespace(create=async_create)),
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            ref = await call_provider(
                provider="anthropic",
                model="claude-sonnet-4-6",
                api_key="sk-ant-test",
                messages=[
                    _msg("system", "be helpful"),
                    _msg("user", "give me a fact"),
                ],
                max_tokens=200,
                temperature=0.3,
                execution_mode="batch",
                custom_id="passid-1:consolidate",
            )

        assert isinstance(ref, BatchSubmissionRef)
        assert ref.provider == "anthropic"
        assert ref.provider_batch_id == "msgbatch_abc123"
        assert ref.custom_id == "passid-1:consolidate"

        async_create.assert_awaited_once()
        kwargs = async_create.call_args.kwargs
        requests = kwargs["requests"]
        assert len(requests) == 1
        req = requests[0]
        assert req["custom_id"] == "passid-1:consolidate"
        params = req["params"]
        assert params["model"] == "claude-sonnet-4-6"
        assert params["max_tokens"] == 200
        assert params["temperature"] == 0.3
        # System prompt landed as cache-controlled text block.
        assert isinstance(params["system"], list)
        assert params["system"][0]["text"] == "be helpful"
        assert params["system"][0]["cache_control"] == {"type": "ephemeral"}

    @pytest.mark.asyncio
    async def test_submit_includes_tool_choice_for_structured_output(self):
        """Step 5 leans on this: pin that ``tool_choice`` and ``tools``
        make it into the batch ``params`` so the model is constrained to
        emit one tool_use block. Without it, the model is free to write
        prose and the dream's JSON parser does extra work."""
        fake_batch = SimpleNamespace(id="msgbatch_xyz")
        async_create = AsyncMock(return_value=fake_batch)
        fake_client = SimpleNamespace(
            messages=SimpleNamespace(batches=SimpleNamespace(create=async_create)),
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            await call_provider(
                provider="anthropic",
                model="claude-sonnet-4-6",
                api_key="sk-ant-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                tools=[{"name": "x", "parameters": {}}],
                tool_choice={"type": "tool", "name": "x"},
                execution_mode="batch",
                custom_id="x",
            )
        params = async_create.call_args.kwargs["requests"][0]["params"]
        assert params["tool_choice"] == {"type": "tool", "name": "x"}
        assert params["tools"][0]["name"] == "x"


class TestPollBatch:
    @pytest.mark.asyncio
    async def test_maps_ended_status(self):
        fake_client = SimpleNamespace(
            messages=SimpleNamespace(
                batches=SimpleNamespace(
                    retrieve=AsyncMock(
                        return_value=SimpleNamespace(processing_status="ended")
                    )
                )
            ),
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            assert (
                await poll_batch(
                    provider="anthropic",
                    provider_batch_id="msgbatch_1",
                    api_key="sk-ant-test",
                )
                == "ended"
            )

    @pytest.mark.asyncio
    async def test_maps_in_progress_to_processing(self):
        fake_client = SimpleNamespace(
            messages=SimpleNamespace(
                batches=SimpleNamespace(
                    retrieve=AsyncMock(
                        return_value=SimpleNamespace(processing_status="in_progress")
                    )
                )
            ),
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            assert (
                await poll_batch(
                    provider="anthropic",
                    provider_batch_id="x",
                    api_key="sk-ant-test",
                )
                == "processing"
            )

    @pytest.mark.asyncio
    async def test_unknown_status_reports_pending(self):
        """Future-proof: if Anthropic adds a new ``processing_status``
        value we don't recognize, we keep polling rather than failing
        the whole pass."""
        fake_client = SimpleNamespace(
            messages=SimpleNamespace(
                batches=SimpleNamespace(
                    retrieve=AsyncMock(
                        return_value=SimpleNamespace(
                            processing_status="some_future_state"
                        )
                    )
                )
            ),
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            assert (
                await poll_batch(
                    provider="anthropic",
                    provider_batch_id="x",
                    api_key="sk-ant-test",
                )
                == "pending"
            )

    @pytest.mark.asyncio
    async def test_openai_raises_not_implemented(self):
        with pytest.raises(NotImplementedError, match="anthropic"):
            await poll_batch(
                provider="openai",
                provider_batch_id="x",
                api_key="x",
            )


class TestDownloadBatchResults:
    @pytest.mark.asyncio
    async def test_extracts_text_block_content(self):
        """A succeeded result with a single text block flattens to the
        text content. That's the most common dream-pass result shape
        when tool_use isn't in play."""
        results_iter = _fake_async_iter(
            [
                SimpleNamespace(
                    custom_id="passid-1:consolidate",
                    result=SimpleNamespace(
                        type="succeeded",
                        message=SimpleNamespace(
                            stop_reason="end_turn",
                            content=[
                                SimpleNamespace(type="text", text='{"facts": []}')
                            ],
                            usage=SimpleNamespace(
                                input_tokens=10,
                                output_tokens=20,
                                cache_read_input_tokens=3,
                                cache_creation_input_tokens=2,
                            ),
                        ),
                    ),
                )
            ]
        )
        fake_client = SimpleNamespace(
            messages=SimpleNamespace(
                batches=SimpleNamespace(results=AsyncMock(return_value=results_iter))
            ),
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            rows = await download_batch_results(
                provider="anthropic",
                provider_batch_id="msgbatch_done",
                api_key="sk-ant-test",
            )
        assert len(rows) == 1
        row = rows[0]
        assert isinstance(row, BatchResultRow)
        assert row.custom_id == "passid-1:consolidate"
        assert row.content == '{"facts": []}'
        assert row.input_tokens == 10
        assert row.output_tokens == 20
        assert row.cache_read_tokens == 3
        assert row.cache_creation_tokens == 2
        assert row.error is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("thinking_first", [False, True])
    @pytest.mark.parametrize("stop_reason", ["tool_use", "max_tokens"])
    async def test_extracts_tool_use_input_as_json(self, thinking_first, stop_reason):
        """Step 5 leans on this: when the dream pass uses
        ``tool_choice={"type":"tool","name":...}`` to force structured
        output, the result is one ``tool_use`` block whose ``input``
        IS the structured payload. Flattening it to a JSON string is
        what the dream parser then validates against the Pydantic
        schema."""
        thinking = (
            [
                anthropic.types.ThinkingBlock(
                    type="thinking", thinking="reasoning", signature="signature"
                )
            ]
            if thinking_first
            else []
        )
        results_iter = _fake_async_iter(
            [
                SimpleNamespace(
                    custom_id="passid-1:sanitize",
                    result=SimpleNamespace(
                        type="succeeded",
                        message=SimpleNamespace(
                            stop_reason=stop_reason,
                            content=thinking
                            + [
                                anthropic.types.ToolUseBlock(
                                    type="tool_use",
                                    id="tool-1",
                                    name="submit_dream_ops",
                                    input={
                                        "writes": [],
                                        "summary_for_user": "ok",
                                    },
                                )
                            ],
                            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
                        ),
                    ),
                )
            ]
        )
        fake_client = SimpleNamespace(
            messages=SimpleNamespace(
                batches=SimpleNamespace(results=AsyncMock(return_value=results_iter))
            ),
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            rows = await download_batch_results(
                provider="anthropic",
                provider_batch_id="x",
                api_key="x",
            )
        assert rows[0].content == '{"writes": [], "summary_for_user": "ok"}'
        assert rows[0].error == ("max_tokens" if stop_reason == "max_tokens" else None)
        assert rows[0].output_tokens == 1

    @pytest.mark.asyncio
    async def test_tool_use_after_a_text_block_is_still_the_result(self):
        """Under ``tool_choice`` ``auto`` (a model that rejects a forced
        tool) a short text block can come before the call. The tool input
        is still the structured payload, not the text."""
        results_iter = _fake_async_iter(
            [
                SimpleNamespace(
                    custom_id="passid-1_recombine",
                    result=SimpleNamespace(
                        type="succeeded",
                        message=SimpleNamespace(
                            stop_reason="end_turn",
                            content=[
                                anthropic.types.TextBlock(
                                    type="text", text="Recording the proposals."
                                ),
                                anthropic.types.ToolUseBlock(
                                    type="tool_use",
                                    id="tool-1",
                                    name="emit_recombination",
                                    input={"proposals": []},
                                ),
                            ],
                            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
                        ),
                    ),
                )
            ]
        )
        fake_client = SimpleNamespace(
            messages=SimpleNamespace(
                batches=SimpleNamespace(results=AsyncMock(return_value=results_iter))
            ),
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            rows = await download_batch_results(
                provider="anthropic",
                provider_batch_id="x",
                api_key="x",
            )
        assert rows[0].content == '{"proposals": []}'

    @pytest.mark.asyncio
    async def test_errored_row_carries_error_string_with_zero_tokens(self):
        """Per-request errors do not fail the whole batch — they surface
        as a row with ``error`` set and token counts at 0. The
        BatchExecutor's dispatch handler reads this to mark the phase
        failed in the JobStatus row."""
        results_iter = _fake_async_iter(
            [
                SimpleNamespace(
                    custom_id="passid-1:recombine",
                    result=SimpleNamespace(
                        type="errored",
                        error=SimpleNamespace(message="content moderation"),
                    ),
                )
            ]
        )
        fake_client = SimpleNamespace(
            messages=SimpleNamespace(
                batches=SimpleNamespace(results=AsyncMock(return_value=results_iter))
            ),
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            rows = await download_batch_results(
                provider="anthropic",
                provider_batch_id="x",
                api_key="x",
            )
        assert rows[0].error is not None
        assert "content moderation" in rows[0].error
        assert rows[0].input_tokens == 0
        assert rows[0].output_tokens == 0


def test_batch_result_row_with_content_keeps_every_other_field():
    row = BatchResultRow(
        custom_id="passid-1_consolidate",
        content='Here are the facts: {"facts": []}',
        input_tokens=10,
        output_tokens=20,
        cache_read_tokens=3,
        cache_creation_tokens=2,
        error="kept as is",
        raw_result=object(),
    )

    swapped = row.with_content('{"facts": []}')

    assert swapped.content == '{"facts": []}'
    assert row.content == 'Here are the facts: {"facts": []}'
    # Every field the row has, so a field added later can't be dropped.
    for name in getattr(BatchResultRow, "__pydantic_fields__"):
        if name != "content":
            assert getattr(swapped, name) == getattr(row, name), name


def _fake_async_iter(items):
    """Build an awaitable that yields an async iterator over ``items``.

    The Anthropic SDK's ``batches.results()`` returns an awaitable
    yielding an async-iterable streamer; this helper mocks that shape
    without dragging the real SDK into the tests.
    """

    class _Iter:
        def __init__(self, items):
            self._items = list(items)

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self._items:
                raise StopAsyncIteration
            return self._items.pop(0)

    return _Iter(items)


# ---------------------------------------------------------------------------
# Streaming + non-streaming OpenAI-compat helpers (chat dispatch)
# ---------------------------------------------------------------------------


class TestCallProviderStream:
    """Regression coverage for ``call_provider_stream``. The chat
    baseline path delegates here; behavior changes break chat in
    user-facing ways (tokens stop streaming, tool calls drop, etc.)."""

    @pytest.mark.asyncio
    async def test_uses_provided_client_directly(self):
        """When a ``client`` is passed, the helper does NOT construct a
        new one — preserves the chat layer's module-cached client + its
        pooled HTTP connections."""
        from backend.util.llm.providers import call_provider_stream

        sentinel_stream = MagicMock(name="async_stream")
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=sentinel_stream)

        result = await call_provider_stream(
            client=client,
            model="gpt-4o",
            messages=[_msg("user", "hi")],
            extra_body={"foo": "bar"},
            stream_options={"include_usage": True},
        )

        assert result is sentinel_stream
        client.chat.completions.create.assert_awaited_once()
        kwargs = client.chat.completions.create.await_args.kwargs
        assert kwargs["stream"] is True
        assert kwargs["model"] == "gpt-4o"
        assert kwargs["extra_body"] == {"foo": "bar"}
        assert kwargs["stream_options"] == {"include_usage": True}

    @pytest.mark.asyncio
    async def test_builds_client_via_factory_when_not_provided(self):
        """When no ``client`` is passed, the helper instantiates one
        via ``client_factory(base_url, api_key)``."""
        from backend.util.llm.providers import call_provider_stream

        captured: dict[str, object] = {}

        class _StubClient:
            def __init__(self, *, base_url: str, api_key: str):
                captured["base_url"] = base_url
                captured["api_key"] = api_key
                self.chat = SimpleNamespace(completions=SimpleNamespace())
                self.chat.completions.create = AsyncMock(return_value="stream")

        result = await call_provider_stream(
            model="claude-sonnet-4-6",
            messages=[_msg("user", "hi")],
            base_url="https://api.test/v1",
            api_key="sk-test",
            client_factory=_StubClient,
        )

        assert result == "stream"
        assert captured == {
            "base_url": "https://api.test/v1",
            "api_key": "sk-test",
        }

    @pytest.mark.asyncio
    async def test_omit_max_tokens_drops_field_from_create_call(self):
        """OpenRouter's thinking routes inject their own ``max_tokens``
        default and 400 if the client sends one too. The chat baseline
        passes ``openai.omit`` to skip the field; the helper must
        actually drop it from create_kwargs (not pass it as the omit
        sentinel which would still register as 'present' on the dict)."""
        import openai

        from backend.util.llm.providers import call_provider_stream

        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value="s")
        await call_provider_stream(
            client=client,
            model="x",
            messages=[_msg("user", "hi")],
            max_tokens=openai.omit,
        )
        kwargs = client.chat.completions.create.await_args.kwargs
        assert "max_tokens" not in kwargs

    @pytest.mark.asyncio
    async def test_real_max_tokens_lands_in_create_kwargs(self):
        """Direct-Anthropic mode passes an explicit max_tokens because
        Anthropic refuses to default it when thinking is enabled. That
        value must reach the SDK call."""
        from backend.util.llm.providers import call_provider_stream

        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value="s")
        await call_provider_stream(
            client=client,
            model="claude-opus-4-1",
            messages=[_msg("user", "hi")],
            max_tokens=8192,
        )
        kwargs = client.chat.completions.create.await_args.kwargs
        assert kwargs["max_tokens"] == 8192

    @pytest.mark.asyncio
    async def test_raises_when_neither_client_nor_credentials(self):
        from backend.util.llm.providers import call_provider_stream

        with pytest.raises(ValueError, match="pass either"):
            await call_provider_stream(
                model="x",
                messages=[_msg("user", "hi")],
            )


class TestCallProviderOpenAICompatSync:
    @pytest.mark.asyncio
    async def test_uses_provided_client_directly(self):
        from backend.util.llm.providers import call_provider_openai_compat_sync

        sentinel = MagicMock(name="response")
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=sentinel)

        result = await call_provider_openai_compat_sync(
            client=client,
            model="claude-haiku-4-5",
            messages=[_msg("user", "hi")],
            max_tokens=20,
            extra_body={"usage": {"include": True}},
        )

        assert result is sentinel
        kwargs = client.chat.completions.create.await_args.kwargs
        assert kwargs["model"] == "claude-haiku-4-5"
        assert kwargs["max_tokens"] == 20
        assert kwargs["extra_body"] == {"usage": {"include": True}}
        assert "stream" not in kwargs

    @pytest.mark.asyncio
    async def test_raises_when_neither_client_nor_credentials(self):
        from backend.util.llm.providers import call_provider_openai_compat_sync

        with pytest.raises(ValueError, match="pass either"):
            await call_provider_openai_compat_sync(
                model="x",
                messages=[_msg("user", "hi")],
                max_tokens=20,
            )


class TestCancelBatch:
    @pytest.mark.asyncio
    async def test_anthropic_cancel_calls_sdk_and_returns_true(self):
        from backend.util.llm.providers import cancel_batch

        async_cancel = AsyncMock(return_value=SimpleNamespace(id="msgbatch_x"))
        fake_client = SimpleNamespace(
            messages=SimpleNamespace(batches=SimpleNamespace(cancel=async_cancel))
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            ok = await cancel_batch(
                provider="anthropic",
                provider_batch_id="msgbatch_x",
                api_key="sk-test",
            )
        assert ok is True
        async_cancel.assert_awaited_once_with("msgbatch_x")

    @pytest.mark.asyncio
    async def test_non_anthropic_provider_returns_false(self):
        from backend.util.llm.providers import cancel_batch

        ok = await cancel_batch(
            provider="openai", provider_batch_id="b1", api_key="sk-test"
        )
        assert ok is False

    @pytest.mark.asyncio
    async def test_cancel_swallows_sdk_error_returns_false(self):
        from backend.util.llm.providers import cancel_batch

        async_cancel = AsyncMock(side_effect=RuntimeError("boom"))
        fake_client = SimpleNamespace(
            messages=SimpleNamespace(batches=SimpleNamespace(cancel=async_cancel))
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            ok = await cancel_batch(
                provider="anthropic", provider_batch_id="b1", api_key="sk-test"
            )
        assert ok is False


class TestAnthropicTemperatureDeprecation:
    """Anthropic rejects ``temperature`` on its newest models with
    '`temperature` is deprecated for this model.' (verified live:
    claude-opus-4-7 and claude-opus-4-8 reject; sonnet-4-6 accepts).
    The dream pass's recombine phase died on this nightly — the param
    must be stripped for known-rejecting models, and the sync path
    must self-heal for unknown future ones."""

    def _fake_response(self):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            stop_reason="end_turn",
        )

    @pytest.mark.asyncio
    async def test_sync_omits_temperature_for_deprecating_model(self):
        async_create = AsyncMock(return_value=self._fake_response())
        fake_client = SimpleNamespace(messages=SimpleNamespace(create=async_create))
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            await call_provider(
                provider="anthropic",
                model="claude-opus-4-7",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                temperature=0.9,
            )
        assert "temperature" not in async_create.call_args.kwargs

    @pytest.mark.asyncio
    async def test_sync_retries_without_temperature_on_deprecation_error(self):
        """Self-healing for future models the deny-list doesn't know:
        one retry without the param, same call otherwise."""
        import httpx

        err = anthropic.BadRequestError(
            message="`temperature` is deprecated for this model.",
            response=httpx.Response(
                400, request=httpx.Request("POST", "https://api.anthropic.com")
            ),
            body={"error": {"message": "`temperature` is deprecated for this model."}},
        )
        async_create = AsyncMock(side_effect=[err, self._fake_response()])
        fake_client = SimpleNamespace(messages=SimpleNamespace(create=async_create))
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            result = await call_provider(
                provider="anthropic",
                model="claude-sonnet-9-9",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                temperature=0.9,
            )
        assert isinstance(result, ProviderResponse)
        assert async_create.await_count == 2
        first, second = async_create.await_args_list
        assert first.kwargs["temperature"] == 0.9
        assert "temperature" not in second.kwargs

    @pytest.mark.asyncio
    async def test_sync_retry_detection_is_case_insensitive(self):
        """The deprecation message wording/casing isn't contractual — a
        future model returning 'Temperature ... Deprecated' must still
        trigger the self-healing retry, not fall through and fail."""
        import httpx

        err = anthropic.BadRequestError(
            message="Temperature is Deprecated for this model.",
            response=httpx.Response(
                400, request=httpx.Request("POST", "https://api.anthropic.com")
            ),
            body={"error": {"message": "Temperature is Deprecated for this model."}},
        )
        async_create = AsyncMock(side_effect=[err, self._fake_response()])
        fake_client = SimpleNamespace(messages=SimpleNamespace(create=async_create))
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            result = await call_provider(
                provider="anthropic",
                model="claude-sonnet-9-9",
                api_key="sk-test",
                messages=[_msg("user", "hi")],
                max_tokens=10,
                temperature=0.9,
            )
        assert isinstance(result, ProviderResponse)
        assert async_create.await_count == 2
        first, second = async_create.await_args_list
        assert first.kwargs["temperature"] == 0.9
        assert "temperature" not in second.kwargs

    @pytest.mark.asyncio
    async def test_batch_omits_temperature_for_deprecating_model(self):
        """Batch errors come back hours later in the result rows — the
        param must never be submitted for known-rejecting models."""
        fake_batch = SimpleNamespace(id="msgbatch_x")
        async_create = AsyncMock(return_value=fake_batch)
        fake_client = SimpleNamespace(
            messages=SimpleNamespace(batches=SimpleNamespace(create=async_create)),
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            await call_provider(
                provider="anthropic",
                model="claude-opus-4-7",
                api_key="sk-ant-test",
                messages=[_msg("user", "recombine this")],
                max_tokens=100,
                temperature=0.9,
                execution_mode="batch",
                custom_id="p1_recombine",
            )
        params = async_create.call_args.kwargs["requests"][0]["params"]
        assert "temperature" not in params

    @pytest.mark.asyncio
    async def test_batch_keeps_temperature_for_supporting_model(self):
        fake_batch = SimpleNamespace(id="msgbatch_y")
        async_create = AsyncMock(return_value=fake_batch)
        fake_client = SimpleNamespace(
            messages=SimpleNamespace(batches=SimpleNamespace(create=async_create)),
        )
        with patch(
            "backend.util.llm.providers.anthropic.AsyncAnthropic",
            return_value=fake_client,
        ):
            await call_provider(
                provider="anthropic",
                model="claude-sonnet-4-6",
                api_key="sk-ant-test",
                messages=[_msg("user", "consolidate this")],
                max_tokens=100,
                temperature=0.2,
                execution_mode="batch",
                custom_id="p1_consolidate",
            )
        params = async_create.call_args.kwargs["requests"][0]["params"]
        assert params["temperature"] == 0.2


class TestClaude5TemperatureRejection:
    """The Claude 5 family 400s on non-default sampling params — the strip
    list is load-bearing for batch (dream) submissions, which have no
    retry self-heal."""

    @pytest.mark.parametrize(
        "model",
        [
            "claude-sonnet-5",
            "claude-fable-5",
            "claude-mythos-5",
            "claude-opus-5",
            "claude-haiku-5-5",
            "claude-opus-4-7",
            "claude-opus-4-8",
        ],
    )
    def test_rejecting_family_members_stripped(self, model: str):
        assert _anthropic_accepts_temperature(model) is False

    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-sonnet-5",
            "anthropic.claude-sonnet-5",
            "openrouter/anthropic/claude-sonnet-5",
            "us.anthropic.claude-sonnet-5",
            "anthropic/claude-opus-5",
        ],
    )
    def test_vendor_prefixed_forms_stripped(self, model: str):
        assert _anthropic_accepts_temperature(model) is False

    @pytest.mark.parametrize(
        "model",
        ["claude-sonnet-4-6", "claude-opus-4-6", "anthropic/claude-sonnet-4-6"],
    )
    def test_accepting_models_keep_temperature(self, model: str):
        assert _anthropic_accepts_temperature(model) is True

    @staticmethod
    def _err(msg: str) -> anthropic.BadRequestError:
        resp = httpx.Response(
            400,
            request=httpx.Request("POST", "https://api.anthropic.com"),
            json={"error": {"message": msg}},
        )
        return anthropic.BadRequestError(msg, response=resp, body=None)

    @pytest.mark.parametrize(
        "message",
        [
            "`temperature` is deprecated for this model",
            "temperature is not supported by this model",
            "temperature is unsupported on this model",
            "the temperature parameter was removed for this model",
        ],
    )
    def test_self_heal_matches_all_rejection_phrasings(self, message: str):
        assert _is_temperature_deprecation_error(self._err(message))

    @pytest.mark.parametrize(
        "message",
        [
            "rate limited",
            # Phrase words without 'temperature' must not match.
            "this model is deprecated",
        ],
    )
    def test_self_heal_ignores_unrelated_errors(self, message: str):
        assert not _is_temperature_deprecation_error(self._err(message))


class TestForcedToolChoiceCapability:
    """Opus 5.5 and the Fable 5.1 / Mythos 5.1 line answer a forced
    ``tool_choice`` with a 400. Exact slugs, not family prefixes: Sonnet 5
    and Opus 5 still accept a forced tool."""

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-5-5",
            "anthropic/claude-opus-5.5",
            "anthropic.claude-opus-5-5",
            "claude-opus-5-5-20261015",
            "claude-opus-5-6",
            "anthropic/claude-opus-5.6",
            "claude-sonnet-5-6",
            "anthropic/claude-sonnet-5.6",
            "claude-sonnet-5-5",
            "anthropic/claude-sonnet-5.5",
            "anthropic.claude-sonnet-5-5",
            "claude-sonnet-5-5-20260928",
            "claude-fable-5-1",
            "claude-fable-5-2",
            "claude-mythos-5-1",
        ],
    )
    def test_rejecting_models(self, model: str):
        assert anthropic_accepts_forced_tool_choice(model) is False

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-5",
            "anthropic/claude-opus-5",
            "claude-sonnet-5",
            "claude-fable-5",
            "claude-opus-4-8",
            "claude-haiku-4-5-20251001",
        ],
    )
    def test_accepting_models(self, model: str):
        assert anthropic_accepts_forced_tool_choice(model) is True

    @staticmethod
    def _err(msg: str) -> anthropic.BadRequestError:
        resp = httpx.Response(
            400,
            request=httpx.Request("POST", "https://api.anthropic.com"),
            json={"error": {"message": msg}},
        )
        return anthropic.BadRequestError(msg, response=resp, body=None)

    def test_rejection_matches_anthropics_400(self):
        assert is_forced_tool_choice_rejection(
            self._err(
                'tool_choice: type "tool" and "any" are not supported for this model.'
            )
        )

    @pytest.mark.parametrize(
        "message",
        [
            "temperature is not supported by this model",
            "tool_choice.name: Field required",
            "rate limited",
        ],
    )
    def test_rejection_ignores_other_errors(self, message: str):
        assert not is_forced_tool_choice_rejection(self._err(message))

    def test_only_a_bad_request_counts_as_the_rejection(self):
        """The documented text is not enough on its own: a 500 or an
        exception of our own quoting it is not Anthropic's 400."""
        text = 'tool_choice: type "tool" and "any" are not supported for this model.'
        server_error = anthropic.InternalServerError(
            text,
            response=httpx.Response(
                500, request=httpx.Request("POST", "https://api.anthropic.com")
            ),
            body=None,
        )
        assert not is_forced_tool_choice_rejection(server_error)
        assert not is_forced_tool_choice_rejection(RuntimeError(text))
