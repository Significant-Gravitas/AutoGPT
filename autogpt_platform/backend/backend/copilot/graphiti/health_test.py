"""Tests for the memory health checks (``health.py``)."""

import asyncio
import json
import logging
import threading
from collections.abc import Callable
from time import monotonic
from unittest.mock import AsyncMock, MagicMock, patch

import anthropic
import httpx
import openai
import pytest
from graphiti_core.embedder import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.llm_client import LLMConfig
from graphiti_core.llm_client.errors import RateLimitError
from graphiti_core.nodes import EntityNode
from graphiti_core.prompts.models import Message
from pydantic import BaseModel

from backend.copilot.graphiti import health
from backend.copilot.graphiti.llm_client import GraphitiOpenAIClient
from backend.util.clients import OPENROUTER_BASE_URL

# A hung call is held for this long; a probe that stops at its budget returns
# long before, so the bound is generous and a regression still shows.
_HANG_SECONDS = 10


@pytest.fixture(autouse=True)
def _fresh_state():
    health.reset_for_tests()
    yield
    health.reset_for_tests()


def _config(
    *,
    embedder_key: str = "",
    embedder_url: str | None = None,
    llm_key: str = "llm-key",
    llm_url: str = OPENROUTER_BASE_URL,
    model: str = "text-embedding-3-small",
    llm_model: str = "openai/gpt-4o-mini",
    llm_provider: str = "openai_compatible",
) -> MagicMock:
    cfg = MagicMock()
    cfg.llm_provider = llm_provider
    cfg.resolve_embedder_api_key.return_value = embedder_key
    cfg.resolve_embedder_base_url.return_value = embedder_url
    cfg.resolve_llm_api_key.return_value = llm_key
    cfg.resolve_llm_base_url.return_value = llm_url
    cfg.embedder_model = model
    cfg.llm_model = llm_model
    return cfg


def _rejected() -> openai.AuthenticationError:
    return openai.AuthenticationError(
        "bad key",
        response=httpx.Response(401, request=httpx.Request("POST", "http://x")),
        body=None,
    )


# The two shapes of OpenAI's "no credit" answer: the older one repeats the type
# as its code, the current one names the cause.
OUT_OF_CREDIT = [
    {"type": "insufficient_quota", "code": "insufficient_quota"},
    {"type": "insufficient_quota", "code": "credit_balance_exhausted"},
]
ORDINARY_RATE_LIMIT = {"type": "requests", "code": "rate_limit_exceeded"}
# OpenRouter's temporary 402, copied from its docs and never seen live:
# https://openrouter.ai/docs/api_reference/limits ("In-flight spending budget",
# read 2026-12-25).
IN_FLIGHT_BUDGET = {
    "code": 402,
    "metadata": {
        "reason": "in_flight_budget_exhausted",
        "limit_source": "openrouter_in_flight_budget",
    },
}


def _refusing_client(status: int, error: dict) -> openai.AsyncOpenAI:
    """The real SDK, whose every request is answered with this error."""

    def answer(_request: httpx.Request) -> httpx.Response:
        body = {"error": {"message": "raw provider text sk-secret", **error}}
        return httpx.Response(status, json=body)

    return _client_answering(answer)


def _client_answering(
    answer: Callable[[httpx.Request], httpx.Response],
) -> openai.AsyncOpenAI:
    transport = httpx.MockTransport(answer)
    return openai.AsyncOpenAI(
        api_key="k", max_retries=0, http_client=httpx.AsyncClient(transport=transport)
    )


class _Fact(BaseModel):
    ok: bool


def _answered(text: str | None) -> dict:
    """A Responses API answer with this text, or with none."""
    content = {"type": "output_text", "text": text, "annotations": []}
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [content],
    }
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "m",
        "status": "completed",
        "output": [] if text is None else [message],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


class TestSetupProblem:
    def test_no_embedder_key_against_openai_is_a_problem(self):
        with patch.object(health, "graphiti_config", _config()):
            assert health.embedder_setup_problem() == health.MISSING_EMBEDDER_KEY
            assert health.setup_problem() == health.MISSING_EMBEDDER_KEY

    def test_an_embedder_key_is_fine(self):
        with patch.object(health, "graphiti_config", _config(embedder_key="k")):
            assert health.embedder_setup_problem() is None
            assert health.setup_problem() is None

    def test_a_local_embeddings_server_needs_no_key(self):
        with patch.object(
            health, "graphiti_config", _config(embedder_url="http://localhost:11434/v1")
        ):
            assert health.embedder_setup_problem() is None

    def test_no_extraction_key_is_a_problem(self):
        cfg = _config(embedder_key="k", llm_key="")
        with patch.object(health, "graphiti_config", cfg):
            assert health.llm_setup_problem() == health.MISSING_LLM_KEY
            assert health.setup_problem() == health.MISSING_LLM_KEY

    def test_a_local_extraction_server_needs_no_key(self):
        cfg = _config(embedder_key="k", llm_key="", llm_url="http://localhost:11434/v1")
        with patch.object(health, "graphiti_config", cfg):
            assert health.llm_setup_problem() is None
            assert health.setup_problem() is None

    def test_the_operator_messages_name_the_setting_to_change(self):
        assert "OPENAI_API_KEY" in health.MISSING_EMBEDDER_KEY
        assert "OPEN_ROUTER_API_KEY" in health.MISSING_LLM_KEY
        assert "copilot" not in health.MISSING_EMBEDDER_KEY
        assert "copilot" not in health.MISSING_LLM_KEY
        assert "copilot" not in health.REJECTED_KEY

    def test_the_chat_messages_hide_setting_names(self):
        assert "OPENAI_API_KEY" not in health.USER_NOT_SET_UP
        assert "GRAPHITI_" not in health.USER_NOT_SET_UP
        assert "copilot" not in health.USER_NOT_SET_UP
        assert "OPENAI_API_KEY" not in health.USER_KEY_REJECTED


class TestRejectedKey:
    def test_a_401_is_recognised(self):
        assert health.is_rejected_key(_rejected())

    def test_a_401_that_was_wrapped_is_recognised(self):
        try:
            try:
                raise _rejected()
            except openai.AuthenticationError as inner:
                raise RuntimeError("search failed") from inner
        except RuntimeError as outer:
            assert health.is_rejected_key(outer)

    def test_another_failure_is_not(self):
        assert not health.is_rejected_key(RuntimeError("down"))

    def test_a_cyclic_chain_ends(self):
        a, b = RuntimeError("a"), RuntimeError("b")
        a.__cause__, b.__cause__ = b, a
        assert not health.is_rejected_key(a)


class TestFailureMessage:
    def test_setup_problem_wins(self):
        with patch.object(health, "graphiti_config", _config()):
            assert health.failure_message(RuntimeError("x")) == (
                health.MISSING_EMBEDDER_KEY
            )

    def test_a_rejected_key_is_named(self):
        with patch.object(health, "graphiti_config", _config(embedder_key="k")):
            assert health.failure_message(_rejected()) == health.REJECTED_KEY

    def test_anything_else_stays_generic(self):
        with patch.object(health, "graphiti_config", _config(embedder_key="k")):
            assert health.failure_message(RuntimeError("x")) == (
                health.GENERIC_UNAVAILABLE
            )
            assert health.failure_message() == health.GENERIC_UNAVAILABLE


class TestLogging:
    def test_a_key_problem_is_logged_once_per_interval(self, caplog):
        with patch.object(health, "graphiti_config", _config()):
            with caplog.at_level(logging.ERROR, logger=health.logger.name):
                health.log_ingest_failure(RuntimeError("x"))
                health.log_ingest_failure(RuntimeError("x"))
        assert len(caplog.records) == 1
        assert "OPENAI_API_KEY" in caplog.records[0].getMessage()

    def test_it_logs_again_after_the_interval(self, caplog):
        with (
            patch.object(health, "graphiti_config", _config()),
            patch.object(health, "monotonic", side_effect=[0.0, 1000.0]),
            caplog.at_level(logging.ERROR, logger=health.logger.name),
        ):
            health.log_ingest_failure(RuntimeError("x"))
            health.log_ingest_failure(RuntimeError("x"))
        assert len(caplog.records) == 2

    def test_other_failures_are_not_added(self, caplog):
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            caplog.at_level(logging.ERROR, logger=health.logger.name),
        ):
            health.log_ingest_failure(RuntimeError("x"))
        assert caplog.records == []

    def test_a_rejected_key_is_logged(self, caplog):
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            caplog.at_level(logging.ERROR, logger=health.logger.name),
        ):
            health.log_ingest_failure(_rejected())
        assert len(caplog.records) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error", [*OUT_OF_CREDIT, ORDINARY_RATE_LIMIT])
    @pytest.mark.parametrize("asked", ["embedder", "extraction"])
    async def test_an_empty_account_is_logged_and_a_rate_limit_is_not(
        self, caplog, asked, error
    ):
        """What graphiti's own clients raise: extraction wraps a 429 in an
        error of its own, with nothing but the cause to read."""
        client = _refusing_client(429, error)
        if asked == "embedder":
            request = OpenAIEmbedder(client=client).create("a fact")
        else:
            llm = GraphitiOpenAIClient(
                config=LLMConfig(api_key="k", model="gpt-4o-mini"), client=client
            )
            request = llm.generate_response(
                [Message(role="system", content="s"), Message(role="user", content="u")]
            )
        async with client:
            with pytest.raises((openai.RateLimitError, RateLimitError)) as raised:
                await request

        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            caplog.at_level(logging.ERROR, logger=health.logger.name),
        ):
            health.log_ingest_failure(raised.value)

        logged = [record.getMessage() for record in caplog.records]
        if error == ORDINARY_RATE_LIMIT:
            assert logged == []
        else:
            [line] = logged
            assert health.NO_CREDIT in line
            assert "raw provider text" not in line

    def test_startup_logs_a_missing_key_and_stays_quiet_when_set(self, caplog):
        with caplog.at_level(logging.ERROR, logger=health.logger.name):
            with patch.object(health, "graphiti_config", _config(embedder_key="k")):
                health.log_startup_problem()
            assert caplog.records == []
            with patch.object(health, "graphiti_config", _config()):
                health.log_startup_problem()
        assert len(caplog.records) == 1


_COMPLETED = MagicMock(status="completed", error=None, incomplete_details=None)
_EMBEDDED = MagicMock(data=[MagicMock(embedding=[0.0])])


def _openai_client(create: AsyncMock) -> MagicMock:
    client = MagicMock()
    client.embeddings.create = create
    client.responses.parse = create
    client.close = AsyncMock()
    return client


class TestProbeEmbedder:
    @pytest.mark.asyncio
    async def test_no_key_answers_without_a_request(self):
        with (
            patch.object(health, "graphiti_config", _config()),
            patch.object(health.openai, "AsyncOpenAI") as factory,
        ):
            result = await health.probe_embedder()
        assert result.status == "missing_key"
        factory.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_working_key_is_ok(self):
        client = _openai_client(AsyncMock(return_value=_EMBEDDED))
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(health.openai, "AsyncOpenAI", return_value=client),
        ):
            result = await health.probe_embedder()
        assert (result.status, result.message) == ("ok", None)
        client.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_the_check_sends_what_a_save_sends(self):
        """A server that takes only text, or only a list, would answer the two
        differently, and the check decides whether a save goes ahead."""
        sent: list[tuple[str, dict]] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent.append((request.url.path, json.loads(request.content)))
            return httpx.Response(200, json={"data": [{"embedding": [0.0]}]})

        client = _client_answering(answer)
        config = _config(embedder_key="k", model="some-embedder")
        embedder = OpenAIEmbedder(
            OpenAIEmbedderConfig(embedding_model="some-embedder"), client
        )
        await EntityNode(name="a fact", group_id="g").generate_name_embedding(embedder)
        with (
            patch.object(health, "graphiti_config", config),
            patch.object(health.openai, "AsyncOpenAI", return_value=client),
        ):
            result = await health.probe_embedder()

        assert (result.status, result.message) == ("ok", None)
        [(save_path, save), (check_path, check)] = sent
        assert check_path == save_path
        assert (save.pop("input"), check.pop("input")) == (
            ["a fact"],
            ["memory health check"],
        )
        assert check == save

    @pytest.mark.asyncio
    async def test_a_rejected_key_is_reported(self):
        client = _openai_client(AsyncMock(side_effect=_rejected()))
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="bad")),
            patch.object(health.openai, "AsyncOpenAI", return_value=client),
        ):
            result = await health.probe_embedder()
        assert result.status == "rejected"
        assert result.message == health.REJECTED_KEY

    @pytest.mark.asyncio
    async def test_a_malformed_base_url_is_reported_not_raised(self):
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(
                health.openai,
                "AsyncOpenAI",
                side_effect=ValueError("bad url"),
            ),
        ):
            result = await health.probe_embedder()
        assert result.status == "unreachable"
        assert "ValueError" in (result.message or "")

    def test_key_hints_name_the_chat_keys_in_precedence_order(self):
        assert health.EMBEDDER_KEY_HINT.index(
            "CHAT_OPENAI_API_KEY"
        ) < health.EMBEDDER_KEY_HINT.index("OPENAI_API_KEY (")
        assert health.LLM_KEY_HINT.index("CHAT_API_KEY") < health.LLM_KEY_HINT.index(
            "OPEN_ROUTER_API_KEY"
        )

    @pytest.mark.asyncio
    async def test_an_unreachable_service_is_reported_not_raised(self):
        client = _openai_client(AsyncMock(side_effect=ConnectionError("no route")))
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(health.openai, "AsyncOpenAI", return_value=client),
        ):
            result = await health.probe_embedder()
        assert result.status == "unreachable"
        assert "ConnectionError" in (result.message or "")
        assert "no route" not in (result.message or "")

    @pytest.mark.asyncio
    async def test_the_result_is_reused_for_a_minute(self):
        create = AsyncMock(return_value=_EMBEDDED)
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(
                health.openai, "AsyncOpenAI", return_value=_openai_client(create)
            ),
        ):
            first = await health.probe_embedder()
            second = await health.probe_embedder()
        assert first is second
        create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_forced_probe_ignores_the_cached_result(self):
        create = AsyncMock(return_value=_EMBEDDED)
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(
                health.openai, "AsyncOpenAI", return_value=_openai_client(create)
            ),
        ):
            await health.probe_embedder()
            await health.probe_embedder(force=True)
        assert create.await_count == 2

    @pytest.mark.asyncio
    async def test_concurrent_callers_share_one_request(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_create(**_kwargs):
            started.set()
            await release.wait()
            return _EMBEDDED

        create = AsyncMock(side_effect=slow_create)
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(
                health.openai, "AsyncOpenAI", return_value=_openai_client(create)
            ),
        ):
            first = asyncio.create_task(health.probe_embedder())
            await started.wait()
            second = asyncio.create_task(health.probe_embedder())
            await asyncio.sleep(0)
            release.set()
            results = await asyncio.gather(first, second)
        assert results[0] is results[1]
        create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_overlapping_refreshes_share_one_request(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_create(**_kwargs):
            started.set()
            await release.wait()
            return _EMBEDDED

        create = AsyncMock(return_value=_EMBEDDED)
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(
                health.openai, "AsyncOpenAI", return_value=_openai_client(create)
            ),
        ):
            await health.probe_embedder()
            create.side_effect = slow_create
            first = asyncio.create_task(health.probe_embedder(force=True))
            await started.wait()
            second = asyncio.create_task(health.probe_embedder(force=True))
            await asyncio.sleep(0)
            release.set()
            results = await asyncio.gather(first, second)
        assert results[0] is results[1]
        assert create.await_count == 2


class TestProbeLlm:
    @pytest.mark.asyncio
    async def test_a_rejected_extraction_key_is_reported(self):
        client = _openai_client(AsyncMock(side_effect=_rejected()))
        with (
            patch.object(
                health, "graphiti_config", _config(embedder_key="k", llm_key="bad")
            ),
            patch.object(health.openai, "AsyncOpenAI", return_value=client),
        ):
            result = await health.probe_llm()
        assert result.status == "rejected"
        assert result.message == health.REJECTED_KEY

    @pytest.mark.asyncio
    async def test_a_working_extraction_key_is_ok(self):
        create = AsyncMock(return_value=_COMPLETED)
        with (
            patch.object(
                health,
                "graphiti_config",
                _config(embedder_key="k", llm_model="gpt-6-luna"),
            ),
            patch.object(
                health.openai, "AsyncOpenAI", return_value=_openai_client(create)
            ),
        ):
            result = await health.probe_llm()
        assert (result.status, result.message) == ("ok", None)
        create.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model", ["gpt-6-luna", "openai/gpt-6-luna", "gpt-5-mini", "o3", "local-model"]
    )
    async def test_the_check_sends_what_extraction_sends(self, model):
        """A field only one of them sends could fail one alone: the check once
        sent ``max_tokens``, which OpenAI's o-series models refuse."""
        sent: list[tuple[str, dict]] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent.append((request.url.path, json.loads(request.content)))
            return httpx.Response(200, json=_answered('{"ok": true}'))

        client = _client_answering(answer)
        config = _config(embedder_key="k", llm_model=model)
        extraction = GraphitiOpenAIClient(config=LLMConfig(model=model), client=client)
        await extraction.generate_response(
            [Message(role="system", content="s"), Message(role="user", content="u")],
            _Fact,
        )
        with (
            patch.object(health, "graphiti_config", config),
            patch.object(health.openai, "AsyncOpenAI", return_value=client),
        ):
            result = await health.probe_llm()

        assert (result.status, result.message) == ("ok", None)
        [(real_path, real), (check_path, check)] = sent
        assert check_path == real_path
        assert check.pop("max_output_tokens") == 16
        assert real.pop("max_output_tokens") > 16
        for request in (real, check):
            del request["input"]
            text_format = request["text"]["format"]
            del text_format["name"], text_format["schema"]
        assert check == real

    @pytest.mark.asyncio
    @pytest.mark.parametrize("text", ['{"ok', None])
    async def test_an_answer_cut_short_still_counts(self, text):
        """16 tokens may not be enough for a whole answer, or for any of it."""
        cut_short = {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
        }

        def answer(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_answered(text) | cut_short)

        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(
                health.openai, "AsyncOpenAI", return_value=_client_answering(answer)
            ),
        ):
            result = await health.probe_llm()
        assert (result.status, result.message) == ("ok", None)

    @pytest.mark.asyncio
    async def test_a_400_only_the_checks_low_limit_gets_is_no_failure(self):
        """OpenRouter's docs give a 400 for an answer that reaches its limit
        (``max_tokens_exceeded``). Extraction's limit is far higher."""
        limits: list[int] = []

        def answer(request: httpx.Request) -> httpx.Response:
            limits.append(json.loads(request.content)["max_output_tokens"])
            if limits[-1] == 16:
                return httpx.Response(400, json={"error": {"message": "limit"}})
            return httpx.Response(200, json=_answered('{"ok": true}'))

        client = _client_answering(answer)
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(health.openai, "AsyncOpenAI", return_value=client),
        ):
            result = await health.probe_llm()
        assert result.status == "ok"
        assert limits == [16, GraphitiOpenAIClient(client=client).max_tokens]
        assert health.user_save_problem(result) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("text", ['{"ok', None])
    @pytest.mark.parametrize(
        ("failure", "says"),
        [
            (
                {
                    "status": "failed",
                    "error": {"code": "server_error", "message": "raw text"},
                },
                "a problem of its own",
            ),
            (
                {
                    "status": "failed",
                    "error": {"code": "rate_limit_exceeded", "message": "raw text"},
                },
                "too many requests",
            ),
            ({"status": "cancelled"}, "a problem of its own"),
            # A proxy can send any JSON as the code.
            (
                {"status": "failed", "error": {"code": ["x"], "message": "raw text"}},
                "a problem of its own",
            ),
            (
                {
                    "status": "failed",
                    "error": {"code": {"a": 1}, "message": "raw text"},
                },
                "a problem of its own",
            ),
            (
                {
                    "status": "incomplete",
                    "incomplete_details": {"reason": "content_filter"},
                },
                "its content filter stopped the answer",
            ),
        ],
    )
    async def test_a_failed_answer_is_not_a_working_model(self, failure, says, text):
        """HTTP 200 and no exception: only the response says that it failed."""

        def answer(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_answered(text) | failure)

        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(
                health.openai, "AsyncOpenAI", return_value=_client_answering(answer)
            ),
        ):
            result = await health.probe_llm()
        assert result.status == "refused"
        assert "took a test request but failed to answer it" in result.message
        assert says in result.message
        assert "raw text" not in result.message
        assert health.user_save_problem(result) is None

    @pytest.mark.asyncio
    async def test_a_forced_extraction_probe_ignores_the_cached_result(self):
        create = AsyncMock(return_value=_COMPLETED)
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(
                health.openai, "AsyncOpenAI", return_value=_openai_client(create)
            ),
        ):
            await health.probe_llm()
            await health.probe_llm(force=True)
        assert create.await_count == 2

    @pytest.mark.asyncio
    async def test_concurrent_extraction_callers_share_one_request(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_create(**_kwargs):
            started.set()
            await release.wait()
            return _COMPLETED

        create = AsyncMock(side_effect=slow_create)
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(
                health.openai, "AsyncOpenAI", return_value=_openai_client(create)
            ),
        ):
            first = asyncio.create_task(health.probe_llm())
            await started.wait()
            second = asyncio.create_task(health.probe_llm())
            await asyncio.sleep(0)
            release.set()
            results = await asyncio.gather(first, second)
        assert results[0] is results[1]
        create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_overlapping_extraction_refreshes_share_one_request(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_create(**_kwargs):
            started.set()
            await release.wait()
            return _COMPLETED

        create = AsyncMock(return_value=_COMPLETED)
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(
                health.openai, "AsyncOpenAI", return_value=_openai_client(create)
            ),
        ):
            await health.probe_llm()
            create.side_effect = slow_create
            first = asyncio.create_task(health.probe_llm(force=True))
            await started.wait()
            second = asyncio.create_task(health.probe_llm(force=True))
            await asyncio.sleep(0)
            release.set()
            results = await asyncio.gather(first, second)
        assert results[0] is results[1]
        assert create.await_count == 2


class TestAnAnsweredRefusal:
    """A provider that answers with an error is there: the message says what it
    answered, not that it "did not answer"."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("code", "says"),
        [
            (402, "no credit left"),
            (403, "not allowed to use this model"),
            (404, "does not have this model"),
            (429, "too many requests, or the quota is used up"),
            (400, "the model name may be wrong"),
            (422, "refused the request"),
            (503, "a problem of its own"),
        ],
    )
    @pytest.mark.parametrize("probe", ["probe_embedder", "probe_llm"])
    async def test_the_message_says_what_the_provider_answered(self, probe, code, says):
        asked: list[str] = []

        def answer(request: httpx.Request) -> httpx.Response:
            asked.append(request.url.path)
            return httpx.Response(
                code, json={"error": {"message": "raw provider text sk-secret"}}
            )

        real_client = openai.AsyncOpenAI

        def client(**kwargs):
            transport = httpx.MockTransport(answer)
            return real_client(
                **kwargs, http_client=httpx.AsyncClient(transport=transport)
            )

        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(health.openai, "AsyncOpenAI", client),
        ):
            result = await getattr(health, probe)()

        assert result.status == "refused"
        assert f"HTTP {code}" in result.message
        assert says in result.message
        assert "did not answer" not in result.message
        assert "raw provider text" not in result.message
        # Only a 400 to the extraction check is asked again.
        assert len(asked) == (2 if (probe, code) == ("probe_llm", 400) else 1)


class TestAnEmptyAccountOrABusyOne:
    """OpenAI answers 429 both for "too many requests" and for an account with
    no credit left, and OpenRouter answers 402 for both. Only the error's own
    fields tell them apart."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error", OUT_OF_CREDIT)
    @pytest.mark.parametrize("probe", ["probe_embedder", "probe_llm"])
    async def test_no_credit_left_stops_a_save(self, probe, error):
        result = await self._probe(probe, error)
        assert result.status == "refused"
        assert "HTTP 429: the account has no credit left" in result.message
        assert "too many requests" not in result.message
        assert "raw provider text" not in result.message
        assert health.user_save_problem(result) == health.USER_NO_CREDIT

    @pytest.mark.asyncio
    @pytest.mark.parametrize("probe", ["probe_embedder", "probe_llm"])
    async def test_openrouters_temporary_402_does_not(self, probe):
        """From OpenRouter's docs only (see ``IN_FLIGHT_BUDGET``)."""
        result = await self._probe(probe, IN_FLIGHT_BUDGET, status=402)
        assert result.status == "refused"
        assert "HTTP 402: too many requests are running at once" in result.message
        assert "no credit" not in result.message
        assert health.user_save_problem(result) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("probe", ["probe_embedder", "probe_llm"])
    async def test_a_code_that_is_not_text_does_not_break_the_check(self, probe):
        result = await self._probe(probe, {"code": ["x"], "type": {"a": 1}}, 500)
        assert result.status == "refused"
        assert "HTTP 500" in result.message
        assert health.user_save_problem(result) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("probe", ["probe_embedder", "probe_llm"])
    async def test_an_ordinary_rate_limit_does_not(self, probe):
        result = await self._probe(probe, ORDINARY_RATE_LIMIT)
        assert result.status == "refused"
        assert "HTTP 429: there were too many requests" in result.message
        assert health.user_save_problem(result) is None

    async def _probe(
        self, probe: str, error: dict, status: int = 429
    ) -> health.ProbeResult:
        client = _refusing_client(status, error)
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(health.openai, "AsyncOpenAI", return_value=client),
        ):
            return await getattr(health, probe)()


class TestUserSaveProblem:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("probe", ["probe_embedder", "probe_llm"])
    @pytest.mark.parametrize(
        ("code", "says"),
        [
            (402, health.USER_NO_CREDIT),
            (403, health.USER_MODEL_NOT_ALLOWED),
            (404, health.USER_MODEL_NOT_FOUND),
            (400, health.USER_REQUEST_NOT_TAKEN),
            (429, None),
            (500, None),
            (503, None),
        ],
    )
    async def test_only_a_lasting_refusal_stops_a_save(self, probe, code, says):
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(
                health.openai, "AsyncOpenAI", return_value=_refusing_client(code, {})
            ),
        ):
            result = await getattr(health, probe)()
        assert result.status == "refused"
        assert health.user_save_problem(result) == says

    @pytest.mark.parametrize("status", ["ok", "missing_key", "unreachable"])
    def test_other_answers_do_not(self, status):
        assert health.user_save_problem(health.ProbeResult(status, None, 0.0)) is None


class TestUserFailureMessage:
    def test_setup_problem_hides_setting_names(self):
        with patch.object(health, "graphiti_config", _config()):
            assert health.user_failure_message(RuntimeError("x")) == (
                health.USER_NOT_SET_UP
            )
            assert health.user_setup_problem() == health.USER_NOT_SET_UP

    def test_a_missing_extraction_key_is_not_why_a_search_failed(self):
        config = _config(embedder_key="k", llm_key="")
        with patch.object(health, "graphiti_config", config):
            assert health.setup_problem() == health.MISSING_LLM_KEY
            assert health.user_failure_message(RuntimeError("x")) == (
                health.GENERIC_UNAVAILABLE
            )

    def test_a_rejected_key_hides_setting_names(self):
        with patch.object(health, "graphiti_config", _config(embedder_key="k")):
            assert health.user_failure_message(_rejected()) == health.USER_KEY_REJECTED


def _anthropic_answering(
    answer: Callable[[httpx.Request], httpx.Response],
) -> Callable[..., anthropic.AsyncAnthropic]:
    """Stands in for ``anthropic.AsyncAnthropic``: the real SDK on the key the
    caller passed, its requests answered by ``answer``."""
    real = anthropic.AsyncAnthropic

    def build(**kwargs) -> anthropic.AsyncAnthropic:
        transport = httpx.MockTransport(answer)
        return real(
            api_key=kwargs["api_key"],
            max_retries=0,
            http_client=httpx.AsyncClient(transport=transport),
        )

    return build


def _claude(**overrides) -> MagicMock:
    return _config(
        llm_provider="anthropic",
        llm_key="sk-ant-key",
        llm_model="claude-haiku-4-5",
        **overrides,
    )


class TestAnthropicProvider:
    """``GRAPHITI_LLM_PROVIDER=anthropic``: the key is Anthropic's, so nothing
    may send it to the OpenAI-compatible address."""

    async def _probe(self, answer):
        openai_client = MagicMock()
        with (
            patch.object(health, "graphiti_config", _claude()),
            patch.object(health.openai, "AsyncOpenAI", openai_client),
            patch.object(
                health.anthropic, "AsyncAnthropic", _anthropic_answering(answer)
            ),
        ):
            result = await health.probe_llm()
        openai_client.assert_not_called()
        return result

    @pytest.mark.asyncio
    async def test_the_check_asks_anthropic_with_its_forced_tool_call(self):
        sent: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5",
                    "content": [],
                    "stop_reason": "max_tokens",
                    "usage": {"input_tokens": 1, "output_tokens": 16},
                },
            )

        result = await self._probe(answer)

        assert (result.status, result.message) == ("ok", None)
        [request] = sent
        assert request.url.host == "api.anthropic.com"
        assert request.headers["x-api-key"] == "sk-ant-key"
        body = json.loads(request.content)
        assert body["model"] == "claude-haiku-4-5"
        assert body["max_tokens"] == 16
        assert body["tool_choice"] == {"type": "tool", "name": body["tools"][0]["name"]}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status, outcome, lasting",
        [(401, "rejected", None), (404, "refused", 404), (529, "refused", None)],
    )
    async def test_a_refusal_is_named(self, status, outcome, lasting):
        def answer(_request: httpx.Request) -> httpx.Response:
            error = {"type": "x", "message": "raw provider text sk-secret"}
            return httpx.Response(status, json={"type": "error", "error": error})

        result = await self._probe(answer)

        assert (result.status, result.lasting_refusal) == (outcome, lasting)
        assert "sk-secret" not in (result.message or "")

    def test_a_missing_key_is_said_whatever_the_llm_address(self):
        config = _config(
            llm_provider="anthropic", llm_key="", llm_url="http://local/v1"
        )
        with patch.object(health, "graphiti_config", config):
            assert health.llm_setup_problem() == health.MISSING_LLM_KEY
        assert "ANTHROPIC_API_KEY" in health.MISSING_LLM_KEY

    def test_a_rejected_anthropic_key_reaches_the_ingest_log(self):
        rejected = anthropic.AuthenticationError(
            "bad key",
            response=httpx.Response(401, request=httpx.Request("POST", "http://x")),
            body=None,
        )
        with patch.object(health, "graphiti_config", _claude(embedder_key="k")):
            assert health.failure_message(rejected) == health.REJECTED_KEY


class TestProbeDatabase:
    @pytest.mark.asyncio
    async def test_a_database_that_answers_is_fine(self):
        client = MagicMock()
        client.list_graphs = AsyncMock(return_value=[])
        client.aclose = AsyncMock()
        with patch(
            "backend.copilot.graphiti.falkordb_connect.build_off_loop",
            AsyncMock(return_value=client),
        ):
            assert await health.probe_database() is None
        client.aclose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_database_that_does_not_answer_gets_a_plain_message(self):
        with patch(
            "backend.copilot.graphiti.falkordb_connect.build_off_loop",
            AsyncMock(side_effect=ConnectionError("refused")),
        ):
            message = await health.probe_database()
        assert message is not None
        assert "FalkorDB" in message
        assert "refused" not in message

    @pytest.mark.asyncio
    async def test_construction_and_the_query_share_one_budget(self):
        """Building the client spends all but 0.05 s of the budget. A query
        given a budget of its own would hang here for an hour."""
        client = MagicMock()
        client.aclose = AsyncMock()
        client.list_graphs = asyncio.Event().wait
        clock = {"now": 0.0}

        async def slow_build(_factory):
            clock["now"] = 3599.95
            return client

        with (
            patch.object(health, "_PROBE_TIMEOUT_SECONDS", 3600.0),
            patch.object(health, "monotonic", side_effect=lambda: clock["now"]),
            patch(
                "backend.copilot.graphiti.falkordb_connect.build_off_loop",
                slow_build,
            ),
        ):
            message = await asyncio.wait_for(health.probe_database(), 10)
        assert message is not None
        assert "TimeoutError" in message
        client.aclose.assert_awaited()

    @pytest.mark.asyncio
    async def test_a_stuck_close_does_not_hold_the_probe(self):
        client = MagicMock()
        client.list_graphs = AsyncMock(return_value=[])

        async def hang():
            await asyncio.sleep(_HANG_SECONDS)

        client.aclose = hang
        with (
            patch.object(health, "_CLEANUP_TIMEOUT_SECONDS", 0.05),
            patch(
                "backend.copilot.graphiti.falkordb_connect.build_off_loop",
                AsyncMock(return_value=client),
            ),
        ):
            started = monotonic()
            assert await health.probe_database() is None
            elapsed = monotonic() - started
        assert elapsed < _HANG_SECONDS


class TestProbeBudget:
    @pytest.mark.asyncio
    async def test_the_embedder_request_uses_the_remaining_budget(self):
        client = _openai_client(AsyncMock(return_value=_EMBEDDED))
        factory = MagicMock(return_value=client)
        with (
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(health.openai, "AsyncOpenAI", factory),
        ):
            await health.probe_embedder()
        timeout = factory.call_args.kwargs["timeout"]
        assert 0 < timeout <= health._PROBE_TIMEOUT_SECONDS

    @pytest.mark.asyncio
    async def test_a_slow_embedder_request_stops_at_the_budget(self):
        async def hang(**_kwargs):
            await asyncio.sleep(_HANG_SECONDS)
            return _EMBEDDED

        client = _openai_client(AsyncMock(side_effect=hang))
        with (
            patch.object(health, "_PROBE_TIMEOUT_SECONDS", 0.05),
            patch.object(health, "graphiti_config", _config(embedder_key="k")),
            patch.object(health.openai, "AsyncOpenAI", return_value=client),
        ):
            started = monotonic()
            result = await health.probe_embedder()
            elapsed = monotonic() - started
        assert result.status == "unreachable"
        assert elapsed < _HANG_SECONDS
        client.close.assert_awaited()


class TestProbeLocks:
    def test_contending_a_probe_lock_on_another_loop_does_not_raise(self):
        errors: list[BaseException] = []

        async def contend(lock_for):
            lock = lock_for()
            held = asyncio.Event()
            release = asyncio.Event()
            waiting = asyncio.Event()

            async def holder():
                async with lock:
                    held.set()
                    await release.wait()

            async def waiter():
                await held.wait()
                waiting.set()
                async with lock:
                    return

            # A group, so a task that raises ends the wait below, not hangs it.
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(holder())
                tasks.create_task(waiter())
                await waiting.wait()
                assert lock.locked()
                release.set()

        def worker():
            for lock_for in (health._embedder_lock, health._llm_lock):
                loop = asyncio.new_event_loop()
                try:
                    loop.run_until_complete(contend(lock_for))
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    loop.close()

        def run_at_once(count: int):
            threads = [threading.Thread(target=worker) for _ in range(count)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        # One thread first, so a process-global lock binds to its loops and the
        # next thread's contention raises. Then two contend at once. Never on
        # this thread, whose event loop later tests still use.
        run_at_once(1)
        run_at_once(2)
        assert errors == []
