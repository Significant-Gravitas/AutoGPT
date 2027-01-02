"""Save refuses a missing or rejected memory key, and still queues on a timeout."""

import asyncio
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
from graphiti_core.llm_client import LLMConfig
from graphiti_core.prompts.models import Message
from pydantic import BaseModel

from backend.copilot.graphiti import health
from backend.copilot.graphiti.health import (
    USER_KEY_REJECTED,
    USER_MODEL_NOT_ALLOWED,
    USER_MODEL_NOT_FOUND,
    USER_NO_CREDIT,
    USER_NOT_SET_UP,
    USER_REQUEST_NOT_TAKEN,
    ProbeResult,
)
from backend.copilot.graphiti.llm_client import GraphitiOpenAIClient
from backend.copilot.model import ChatSession
from backend.copilot.tools.graphiti_store import MemoryStoreTool
from backend.copilot.tools.models import ErrorResponse, MemoryStoreResponse


def _session() -> ChatSession:
    return ChatSession(
        session_id="test-session",
        user_id="test-user",
        title=None,
        messages=[],
        usage=[],
        credentials={},
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )


@pytest.fixture(autouse=True)
def _memory_is_set_up():
    ok = MagicMock(status="ok", message=None)
    with (
        patch(
            "backend.copilot.tools.graphiti_store.user_setup_problem",
            return_value=None,
        ),
        patch(
            "backend.copilot.tools.graphiti_store.probe_embedder",
            new=AsyncMock(return_value=ok),
        ),
        patch(
            "backend.copilot.tools.graphiti_store.probe_llm",
            new=AsyncMock(return_value=ok),
        ),
        patch(
            "backend.copilot.tools.graphiti_store.resolve_user_name",
            new_callable=AsyncMock,
            return_value="Alice",
        ),
    ):
        yield


async def _store():
    return await MemoryStoreTool()._execute(
        user_id="user-1",
        session=_session(),
        name="pref",
        content="likes python",
    )


@pytest.mark.asyncio
async def test_store_with_a_rejected_key_says_so_and_queues_nothing():
    mock_enqueue = AsyncMock(return_value=True)
    rejected = MagicMock(status="rejected", message="Memory: key rejected.")
    with (
        patch(
            "backend.copilot.tools.graphiti_store.probe_embedder",
            new=AsyncMock(return_value=rejected),
        ),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, ErrorResponse)
    assert result.message == USER_KEY_REJECTED
    mock_enqueue.assert_not_awaited()


@pytest.mark.asyncio
async def test_store_with_a_rejected_extraction_key_says_so_and_queues_nothing():
    mock_enqueue = AsyncMock(return_value=True)
    rejected = MagicMock(status="rejected", message="Memory: key rejected.")
    with (
        patch(
            "backend.copilot.tools.graphiti_store.probe_llm",
            new=AsyncMock(return_value=rejected),
        ),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, ErrorResponse)
    assert result.message == USER_KEY_REJECTED
    mock_enqueue.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("probe", ["probe_embedder", "probe_llm"])
@pytest.mark.parametrize(
    ("code", "says"),
    [
        (402, USER_NO_CREDIT),
        (403, USER_MODEL_NOT_ALLOWED),
        (404, USER_MODEL_NOT_FOUND),
    ],
)
async def test_store_says_why_when_a_refusal_would_lose_the_memory(probe, code, says):
    mock_enqueue = AsyncMock(return_value=True)
    refused = ProbeResult("refused", "for the admin", 0.0, lasting_refusal=code)
    with (
        patch(
            f"backend.copilot.tools.graphiti_store.{probe}",
            new=AsyncMock(return_value=refused),
        ),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, ErrorResponse)
    assert result.message == says
    mock_enqueue.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("probe", ["probe_embedder", "probe_llm"])
async def test_store_still_queues_on_a_refusal_that_may_pass(probe):
    mock_enqueue = AsyncMock(return_value=True)
    refused = ProbeResult("refused", "for the admin", 0.0)
    with (
        patch(
            f"backend.copilot.tools.graphiti_store.{probe}",
            new=AsyncMock(return_value=refused),
        ),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, MemoryStoreResponse)
    mock_enqueue.assert_awaited_once()


@pytest.mark.asyncio
async def test_store_still_queues_when_a_probe_cannot_reach_the_provider():
    mock_enqueue = AsyncMock(return_value=True)
    unreachable = MagicMock(status="unreachable", message="did not answer")
    with (
        patch(
            "backend.copilot.tools.graphiti_store.probe_embedder",
            new=AsyncMock(return_value=unreachable),
        ),
        patch(
            "backend.copilot.tools.graphiti_store.probe_llm",
            new=AsyncMock(return_value=unreachable),
        ),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, MemoryStoreResponse)
    mock_enqueue.assert_awaited_once()


@pytest.mark.asyncio
async def test_store_without_a_key_says_so_and_queues_nothing():
    mock_enqueue = AsyncMock(return_value=True)
    with (
        patch(
            "backend.copilot.tools.graphiti_store.user_setup_problem",
            return_value=USER_NOT_SET_UP,
        ),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, ErrorResponse)
    assert result.message == USER_NOT_SET_UP
    mock_enqueue.assert_not_awaited()


@pytest.mark.asyncio
async def test_store_asks_both_providers_at_once():
    asked: list[str] = []
    both_asked = asyncio.Event()

    def probe(name: str):
        async def ask():
            asked.append(name)
            if len(asked) == 2:
                both_asked.set()
            # One after the other, the first would wait here for the second.
            await both_asked.wait()
            return MagicMock(status="rejected" if name == "llm" else "ok")

        return ask

    mock_enqueue = AsyncMock(return_value=True)
    with (
        patch("backend.copilot.tools.graphiti_store.probe_embedder", probe("embedder")),
        patch("backend.copilot.tools.graphiti_store.probe_llm", probe("llm")),
        patch("backend.copilot.tools.graphiti_store._KEY_CHECK_WAIT_SECONDS", 10),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, ErrorResponse)
    assert result.message == USER_KEY_REJECTED
    mock_enqueue.assert_not_awaited()


@pytest.mark.asyncio
async def test_store_does_not_wait_for_a_provider_that_hangs():
    """The save goes ahead; the check runs on and leaves its answer behind."""
    release = asyncio.Event()
    finished = asyncio.Event()

    async def hangs():
        await release.wait()
        finished.set()
        return MagicMock(status="ok")

    mock_enqueue = AsyncMock(return_value=True)
    with (
        patch("backend.copilot.tools.graphiti_store.probe_embedder", hangs),
        patch("backend.copilot.tools.graphiti_store._KEY_CHECK_WAIT_SECONDS", 0.05),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await asyncio.wait_for(_store(), 10)

    assert isinstance(result, MemoryStoreResponse)
    mock_enqueue.assert_awaited_once()
    assert not finished.is_set()
    release.set()
    await asyncio.wait_for(finished.wait(), 10)


@pytest.mark.asyncio
@pytest.mark.parametrize("probe", ["probe_embedder", "probe_llm"])
@pytest.mark.parametrize("failure", [RuntimeError("no loop"), asyncio.CancelledError()])
async def test_store_still_queues_when_a_check_itself_fails(probe, failure):
    """A check that breaks says nothing about the key."""
    mock_enqueue = AsyncMock(return_value=True)
    with (
        patch(
            f"backend.copilot.tools.graphiti_store.{probe}",
            new=AsyncMock(side_effect=failure),
        ),
        patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
    ):
        result = await _store()

    assert isinstance(result, MemoryStoreResponse)
    mock_enqueue.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_slow_check_that_ends_rejected_stops_the_next_save():
    """The first save cannot wait for the answer. The next one has it, without
    asking the provider again."""
    release = asyncio.Event()
    asked = 0

    async def answer_late(_request: httpx.Request) -> httpx.Response:
        nonlocal asked
        asked += 1
        await release.wait()
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    client = openai.AsyncOpenAI(
        api_key="k",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(answer_late)),
    )
    config = MagicMock(embedder_model="text-embedding-3-small")
    config.resolve_embedder_api_key.return_value = "k"
    mock_enqueue = AsyncMock(return_value=True)
    health.reset_for_tests()
    try:
        with (
            patch.object(health, "graphiti_config", config),
            patch.object(health.openai, "AsyncOpenAI", return_value=client),
            patch(
                "backend.copilot.tools.graphiti_store.probe_embedder",
                health.probe_embedder,
            ),
            patch("backend.copilot.tools.graphiti_store._KEY_CHECK_WAIT_SECONDS", 0.05),
            patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
        ):
            first = await _store()
            release.set()
            await asyncio.wait_for(health.probe_embedder(), 10)
            second = await _store()
    finally:
        health.reset_for_tests()

    assert isinstance(first, MemoryStoreResponse)
    assert isinstance(second, ErrorResponse)
    assert second.message == USER_KEY_REJECTED
    mock_enqueue.assert_awaited_once()
    assert asked == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "refused"),
    [
        ({"type": "insufficient_quota", "code": "insufficient_quota"}, True),
        ({"type": "insufficient_quota", "code": "credit_balance_exhausted"}, True),
        ({"type": "requests", "code": "rate_limit_exceeded"}, False),
    ],
)
async def test_a_429_stops_a_save_only_when_the_account_is_empty(error, refused):
    """OpenAI's own answers, through the real check."""

    def answer(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "m", **error}})

    client = openai.AsyncOpenAI(
        api_key="k",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(answer)),
    )
    config = MagicMock(embedder_model="text-embedding-3-small")
    config.resolve_embedder_api_key.return_value = "k"
    mock_enqueue = AsyncMock(return_value=True)
    health.reset_for_tests()
    try:
        with (
            patch.object(health, "graphiti_config", config),
            patch.object(health.openai, "AsyncOpenAI", return_value=client),
            patch(
                "backend.copilot.tools.graphiti_store.probe_embedder",
                health.probe_embedder,
            ),
            patch("backend.copilot.tools.graphiti_store._KEY_CHECK_WAIT_SECONDS", 10),
            patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
        ):
            result = await _store()
    finally:
        health.reset_for_tests()

    if refused:
        assert isinstance(result, ErrorResponse)
        assert result.message == USER_NO_CREDIT
        mock_enqueue.assert_not_awaited()
    else:
        assert isinstance(result, MemoryStoreResponse)
        mock_enqueue.assert_awaited_once()


class _Extracted(BaseModel):
    ok: bool


def _ready(text: str = '{"ok": true}') -> dict:
    """An answer to the extraction check, as the Responses API gives it."""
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
        "output": [message],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


@pytest.fixture
def real_checks() -> Iterator[Callable[..., openai.AsyncOpenAI]]:
    """Both checks, unpatched, asking the provider that the test hands over."""
    config = MagicMock(embedder_model="embedder", llm_model="gpt-6-luna")
    config.resolve_embedder_api_key.return_value = "k"
    config.resolve_llm_api_key.return_value = "k"
    store = "backend.copilot.tools.graphiti_store"
    health.reset_for_tests()
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(health, "graphiti_config", config)
        patched.setattr(f"{store}.probe_embedder", health.probe_embedder)
        patched.setattr(f"{store}.probe_llm", health.probe_llm)
        patched.setattr(f"{store}._KEY_CHECK_WAIT_SECONDS", 60)
        patched.setattr(health, "_PROBE_TIMEOUT_SECONDS", 60.0)

        def ask(answer: Callable[[httpx.Request], httpx.Response]):
            def client(**_kwargs) -> openai.AsyncOpenAI:
                transport = httpx.MockTransport(answer)
                return real_client(
                    api_key="k",
                    max_retries=0,
                    http_client=httpx.AsyncClient(transport=transport),
                )

            patched.setattr(health.openai, "AsyncOpenAI", client)
            return client()

        real_client = openai.AsyncOpenAI
        yield ask
    health.reset_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize("mistyped", ["embeddings", "responses"])
async def test_a_mistyped_openrouter_model_says_so_and_queues_nothing(
    real_checks, mistyped
):
    """OpenRouter's answer to a model it does not have: a 400, not a 404."""

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(mistyped):
            error = {"message": "gpt-6-lunaa is not a valid model ID", "code": 400}
            return httpx.Response(400, json={"error": error})
        return httpx.Response(200, json=_ready() | {"data": [{"embedding": [0.0]}]})

    mock_enqueue = AsyncMock(return_value=True)
    with patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue):
        async with real_checks(answer):
            result = await _store()

    assert isinstance(result, ErrorResponse)
    assert result.message == USER_REQUEST_NOT_TAKEN
    mock_enqueue.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["context_length_exceeded", "invalid_prompt"])
async def test_one_memory_the_provider_will_not_take_stops_no_other_save(
    real_checks, code
):
    """A 400 about someone's own text: too long, or not allowed. The checks never
    send that text, so the next save goes ahead within the same minute."""
    refused: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        if b"the refused text" in request.content:
            refused.append(request.url.path)
            return httpx.Response(400, json={"error": {"message": "m", "code": code}})
        return httpx.Response(200, json=_ready() | {"data": [{"embedding": [0.0]}]})

    mock_enqueue = AsyncMock(return_value=True)
    with patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue):
        async with real_checks(answer) as client:
            extraction = GraphitiOpenAIClient(
                config=LLMConfig(model="gpt-6-luna"), client=client
            )
            before = await _store()
            with pytest.raises(openai.BadRequestError) as failed:
                await extraction.generate_response(
                    [
                        Message(role="system", content="s"),
                        Message(role="user", content="the refused text"),
                    ],
                    _Extracted,
                )
            health.log_ingest_failure(failed.value)
            after = await _store()
            # And once the first answer has run out, so the checks ask again.
            health.reset_for_tests()
            later = await _store()

    assert refused
    assert [type(saved) for saved in (before, after, later)] == [
        MemoryStoreResponse
    ] * 3
    assert mock_enqueue.await_count == 3
