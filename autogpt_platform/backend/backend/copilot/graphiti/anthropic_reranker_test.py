"""Tests for the Anthropic score-based reranker."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import anthropic
import httpx
import pytest
from graphiti_core.llm_client import LLMConfig, RateLimitError

from .anthropic_reranker import BATCH_SIZE, AnthropicRerankerClient, _scores_from


def _tool_answer(scores: list[dict]) -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", input={"scores": scores})]
    )


def _client(create: AsyncMock) -> AnthropicRerankerClient:
    fake = MagicMock()
    fake.messages.create = create
    return AnthropicRerankerClient(
        config=LLMConfig(api_key="k", model="claude-haiku-4-5"), client=fake
    )


class TestScoresFrom:
    def test_scores_land_on_their_passages(self) -> None:
        got = _scores_from(
            {"scores": [{"index": 1, "score": 0.9}, {"index": 0, "score": 0.2}]}, 2
        )
        assert got == [0.2, 0.9]

    def test_missing_passages_score_zero(self) -> None:
        assert _scores_from({"scores": [{"index": 2, "score": 1}]}, 3) == [0, 0, 1.0]

    def test_out_of_range_scores_are_zero_not_clamped(self) -> None:
        got = _scores_from(
            {
                "scores": [
                    {"index": 0, "score": 7},
                    {"index": 1, "score": -3},
                    {"index": 2, "score": 0.8},
                ]
            },
            3,
        )
        assert got == [0.0, 0.0, 0.8]

    def test_boundary_scores_are_kept(self) -> None:
        got = _scores_from(
            {"scores": [{"index": 0, "score": 0}, {"index": 1, "score": 1}]}, 2
        )
        assert got == [0.0, 1.0]

    @pytest.mark.parametrize(
        "item",
        [
            {"index": 5, "score": 0.5},
            {"index": -1, "score": 0.5},
            {"index": "0", "score": 0.5},
            {"index": True, "score": 0.5},
            {"index": 0, "score": "high"},
            {"index": 0, "score": None},
            {"index": 0, "score": float("nan")},
            {"index": 0, "score": float("inf")},
            {"index": 0, "score": 10**309},
            {"index": 0, "score": -(10**309)},
            {"index": 0, "score": 7},
            {"index": 0},
            "nonsense",
        ],
    )
    def test_unusable_entries_are_ignored(self, item: object) -> None:
        assert _scores_from({"scores": [item]}, 1) == [0.0]

    @pytest.mark.parametrize("answer", [None, [], "x", {}, {"scores": "x"}])
    def test_unusable_answers_score_everything_zero(self, answer: object) -> None:
        assert _scores_from(answer, 2) == [0.0, 0.0]


class TestRank:
    @pytest.mark.asyncio
    async def test_empty_passages_make_no_call(self) -> None:
        create = AsyncMock()
        assert await _client(create).rank("q", []) == []
        create.assert_not_called()

    @pytest.mark.asyncio
    async def test_ranks_best_first_and_forces_the_scoring_tool(self) -> None:
        create = AsyncMock(
            return_value=_tool_answer(
                [{"index": 0, "score": 0.1}, {"index": 1, "score": 0.8}]
            )
        )
        got = await _client(create).rank("who pays?", ["noise", "Sarah pays"])
        assert got == [("Sarah pays", 0.8), ("noise", 0.1)]
        kwargs = create.call_args.kwargs
        assert kwargs["model"] == "claude-haiku-4-5"
        assert kwargs["tool_choice"] == {"type": "tool", "name": "score_passages"}
        # Claude 4.7 and later answer any other temperature than 1 with a 400.
        assert "temperature" not in kwargs
        assert "who pays?" in kwargs["messages"][0]["content"]
        assert "<PASSAGE index=1>\nSarah pays" in kwargs["messages"][0]["content"]

    @pytest.mark.asyncio
    async def test_no_tool_answer_scores_zero_and_keeps_every_passage(self) -> None:
        create = AsyncMock(
            return_value=SimpleNamespace(
                content=[SimpleNamespace(type="text", text="no")]
            )
        )
        got = await _client(create).rank("q", ["a", "b"])
        assert sorted(got) == [("a", 0.0), ("b", 0.0)]

    @pytest.mark.asyncio
    async def test_large_lists_are_scored_in_batches(self) -> None:
        passages = [f"p{i}" for i in range(BATCH_SIZE + 5)]

        async def create(**kwargs):
            count = kwargs["messages"][0]["content"].count("<PASSAGE index=")
            return _tool_answer([{"index": i, "score": 0.5} for i in range(count)])

        mock = AsyncMock(side_effect=create)
        got = await _client(mock).rank("q", passages)
        assert mock.call_count == 2
        assert sorted(p for p, _ in got) == sorted(passages)

    @pytest.mark.asyncio
    async def test_rate_limit_becomes_graphitis_rate_limit_error(self) -> None:
        request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        err = anthropic.RateLimitError(
            "slow down", response=httpx.Response(429, request=request), body=None
        )
        with pytest.raises(RateLimitError):
            await _client(AsyncMock(side_effect=err)).rank("q", ["a"])

    @pytest.mark.asyncio
    async def test_other_errors_propagate(self) -> None:
        with pytest.raises(RuntimeError, match="boom"):
            await _client(AsyncMock(side_effect=RuntimeError("boom"))).rank("q", ["a"])

    @pytest.mark.asyncio
    async def test_a_failed_batch_scores_zero_and_keeps_the_rest(self) -> None:
        passages = [f"p{i}" for i in range(BATCH_SIZE + 1)]
        calls = 0

        async def create(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("boom")
            count = kwargs["messages"][0]["content"].count("<PASSAGE index=")
            return _tool_answer([{"index": i, "score": 0.9} for i in range(count)])

        got = await _client(AsyncMock(side_effect=create)).rank("q", passages)
        by_passage = dict(got)
        assert all(by_passage[p] == 0.9 for p in passages[:BATCH_SIZE])
        assert by_passage[passages[-1]] == 0.0


_HANG_SECONDS = 10


async def _drain() -> None:
    """Let the background cost-write tasks the reranker schedules finish."""
    for _ in range(5):
        await asyncio.sleep(0)


class TestUsageMetering:
    """The rerank pass's tokens reach the memory usage sink (issue #18395)."""

    @staticmethod
    def _metered(create: AsyncMock) -> tuple[AnthropicRerankerClient, AsyncMock]:
        client = _client(create)
        sink = MagicMock()
        sink.report_async = AsyncMock()
        sink._scope_for_report.return_value = None
        client.usage_sink = sink
        return client, sink.report_async

    @staticmethod
    def _answer_with_usage(
        count: int, input_tokens: int, output_tokens: int
    ) -> SimpleNamespace:
        answer = _tool_answer([{"index": i, "score": 0.5} for i in range(count)])
        answer.usage = SimpleNamespace(
            input_tokens=input_tokens, output_tokens=output_tokens
        )
        return answer

    @pytest.mark.asyncio
    async def test_one_row_sums_every_batch_and_names_anthropic(self) -> None:
        passages = [f"p{i}" for i in range(BATCH_SIZE + 5)]

        async def create(**kwargs):
            count = kwargs["messages"][0]["content"].count("<PASSAGE index=")
            return self._answer_with_usage(count, 100, 10)

        client, report = self._metered(AsyncMock(side_effect=create))

        await client.rank("q", passages)

        await _drain()

        report.assert_awaited_once_with(
            "rerank",
            model="claude-haiku-4-5",
            base_url=None,
            input_tokens=200,
            output_tokens=20,
            provider="anthropic",
            scope=None,
        )

    @pytest.mark.asyncio
    async def test_a_failed_pass_still_reports_what_finished(self) -> None:
        passages = [f"p{i}" for i in range(BATCH_SIZE + 1)]
        calls = 0

        async def create(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("boom")
            return self._answer_with_usage(BATCH_SIZE, 70, 7)

        client, report = self._metered(AsyncMock(side_effect=create))

        await client.rank("q", passages)

        await _drain()
        assert report.await_args.kwargs["input_tokens"] == 70

    @pytest.mark.asyncio
    async def test_an_answer_without_usage_reports_nothing_to_count(self) -> None:
        create = AsyncMock(return_value=_tool_answer([{"index": 0, "score": 0.5}]))
        client, report = self._metered(create)

        await client.rank("q", ["a"])

        await _drain()
        assert report.await_args.kwargs["input_tokens"] == 0

    @pytest.mark.asyncio
    async def test_without_a_sink_ranking_is_unchanged(self) -> None:
        create = AsyncMock(return_value=_tool_answer([{"index": 0, "score": 0.5}]))
        assert await _client(create).rank("q", ["a"]) == [("a", 0.5)]

    @pytest.mark.asyncio
    async def test_cancelled_rerank_does_not_wait_for_the_usage_write(
        self, mocker
    ) -> None:
        started = asyncio.Event()

        async def create(**_kwargs):
            started.set()
            await asyncio.Event().wait()

        client = _client(AsyncMock(side_effect=create))
        client.usage_sink = MagicMock()
        scheduled = mocker.patch(
            "backend.copilot.graphiti.anthropic_reranker.schedule_rerank_tokens"
        )

        task = asyncio.create_task(client.rank("q", ["a"]))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=_HANG_SECONDS)

        scheduled.assert_called_once()
