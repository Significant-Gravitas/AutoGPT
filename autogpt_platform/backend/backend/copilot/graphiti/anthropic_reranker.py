"""Relevance reranking on Anthropic, for deployments whose memory LLM is Claude.

The OpenAI reranker (``reranker.py``) scores a passage from the log-probability
of a ``True``/``False`` first token. Anthropic returns no logprobs, so this one
asks the model for a 0 to 1 relevance score per passage instead, a batch of
passages per call (forced tool use, so the answer is structured). A passage the
model leaves out or scores with something unusable scores zero, so scores stay
aligned with passages and one bad answer cannot abort a rerank.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import anthropic
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.llm_client import LLMConfig, RateLimitError

from .usage import (
    MemoryUsageSink,
    report_rerank_tokens,
    rerank_was_cancelled,
    schedule_rerank_tokens,
)

logger = logging.getLogger(__name__)

# Passages scored per call. Small enough that the model's answer stays short
# and reliable, large enough that a typical 40-candidate warm-context rerank
# is a couple of calls run at once.
BATCH_SIZE = 20

_TOOL_NAME = "score_passages"
_TOOL = {
    "name": _TOOL_NAME,
    "description": "Report how relevant each passage is to the query.",
    "input_schema": {
        "type": "object",
        "properties": {
            "scores": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "index": {
                            "type": "integer",
                            "description": "The passage's number, as given.",
                        },
                        "score": {
                            "type": "number",
                            "description": (
                                "0 (unrelated) to 1 (directly answers or "
                                "relates to the query)."
                            ),
                        },
                    },
                    "required": ["index", "score"],
                },
            }
        },
        "required": ["scores"],
    },
}
_SYSTEM = (
    "You are an expert tasked with determining how relevant each numbered "
    "passage is to the query. Score every passage from 0 to 1."
)


def _scores_from(tool_input: Any, count: int) -> list[float]:
    """The ``count`` scores in a tool answer, by passage index; zero for any
    passage that is missing, repeated badly, out of range or not a number.

    A score outside 0 to 1 is rejected, not clamped: clamping would rank a
    malformed ``7`` ahead of a valid ``0.8``."""
    scores = [0.0] * count
    items = tool_input.get("scores") if isinstance(tool_input, dict) else None
    if not isinstance(items, list):
        return scores
    for item in items:
        if not isinstance(item, dict):
            continue
        index, score = item.get("index"), item.get("score")
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < count
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            # Compared as given, never converted first: a huge integer would
            # overflow ``float`` and NaN/inf fail the range test on their own.
            or not 0 <= score <= 1
        ):
            continue
        scores[index] = float(score)
    return scores


class AnthropicRerankerClient(CrossEncoderClient):
    """Graphiti cross-encoder that scores passages with a Claude model.

    ``usage_sink`` (set by ``client._build_graphiti``) is told what each rank
    pass used, summed over its batches, so the reranker's spend is metered.
    """

    usage_sink: MemoryUsageSink | None = None
    usage_provider: str | None = None

    def __init__(
        self,
        config: LLMConfig,
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        self.config = config
        self.client = client or anthropic.AsyncAnthropic(
            api_key=config.api_key, max_retries=2
        )

    async def _score_batch(
        self, query: str, passages: list[str], used: list[int]
    ) -> list[float]:
        """Scores for one batch; its tokens are added to ``used`` (input, output)."""
        listing = "\n".join(
            f"<PASSAGE index={i}>\n{p}\n</PASSAGE>" for i, p in enumerate(passages)
        )
        result = await self.client.messages.create(
            model=self.config.model or "claude-haiku-4-5",
            max_tokens=64 + 24 * len(passages),
            temperature=0,
            system=_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": f"<QUERY>\n{query}\n</QUERY>\n{listing}",
                }
            ],
            tools=[_TOOL],  # type: ignore[list-item]
            tool_choice={"type": "tool", "name": _TOOL_NAME},
        )
        usage = getattr(result, "usage", None)
        if usage is not None:
            used[0] += int(getattr(usage, "input_tokens", 0) or 0)
            used[1] += int(getattr(usage, "output_tokens", 0) or 0)
        for block in result.content:
            if block.type == "tool_use":
                return _scores_from(block.input, len(passages))
        logger.warning("Reranker returned no scores for a batch; scoring zero")
        return [0.0] * len(passages)

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        if not passages:
            return []
        batches = [
            passages[i : i + BATCH_SIZE] for i in range(0, len(passages), BATCH_SIZE)
        ]
        used = [0, 0]
        try:
            batch_results = await asyncio.gather(
                *(self._score_batch(query, batch, used) for batch in batches),
                return_exceptions=True,
            )
        finally:
            # Every batch has finished or failed; report what was paid for.
            # A cancelled warm-context fetch must not wait on that write.
            model = self.config.model or "claude-haiku-4-5"
            provider = self.usage_provider or "anthropic"
            if rerank_was_cancelled():
                schedule_rerank_tokens(
                    self.usage_sink,
                    model=model,
                    provider=provider,
                    input_tokens=used[0],
                    output_tokens=used[1],
                )
            else:
                await report_rerank_tokens(
                    self.usage_sink,
                    model=model,
                    provider=provider,
                    input_tokens=used[0],
                    output_tokens=used[1],
                )
        batch_scores: list[list[float]] = []
        succeeded = 0
        rate_limit: anthropic.RateLimitError | None = None
        first_error: BaseException | None = None
        for batch, result in zip(batches, batch_results, strict=True):
            if isinstance(result, anthropic.RateLimitError):
                rate_limit = result
                batch_scores.append([0.0] * len(batch))
            elif isinstance(result, BaseException):
                if first_error is None:
                    first_error = result
                logger.error(f"Error in generating LLM response: {result}")
                batch_scores.append([0.0] * len(batch))
            else:
                succeeded += 1
                batch_scores.append(result)
        if succeeded == 0:
            if rate_limit is not None:
                raise RateLimitError from rate_limit
            if first_error is not None:
                raise first_error
        scores = [score for batch in batch_scores for score in batch]
        results = list(zip(passages, scores, strict=True))
        results.sort(reverse=True, key=lambda x: x[1])
        return results


__all__ = ["AnthropicRerankerClient", "BATCH_SIZE"]
