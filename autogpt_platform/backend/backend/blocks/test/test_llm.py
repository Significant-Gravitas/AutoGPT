import asyncio
import contextlib
import json
import logging
import re
import time
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import anthropic
import groq
import httpx
import openai
import pytest

import backend.blocks.llm as llm
from backend.blocks._base import DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS
from backend.data.execution import ExecutionContext
from backend.data.model import NodeExecutionStats
from backend.util.exceptions import BlockExecutionError
from backend.util.llm import saturation
from backend.util.llm.http_attempts import HttpAttemptLog
from backend.util.llm.prompt_refusal import PROMPT_REFUSED_MESSAGE
from backend.util.llm.prompt_refusal_test import (
    OPENAI_INVALID_PROMPT_BODY,
    openai_sdk_error,
)
from backend.util.llm.providers import FAST_FAIL_TIMEOUT_SECONDS, ProviderResponse
from backend.util.prompt import estimate_token_count
from backend.util.settings import Config

# TEST_CREDENTIALS_INPUT is a plain dict that satisfies AICredentials at runtime
# but not at the type level. Cast once here to avoid per-test suppressors.
_TEST_AI_CREDENTIALS = cast(llm.AICredentials, llm.TEST_CREDENTIALS_INPUT)


class TestLLMStatsTracking:
    """Test that LLM blocks correctly track token usage statistics."""

    @pytest.mark.asyncio
    async def test_llm_call_returns_token_counts(self):
        """Test that llm_call returns proper token counts in LLMResponse."""
        import backend.blocks.llm as llm

        # Mock the OpenAI Responses API response
        mock_response = MagicMock()
        mock_response.output_text = "Test response"
        mock_response.output = []
        mock_response.usage = MagicMock(input_tokens=10, output_tokens=20)

        with patch("openai.AsyncOpenAI") as mock_openai:
            mock_client = AsyncMock()
            mock_openai.return_value = mock_client
            mock_client.responses.create = AsyncMock(return_value=mock_response)

            response = await llm.llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=llm.DEFAULT_LLM_MODEL,
                prompt=[{"role": "user", "content": "Hello"}],
                max_tokens=100,
                on_abandoned=None,
            )

            assert isinstance(response, llm.LLMResponse)
            assert response.prompt_tokens == 10
            assert response.completion_tokens == 20
            assert response.response == "Test response"

    @pytest.mark.asyncio
    async def test_llm_call_anthropic_returns_cache_tokens(self):
        """Test that llm_call returns cache read/creation tokens from Anthropic."""
        from pydantic import SecretStr

        import backend.blocks.llm as llm
        from backend.data.model import APIKeyCredentials

        anthropic_creds = APIKeyCredentials(
            id="test-anthropic-id",
            provider="anthropic",
            api_key=SecretStr("mock-anthropic-key"),
            title="Mock Anthropic key",
            expires_at=None,
        )

        mock_content_block = MagicMock()
        mock_content_block.type = "text"
        mock_content_block.text = "Test anthropic response"

        mock_usage = MagicMock()
        mock_usage.input_tokens = 15
        mock_usage.output_tokens = 25
        mock_usage.cache_read_input_tokens = 100
        mock_usage.cache_creation_input_tokens = 50

        mock_response = MagicMock()
        mock_response.content = [mock_content_block]
        mock_response.usage = mock_usage
        mock_response.stop_reason = "end_turn"

        with patch("anthropic.AsyncAnthropic") as mock_anthropic:
            mock_client = AsyncMock()
            mock_anthropic.return_value = mock_client
            mock_client.messages.create = AsyncMock(return_value=mock_response)

            response = await llm.llm_call(
                credentials=anthropic_creds,
                llm_model=llm.LLMModel.CLAUDE_4_5_HAIKU,
                prompt=[{"role": "user", "content": "Hello"}],
                max_tokens=100,
                on_abandoned=None,
            )

            assert isinstance(response, llm.LLMResponse)
            assert response.prompt_tokens == 15
            assert response.completion_tokens == 25
            assert response.cache_read_tokens == 100
            assert response.cache_creation_tokens == 50
            assert response.response == "Test anthropic response"

    @pytest.mark.asyncio
    async def test_ai_structured_response_block_tracks_stats(self):
        """Test that AIStructuredResponseGeneratorBlock correctly tracks stats."""
        from unittest.mock import patch

        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()

        # Mock the llm_call method
        async def mock_llm_call(*args, **kwargs):
            return llm.LLMResponse(
                raw_response="",
                prompt=[],
                response='<json_output id="test123456">{"key1": "value1", "key2": "value2"}</json_output>',
                tool_calls=None,
                prompt_tokens=15,
                completion_tokens=25,
                reasoning=None,
            )

        block.llm_call = mock_llm_call  # type: ignore

        # Run the block
        input_data = llm.AIStructuredResponseGeneratorBlock.Input(
            prompt="Test prompt",
            expected_format={"key1": "desc1", "key2": "desc2"},
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore  # type: ignore
        )

        outputs = {}
        # Patch the deterministic output-tag helper to a fixed value
        with patch.object(
            llm.AIStructuredResponseGeneratorBlock,
            "get_collision_proof_output_tag_id",
            return_value="test123456",
        ):
            async for output_name, output_data in block.run(
                input_data, credentials=llm.TEST_CREDENTIALS
            ):
                outputs[output_name] = output_data

        # Check stats
        assert block.execution_stats.input_token_count == 15
        assert block.execution_stats.output_token_count == 25
        assert block.execution_stats.llm_call_count == 1
        assert block.execution_stats.llm_retry_count == 0

        # Check output
        assert "response" in outputs
        assert outputs["response"] == {"key1": "value1", "key2": "value2"}

    @pytest.mark.asyncio
    async def test_ai_text_generator_block_tracks_stats(self):
        """Test that AITextGeneratorBlock correctly tracks stats through delegation."""
        import backend.blocks.llm as llm

        block = llm.AITextGeneratorBlock()

        # Mock the underlying structured response block
        async def mock_llm_call(input_data, credentials, *_, **__):
            # Simulate the structured block setting stats
            block.execution_stats = NodeExecutionStats(
                input_token_count=30,
                output_token_count=40,
                llm_call_count=1,
            )
            return "Generated text"  # AITextGeneratorBlock.llm_call returns a string

        block.llm_call = mock_llm_call  # type: ignore

        # Run the block
        input_data = llm.AITextGeneratorBlock.Input(
            prompt="Generate text",
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
        )

        outputs = {}
        async for output_name, output_data in block.run(
            input_data, credentials=llm.TEST_CREDENTIALS
        ):
            outputs[output_name] = output_data

        # Check stats
        assert block.execution_stats.input_token_count == 30
        assert block.execution_stats.output_token_count == 40
        assert block.execution_stats.llm_call_count == 1

        # Check output - AITextGeneratorBlock returns the response directly, not in a dict
        assert outputs["response"] == "Generated text"

    @pytest.mark.asyncio
    async def test_stats_accumulation_with_retries(self):
        """Test that stats correctly accumulate across retries."""
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()

        # Counter to track calls
        call_count = 0

        async def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1

            # First call returns invalid format
            if call_count == 1:
                return llm.LLMResponse(
                    raw_response="",
                    prompt=[],
                    response='<json_output id="test123456">{"wrong": "format"}</json_output>',
                    tool_calls=None,
                    prompt_tokens=10,
                    completion_tokens=15,
                    reasoning=None,
                )
            # Second call returns correct format
            else:
                return llm.LLMResponse(
                    raw_response="",
                    prompt=[],
                    response='<json_output id="test123456">{"key1": "value1", "key2": "value2"}</json_output>',
                    tool_calls=None,
                    prompt_tokens=20,
                    completion_tokens=25,
                    reasoning=None,
                )

        block.llm_call = mock_llm_call  # type: ignore

        # Run the block with retry
        input_data = llm.AIStructuredResponseGeneratorBlock.Input(
            prompt="Test prompt",
            expected_format={"key1": "desc1", "key2": "desc2"},
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
            retry=2,
        )

        outputs = {}
        # Patch the deterministic output-tag helper to a fixed value
        with patch.object(
            llm.AIStructuredResponseGeneratorBlock,
            "get_collision_proof_output_tag_id",
            return_value="test123456",
        ):
            async for output_name, output_data in block.run(
                input_data, credentials=llm.TEST_CREDENTIALS
            ):
                outputs[output_name] = output_data

        # Check stats - should accumulate both calls
        # For 2 attempts: attempt 1 (failed) + attempt 2 (success) = 2 total
        # but llm_call_count is only set on success, so it shows 1 for the final successful attempt
        assert block.execution_stats.input_token_count == 30  # 10 + 20
        assert block.execution_stats.output_token_count == 40  # 15 + 25
        assert block.execution_stats.llm_call_count == 2  # retry_count + 1 = 1 + 1 = 2
        assert block.execution_stats.llm_retry_count == 1

    @pytest.mark.asyncio
    async def test_attempts_stop_at_the_retry_cap(self):
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()
        calls = 0

        async def mock_llm_call(*args, **kwargs):
            nonlocal calls
            calls += 1
            return llm.LLMResponse(
                raw_response="",
                prompt=[],
                response='<json_output id="test123456">{"wrong": "format"}</json_output>',
                tool_calls=None,
                prompt_tokens=1,
                completion_tokens=1,
                reasoning=None,
            )

        input_data = llm.AIStructuredResponseGeneratorBlock.Input(
            prompt="Test prompt",
            expected_format={"key1": "desc1"},
            model=llm.DEFAULT_LLM_MODEL,
            credentials=_TEST_AI_CREDENTIALS,
            retry=llm.MAX_LLM_RETRIES + 40,
        )
        with (
            patch.object(block, "llm_call", new=AsyncMock(side_effect=mock_llm_call)),
            patch.object(
                llm.AIStructuredResponseGeneratorBlock,
                "get_collision_proof_output_tag_id",
                return_value="test123456",
            ),
            pytest.raises(RuntimeError),
        ):
            async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                pass

        assert calls == llm.MAX_LLM_RETRIES

    @pytest.mark.asyncio
    async def test_retry_cost_accumulates_across_attempts(self):
        """provider_cost accumulates across all retry attempts.

        Each LLM call incurs a real cost, including failed validation attempts.
        The total cost is the sum of all attempts so no billed USD is lost.
        """
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()
        call_count = 0

        async def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # First attempt: fails validation, returns cost $0.01
                return llm.LLMResponse(
                    raw_response="",
                    prompt=[],
                    response='<json_output id="test123456">{"wrong": "key"}</json_output>',
                    tool_calls=None,
                    prompt_tokens=10,
                    completion_tokens=5,
                    reasoning=None,
                    provider_cost=0.01,
                )
            # Second attempt: succeeds, returns cost $0.02
            return llm.LLMResponse(
                raw_response="",
                prompt=[],
                response='<json_output id="test123456">{"key1": "value1", "key2": "value2"}</json_output>',
                tool_calls=None,
                prompt_tokens=20,
                completion_tokens=10,
                reasoning=None,
                provider_cost=0.02,
            )

        block.llm_call = mock_llm_call  # type: ignore

        input_data = llm.AIStructuredResponseGeneratorBlock.Input(
            prompt="Test prompt",
            expected_format={"key1": "desc1", "key2": "desc2"},
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
            retry=2,
        )

        with patch.object(
            llm.AIStructuredResponseGeneratorBlock,
            "get_collision_proof_output_tag_id",
            return_value="test123456",
        ):
            async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                pass

        # provider_cost accumulates across all attempts: $0.01 + $0.02 = $0.03
        assert block.execution_stats.provider_cost == pytest.approx(0.03)
        # Tokens from both attempts accumulate
        assert block.execution_stats.input_token_count == 30
        assert block.execution_stats.output_token_count == 15

    @pytest.mark.asyncio
    async def test_cache_tokens_accumulated_in_stats(self):
        """Cache read/creation tokens are tracked per-attempt and accumulated."""
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()

        async def mock_llm_call(*args, **kwargs):
            return llm.LLMResponse(
                raw_response="",
                prompt=[],
                response='<json_output id="tok123456">{"key1": "v1", "key2": "v2"}</json_output>',
                tool_calls=None,
                prompt_tokens=10,
                completion_tokens=5,
                cache_read_tokens=20,
                cache_creation_tokens=8,
                reasoning=None,
                provider_cost=0.005,
            )

        block.llm_call = mock_llm_call  # type: ignore

        input_data = llm.AIStructuredResponseGeneratorBlock.Input(
            prompt="Test prompt",
            expected_format={"key1": "desc1", "key2": "desc2"},
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
            retry=1,
        )

        with patch.object(
            llm.AIStructuredResponseGeneratorBlock,
            "get_collision_proof_output_tag_id",
            return_value="tok123456",
        ):
            async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                pass

        assert block.execution_stats.cache_read_token_count == 20
        assert block.execution_stats.cache_creation_token_count == 8

    @pytest.mark.asyncio
    async def test_failure_path_persists_accumulated_cost(self):
        """When all retries are exhausted, accumulated provider_cost is preserved."""
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()

        async def mock_llm_call(*args, **kwargs):
            return llm.LLMResponse(
                raw_response="",
                prompt=[],
                response="not valid json at all",
                tool_calls=None,
                prompt_tokens=10,
                completion_tokens=5,
                reasoning=None,
                provider_cost=0.01,
            )

        block.llm_call = mock_llm_call  # type: ignore

        input_data = llm.AIStructuredResponseGeneratorBlock.Input(
            prompt="Test prompt",
            expected_format={"key1": "desc1"},
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
            retry=2,
        )

        with pytest.raises(RuntimeError):
            async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                pass

        # Both retry attempts each cost $0.01, total $0.02
        assert block.execution_stats.provider_cost == pytest.approx(0.02)

    @pytest.mark.asyncio
    async def test_ai_text_summarizer_multiple_chunks(self):
        """Test that AITextSummarizerBlock correctly accumulates stats across multiple chunks."""
        import backend.blocks.llm as llm

        block = llm.AITextSummarizerBlock()

        # Track calls to simulate multiple chunks
        call_count = 0

        async def mock_llm_call(input_data, credentials, *_, **__):
            nonlocal call_count
            call_count += 1

            # Create a mock block with stats to merge from
            mock_structured_block = llm.AIStructuredResponseGeneratorBlock()
            mock_structured_block.execution_stats = NodeExecutionStats(
                input_token_count=25,
                output_token_count=15,
                llm_call_count=1,
            )

            # Simulate merge_llm_stats behavior
            block.merge_llm_stats(mock_structured_block)

            if "final_summary" in input_data.expected_format:
                return {"final_summary": "Final combined summary"}
            else:
                return {"summary": f"Summary of chunk {call_count}"}

        block.llm_call = mock_llm_call  # type: ignore

        # Create long text that will be split into chunks
        long_text = " ".join(["word"] * 1000)  # Moderate size to force ~2-3 chunks

        input_data = llm.AITextSummarizerBlock.Input(
            text=long_text,
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
            max_tokens=100,  # Small chunks
            chunk_overlap=10,
        )

        # Run the block
        outputs = {}
        async for output_name, output_data in block.run(
            input_data, credentials=llm.TEST_CREDENTIALS
        ):
            outputs[output_name] = output_data

        # Block finished - now grab and assert stats
        assert block.execution_stats is not None
        assert call_count > 1  # Should have made multiple calls
        assert block.execution_stats.llm_call_count > 0
        assert block.execution_stats.input_token_count > 0
        assert block.execution_stats.output_token_count > 0

        # Check output
        assert "summary" in outputs
        assert outputs["summary"] == "Final combined summary"

    @pytest.mark.asyncio
    async def test_ai_text_summarizer_real_llm_call_stats(self):
        """Test AITextSummarizer with real LLM call mocking to verify llm_call_count."""
        from unittest.mock import AsyncMock, MagicMock, patch

        import backend.blocks.llm as llm

        block = llm.AITextSummarizerBlock()

        # Mock the actual LLM call instead of the llm_call method
        call_count = 0

        async def mock_create(*args, **kwargs):
            nonlocal call_count
            call_count += 1

            mock_response = MagicMock()
            # Return different responses for chunk summary vs final summary
            if call_count == 1:
                mock_response.output_text = '<json_output id="test123456">{"summary": "Test chunk summary"}</json_output>'
            else:
                mock_response.output_text = '<json_output id="test123456">{"final_summary": "Test final summary"}</json_output>'
            mock_response.output = []
            mock_response.usage = MagicMock(input_tokens=50, output_tokens=30)
            return mock_response

        with patch("openai.AsyncOpenAI") as mock_openai:
            mock_client = AsyncMock()
            mock_openai.return_value = mock_client
            mock_client.responses.create = mock_create

            # Test with very short text (should only need 1 chunk + 1 final summary)
            input_data = llm.AITextSummarizerBlock.Input(
                text="This is a short text.",
                model=llm.DEFAULT_LLM_MODEL,
                credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
                max_tokens=1000,  # Large enough to avoid chunking
            )

            # Patch the deterministic output-tag helper to a fixed value
            with patch.object(
                llm.AIStructuredResponseGeneratorBlock,
                "get_collision_proof_output_tag_id",
                return_value="test123456",
            ):
                outputs = {}
                async for output_name, output_data in block.run(
                    input_data, credentials=llm.TEST_CREDENTIALS
                ):
                    outputs[output_name] = output_data

            print(f"Actual calls made: {call_count}")
            print(f"Block stats: {block.execution_stats}")
            print(f"LLM call count: {block.execution_stats.llm_call_count}")

            # Should have made 2 calls: 1 for chunk summary + 1 for final summary
            assert block.execution_stats.llm_call_count >= 1
            assert block.execution_stats.input_token_count > 0
            assert block.execution_stats.output_token_count > 0

    @pytest.mark.asyncio
    async def test_ai_conversation_block_tracks_stats(self):
        """Test that AIConversationBlock correctly tracks stats."""
        import backend.blocks.llm as llm

        block = llm.AIConversationBlock()

        # Mock the llm_call method
        async def mock_llm_call(input_data, credentials, *_, **__):
            block.execution_stats = NodeExecutionStats(
                input_token_count=100,
                output_token_count=50,
                llm_call_count=1,
            )
            return {"response": "AI response to conversation"}

        block.llm_call = mock_llm_call  # type: ignore

        # Run the block
        input_data = llm.AIConversationBlock.Input(
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"},
            ],
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
        )

        outputs = {}
        async for output_name, output_data in block.run(
            input_data, credentials=llm.TEST_CREDENTIALS
        ):
            outputs[output_name] = output_data

        # Check stats
        assert block.execution_stats.input_token_count == 100
        assert block.execution_stats.output_token_count == 50
        assert block.execution_stats.llm_call_count == 1

        # Check output
        assert outputs["response"] == "AI response to conversation"

    @pytest.mark.asyncio
    async def test_ai_list_generator_basic_functionality(self):
        """Test that AIListGeneratorBlock correctly works with structured responses."""
        import backend.blocks.llm as llm

        block = llm.AIListGeneratorBlock()

        # Mock the llm_call to return a structured response
        async def mock_llm_call(input_data, credentials, *_, **__):
            # Update stats to simulate LLM call
            block.execution_stats = NodeExecutionStats(
                input_token_count=50,
                output_token_count=30,
                llm_call_count=1,
            )
            # Return a structured response with the expected format
            return {"list": ["item1", "item2", "item3"]}

        block.llm_call = mock_llm_call  # type: ignore

        # Run the block
        input_data = llm.AIListGeneratorBlock.Input(
            focus="test items",
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
            max_retries=3,
        )

        outputs = {}
        async for output_name, output_data in block.run(
            input_data, credentials=llm.TEST_CREDENTIALS
        ):
            outputs[output_name] = output_data

        # Check stats
        assert block.execution_stats.input_token_count == 50
        assert block.execution_stats.output_token_count == 30
        assert block.execution_stats.llm_call_count == 1

        # Check output
        assert outputs["generated_list"] == ["item1", "item2", "item3"]
        # Check that individual items were yielded
        # Note: outputs dict will only contain the last value for each key
        # So we need to check that the list_item output exists
        assert "list_item" in outputs
        # The list_item output should be the last item in the list
        assert outputs["list_item"] == "item3"
        assert "prompt" in outputs

    @pytest.mark.asyncio
    async def test_merge_llm_stats(self):
        """Test the merge_llm_stats method correctly merges stats from another block."""
        import backend.blocks.llm as llm

        block1 = llm.AITextGeneratorBlock()
        block2 = llm.AIStructuredResponseGeneratorBlock()

        # Set stats on block2
        block2.execution_stats = NodeExecutionStats(
            input_token_count=100,
            output_token_count=50,
            llm_call_count=2,
            llm_retry_count=1,
        )
        block2.prompt = [{"role": "user", "content": "Test"}]

        # Merge stats from block2 into block1
        block1.merge_llm_stats(block2)

        # Check that stats were merged
        assert block1.execution_stats.input_token_count == 100
        assert block1.execution_stats.output_token_count == 50
        assert block1.execution_stats.llm_call_count == 2
        assert block1.execution_stats.llm_retry_count == 1
        assert block1.prompt == [{"role": "user", "content": "Test"}]

    @pytest.mark.asyncio
    async def test_stats_initialization(self):
        """Test that blocks properly initialize stats when not present."""
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()

        # Initially stats should be initialized with zeros
        assert hasattr(block, "execution_stats")
        assert block.execution_stats.llm_call_count == 0

        # Mock llm_call
        async def mock_llm_call(*args, **kwargs):
            return llm.LLMResponse(
                raw_response="",
                prompt=[],
                response='<json_output id="test123456">{"result": "test"}</json_output>',
                tool_calls=None,
                prompt_tokens=10,
                completion_tokens=20,
                reasoning=None,
            )

        block.llm_call = mock_llm_call  # type: ignore

        # Run the block
        input_data = llm.AIStructuredResponseGeneratorBlock.Input(
            prompt="Test",
            expected_format={"result": "desc"},
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
        )

        # Run the block
        outputs = {}
        # Patch the deterministic output-tag helper to a fixed value
        with patch.object(
            llm.AIStructuredResponseGeneratorBlock,
            "get_collision_proof_output_tag_id",
            return_value="test123456",
        ):
            async for output_name, output_data in block.run(
                input_data, credentials=llm.TEST_CREDENTIALS
            ):
                outputs[output_name] = output_data

        # Block finished - now grab and assert stats
        assert block.execution_stats is not None
        assert block.execution_stats.input_token_count == 10
        assert block.execution_stats.output_token_count == 20
        assert block.execution_stats.llm_call_count == 1  # Should have exactly 1 call

        # Check output
        assert "response" in outputs
        assert outputs["response"] == {"result": "test"}


class TestAIConversationBlockValidation:
    """Test that AIConversationBlock validates inputs before calling the LLM."""

    @pytest.mark.asyncio
    async def test_empty_messages_and_empty_prompt_raises_error(self):
        """Empty messages with no prompt should raise ValueError, not a cryptic API error."""
        block = llm.AIConversationBlock()

        input_data = llm.AIConversationBlock.Input(
            messages=[],
            prompt="",
            model=llm.DEFAULT_LLM_MODEL,
            credentials=_TEST_AI_CREDENTIALS,
        )

        with pytest.raises(ValueError, match="no messages and no prompt"):
            async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                pass

    @pytest.mark.asyncio
    async def test_empty_messages_with_prompt_succeeds(self):
        """Empty messages but a non-empty prompt should proceed without error."""
        block = llm.AIConversationBlock()

        async def mock_llm_call(input_data, credentials, *_, **__):
            return {"response": "OK"}

        with patch.object(block, "llm_call", new=AsyncMock(side_effect=mock_llm_call)):
            input_data = llm.AIConversationBlock.Input(
                messages=[],
                prompt="Hello, how are you?",
                model=llm.DEFAULT_LLM_MODEL,
                credentials=_TEST_AI_CREDENTIALS,
            )

            outputs = {}
            async for name, data in block.run(
                input_data, credentials=llm.TEST_CREDENTIALS
            ):
                outputs[name] = data

        assert outputs["response"] == "OK"

    @pytest.mark.asyncio
    async def test_nonempty_messages_with_empty_prompt_succeeds(self):
        """Non-empty messages with no prompt should proceed without error."""
        block = llm.AIConversationBlock()

        async def mock_llm_call(input_data, credentials, *_, **__):
            return {"response": "response from conversation"}

        with patch.object(block, "llm_call", new=AsyncMock(side_effect=mock_llm_call)):
            input_data = llm.AIConversationBlock.Input(
                messages=[{"role": "user", "content": "Hello"}],
                prompt="",
                model=llm.DEFAULT_LLM_MODEL,
                credentials=_TEST_AI_CREDENTIALS,
            )

            outputs = {}
            async for name, data in block.run(
                input_data, credentials=llm.TEST_CREDENTIALS
            ):
                outputs[name] = data

        assert outputs["response"] == "response from conversation"

    @pytest.mark.asyncio
    async def test_messages_with_empty_content_raises_error(self):
        """Messages with empty content strings should be treated as no messages."""
        block = llm.AIConversationBlock()

        input_data = llm.AIConversationBlock.Input(
            messages=[{"role": "user", "content": ""}],
            prompt="",
            model=llm.DEFAULT_LLM_MODEL,
            credentials=_TEST_AI_CREDENTIALS,
        )

        with pytest.raises(ValueError, match="no messages and no prompt"):
            async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                pass

    @pytest.mark.asyncio
    async def test_messages_with_whitespace_content_raises_error(self):
        """Messages with whitespace-only content should be treated as no messages."""
        block = llm.AIConversationBlock()

        input_data = llm.AIConversationBlock.Input(
            messages=[{"role": "user", "content": "   "}],
            prompt="",
            model=llm.DEFAULT_LLM_MODEL,
            credentials=_TEST_AI_CREDENTIALS,
        )

        with pytest.raises(ValueError, match="no messages and no prompt"):
            async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                pass

    @pytest.mark.asyncio
    async def test_messages_with_none_entry_raises_error(self):
        """Messages list containing None should be treated as no messages."""
        block = llm.AIConversationBlock()

        input_data = llm.AIConversationBlock.Input(
            messages=[None],
            prompt="",
            model=llm.DEFAULT_LLM_MODEL,
            credentials=_TEST_AI_CREDENTIALS,
        )

        with pytest.raises(ValueError, match="no messages and no prompt"):
            async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                pass

    @pytest.mark.asyncio
    async def test_messages_with_empty_dict_raises_error(self):
        """Messages list containing empty dict should be treated as no messages."""
        block = llm.AIConversationBlock()

        input_data = llm.AIConversationBlock.Input(
            messages=[{}],
            prompt="",
            model=llm.DEFAULT_LLM_MODEL,
            credentials=_TEST_AI_CREDENTIALS,
        )

        with pytest.raises(ValueError, match="no messages and no prompt"):
            async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                pass

    @pytest.mark.asyncio
    async def test_messages_with_none_content_raises_error(self):
        """Messages with content=None should not crash with AttributeError."""
        block = llm.AIConversationBlock()

        input_data = llm.AIConversationBlock.Input(
            messages=[{"role": "user", "content": None}],
            prompt="",
            model=llm.DEFAULT_LLM_MODEL,
            credentials=_TEST_AI_CREDENTIALS,
        )

        with pytest.raises(ValueError, match="no messages and no prompt"):
            async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                pass


class TestAITextSummarizerValidation:
    """Test that AITextSummarizerBlock validates LLM responses are strings."""

    @pytest.mark.asyncio
    async def test_summarize_chunk_rejects_list_response(self):
        """Test that _summarize_chunk raises ValueError when LLM returns a list instead of string."""
        import backend.blocks.llm as llm

        block = llm.AITextSummarizerBlock()

        # Mock llm_call to return a list instead of a string
        async def mock_llm_call(input_data, credentials, *_, **__):
            # Simulate LLM returning a list when it should return a string
            return {"summary": ["bullet point 1", "bullet point 2", "bullet point 3"]}

        block.llm_call = mock_llm_call  # type: ignore

        # Create input data
        input_data = llm.AITextSummarizerBlock.Input(
            text="Some text to summarize",
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
            style=llm.SummaryStyle.BULLET_POINTS,
        )

        # Should raise ValueError with descriptive message
        with pytest.raises(ValueError) as exc_info:
            await block._summarize_chunk(
                "Some text to summarize",
                input_data,
                credentials=llm.TEST_CREDENTIALS,
            )

        error_message = str(exc_info.value)
        assert "Expected a string summary" in error_message
        assert "received list" in error_message
        assert "incorrectly formatted" in error_message

    @pytest.mark.asyncio
    async def test_combine_summaries_rejects_list_response(self):
        """Test that _combine_summaries raises ValueError when LLM returns a list instead of string."""
        import backend.blocks.llm as llm

        block = llm.AITextSummarizerBlock()

        # Mock llm_call to return a list instead of a string
        async def mock_llm_call(input_data, credentials, *_, **__):
            # Check if this is the final summary call
            if "final_summary" in input_data.expected_format:
                # Simulate LLM returning a list when it should return a string
                return {
                    "final_summary": [
                        "bullet point 1",
                        "bullet point 2",
                        "bullet point 3",
                    ]
                }
            else:
                return {"summary": "Valid summary"}

        block.llm_call = mock_llm_call  # type: ignore

        # Create input data
        input_data = llm.AITextSummarizerBlock.Input(
            text="Some text to summarize",
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
            style=llm.SummaryStyle.BULLET_POINTS,
            max_tokens=1000,
        )

        # Should raise ValueError with descriptive message
        with pytest.raises(ValueError) as exc_info:
            await block._combine_summaries(
                ["summary 1", "summary 2"],
                input_data,
                credentials=llm.TEST_CREDENTIALS,
            )

        error_message = str(exc_info.value)
        assert "Expected a string final summary" in error_message
        assert "received list" in error_message
        assert "incorrectly formatted" in error_message

    @pytest.mark.asyncio
    async def test_summarize_chunk_accepts_valid_string_response(self):
        """Test that _summarize_chunk accepts valid string responses."""
        import backend.blocks.llm as llm

        block = llm.AITextSummarizerBlock()

        # Mock llm_call to return a valid string
        async def mock_llm_call(input_data, credentials, *_, **__):
            return {"summary": "This is a valid string summary"}

        block.llm_call = mock_llm_call  # type: ignore

        # Create input data
        input_data = llm.AITextSummarizerBlock.Input(
            text="Some text to summarize",
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
        )

        # Should not raise any error
        result = await block._summarize_chunk(
            "Some text to summarize",
            input_data,
            credentials=llm.TEST_CREDENTIALS,
        )

        assert result == "This is a valid string summary"
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_combine_summaries_accepts_valid_string_response(self):
        """Test that _combine_summaries accepts valid string responses."""
        import backend.blocks.llm as llm

        block = llm.AITextSummarizerBlock()

        # Mock llm_call to return a valid string
        async def mock_llm_call(input_data, credentials, *_, **__):
            return {"final_summary": "This is a valid final summary string"}

        block.llm_call = mock_llm_call  # type: ignore

        # Create input data
        input_data = llm.AITextSummarizerBlock.Input(
            text="Some text to summarize",
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
            max_tokens=1000,
        )

        # Should not raise any error
        result = await block._combine_summaries(
            ["summary 1", "summary 2"],
            input_data,
            credentials=llm.TEST_CREDENTIALS,
        )

        assert result == "This is a valid final summary string"
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_summarize_chunk_rejects_dict_response(self):
        """Test that _summarize_chunk raises ValueError when LLM returns a dict instead of string."""
        import backend.blocks.llm as llm

        block = llm.AITextSummarizerBlock()

        # Mock llm_call to return a dict instead of a string
        async def mock_llm_call(input_data, credentials, *_, **__):
            return {"summary": {"nested": "object", "with": "data"}}

        block.llm_call = mock_llm_call  # type: ignore

        # Create input data
        input_data = llm.AITextSummarizerBlock.Input(
            text="Some text to summarize",
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
        )

        # Should raise ValueError
        with pytest.raises(ValueError) as exc_info:
            await block._summarize_chunk(
                "Some text to summarize",
                input_data,
                credentials=llm.TEST_CREDENTIALS,
            )

        error_message = str(exc_info.value)
        assert "Expected a string summary" in error_message
        assert "received dict" in error_message


def _make_anthropic_status_error(status_code: int) -> anthropic.APIStatusError:
    """Create an anthropic.APIStatusError with the given status code."""
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status_code, request=request)
    return anthropic.APIStatusError(
        f"Error code: {status_code}", response=response, body=None
    )


def _make_openai_status_error(status_code: int) -> openai.APIStatusError:
    """Create an openai.APIStatusError with the given status code."""
    response = httpx.Response(
        status_code, request=httpx.Request("POST", "https://api.openai.com/v1/chat")
    )
    return openai.APIStatusError(
        f"Error code: {status_code}", response=response, body=None
    )


class TestUserErrorStatusCodeHandling:
    """Test that user-caused LLM API errors (401/403/429) break the retry loop
    and are logged as warnings, while server errors (500) trigger retries."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code", [401, 403, 429])
    async def test_anthropic_user_error_breaks_retry_loop(self, status_code: int):
        """401/403/429 Anthropic errors should break immediately, not retry."""
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()
        call_count = 0

        async def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise _make_anthropic_status_error(status_code)

        with patch.object(block, "llm_call", new=AsyncMock(side_effect=mock_llm_call)):
            input_data = llm.AIStructuredResponseGeneratorBlock.Input(
                prompt="Test",
                expected_format={"key": "desc"},
                model=llm.DEFAULT_LLM_MODEL,
                credentials=_TEST_AI_CREDENTIALS,
                retry=3,
            )

            with pytest.raises(RuntimeError):
                async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                    pass

        assert (
            call_count == 1
        ), f"Expected exactly 1 call for status {status_code}, got {call_count}"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code", [401, 403, 429])
    async def test_openai_user_error_breaks_retry_loop(self, status_code: int):
        """401/403/429 OpenAI errors should break immediately, not retry."""
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()
        call_count = 0

        async def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise _make_openai_status_error(status_code)

        with patch.object(block, "llm_call", new=AsyncMock(side_effect=mock_llm_call)):
            input_data = llm.AIStructuredResponseGeneratorBlock.Input(
                prompt="Test",
                expected_format={"key": "desc"},
                model=llm.DEFAULT_LLM_MODEL,
                credentials=_TEST_AI_CREDENTIALS,
                retry=3,
            )

            with pytest.raises(RuntimeError):
                async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                    pass

        assert (
            call_count == 1
        ), f"Expected exactly 1 call for status {status_code}, got {call_count}"

    @pytest.mark.asyncio
    async def test_server_error_retries(self):
        """500 errors should be retried (not break immediately)."""
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()
        call_count = 0

        async def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise _make_anthropic_status_error(500)

        with patch.object(block, "llm_call", new=AsyncMock(side_effect=mock_llm_call)):
            input_data = llm.AIStructuredResponseGeneratorBlock.Input(
                prompt="Test",
                expected_format={"key": "desc"},
                model=llm.DEFAULT_LLM_MODEL,
                credentials=_TEST_AI_CREDENTIALS,
                retry=3,
            )

            with pytest.raises(RuntimeError):
                async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                    pass

        assert (
            call_count > 1
        ), f"Expected multiple retry attempts for 500, got {call_count}"


class TestContextLengthRetryHandling:
    """Context-length failures retry with reduced max_tokens, never reaching 0."""

    @pytest.mark.asyncio
    async def test_max_tokens_reduction_clamps_above_zero(self):
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()
        seen_max_tokens = []

        async def mock_llm_call(*args, **kwargs):
            seen_max_tokens.append(kwargs["max_tokens"])
            raise ValueError("This model's maximum context length is 8192 tokens")

        with patch.object(block, "llm_call", new=AsyncMock(side_effect=mock_llm_call)):
            input_data = llm.AIStructuredResponseGeneratorBlock.Input(
                prompt="Test",
                expected_format={"key": "desc"},
                model=llm.DEFAULT_LLM_MODEL,
                credentials=_TEST_AI_CREDENTIALS,
                max_tokens=2,
                retry=5,
            )

            with pytest.raises(RuntimeError):
                async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                    pass

        assert len(seen_max_tokens) > 1, "context-length errors should keep retrying"
        assert all(
            tokens >= 1 for tokens in seen_max_tokens[1:]
        ), f"max_tokens decayed below 1: {seen_max_tokens}"

    @pytest.mark.asyncio
    async def test_user_error_logs_warning_not_exception(self):
        """User-caused errors should log with logger.warning, not logger.exception."""
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()

        async def mock_llm_call(*args, **kwargs):
            raise _make_anthropic_status_error(401)

        with patch.object(block, "llm_call", new=AsyncMock(side_effect=mock_llm_call)):
            input_data = llm.AIStructuredResponseGeneratorBlock.Input(
                prompt="Test",
                expected_format={"key": "desc"},
                model=llm.DEFAULT_LLM_MODEL,
                credentials=_TEST_AI_CREDENTIALS,
            )

            with (
                patch.object(llm.logger, "warning") as mock_warning,
                patch.object(llm.logger, "exception") as mock_exception,
                pytest.raises(RuntimeError),
            ):
                async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                    pass

        mock_warning.assert_called_once()
        mock_exception.assert_not_called()

    @pytest.mark.asyncio
    async def test_invalid_model_id_error_appends_guidance(self):
        """Invalid model ID errors should surface a targeted remediation hint."""
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()
        call_count = 0

        async def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            response = httpx.Response(
                400, request=httpx.Request("POST", "https://api.openai.com/v1/chat")
            )
            raise openai.APIStatusError(
                (
                    "Error code: 400 - {'error': {'message': "
                    "'invalid model ID: claude-haiku-4-5-20251001'}}"
                ),
                response=response,
                body=None,
            )

        with patch.object(block, "llm_call", new=AsyncMock(side_effect=mock_llm_call)):
            input_data = llm.AIStructuredResponseGeneratorBlock.Input(
                prompt="Test",
                expected_format={"key": "desc"},
                model=llm.LLMModel.CLAUDE_4_5_HAIKU,
                credentials=_TEST_AI_CREDENTIALS,
                retry=3,
            )

            with pytest.raises(RuntimeError) as exc_info:
                async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                    pass

        assert call_count == 1
        assert "check anthropic's current model list" in str(exc_info.value).lower()
        assert "update the block's model configuration" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_generic_bad_request_does_not_append_model_guidance(self):
        """Non-model 400 errors should keep their original provider message and
        still be retried (i.e. they are not treated as non-retryable)."""
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()
        call_count = 0

        async def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            response = httpx.Response(
                400, request=httpx.Request("POST", "https://api.openai.com/v1/chat")
            )
            raise openai.APIStatusError(
                "Error code: 400 - {'error': {'message': 'prompt rejected by moderation'}}",
                response=response,
                body=None,
            )

        with patch.object(block, "llm_call", new=AsyncMock(side_effect=mock_llm_call)):
            input_data = llm.AIStructuredResponseGeneratorBlock.Input(
                prompt="Test",
                expected_format={"key": "desc"},
                model=llm.LLMModel.CLAUDE_4_5_HAIKU,
                credentials=_TEST_AI_CREDENTIALS,
                retry=2,
            )

            with pytest.raises(RuntimeError) as exc_info:
                async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                    pass

        # Generic 400s are retryable, so the mock must be invoked more than once.
        assert call_count > 1
        error_message = str(exc_info.value).lower()
        assert "check anthropic's current model list" not in error_message
        assert "update the block's model configuration" not in error_message

    @pytest.mark.asyncio
    async def test_anthropic_invalid_model_id_error_appends_guidance(self):
        """Invalid model ID errors from the Anthropic SDK should also surface
        remediation guidance and skip retries."""
        import backend.blocks.llm as llm

        block = llm.AIStructuredResponseGeneratorBlock()
        call_count = 0

        async def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
            response = httpx.Response(404, request=request)
            raise anthropic.APIStatusError(
                "Error code: 404 - model `claude-imaginary` does not exist",
                response=response,
                body=None,
            )

        with patch.object(block, "llm_call", new=AsyncMock(side_effect=mock_llm_call)):
            input_data = llm.AIStructuredResponseGeneratorBlock.Input(
                prompt="Test",
                expected_format={"key": "desc"},
                model=llm.LLMModel.CLAUDE_4_5_HAIKU,
                credentials=_TEST_AI_CREDENTIALS,
                retry=3,
            )

            with pytest.raises(RuntimeError) as exc_info:
                async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                    pass

        assert call_count == 1
        error_message = str(exc_info.value).lower()
        assert "check anthropic's current model list" in error_message
        assert "update the block's model configuration" in error_message


async def test_a_refused_prompt_fails_the_block_with_a_plain_error():
    """Not a BlockUnknownError quoting the provider: those go to Sentry."""
    provider = AsyncMock(
        side_effect=await openai_sdk_error(400, OPENAI_INVALID_PROMPT_BODY)
    )
    block = llm.AITextGeneratorBlock()

    with (
        patch.object(llm, "_llm_call", provider),
        pytest.raises(BlockExecutionError) as caught,
    ):
        async for _ in block.execute(
            {
                "prompt": "the user's prompt",
                "model": llm.DEFAULT_LLM_MODEL,
                "credentials": llm.TEST_CREDENTIALS_INPUT,
                "retry": 3,
            },
            execution_context=ExecutionContext(),
            credentials=llm.TEST_CREDENTIALS,
        ):
            pass

    assert str(caught.value) == PROMPT_REFUSED_MESSAGE
    assert provider.await_count == 1


async def test_an_invalid_list_response_lists_each_distinct_failure_once():
    """The re-prompt names every key some item lacks, and each non-object type, once."""
    expected_format = {f"key{n}": "" for n in range(50)}
    items: list[Any] = [
        {key: "value" for key in expected_format if key != f"key{n % 50}"}
        for n in range(200)
    ]
    answer = llm.LLMResponse(
        raw_response="",
        prompt=[],
        response=json.dumps(items + ["text"] * 100 + [1] * 100),
        tool_calls=None,
        prompt_tokens=0,
        completion_tokens=0,
        reasoning=None,
    )
    block = llm.AIStructuredResponseGeneratorBlock()
    input_data = llm.AIStructuredResponseGeneratorBlock.Input(
        prompt="Test prompt",
        expected_format=expected_format,
        model=llm.DEFAULT_LLM_MODEL,
        credentials=_TEST_AI_CREDENTIALS,
        list_result=True,
        force_json_output=True,
        retry=1,
    )

    with (
        patch.object(block, "llm_call", AsyncMock(return_value=answer)),
        pytest.raises(RuntimeError) as caught,
    ):
        async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
            pass

    feedback = str(caught.value)
    assert feedback.count("Missing keys: ") == 1
    assert all(f"'{key}'" in feedback for key in expected_format)
    assert feedback.count("Expected an object") == 2
    assert "<class 'str'>" in feedback and "<class 'int'>" in feedback


class TestLLMModelMissing:
    """Test that LLMModel handles provider-prefixed model names."""

    def test_provider_prefixed_model_resolves(self):
        """Provider-prefixed model string should resolve to the correct enum member."""
        assert (
            llm.LLMModel("anthropic/claude-sonnet-4-6")
            == llm.LLMModel.CLAUDE_4_6_SONNET
        )

    def test_bare_model_still_works(self):
        """Bare (non-prefixed) model string should still resolve correctly."""
        assert llm.LLMModel("claude-sonnet-4-6") == llm.LLMModel.CLAUDE_4_6_SONNET

    def test_invalid_prefixed_model_raises(self):
        """Unknown provider-prefixed model string should raise ValueError."""
        with pytest.raises(ValueError):
            llm.LLMModel("invalid/nonexistent-model")

    def test_slash_containing_value_direct_lookup(self):
        """Enum values with '/' (e.g., OpenRouter models) should resolve via direct lookup, not _missing_."""
        assert llm.LLMModel("google/gemini-2.5-pro") == llm.LLMModel.GEMINI_2_5_PRO

    def test_double_prefixed_slash_model(self):
        """Double-prefixed value should still resolve by stripping first prefix."""
        assert (
            llm.LLMModel("extra/google/gemini-2.5-pro") == llm.LLMModel.GEMINI_2_5_PRO
        )


class TestExtractOpenRouterCost:
    """Tests for extract_openrouter_cost — reads ``response.usage.model_extra['cost']``.

    OpenRouter's ``cost`` field is not a declared attribute on the OpenAI SDK's
    ``CompletionUsage``; pydantic v2 puts unknown fields in ``model_extra`` when
    the model is configured with ``extra='allow'``. Tests here exercise that
    typed-access path — no duck typing.
    """

    def _mk_response(self, *, cost: Any = ...):
        """Build a response with ``usage.model_extra['cost']`` set to ``cost``.

        Pass ``cost=...`` (the default) to omit the cost key entirely.
        """
        response = MagicMock()
        response.usage = MagicMock()
        if cost is ...:
            response.usage.model_extra = {}
        else:
            response.usage.model_extra = {"cost": cost}
        return response

    def test_extracts_numeric_cost(self):
        assert llm.extract_openrouter_cost(self._mk_response(cost=0.0042)) == 0.0042

    def test_extracts_string_cost(self):
        assert llm.extract_openrouter_cost(self._mk_response(cost="0.0042")) == 0.0042

    def test_returns_none_when_cost_missing(self):
        assert llm.extract_openrouter_cost(self._mk_response()) is None

    def test_returns_none_when_cost_is_none(self):
        assert llm.extract_openrouter_cost(self._mk_response(cost=None)) is None

    def test_returns_none_when_usage_missing(self):
        response = MagicMock()
        response.usage = None
        assert llm.extract_openrouter_cost(response) is None

    def test_returns_none_when_model_extra_is_none(self):
        response = MagicMock()
        response.usage = MagicMock()
        response.usage.model_extra = None
        assert llm.extract_openrouter_cost(response) is None

    def test_returns_zero_for_zero_cost(self):
        """Zero-cost is a valid value (free tier) and must not become None."""
        assert llm.extract_openrouter_cost(self._mk_response(cost=0)) == 0.0

    def test_returns_none_for_non_numeric(self):
        assert (
            llm.extract_openrouter_cost(self._mk_response(cost="not-a-number")) is None
        )

    def test_returns_none_for_inf(self):
        assert llm.extract_openrouter_cost(self._mk_response(cost=float("inf"))) is None

    def test_returns_none_for_negative_inf(self):
        assert (
            llm.extract_openrouter_cost(self._mk_response(cost=float("-inf"))) is None
        )

    def test_returns_none_for_nan(self):
        assert llm.extract_openrouter_cost(self._mk_response(cost=float("nan"))) is None

    def test_returns_none_for_negative_cost(self):
        assert llm.extract_openrouter_cost(self._mk_response(cost=-0.005)) is None


class TestAnthropicCacheControl:
    """Verify that llm_call attaches cache_control to the system prompt block
    and to the last tool definition when calling the Anthropic API."""

    def _make_anthropic_credentials(self) -> llm.APIKeyCredentials:
        from pydantic import SecretStr

        return llm.APIKeyCredentials(
            id="test-anthropic-id",
            provider="anthropic",
            api_key=SecretStr("mock-anthropic-key"),
            title="Mock Anthropic key",
            expires_at=None,
        )

    @pytest.mark.asyncio
    async def test_system_prompt_sent_as_block_with_cache_control(self):
        """The system prompt is wrapped in a structured block with cache_control ephemeral."""
        mock_resp = MagicMock(stop_reason="end_turn")
        mock_resp.content = [MagicMock(type="text", text="hello")]
        mock_resp.usage = MagicMock(input_tokens=5, output_tokens=3)

        captured_kwargs: dict = {}

        async def fake_create(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_resp

        mock_client = MagicMock()
        mock_client.messages.create = fake_create

        credentials = self._make_anthropic_credentials()

        with patch("anthropic.AsyncAnthropic", return_value=mock_client):
            await llm.llm_call(
                credentials=credentials,
                llm_model=llm.LLMModel.CLAUDE_4_6_SONNET,
                prompt=[
                    {"role": "system", "content": "You are an assistant."},
                    {"role": "user", "content": "Hello"},
                ],
                max_tokens=100,
                on_abandoned=None,
            )

        system_arg = captured_kwargs.get("system")
        assert isinstance(system_arg, list), "system should be a list of blocks"
        assert len(system_arg) == 1
        block = system_arg[0]
        assert block["type"] == "text"
        assert block["text"] == "You are an assistant."
        assert block.get("cache_control") == {"type": "ephemeral"}

    @pytest.mark.asyncio
    async def test_last_tool_gets_cache_control(self):
        """cache_control is placed on the last tool in the Anthropic tools list."""
        mock_resp = MagicMock(stop_reason="end_turn")
        mock_resp.content = [MagicMock(type="text", text="ok")]
        mock_resp.usage = MagicMock(input_tokens=10, output_tokens=5)

        captured_kwargs: dict = {}

        async def fake_create(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_resp

        mock_client = MagicMock()
        mock_client.messages.create = fake_create

        credentials = self._make_anthropic_credentials()
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "tool_a",
                    "description": "First tool",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "tool_b",
                    "description": "Second tool",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
        ]

        with patch("anthropic.AsyncAnthropic", return_value=mock_client):
            await llm.llm_call(
                credentials=credentials,
                llm_model=llm.LLMModel.CLAUDE_4_6_SONNET,
                prompt=[
                    {"role": "system", "content": "System."},
                    {"role": "user", "content": "Do something"},
                ],
                max_tokens=100,
                tools=tools,
                on_abandoned=None,
            )

        an_tools = captured_kwargs.get("tools")
        assert isinstance(an_tools, list)
        assert len(an_tools) == 2
        assert (
            an_tools[0].get("cache_control") is None
        ), "Only last tool gets cache_control"
        assert an_tools[-1].get("cache_control") == {"type": "ephemeral"}

    @pytest.mark.asyncio
    async def test_no_tools_no_cache_control_on_tools(self):
        """When there are no tools, the Anthropic call receives anthropic.NOT_GIVEN for tools."""
        mock_resp = MagicMock(stop_reason="end_turn")
        mock_resp.content = [MagicMock(type="text", text="ok")]
        mock_resp.usage = MagicMock(input_tokens=5, output_tokens=2)

        captured_kwargs: dict = {}

        async def fake_create(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_resp

        mock_client = MagicMock()
        mock_client.messages.create = fake_create

        credentials = self._make_anthropic_credentials()

        with patch("anthropic.AsyncAnthropic", return_value=mock_client):
            await llm.llm_call(
                credentials=credentials,
                llm_model=llm.LLMModel.CLAUDE_4_6_SONNET,
                prompt=[
                    {"role": "system", "content": "System."},
                    {"role": "user", "content": "Hello"},
                ],
                max_tokens=100,
                tools=None,
                on_abandoned=None,
            )

        import anthropic

        tools_arg = captured_kwargs.get("tools")
        assert (
            tools_arg is anthropic.NOT_GIVEN
        ), "Empty tools should pass anthropic.NOT_GIVEN sentinel"

    @pytest.mark.asyncio
    async def test_empty_system_prompt_omits_system_key(self):
        """When sysprompt is empty, the 'system' key must not be sent to Anthropic.

        Anthropic rejects empty text blocks; the guard in llm_call must ensure
        the system argument is omitted entirely when no system messages are present.
        """
        mock_resp = MagicMock(stop_reason="end_turn")
        mock_resp.content = [MagicMock(type="text", text="ok")]
        mock_resp.usage = MagicMock(input_tokens=3, output_tokens=2)

        captured_kwargs: dict = {}

        async def fake_create(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_resp

        mock_client = MagicMock()
        mock_client.messages.create = fake_create

        credentials = self._make_anthropic_credentials()

        with patch("anthropic.AsyncAnthropic", return_value=mock_client):
            await llm.llm_call(
                credentials=credentials,
                llm_model=llm.LLMModel.CLAUDE_4_6_SONNET,
                prompt=[{"role": "user", "content": "Hi"}],
                max_tokens=50,
                on_abandoned=None,
            )

        assert (
            "system" not in captured_kwargs
        ), "system must be omitted when sysprompt is empty to avoid Anthropic 400"

    @pytest.mark.asyncio
    async def test_whitespace_only_system_prompt_omits_system_key(self):
        """Whitespace-only system content is treated as empty and omitted.

        The guard in llm_call uses sysprompt.strip() so a prompt consisting of
        only whitespace should NOT reach the Anthropic API (it would be rejected
        as an empty text block).
        """
        mock_resp = MagicMock(stop_reason="end_turn")
        mock_resp.content = [MagicMock(type="text", text="ok")]
        mock_resp.usage = MagicMock(input_tokens=3, output_tokens=2)

        captured_kwargs: dict = {}

        async def fake_create(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_resp

        mock_client = MagicMock()
        mock_client.messages.create = fake_create

        credentials = self._make_anthropic_credentials()

        with patch("anthropic.AsyncAnthropic", return_value=mock_client):
            await llm.llm_call(
                credentials=credentials,
                llm_model=llm.LLMModel.CLAUDE_4_6_SONNET,
                prompt=[
                    {"role": "system", "content": "   \n\t  "},
                    {"role": "user", "content": "Hi"},
                ],
                max_tokens=50,
                on_abandoned=None,
            )

        assert (
            "system" not in captured_kwargs
        ), "whitespace-only sysprompt must be omitted to avoid Anthropic 400"


class TestStableStructuredOutputTag:
    """The json_output tag must be deterministic for a given expected_format so
    Anthropic ephemeral prompt-cache prefixes stay byte-stable across calls."""

    def test_same_expected_format_yields_identical_tag_and_system_prefix(self):
        import json as _json

        block_a = llm.AIStructuredResponseGeneratorBlock()
        block_b = llm.AIStructuredResponseGeneratorBlock()
        expected_format = {"key1": "desc1", "key2": "desc2"}

        tag_a = block_a.get_collision_proof_output_tag_id(expected_format)
        tag_b = block_b.get_collision_proof_output_tag_id(expected_format)
        assert tag_a == tag_b
        assert len(tag_a) == 16

        output_tag_start = f'<json_output id="{tag_a}">'
        sys_a = block_a.response_format_instructions(
            expected_format,
            list_mode=False,
            pure_json_mode=False,
            output_tag_start=output_tag_start,
        )
        sys_b = block_b.response_format_instructions(
            expected_format,
            list_mode=False,
            pure_json_mode=False,
            output_tag_start=f'<json_output id="{tag_b}">',
        )
        assert sys_a == sys_b
        assert output_tag_start in sys_a

        # Parser still matches the deterministic tag used in the instruction.
        payload = {"key1": "v1", "key2": "v2"}
        response_text = f"{output_tag_start}{_json.dumps(payload)}</json_output>"
        parsed = block_a.get_json_from_response(
            response_text,
            pure_json_mode=False,
            output_tag_start=output_tag_start,
        )
        assert parsed == payload

    def test_different_expected_format_yields_different_tag(self):
        block = llm.AIStructuredResponseGeneratorBlock()
        tag_a = block.get_collision_proof_output_tag_id({"a": "1"})
        tag_b = block.get_collision_proof_output_tag_id({"a": "2"})
        assert tag_a != tag_b


class TestLLMRequestTimeout:
    """Test that llm_call enforces a hard request timeout regardless of provider."""

    def test_configurable_ceiling_stays_under_the_node_cap(self):
        # Asserted on the schema bound, not the live constant: the constant is
        # env-derived, so checking it would pass or fail on the runner's
        # environment instead of on the code, and would leave a misconfigured
        # deployment unguarded. Past the node cap the node timeout fires first
        # and replaces the provider/model error with a generic one.
        bound = next(
            (
                m.le
                for m in Config.model_fields["llm_request_timeout_seconds"].metadata
                if getattr(m, "le", None) is not None
            ),
            None,
        )
        assert bound is not None, "llm_request_timeout_seconds lost its upper bound"
        assert bound < DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS

    @pytest.mark.asyncio
    async def test_llm_call_times_out_when_provider_hangs(self, monkeypatch):
        """A hanging provider call must not park the caller indefinitely."""
        # Force a tiny timeout so the test runs quickly.
        monkeypatch.setattr(llm, "LLM_REQUEST_TIMEOUT_SECONDS", 0.2)

        async def hang_forever(*args, **kwargs):
            await asyncio.sleep(60)

        with patch("openai.AsyncOpenAI") as mock_openai:
            mock_client = AsyncMock()
            mock_openai.return_value = mock_client
            mock_client.responses.create = AsyncMock(side_effect=hang_forever)

            with pytest.raises(TimeoutError) as exc_info:
                await llm.llm_call(
                    credentials=llm.TEST_CREDENTIALS,
                    llm_model=llm.DEFAULT_LLM_MODEL,
                    prompt=[{"role": "user", "content": "Hello"}],
                    max_tokens=100,
                    on_abandoned=None,
                )

            msg = str(exc_info.value)
            assert "0.2s" in msg and "exceeded" in msg
            # The remediation hint is the user-visible half of this error.
            assert "shorten the prompt" in msg

    @pytest.mark.asyncio
    async def test_llm_call_passes_timeout_to_openai_sdk(self):
        """The OpenAI SDK call must receive a `timeout=` argument so it errors
        out on its own without waiting for our outer wait_for to fire."""
        captured_kwargs: dict[str, Any] = {}

        mock_response = MagicMock()
        mock_response.output_text = "ok"
        mock_response.output = []
        mock_response.usage = MagicMock(input_tokens=1, output_tokens=1)

        async def capture(*args, **kwargs):
            captured_kwargs.update(kwargs)
            return mock_response

        with patch("openai.AsyncOpenAI") as mock_openai:
            mock_client = AsyncMock()
            mock_openai.return_value = mock_client
            mock_client.responses.create = AsyncMock(side_effect=capture)

            await llm.llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=llm.DEFAULT_LLM_MODEL,
                prompt=[{"role": "user", "content": "Hello"}],
                max_tokens=100,
                on_abandoned=None,
            )

        # The generation budget lands on the read phase; connect stays short so
        # a blackholed SYN can't park a worker for the whole deadline.
        sdk_timeout = captured_kwargs["timeout"]
        assert isinstance(sdk_timeout, httpx.Timeout)
        assert sdk_timeout.read == llm.LLM_REQUEST_TIMEOUT_SECONDS
        assert sdk_timeout.connect == FAST_FAIL_TIMEOUT_SECONDS

    @pytest.mark.parametrize(
        "exc_factory",
        [
            pytest.param(lambda: TimeoutError("builtin"), id="builtin"),
            pytest.param(
                lambda: openai.APITimeoutError(
                    request=httpx.Request("POST", "http://x")
                ),
                id="openai-sdk",
            ),
            pytest.param(
                lambda: anthropic.APITimeoutError(
                    request=httpx.Request("POST", "http://x")
                ),
                id="anthropic-sdk",
            ),
            pytest.param(
                lambda: groq.APITimeoutError(request=httpx.Request("POST", "http://x")),
                id="groq-sdk",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_sdk_timeouts_also_break_the_retry_loop(self, exc_factory):
        """The SDK timeout types do NOT subclass builtin TimeoutError, so a
        connect/read timeout would otherwise burn the whole retry budget with a
        retry-prompt appended — the opposite of the no-retry-on-timeout rule."""
        calls = {"n": 0}

        async def always_timeout(*args, **kwargs):
            calls["n"] += 1
            raise exc_factory()

        with patch("openai.AsyncOpenAI") as mock_openai:
            mock_client = AsyncMock()
            mock_openai.return_value = mock_client
            mock_client.responses.create = AsyncMock(side_effect=always_timeout)

            block = llm.AIStructuredResponseGeneratorBlock()
            input_data = llm.AIStructuredResponseGeneratorBlock.Input(
                prompt="Hello",
                expected_format={"key": "value"},
                model=llm.DEFAULT_LLM_MODEL,
                credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
                retry=5,
            )
            with pytest.raises(RuntimeError):
                async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                    pass

        assert calls["n"] == 1, f"timeout was retried {calls['n']}x instead of breaking"

    async def _run_block_expecting_failure(self, side_effect, retry=3, ctx=None):
        with patch("openai.AsyncOpenAI") as mock_openai:
            mock_client = AsyncMock()
            mock_openai.return_value = mock_client
            mock_client.responses.create = AsyncMock(side_effect=side_effect)
            block = llm.AIStructuredResponseGeneratorBlock()
            input_data = llm.AIStructuredResponseGeneratorBlock.Input(
                prompt="Hello",
                expected_format={"key": "value"},
                model=llm.DEFAULT_LLM_MODEL,
                credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
                retry=retry,
            )
            extra = {"execution_context": ctx} if ctx is not None else {}
            with pytest.raises(RuntimeError):
                async for _ in block.run(
                    input_data, credentials=llm.TEST_CREDENTIALS, **extra
                ):
                    pass

    @staticmethod
    @contextlib.contextmanager
    def _captured_logs():
        """Attach to the module logger directly. Going through caplog's root
        handler silently captured nothing under the app's logging config, which
        is how a batch of assert-absence tests passed without ever running."""
        records: list[logging.LogRecord] = []

        class _Collect(logging.Handler):
            def emit(self, record):
                records.append(record)

        target = llm.logger.logger
        handler = _Collect(level=logging.DEBUG)
        target.addHandler(handler)
        previous = target.level
        target.setLevel(logging.DEBUG)
        try:
            yield records
        finally:
            target.removeHandler(handler)
            target.setLevel(previous)

    @staticmethod
    def _alerts(records):
        # Containment, not equality: the app's log config wraps record.msg in
        # ANSI colour codes, so an == match silently finds nothing.
        return [r for r in records if llm.SPEND_BURNED_ALERT in r.getMessage()]

    @pytest.mark.parametrize(
        "elapsed, budget, alerts",
        [
            (0.5, 100, False),  # fast fail: nothing was generated
            (89.0, 100, False),  # just under the threshold
            (91.0, 100, True),  # just over: inference ran, provider billed
            (100.0, 100, True),  # the full budget
        ],
    )
    def test_burn_threshold_classifies_by_elapsed_fraction(
        self, monkeypatch, elapsed, budget, alerts
    ):
        """The 0.9 threshold is the new business logic, so pin it either side.
        Both degenerate budgets (0 / 3600) leave it free to be any value."""
        with self._captured_logs() as records:
            llm._log_timeout_outcome(
                started=0.0,
                cut_off=elapsed,
                attempts=HttpAttemptLog(clock=llm._now),
                timeout_seconds=budget,
                llm_model=llm.DEFAULT_LLM_MODEL,
                execution_context=None,
                error=TimeoutError("x"),
            )
        assert bool(self._alerts(records)) is alerts

    def test_a_bare_timeout_still_names_its_cause(self, monkeypatch):
        """``str(asyncio.TimeoutError())`` is "", and ``error`` is the only field
        in the alert that says what went wrong."""
        with self._captured_logs() as records:
            llm._log_timeout_outcome(
                started=0.0,
                cut_off=99.0,
                attempts=HttpAttemptLog(clock=llm._now),
                timeout_seconds=100,
                llm_model=llm.DEFAULT_LLM_MODEL,
                execution_context=None,
                error=asyncio.TimeoutError(),
            )
        assert self._alerts(records)[0].json_fields["error"] == "TimeoutError()"

    @pytest.mark.asyncio
    async def test_real_cutoff_alerts_once_with_searchable_ids(self, monkeypatch):
        """End-to-end through the seam: a provider that never answers, cut off by
        a real (small, non-zero) budget — 2s, not 0.2s: block setup and prompt
        compression take ~0.3s locally and longer on CI, and a budget that races
        them means the provider mock is never entered and the test proves
        nothing. The ids are what an on-call needs to find
        the run that burned money — they live in json_fields, not the message, so
        Sentry aggregates a provider incident into one issue."""
        monkeypatch.setattr(llm, "LLM_REQUEST_TIMEOUT_SECONDS", 2.0)
        provider_calls = {"n": 0}

        async def never_answers(**kwargs):
            provider_calls["n"] += 1
            await asyncio.sleep(30)

        ctx = ExecutionContext(
            user_id="u-1",
            graph_id="g-1",
            graph_exec_id="ge-1",
            node_id="n-1",
            node_exec_id="ne-1",
        )
        with self._captured_logs() as records:
            await self._run_block_expecting_failure(never_answers, ctx=ctx)

        assert provider_calls["n"] == 1, "the provider mock was never actually called"
        alerts = self._alerts(records)
        assert len(alerts) == 1, f"expected exactly 1 alert, got {len(alerts)}"
        assert alerts[0].levelno == logging.ERROR, "must be ERROR so Sentry raises it"
        fields = alerts[0].json_fields
        assert fields["user_id"] == "u-1"
        assert fields["graph_id"] == "g-1"
        assert fields["graph_exec_id"] == "ge-1"
        assert fields["node_id"] == "n-1"
        assert fields["node_exec_id"] == "ne-1"
        assert fields["provider"] == "openai"
        assert fields["configured_timeout_seconds"] == 2.0

    @pytest.mark.asyncio
    async def test_ids_survive_the_run_once_delegation(self, monkeypatch):
        """AITextGeneratorBlock reaches the structured block through run_once,
        which forwards only what it is handed. An alert with every id None is
        useless to the on-call it wakes."""
        monkeypatch.setattr(llm, "LLM_REQUEST_TIMEOUT_SECONDS", 2.0)

        async def never_answers(**kwargs):
            await asyncio.sleep(30)

        ctx = ExecutionContext(
            user_id="u-2",
            graph_id="g-2",
            graph_exec_id="ge-2",
            node_id="n-2",
            node_exec_id="ne-2",
        )
        with self._captured_logs() as records:
            with patch("openai.AsyncOpenAI") as mock_openai:
                mock_client = AsyncMock()
                mock_openai.return_value = mock_client
                mock_client.responses.create = AsyncMock(side_effect=never_answers)
                block = llm.AITextGeneratorBlock()
                input_data = llm.AITextGeneratorBlock.Input(
                    prompt="Hello",
                    model=llm.DEFAULT_LLM_MODEL,
                    credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
                )
                with pytest.raises(RuntimeError):
                    async for _ in block.run(
                        input_data,
                        credentials=llm.TEST_CREDENTIALS,
                        execution_context=ctx,
                    ):
                        pass

        alerts = self._alerts(records)
        assert len(alerts) == 1, f"expected exactly 1 alert, got {len(alerts)}"
        assert alerts[0].json_fields["user_id"] == "u-2"
        assert alerts[0].json_fields["node_exec_id"] == "ne-2"

    @pytest.mark.parametrize(
        "sdk_timeout",
        [
            pytest.param(openai.APITimeoutError, id="openai-sdk"),
            pytest.param(anthropic.APITimeoutError, id="anthropic-sdk"),
            # Unrelated to openai's class; a shortened per-attempt slice lets it
            # surface before the outer wait_for, so the seam must name it too.
            pytest.param(groq.APITimeoutError, id="groq-sdk"),
        ],
    )
    @pytest.mark.asyncio
    async def test_fast_failure_warns_instead_of_alerting(
        self, monkeypatch, sdk_timeout
    ):
        """A connect-phase failure burns no provider spend; paging on it during an
        outage would bury the cutoffs that cost money. Asserts the warning is
        actually emitted — absence alone would pass against a no-op helper, and
        the warning proves each SDK's timeout was classified at the seam."""
        monkeypatch.setattr(llm, "LLM_REQUEST_TIMEOUT_SECONDS", 3600)

        with self._captured_logs() as records:
            await self._run_block_expecting_failure(
                sdk_timeout(request=httpx.Request("POST", "http://x"))
            )

        assert not self._alerts(records)
        assert [
            r
            for r in records
            if r.levelno == logging.WARNING
            and "below the mid-inference alert threshold" in r.getMessage()
        ], "the sub-threshold branch must still say what happened"

    @pytest.mark.asyncio
    async def test_the_seam_registers_the_call_for_saturation(self):
        """Wiring guard: the saturation warning is only as good as this. Read
        from the real registry while the provider call is in flight."""
        seen: dict = {}

        async def observe(**kwargs):
            seen["runs"] = [c.graph_exec_id for c in saturation._in_flight.values()]
            seen["providers"] = [c.provider for c in saturation._in_flight.values()]
            response = MagicMock()
            response.output_text = '{"key": "value"}'
            response.output = []
            response.usage = MagicMock(input_tokens=1, output_tokens=1)
            return response

        ctx = ExecutionContext(
            user_id="u-1",
            graph_id="g-1",
            graph_exec_id="ge-1",
            node_id="n-1",
            node_exec_id="ne-1",
        )
        with patch("openai.AsyncOpenAI") as mock_openai:
            mock_client = AsyncMock()
            mock_openai.return_value = mock_client
            mock_client.responses.create = AsyncMock(side_effect=observe)
            block = llm.AIStructuredResponseGeneratorBlock()
            input_data = llm.AIStructuredResponseGeneratorBlock.Input(
                prompt="Hello",
                expected_format={"key": "value"},
                model=llm.DEFAULT_LLM_MODEL,
                credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
                force_json_output=True,
            )
            async for _ in block.run(
                input_data, credentials=llm.TEST_CREDENTIALS, execution_context=ctx
            ):
                pass

        assert seen["runs"] == ["ge-1"], "the seam did not register the in-flight call"
        assert seen["providers"] == ["openai"]
        assert not saturation._in_flight, "the call must be released on the way out"

    @pytest.mark.asyncio
    async def test_structured_block_does_not_retry_on_timeout(self, monkeypatch):
        """A timed-out llm_call must not be retried — retrying a hung request
        wastes another full timeout window per attempt."""
        monkeypatch.setattr(llm, "LLM_REQUEST_TIMEOUT_SECONDS", 0.05)

        call_count = {"n": 0}

        async def always_timeout(*args, **kwargs):
            call_count["n"] += 1
            await asyncio.sleep(60)

        with patch("openai.AsyncOpenAI") as mock_openai:
            mock_client = AsyncMock()
            mock_openai.return_value = mock_client
            mock_client.responses.create = AsyncMock(side_effect=always_timeout)

            block = llm.AIStructuredResponseGeneratorBlock()
            input_data = llm.AIStructuredResponseGeneratorBlock.Input(
                prompt="Hello",
                expected_format={"key": "value"},
                model=llm.DEFAULT_LLM_MODEL,
                credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
                retry=5,  # would be 5 attempts × timeout if retry kicked in
            )

            with pytest.raises(RuntimeError):
                async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
                    pass

        assert (
            call_count["n"] == 1
        ), f"Expected exactly 1 call (no retry on timeout), got {call_count['n']}"


class TestLLMModelMissingHandler:
    """``LLMModel._missing_`` resolves provider-prefixed slugs back to enum
    members.  Used by the dry-run simulator to send an OpenRouter slug
    (``anthropic/claude-haiku-4-5``) that OpenRouter's OpenAI-compat endpoint
    accepts, while still validating through ``OrchestratorBlock.Input.model``
    which is typed as ``LLMModel``."""

    def test_openrouter_alias_maps_to_canonical(self) -> None:
        # The OpenRouter slug for Haiku 4.5 drops the snapshot suffix that
        # Anthropic's direct API uses — pure prefix strip wouldn't find it,
        # so the alias map is required.
        assert (
            llm.LLMModel("anthropic/claude-haiku-4-5") is llm.LLMModel.CLAUDE_4_5_HAIKU
        )
        assert llm.LLMModel("anthropic/claude-opus-4-5") is llm.LLMModel.CLAUDE_4_5_OPUS
        assert (
            llm.LLMModel("anthropic/claude-sonnet-4-5")
            is llm.LLMModel.CLAUDE_4_5_SONNET
        )

    def test_prefix_strip_still_works(self) -> None:
        # 4.6/4.7 enum values already match OpenRouter's slug after prefix
        # strip — no alias-map entry needed.
        assert llm.LLMModel("anthropic/claude-opus-4-7") is llm.LLMModel.CLAUDE_4_7_OPUS
        assert llm.LLMModel("anthropic/claude-opus-4-6") is llm.LLMModel.CLAUDE_4_6_OPUS

    def test_dot_versioned_point_release_resolves(self) -> None:
        # OpenRouter serves the point releases under dot-versioned slugs
        # (``anthropic/claude-sonnet-5.5``) while the enum value hyphenates
        # them; ``_missing_``'s prefix strip alone can't bridge that, so the
        # alias map carries the dotted form.
        assert (
            llm.LLMModel("anthropic/claude-sonnet-5.5")
            is llm.LLMModel.CLAUDE_5_5_SONNET
        )

    def test_unknown_slug_raises(self) -> None:
        # Bare unknown strings still fail loudly — the alias map is an
        # additive shortcut, not a silent catch-all.
        with pytest.raises(ValueError):
            llm.LLMModel("anthropic/claude-haiku-999")

    def test_all_claude_snapshots_reachable_via_openrouter_slug(self) -> None:
        """Every Claude enum value whose canonical form carries a trailing
        ``-YYYYMMDD`` snapshot suffix must be reachable via the OpenRouter
        ``anthropic/<base>`` slug — otherwise the dry-run simulator (and any
        other caller passing the OpenRouter form) hits ``_missing_``'s
        prefix-strip path with a string the enum doesn't recognise and
        validation fails. Catches the drift class where a new snapshot-
        dated Claude member is added without updating ``_OPENROUTER_ALIASES``.
        """
        # Capture the full ``claude-...`` base so the OpenRouter slug is
        # constructed correctly: ``claude-haiku-4-5-20251001`` →
        # ``anthropic/claude-haiku-4-5`` (NOT ``anthropic/haiku-4-5``).
        snapshot_re = re.compile(r"^(claude-.+)-\d{8}$")
        for member in llm.LLMModel:
            match = snapshot_re.match(member.value)
            if match is None:
                continue
            slug = f"anthropic/{match.group(1)}"
            assert llm.LLMModel(slug) is member, (
                f"OpenRouter alias missing for {member.value} — expected slug "
                f"{slug!r} to resolve back to {member.name}"
            )


class TestClaude5ModelThreading:
    """The Claude-5 correction only works if ``llm_call`` threads the
    selected model into BOTH token paths: compaction (``compress_context``)
    and budget sizing (``estimate_token_count``). These pin the wiring —
    the estimator behavior itself is covered in ``util/prompt_test.py``."""

    @pytest.mark.asyncio
    async def test_llm_call_threads_model_into_both_token_paths(self):
        mock_response = MagicMock()
        mock_response.output_text = "ok"
        mock_response.output = []
        mock_response.usage = MagicMock(input_tokens=1, output_tokens=1)

        compress_result = MagicMock()
        compress_result.error = None
        compress_result.messages = [{"role": "user", "content": "hi"}]

        with (
            patch(
                "backend.blocks.llm.compress_context",
                new=AsyncMock(return_value=compress_result),
            ) as mock_compress,
            patch(
                "backend.blocks.llm.estimate_token_count", return_value=100
            ) as mock_estimate,
            patch("openai.AsyncOpenAI") as mock_openai,
        ):
            mock_client = AsyncMock()
            mock_openai.return_value = mock_client
            mock_client.responses.create = AsyncMock(return_value=mock_response)

            await llm.llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=llm.DEFAULT_LLM_MODEL,
                prompt=[{"role": "user", "content": "hi"}],
                max_tokens=100,
                compress_prompt_to_fit=True,
                on_abandoned=None,
            )

        expected_model = llm.DEFAULT_LLM_MODEL.value
        assert mock_compress.call_args.kwargs["model"] == expected_model
        assert mock_estimate.call_args.kwargs["model"] == expected_model

    @pytest.mark.asyncio
    async def test_available_tokens_shrink_for_claude_5(self):
        """Same context window, same prompt: the Claude-5 estimate must be
        larger than the 4.6 estimate, shrinking max_tokens headroom."""
        from backend.util.prompt import estimate_token_count

        prompt = [{"role": "user", "content": "hello world " * 500}]
        m46 = llm.LLMModel.CLAUDE_4_6_SONNET
        m5 = llm.LLMModel.CLAUDE_5_SONNET
        est_46 = estimate_token_count(prompt, model=m46.value)
        est_5 = estimate_token_count(prompt, model=m5.value)
        assert est_5 == int(est_46 * 1.5)
        assert (m5.context_window - est_5) < (m46.context_window - est_46)


class TestOllamaCredentials:
    def test_ai_credentials_only_require_keys_for_remote_models(self):
        info = (
            llm.AIStructuredResponseGeneratorBlock.Input.get_credentials_fields_info()[
                "credentials"
            ]
        )

        assert (
            "credentials"
            not in llm.AIStructuredResponseGeneratorBlock.Input.get_required_fields()
        )
        for model in llm.LLMModel:
            assert info.requires_credentials(model.value) is (
                model.metadata.provider != llm.ProviderName.OLLAMA
            )

        # A model removed from the registry must not be mistaken for a known
        # credential-free local model.
        assert info.requires_credentials("retired-model") is True
        assert llm.ProviderName.OLLAMA in info.provider
        assert llm.LLMModel.OLLAMA_LLAMA3_3.value not in info.discriminator_mapping

    @pytest.mark.asyncio
    async def test_ollama_call_does_not_require_credentials(self):
        provider_response = ProviderResponse(
            content="local response",
            prompt_tokens=2,
            completion_tokens=3,
        )

        with patch(
            "backend.util.llm.providers.call_provider",
            new=AsyncMock(return_value=provider_response),
        ) as call_provider:
            response = await llm._llm_call(
                credentials=None,
                llm_model=llm.LLMModel.OLLAMA_LLAMA3_3,
                prompt=[{"role": "user", "content": "Hello"}],
                max_tokens=100,
                compress_prompt_to_fit=False,
            )

        assert response.response == "local response"
        call_provider.assert_awaited_once()
        assert call_provider.call_args.kwargs["api_key"] == ""
        assert call_provider.call_args.kwargs["provider"] == llm.ProviderName.OLLAMA

    @pytest.mark.asyncio
    async def test_remote_model_without_credentials_fails_before_provider_call(self):
        with (
            patch(
                "backend.util.llm.providers.call_provider", new_callable=AsyncMock
            ) as call_provider,
            pytest.raises(ValueError, match=r"Credentials are required for openai/"),
        ):
            await llm._llm_call(
                credentials=None,
                llm_model=llm.DEFAULT_LLM_MODEL,
                prompt=[{"role": "user", "content": "Hello"}],
                max_tokens=100,
                compress_prompt_to_fit=False,
            )

        call_provider.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("estimate", [263_841, 300_000])
    async def test_a_prompt_over_the_input_limit_is_never_sent(self, estimate):
        """OpenAI bills a GPT-5.6 Terra prompt over 272K input tokens above
        the model's credits, so with compression off a prompt past 272K less
        the 3% margin (263,840) must not reach OpenAI."""
        from backend.util.llm.request_too_large import RequestTooLargeError

        model = llm.LLMModel("gpt-5.6-terra")
        assert model.context_window == 1_050_000
        assert model.max_input_tokens == 272_000
        with (
            patch("backend.blocks.llm.estimate_token_count", return_value=estimate),
            patch(
                "backend.util.llm.providers.call_provider", new_callable=AsyncMock
            ) as call_provider,
            pytest.raises(RequestTooLargeError) as raised,
        ):
            await llm._llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=model,
                prompt=[{"role": "user", "content": "Hello"}],
                max_tokens=100,
                compress_prompt_to_fit=False,
            )

        call_provider.assert_not_awaited()
        assert str(raised.value) == (
            "This prompt is longer than GPT-5.6 Terra takes in one call. It was "
            f"about {estimate:,} tokens; the limit is 263,840. Shorten the "
            'input, turn on the block\'s "Compress Prompt To Fit" or "Context '
            'window auto-compaction" setting, or choose a model with a higher '
            "limit."
        )

    @pytest.mark.asyncio
    async def test_a_prompt_still_over_the_input_limit_after_compression_is_never_sent(
        self,
    ):
        """With compression already on, the error must not tell the user to
        turn it on."""
        from backend.util.llm.request_too_large import PromptOverWindowError

        compressed = MagicMock()
        compressed.error = "could not reach target"
        compressed.messages = [{"role": "user", "content": "Hello"}]
        with (
            patch(
                "backend.blocks.llm.compress_context",
                new=AsyncMock(return_value=compressed),
            ) as compress,
            patch("backend.blocks.llm.estimate_token_count", return_value=300_000),
            patch(
                "backend.util.llm.providers.call_provider", new_callable=AsyncMock
            ) as call_provider,
            pytest.raises(PromptOverWindowError) as raised,
        ):
            await llm._llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=llm.LLMModel("gpt-5.6-terra"),
                prompt=[{"role": "user", "content": "Hello"}],
                max_tokens=100,
                compress_prompt_to_fit=True,
            )

        call_provider.assert_not_awaited()
        assert compress.call_args.kwargs["target_tokens"] == 263_840
        assert str(raised.value) == (
            "This prompt is longer than GPT-5.6 Terra takes in one call, even "
            "after it was shortened to fit. It was still about 300,000 tokens; "
            "the limit is 263,840. Shorten the input, or choose a model with a "
            "higher limit."
        )

    @pytest.mark.asyncio
    async def test_a_prompt_at_the_input_limit_is_sent_with_the_full_reply_budget(
        self,
    ):
        """The input limit sits far below the 1.05M window, so the reply
        budget is still sized from the window: the model's full 128K."""
        provider_response = ProviderResponse(
            content="ok", prompt_tokens=263_840, completion_tokens=1
        )
        with (
            patch("backend.blocks.llm.estimate_token_count", return_value=263_840),
            patch(
                "backend.util.llm.providers.call_provider",
                new=AsyncMock(return_value=provider_response),
            ) as call_provider,
        ):
            await llm._llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=llm.LLMModel("gpt-5.6-terra"),
                prompt=[{"role": "user", "content": "Hello"}],
                max_tokens=None,
                compress_prompt_to_fit=False,
            )

        call_provider.assert_awaited_once()
        assert call_provider.call_args.kwargs["max_tokens"] == 128_000

    @pytest.mark.asyncio
    @pytest.mark.parametrize("free, sent", [(15, False), (16, True)])
    async def test_a_prompt_must_leave_room_for_a_reply(self, free, sent):
        """A model without an input price step takes prompts up to its
        window, less the 16 reply tokens OpenAI's Responses API needs at
        least; a fuller prompt fails here instead of at the provider."""
        from backend.util.llm.request_too_large import PromptOverWindowError

        model = llm.LLMModel("gpt-4.1-2025-04-14")
        assert model.max_input_tokens is None
        provider_response = ProviderResponse(
            content="ok", prompt_tokens=1, completion_tokens=1
        )
        with (
            patch(
                "backend.blocks.llm.estimate_token_count",
                return_value=model.context_window - free,
            ),
            patch(
                "backend.util.llm.providers.call_provider",
                new=AsyncMock(return_value=provider_response),
            ) as call_provider,
            (
                pytest.raises(PromptOverWindowError)
                if not sent
                else contextlib.nullcontext()
            ),
        ):
            await llm._llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=model,
                prompt=[{"role": "user", "content": "Hello"}],
                max_tokens=None,
                compress_prompt_to_fit=False,
            )

        if sent:
            assert call_provider.call_args.kwargs["max_tokens"] == 16
        else:
            call_provider.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_tool_schemas_count_toward_the_input_limit(self):
        """An orchestrator call sends its tool schemas as input too, so
        messages just under the limit plus the tools must not reach OpenAI."""
        from backend.util.llm.request_too_large import PromptOverWindowError

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_the_web",
                    "description": "Search the web and return the top results.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        ]
        sent: list[int] = []
        with (
            patch("backend.blocks.llm.estimate_token_count", return_value=263_830),
            patch(
                "backend.util.llm.providers.call_provider", new_callable=AsyncMock
            ) as call_provider,
            pytest.raises(PromptOverWindowError),
        ):
            await llm._llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=llm.LLMModel("gpt-5.6-terra"),
                prompt=[{"role": "user", "content": "Hello"}],
                max_tokens=100,
                tools=tools,
                compress_prompt_to_fit=False,
                on_request_sent=sent.append,
            )

        call_provider.assert_not_awaited()
        assert sent == []

    @pytest.mark.asyncio
    async def test_compression_leaves_room_for_the_tool_schemas(self):
        """With compression on, as in the Orchestrator, a prompt past the
        input limit is shortened enough that it and the tool schemas fit
        together, and the call goes through."""
        from backend.util.prompt import estimate_token_count_str

        model = llm.LLMModel("gpt-5.6-terra")
        tools = [
            {
                "type": "function",
                "function": {
                    "name": f"tool_{n}",
                    "description": "word " * 500,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for n in range(4)
        ]
        tool_tokens = estimate_token_count_str(tools, model=model.value)
        assert tool_tokens > 1_000
        provider_response = ProviderResponse(
            content="ok", prompt_tokens=1, completion_tokens=1
        )
        with patch(
            "backend.util.llm.providers.call_provider",
            new=AsyncMock(return_value=provider_response),
        ) as call_provider:
            await llm._llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=model,
                prompt=[{"role": "user", "content": _prompt_of_about(300_000)}],
                max_tokens=100,
                tools=tools,
                compress_prompt_to_fit=True,
            )

        call_provider.assert_awaited_once()
        sent = call_provider.call_args.kwargs["messages"]
        sent_tokens = estimate_token_count(sent, model=model.value) + tool_tokens
        assert 263_000 <= sent_tokens <= 263_840

    @pytest.mark.asyncio
    async def test_models_without_a_price_step_compress_to_half_their_window(self):
        """Only models with an input price step compress below half their
        window; the others keep the target they had."""
        compressed = MagicMock()
        compressed.error = None
        compressed.messages = [{"role": "user", "content": "Hello"}]
        provider_response = ProviderResponse(
            content="ok", prompt_tokens=1, completion_tokens=1
        )
        model = llm.LLMModel("gpt-4.1-2025-04-14")
        with (
            patch(
                "backend.blocks.llm.compress_context",
                new=AsyncMock(return_value=compressed),
            ) as compress,
            patch(
                "backend.util.llm.providers.call_provider",
                new=AsyncMock(return_value=provider_response),
            ),
        ):
            await llm._llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=model,
                prompt=[{"role": "user", "content": "Hello"}],
                max_tokens=100,
            )

        assert compress.call_args.kwargs["target_tokens"] == model.context_window // 2

    @pytest.mark.asyncio
    async def test_tool_schemas_alone_over_the_input_limit_name_the_tools(self):
        """Compression can't shorten tool schemas, so when they alone fill
        the limit the call stops before compressing, naming the largest."""
        from backend.util.llm.request_too_large import ToolSchemasOverWindowError

        def tool(name: str, words: int) -> dict:
            return {
                "type": "function",
                "function": {
                    "name": name,
                    "description": "word " * words,
                    "parameters": {"type": "object", "properties": {}},
                },
            }

        tools = [tool("small_tool", 10), tool("huge_tool", 270_000)]
        with (
            patch(
                "backend.blocks.llm.compress_context", new_callable=AsyncMock
            ) as compress,
            patch(
                "backend.util.llm.providers.call_provider", new_callable=AsyncMock
            ) as call_provider,
            pytest.raises(ToolSchemasOverWindowError) as raised,
        ):
            await llm._llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=llm.LLMModel("gpt-5.6-terra"),
                prompt=[{"role": "user", "content": "Hello"}],
                max_tokens=100,
                tools=tools,
            )

        compress.assert_not_awaited()
        call_provider.assert_not_awaited()
        message = str(raised.value)
        assert message.startswith(
            "The tools connected to this block are longer than GPT-5.6 Terra "
            "takes in one call, before any prompt. They come to about "
        )
        assert message.endswith(
            "tokens; the limit is 263,840. The largest are huge_tool, "
            "small_tool. Connect fewer tools, or choose a model with a higher "
            "limit."
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("compress", [False, True])
    async def test_replayed_reasoning_items_count_toward_the_input_limit(
        self, compress
    ):
        """An orchestrator loop on GPT-5.x sends every reasoning item back,
        and OpenAI bills the reasoning in each encrypted blob as input. A
        loop whose blobs carry about 265K tokens must not reach OpenAI,
        even though its text alone is a few hundred tokens. Compaction
        can't shrink reasoning items, so it doesn't save the call."""
        from backend.util.llm.request_too_large import PromptOverWindowError

        sent: list[int] = []
        with (
            patch(
                "backend.util.llm.providers.call_provider", new_callable=AsyncMock
            ) as call_provider,
            pytest.raises(PromptOverWindowError),
        ):
            await llm._llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=llm.LLMModel("gpt-5.6-terra"),
                prompt=_reasoning_loop(turns=10, blob_chars=106_000),
                max_tokens=100,
                compress_prompt_to_fit=compress,
                on_request_sent=sent.append,
            )

        call_provider.assert_not_awaited()
        assert sent == []

    @pytest.mark.asyncio
    async def test_compaction_keeps_reasoning_items_and_fits_the_loop(self):
        """With compaction on (the orchestrator's default), a loop whose tool
        outputs push it past the input limit is cut down by truncating those
        outputs. Every reasoning item is still sent, since OpenAI refuses a
        function_call without the reasoning item that produced it."""
        provider_response = ProviderResponse(
            content="ok", prompt_tokens=100_000, completion_tokens=1
        )
        prompt = _reasoning_loop(turns=10, blob_chars=40_000, output_words=30_000)
        with patch(
            "backend.util.llm.providers.call_provider",
            new=AsyncMock(return_value=provider_response),
        ) as call_provider:
            await llm._llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=llm.LLMModel("gpt-5.6-terra"),
                prompt=prompt,
                max_tokens=100,
                compress_prompt_to_fit=True,
            )

        call_provider.assert_awaited_once()
        sent_prompt = call_provider.call_args.kwargs["messages"]
        assert [m for m in sent_prompt if m.get("type") == "reasoning"] == [
            m for m in prompt if m.get("type") == "reasoning"
        ]
        total = estimate_token_count(sent_prompt, model="gpt-5.6-terra")
        assert 150_000 < total <= 263_840

    @pytest.mark.asyncio
    async def test_compaction_fits_a_loop_whose_reasoning_fills_half_the_limit(
        self,
    ):
        """Reasoning items fall outside compaction's target, so a loop with
        about 140K tokens of reasoning and 128K of tool output is under that
        target but over the 263,840 limit. Compaction must keep truncating
        tool outputs until the whole prompt fits, not leave it for the guard
        to stop."""
        provider_response = ProviderResponse(
            content="ok", prompt_tokens=200_000, completion_tokens=1
        )
        prompt = _reasoning_loop(turns=10, blob_chars=56_000, output_words=12_800)
        assert estimate_token_count(prompt, model="gpt-5.6-terra") > 263_840
        with patch(
            "backend.util.llm.providers.call_provider",
            new=AsyncMock(return_value=provider_response),
        ) as call_provider:
            await llm._llm_call(
                credentials=llm.TEST_CREDENTIALS,
                llm_model=llm.LLMModel("gpt-5.6-terra"),
                prompt=prompt,
                max_tokens=100,
                compress_prompt_to_fit=True,
            )

        call_provider.assert_awaited_once()
        sent_prompt = call_provider.call_args.kwargs["messages"]
        assert [m for m in sent_prompt if m.get("type") == "reasoning"] == [
            m for m in prompt if m.get("type") == "reasoning"
        ]
        assert estimate_token_count(sent_prompt, model="gpt-5.6-terra") <= 263_840

    @pytest.mark.asyncio
    async def test_text_block_runs_ollama_without_credentials_kwarg(self):
        block = llm.AITextGeneratorBlock()
        input_data = block.Input(
            prompt="Hello",
            model=llm.LLMModel.OLLAMA_LLAMA3_3,
        )

        with patch.object(
            block,
            "llm_call",
            new_callable=AsyncMock,
            return_value="local response",
        ) as mock_llm_call:
            execution_context = ExecutionContext()
            outputs = [
                item
                async for item in block.execute(
                    input_data.model_dump(), execution_context=execution_context
                )
            ]

        assert ("response", "local response") in outputs
        mock_llm_call.assert_awaited_once()
        assert mock_llm_call.await_args is not None
        structured_input, credentials, execution_context = mock_llm_call.await_args.args
        assert credentials is None
        assert isinstance(execution_context, ExecutionContext)
        assert structured_input.credentials is None
        assert structured_input.model == llm.LLMModel.OLLAMA_LLAMA3_3


def _reasoning_loop(
    *, turns: int, blob_chars: int, output_words: int = 5
) -> list[dict]:
    """An orchestrator prompt on the Responses API: each turn replays a
    reasoning item with its encrypted blob, a function_call and its output."""
    prompt: list[dict] = [
        {"role": "system", "content": "You are a research assistant."},
        {"role": "user", "content": "Find recent papers on solar storage."},
    ]
    for turn in range(turns):
        prompt += [
            {
                "type": "reasoning",
                "id": f"rs_{turn}",
                "summary": [],
                "encrypted_content": "gAAAAAB" + "x" * blob_chars,
            },
            {
                "type": "function_call",
                "id": f"fc_{turn}",
                "call_id": f"call_{turn}",
                "name": "search_the_web",
                "arguments": '{"query": "solar storage"}',
            },
            {
                "type": "function_call_output",
                "call_id": f"call_{turn}",
                "output": "result " * output_words,
            },
        ]
    return prompt


def _prompt_of_about(tokens: int) -> str:
    # " word" is one token in OpenAI's tokenizers.
    return "word" + " word" * (tokens - 1)


class TestDefaultModelLongPrompts:
    """The text block on the default model, end to end down to the provider
    call, with compression on as the block's default."""

    @staticmethod
    async def _run(prompt: str) -> AsyncMock:
        block = llm.AITextGeneratorBlock()
        input_data = llm.AITextGeneratorBlock.Input(
            prompt=prompt,
            model=llm.DEFAULT_LLM_MODEL,
            credentials=llm.TEST_CREDENTIALS_INPUT,  # type: ignore
        )
        provider_response = ProviderResponse(
            content="ok", prompt_tokens=1, completion_tokens=1
        )
        call_provider = AsyncMock(return_value=provider_response)
        with patch("backend.util.llm.providers.call_provider", new=call_provider):
            outputs = [
                item
                async for item in block.run(
                    input_data, credentials=llm.TEST_CREDENTIALS
                )
            ]
        assert ("response", "ok") in outputs
        return call_provider

    @pytest.mark.asyncio
    async def test_a_200k_prompt_is_sent_whole(self):
        """Compression must not cut a prompt that bills at the normal rate
        (dev compressed the default model to half its 1.05M window)."""
        assert llm.DEFAULT_LLM_MODEL.max_input_tokens == 272_000
        prompt = _prompt_of_about(200_000)

        call_provider = await self._run(prompt)

        call_provider.assert_awaited_once()
        sent = call_provider.call_args.kwargs["messages"]
        assert any(m.get("content") == prompt for m in sent)
        assert call_provider.call_args.kwargs["max_tokens"] == 128_000

    @pytest.mark.asyncio
    @pytest.mark.parametrize("length", [300_000, 500_000])
    async def test_a_longer_prompt_is_shortened_to_the_input_limit(self, length):
        """A prompt past OpenAI's 272K price step is shortened to the input
        limit before it is sent: never sent whole, and not cut far below
        what fits (dev sent prompts up to 525K whole)."""
        model = llm.DEFAULT_LLM_MODEL
        call_provider = await self._run(_prompt_of_about(length))

        call_provider.assert_awaited_once()
        sent = call_provider.call_args.kwargs["messages"]
        assert 263_000 <= estimate_token_count(sent, model=model.value) <= 263_840


@pytest.mark.parametrize(
    "block_name",
    ["StagehandObserveBlock", "StagehandActBlock", "StagehandExtractBlock"],
)
def test_stagehand_keeps_remote_model_credentials_required(block_name):
    from backend.blocks.stagehand import blocks

    schema = getattr(blocks, block_name).Input
    assert "model_credentials" in schema.get_required_fields()
    assert (
        schema.get_field_schema("model_credentials")[
            "credential_free_discriminator_values"
        ]
        == []
    )


@pytest.mark.parametrize(
    "values, expected",
    [
        ({"name ": "Ada"}, {"name": "Ada"}),
        ({" name\t": "Ada", "topic": "maths"}, {"name": "Ada", "topic": "maths"}),
        ({"name ": "padded", "name": "clean"}, {"name": "clean"}),
        ({"name": "clean", " name": "padded"}, {"name": "clean"}),
        ({" name": "first", "name ": "second"}, {"name": "first"}),
        ({"\ufeffname\u00a0": "Ada"}, {"name": "Ada"}),
        ({"\ufeff name \ufeff": "Ada"}, {"name": "Ada"}),
        ({" first  name ": "Ada"}, {"first  name": "Ada"}),
        ({"   ": "blank", "name": "Ada"}, {"name": "Ada"}),
        ({}, {}),
    ],
)
def test_strip_prompt_value_keys(values, expected):
    assert llm.strip_prompt_value_keys(values) == expected


def test_a_prompt_value_key_with_a_long_inner_run_of_spaces_strips_cheaply():
    gap = " " * 70_000
    started = time.thread_time()
    stripped = llm.strip_prompt_value_keys({f"a{gap}b": "Ada"})
    assert time.thread_time() - started < 1.0
    assert stripped == {f"a{gap}b": "Ada"}


@pytest.mark.asyncio
async def test_a_prompt_value_key_with_whitespace_fills_its_variable():
    block = llm.AIStructuredResponseGeneratorBlock()
    sent: dict[str, Any] = {}

    async def fake_llm_call(*, prompt, **_):
        sent["prompt"] = prompt
        return llm.LLMResponse(
            raw_response="",
            prompt=[],
            response="Hello",
            tool_calls=None,
            prompt_tokens=1,
            completion_tokens=1,
            reasoning=None,
        )

    input_data = llm.AIStructuredResponseGeneratorBlock.Input(
        prompt="Greet {{name}}",
        sys_prompt="You talk to {{name}}.",
        prompt_values={"name ": "Ada"},
        expected_format={},
        model=llm.DEFAULT_LLM_MODEL,
        credentials=_TEST_AI_CREDENTIALS,
    )

    with patch.object(block, "llm_call", new=AsyncMock(side_effect=fake_llm_call)):
        async for _ in block.run(input_data, credentials=llm.TEST_CREDENTIALS):
            pass

    contents = [message["content"] for message in sent["prompt"]]
    assert any("You talk to Ada." in content for content in contents)
    assert any("Greet Ada" in content for content in contents)
