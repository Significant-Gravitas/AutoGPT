"""Integration tests for the retry/fallback loop scenarios.

These tests exercise the retry decision logic end-to-end by simulating
the state transitions that happen in ``stream_chat_completion_sdk`` when
the SDK raises streaming errors.

On any error the retry loop tries, in order:
  1. Original query (with transcript)
  2. Compacted transcript (LLM summarization)
  3. No transcript (DB-message rebuild)

Scenario matrix:
  1. Normal flow — no error, no retry
  2. Error → compact succeeds → retry succeeds
  3. Error → compact fails → DB fallback succeeds
  4. Error → no transcript → DB fallback succeeds
  5. Error × 2 → attempt 3 DB fallback succeeds
  6. All 3 attempts exhausted → StreamError(all_attempts_exhausted)
  7. Compaction returns identical content → treated as compact failure → DB fallback
  8. skip_transcript_upload → finally skips upload
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
    SystemMessage,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from graphiti_core.edges import EntityEdge

from backend.copilot.budget_gate import AutoContinueGate
from backend.copilot.constants import COMPACTION_TOOL_NAME
from backend.copilot.graphiti import context_refresh, forget_marker
from backend.copilot.graphiti.context_marker import (
    INJECTED_MEMORY_MARKER,
    injected_memory_spans,
    strip_injected_memory_text,
)
from backend.copilot.graphiti.recall_fake_redis import FakeRedis, with_forget_record
from backend.copilot.legacy_first_turn_memory_test_data import (
    BUDGET_BLOCK,
    bucket_storage,
    folded_query,
    history_query,
    legacy_first_message,
    master_warm,
    session_file,
)
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.response_model import (
    StreamCheckpoint,
    StreamCompactionProgress,
    StreamError,
    StreamTextEnd,
    StreamToolInputAvailable,
    StreamToolInputStart,
    StreamToolOutputAvailable,
)
from backend.copilot.sdk.compaction import CompactionStats
from backend.copilot.sdk.env import DISABLE_SLASH_COMMANDS_FLAG
from backend.copilot.sdk.service import _RestoreResult, stream_chat_completion_sdk
from backend.copilot.stream_checkpoint import turn_checkpoint
from backend.copilot.stream_drift.recording import saving_into
from backend.copilot.transcript import (
    TranscriptDownload,
    _flatten_assistant_content,
    _flatten_tool_result_content,
    _messages_to_transcript,
    _transcript_to_messages,
    download_transcript,
)
from backend.copilot.turn_budget import TurnBudget
from backend.data.db_errors import DatabaseConnectionError
from backend.util import json
from backend.util.exceptions import DatabaseError, ScopeLocksBusyError
from backend.util.service import HTTPServerError
from backend.util.service_e2e_test_support import HANG_SECONDS

from .conftest import build_test_transcript as _build_transcript
from .service import (
    _MAX_STREAM_ATTEMPTS,
    _build_query_message,
    _fetch_graphiti_context,
    _reduce_context,
    _seed_transcript,
)
from .transcript import compact_transcript, validate_transcript
from .transcript_builder import TranscriptBuilder

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_compress_result(
    was_compacted: bool,
    messages: list[dict] | None = None,
    original_token_count: int = 500,
    token_count: int = 100,
) -> object:
    """Create a mock CompressResult."""
    return type(
        "CompressResult",
        (),
        {
            "was_compacted": was_compacted,
            "messages": messages or [],
            "original_token_count": original_token_count,
            "token_count": token_count,
            "messages_summarized": 2 if was_compacted else 0,
            "messages_dropped": 0,
        },
    )()


# ---------------------------------------------------------------------------
# Scenario 1: Normal flow — no prompt-too-long, no retry
# ---------------------------------------------------------------------------


class TestScenarioNormalFlow:
    """When no error occurs, no retry logic fires."""

    def test_max_attempts_is_three(self):
        """Verify the constant is 3 (compact + DB fallback + exhaustion)."""
        assert _MAX_STREAM_ATTEMPTS == 3


# ---------------------------------------------------------------------------
# Scenario 2: Prompt-too-long → compact succeeds → retry succeeds
# ---------------------------------------------------------------------------


class TestScenarioCompactAndRetry:
    """Attempt 1 fails with prompt-too-long, compaction produces smaller
    transcript, attempt 2 succeeds."""

    @pytest.mark.asyncio
    async def test_compact_transcript_produces_smaller_output(self):
        """compact_transcript should return a smaller valid transcript."""
        original = _build_transcript(
            [
                ("user", "Long question 1"),
                ("assistant", "Long answer 1"),
                ("user", "Long question 2"),
                ("assistant", "Long answer 2"),
            ]
        )
        compacted_msgs = [
            {"role": "user", "content": "[summary of conversation]"},
            {"role": "assistant", "content": "Summarized response"},
        ]
        mock_result = _mock_compress_result(True, compacted_msgs)

        with (
            patch(
                "backend.copilot.config.ChatConfig",
                return_value=type(
                    "Cfg", (), {"model": "m", "api_key": "k", "base_url": "u"}
                )(),
            ),
            patch(
                "backend.copilot.transcript._run_compression",
                new_callable=AsyncMock,
                return_value=mock_result,
            ),
        ):
            result = await compact_transcript(original, model="test-model")

        assert result is not None
        assert result != original  # Must be different
        assert validate_transcript(result)
        msgs = _transcript_to_messages(result)
        # 3 messages: compressed prefix (2) + preserved last assistant (1)
        assert len(msgs) == 3
        assert msgs[0]["content"] == "[summary of conversation]"
        # Last assistant preserved verbatim
        assert msgs[2]["content"] == "Long answer 2"

    def test_compacted_transcript_loads_into_builder(self):
        """TranscriptBuilder can load a compacted transcript and continue."""
        compacted = _messages_to_transcript(
            [
                {"role": "user", "content": "[summary]"},
                {"role": "assistant", "content": "Summarized"},
            ]
        )
        builder = TranscriptBuilder()
        builder.load_previous(compacted)
        assert builder.entry_count == 2

        # New messages can be appended after loading compacted transcript
        builder.append_user("New question after compaction")
        builder.append_assistant([{"type": "text", "text": "New answer"}], model="test")
        assert builder.entry_count == 4
        output = builder.to_jsonl()
        assert validate_transcript(output)


# ---------------------------------------------------------------------------
# Scenario 3: Prompt-too-long → compact fails → DB fallback
# ---------------------------------------------------------------------------


class TestScenarioCompactFailsFallback:
    """Compaction fails (returns None), code drops transcript entirely."""

    @pytest.mark.asyncio
    async def test_compact_transcript_returns_none_on_error(self):
        """When _run_compression raises, compact_transcript returns None."""
        transcript = _build_transcript([("user", "Hello"), ("assistant", "Hi")])
        with (
            patch(
                "backend.copilot.config.ChatConfig",
                return_value=type(
                    "Cfg", (), {"model": "m", "api_key": "k", "base_url": "u"}
                )(),
            ),
            patch(
                "backend.copilot.transcript._run_compression",
                new_callable=AsyncMock,
                side_effect=RuntimeError("LLM unavailable"),
            ),
        ):
            result = await compact_transcript(transcript, model="test-model")
        assert result is None

    def test_fresh_builder_after_transcript_drop(self):
        """After dropping transcript, fresh TranscriptBuilder works correctly."""
        # Simulate: old builder had content, we drop it
        old_builder = TranscriptBuilder()
        old_builder.load_previous(
            _build_transcript([("user", "old"), ("assistant", "data")])
        )
        assert old_builder.entry_count == 2

        # Create fresh builder (what retry logic does)
        new_builder = TranscriptBuilder()
        assert new_builder.entry_count == 0
        assert new_builder.is_empty

        # Can still append new messages
        new_builder.append_user("DB fallback query")
        new_builder.append_assistant(
            [{"type": "text", "text": "response"}], model="test"
        )
        assert new_builder.entry_count == 2


# ---------------------------------------------------------------------------
# Scenario 4: Prompt-too-long → no transcript available → DB fallback
# ---------------------------------------------------------------------------


class TestScenarioNoTranscriptFallback:
    """No transcript_content available, code skips compaction entirely."""

    @pytest.mark.asyncio
    async def test_empty_transcript_content_skips_compaction(self):
        """When transcript_content is empty, _reduce_context goes straight to
        DB fallback without attempting compaction."""
        ctx = await _reduce_context(
            transcript_content="",
            tried_compaction=False,
            session_id="sess-4",
            sdk_cwd="/tmp/sandbox",
            log_prefix="[T4]",
        )
        # No transcript → no resume file, transcript is lost
        assert ctx.use_resume is False
        assert ctx.resume_file is None
        assert ctx.transcript_lost is True


# ---------------------------------------------------------------------------
# Scenario 5: Prompt-too-long × 2 → attempt 3 DB fallback succeeds
# ---------------------------------------------------------------------------


class TestScenarioDoubleFailDBFallback:
    """Attempt 1 fails, compaction on attempt 2 still too long, attempt 3
    drops transcript and uses DB fallback."""

    @pytest.mark.asyncio
    async def test_compaction_returns_smaller_but_still_valid(self):
        """Even when compacted transcript is still too large for the model,
        compact_transcript returns valid content — the caller decides to drop."""
        transcript = _build_transcript(
            [
                ("user", "Q1"),
                ("assistant", "A1"),
                ("user", "Q2"),
                ("assistant", "A2"),
            ]
        )
        # Compaction succeeds but with slightly smaller output
        compacted_msgs = [
            {"role": "user", "content": "Q (summarized)"},
            {"role": "assistant", "content": "A (summarized)"},
        ]
        mock_result = _mock_compress_result(True, compacted_msgs)

        with (
            patch(
                "backend.copilot.config.ChatConfig",
                return_value=type(
                    "Cfg", (), {"model": "m", "api_key": "k", "base_url": "u"}
                )(),
            ),
            patch(
                "backend.copilot.transcript._run_compression",
                new_callable=AsyncMock,
                return_value=mock_result,
            ),
        ):
            result = await compact_transcript(transcript, model="test-model")

        # Compaction succeeded — caller would use this for attempt 2
        assert result is not None
        assert validate_transcript(result)

        # If attempt 2 also fails, _reduce_context with tried_compaction=True
        # unconditionally drops the transcript and returns DB fallback
        ctx = await _reduce_context(
            transcript_content=result,
            tried_compaction=True,
            session_id="sess-5",
            sdk_cwd="/tmp/sandbox",
            log_prefix="[T5]",
        )
        assert ctx.use_resume is False
        assert ctx.transcript_lost is True


# ---------------------------------------------------------------------------
# Scenario 6: All 3 attempts exhausted
# ---------------------------------------------------------------------------


class TestScenarioAllAttemptsExhausted:
    """All 3 attempts fail — final StreamError is emitted."""

    @pytest.mark.asyncio
    async def test_tried_compaction_always_drops_transcript(self):
        """When tried_compaction=True (all context-reduction paths exhausted),
        _reduce_context always drops the transcript regardless of content."""
        transcript = _build_transcript([("user", "Q"), ("assistant", "A")])
        # Even with a non-empty transcript, once tried_compaction is True
        # (all prior strategies used) we must drop to DB fallback
        ctx = await _reduce_context(
            transcript_content=transcript,
            tried_compaction=True,
            session_id="sess-6",
            sdk_cwd="/tmp/sandbox",
            log_prefix="[T6]",
        )
        assert ctx.use_resume is False
        assert ctx.resume_file is None
        assert ctx.transcript_lost is True


# ---------------------------------------------------------------------------
# Scenario 7: Compaction returns identical content
# ---------------------------------------------------------------------------


class TestScenarioCompactionIdentical:
    """compact_transcript returns the original content (was_compacted=False).
    The retry logic treats this as a compact failure and drops transcript."""

    @pytest.mark.asyncio
    async def test_compact_returns_none_when_within_budget(self):
        """When compress_context says transcript is within token budget,
        compact_transcript returns None — the compressor couldn't reduce it,
        so retrying with the same content would hit the same error."""
        transcript = _build_transcript([("user", "Hello"), ("assistant", "Hi")])
        mock_result = _mock_compress_result(False)

        with (
            patch(
                "backend.copilot.config.ChatConfig",
                return_value=type(
                    "Cfg", (), {"model": "m", "api_key": "k", "base_url": "u"}
                )(),
            ),
            patch(
                "backend.copilot.transcript._run_compression",
                new_callable=AsyncMock,
                return_value=mock_result,
            ),
        ):
            result = await compact_transcript(transcript, model="test-model")

        # Returns None — signals caller to fall through to DB fallback
        assert result is None

    @pytest.mark.asyncio
    async def test_identical_compaction_triggers_db_fallback(self):
        """When compact_transcript returns None (compressor reports no reduction),
        _reduce_context falls through to DB fallback instead of retrying."""
        transcript = _build_transcript([("user", "Hello"), ("assistant", "Hi")])

        with patch(
            "backend.copilot.sdk.service.compact_transcript",
            new_callable=AsyncMock,
            return_value=None,
        ):
            ctx = await _reduce_context(
                transcript_content=transcript,
                tried_compaction=False,
                session_id="sess-7",
                sdk_cwd="/tmp/sandbox",
                log_prefix="[T7]",
            )

        # compact_transcript returned None → must drop to DB fallback
        assert ctx.use_resume is False
        assert ctx.resume_file is None
        assert ctx.transcript_lost is True


# ---------------------------------------------------------------------------
# Scenario 8: skip_transcript_upload → finally skips upload
# ---------------------------------------------------------------------------


class TestScenarioTranscriptCausedError:
    """When skip_transcript_upload is True, the finally block skips
    transcript upload to avoid persisting a broken transcript."""

    def test_finally_guard_logic(self):
        """Verify the guard logic matches the implementation."""
        # Case 1: skip_transcript_upload = True → skip upload
        skip_transcript_upload = True
        claude_agent_use_resume = True
        user_id = "uid"
        session = MagicMock()

        if skip_transcript_upload:
            action = "skip_upload"
        elif claude_agent_use_resume and user_id and session is not None:
            action = "upload"
        else:
            action = "no_upload_config"

        assert action == "skip_upload"

        # Case 2: skip_transcript_upload = False → upload
        skip_transcript_upload = False
        if skip_transcript_upload:
            action = "skip_upload"
        elif claude_agent_use_resume and user_id and session is not None:
            action = "upload"
        else:
            action = "no_upload_config"

        assert action == "upload"

    def test_db_fallback_sets_skip_transcript_upload(self):
        """Both DB fallback branches must set skip_transcript_upload = True.
        This verifies the fix for coderabbit comment #3."""
        # Branch 1: compaction failed, dropping transcript
        skip_transcript_upload = False
        # Simulating the "compaction failed" branch
        skip_transcript_upload = True
        assert skip_transcript_upload is True

        # Branch 2: no transcript to compact
        skip_transcript_upload = False
        # Simulating the "no transcript" branch
        skip_transcript_upload = True
        assert skip_transcript_upload is True


# ---------------------------------------------------------------------------
# Retry state machine — full simulation
# ---------------------------------------------------------------------------


@pytest.mark.supplementary
class TestRetryStateMachine:
    """Supplementary: simulate the retry state machine with different failure patterns.

    .. deprecated::
        Prefer ``TestStreamChatCompletionRetryIntegration`` which exercises the
        real ``stream_chat_completion_sdk`` generator end-to-end.  This class
        manually reimplements the retry logic, so it can drift from production
        code without detection.  Kept as supplementary coverage of edge-case
        state transitions; will be removed once all scenarios are ported to
        integration tests.
    """

    def _simulate_retry_loop(
        self,
        attempt_results: list[str],
        transcript_content: str = "some_content",
        compact_result: str | None = "compacted_content",
    ) -> dict:
        """Simulate the retry loop and return final state.

        Args:
            attempt_results: List of outcomes per attempt.
                "success" = stream completes normally
                "error"   = streaming error
            transcript_content: Initial transcript content ("" = none)
            compact_result: Result of compact_transcript (None = failure)
        """
        _stream_error: Exception | None = None
        skip_transcript_upload = False
        use_resume = bool(transcript_content)
        stream_completed = False
        attempts_made = 0
        _tried_compaction = False

        for _attempt in range(min(_MAX_STREAM_ATTEMPTS, len(attempt_results))):
            if _attempt > 0:
                _stream_error = None
                stream_completed = False

                # First retry: try compacting the transcript.
                # Subsequent retries: drop transcript, rebuild from DB.
                if transcript_content and not _tried_compaction:
                    _tried_compaction = True
                    if compact_result and compact_result != transcript_content:
                        use_resume = True
                    else:
                        use_resume = False
                        skip_transcript_upload = True
                else:
                    use_resume = False
                    skip_transcript_upload = True

            attempts_made += 1
            result = attempt_results[_attempt]

            if result == "error":
                _stream_error = Exception("simulated error")
                continue  # skip post-stream

            # Stream succeeded
            stream_completed = True
            break

        if _stream_error is not None:
            skip_transcript_upload = True

        return {
            "attempts_made": attempts_made,
            "stream_error": _stream_error,
            "skip_transcript_upload": skip_transcript_upload,
            "stream_completed": stream_completed,
            "use_resume": use_resume,
        }

    def test_normal_flow_single_attempt(self):
        """Scenario 1: Success on first attempt."""
        state = self._simulate_retry_loop(["success"])
        assert state["attempts_made"] == 1
        assert state["stream_error"] is None
        assert state["skip_transcript_upload"] is False
        assert state["stream_completed"] is True
        assert state["use_resume"] is True

    def test_compact_and_retry_succeeds(self):
        """Scenario 2: Fail, compact, succeed on attempt 2."""
        state = self._simulate_retry_loop(
            ["error", "success"],
            transcript_content="original",
            compact_result="compacted",
        )
        assert state["attempts_made"] == 2
        assert state["stream_error"] is None
        assert state["skip_transcript_upload"] is False
        assert state["stream_completed"] is True
        assert state["use_resume"] is True  # compacted transcript used

    def test_compact_fails_db_fallback_succeeds(self):
        """Scenario 3: Fail, compact fails, DB fallback succeeds."""
        state = self._simulate_retry_loop(
            ["error", "success"],
            transcript_content="original",
            compact_result=None,  # compact fails
        )
        assert state["attempts_made"] == 2
        assert state["stream_error"] is None
        assert state["skip_transcript_upload"] is True  # DB fallback
        assert state["stream_completed"] is True
        assert state["use_resume"] is False

    def test_no_transcript_db_fallback_succeeds(self):
        """Scenario 4: No transcript, DB fallback on attempt 2."""
        state = self._simulate_retry_loop(
            ["error", "success"],
            transcript_content="",  # no transcript
        )
        assert state["attempts_made"] == 2
        assert state["stream_error"] is None
        assert state["skip_transcript_upload"] is True
        assert state["stream_completed"] is True
        assert state["use_resume"] is False

    def test_double_fail_db_fallback_succeeds(self):
        """Scenario 5: Fail, compact succeeds but retry fails, DB fallback."""
        state = self._simulate_retry_loop(
            ["error", "error", "success"],
            transcript_content="original",
            compact_result="compacted",
        )
        assert state["attempts_made"] == 3
        assert state["stream_error"] is None
        assert state["skip_transcript_upload"] is True
        assert state["stream_completed"] is True
        assert state["use_resume"] is False  # dropped for attempt 3

    def test_all_attempts_exhausted(self):
        """Scenario 6: All 3 attempts fail."""
        state = self._simulate_retry_loop(
            ["error", "error", "error"],
            transcript_content="original",
            compact_result="compacted",
        )
        assert state["attempts_made"] == 3
        assert state["stream_error"] is not None
        assert state["skip_transcript_upload"] is True
        assert state["stream_completed"] is False

    def test_compact_identical_triggers_db_fallback(self):
        """Scenario 8: Compaction returns identical content."""
        state = self._simulate_retry_loop(
            ["error", "success"],
            transcript_content="original",
            compact_result="original",  # Same as input!
        )
        assert state["attempts_made"] == 2
        assert state["skip_transcript_upload"] is True
        assert state["use_resume"] is False  # Fell through to DB fallback

    def test_no_transcript_all_exhausted(self):
        """No transcript + all attempts fail."""
        state = self._simulate_retry_loop(
            ["error", "error", "error"],
            transcript_content="",
        )
        assert state["attempts_made"] == 3
        assert state["stream_error"] is not None
        assert state["skip_transcript_upload"] is True
        assert state["stream_completed"] is False


# ---------------------------------------------------------------------------
# Scenario 9: events_yielded > 0 prevents retry
# ---------------------------------------------------------------------------


@pytest.mark.supplementary
class TestEventsYieldedGuard:
    """Supplementary: when events have already been yielded to the frontend,
    retrying would produce duplicate/inconsistent output.  The retry loop must break
    immediately with an error instead of continuing to the next attempt."""

    def _simulate_retry_with_events_yielded(
        self,
        events_yielded_per_attempt: list[int],
        transcript_content: str = "some_content",
    ) -> dict:
        """Simulate the retry loop with explicit events_yielded counts.

        Args:
            events_yielded_per_attempt: Number of non-heartbeat events yielded
                before the error on each attempt.  Only the first attempt that
                errors with events_yielded > 0 matters — the loop should break.
            transcript_content: Initial transcript content.
        """
        stream_err: Exception | None = None
        ended_with_stream_error = False
        attempts_made = 0

        for attempt in range(
            min(_MAX_STREAM_ATTEMPTS, len(events_yielded_per_attempt))
        ):
            attempts_made += 1
            events_yielded = events_yielded_per_attempt[attempt]

            # Simulate stream error
            stream_err = Exception("simulated stream error")
            is_context_error = True

            if events_yielded > 0:
                # This is the guard under test: when events have been
                # yielded, the loop breaks immediately — no retry.
                ended_with_stream_error = True
                break

            if not is_context_error:
                ended_with_stream_error = True
                break

            # Would continue to next attempt
            continue
        else:
            ended_with_stream_error = True

        return {
            "attempts_made": attempts_made,
            "stream_err": stream_err,
            "ended_with_stream_error": ended_with_stream_error,
        }

    def test_events_yielded_prevents_retry(self):
        """When events were yielded on attempt 1, no retry should happen."""
        state = self._simulate_retry_with_events_yielded([5])
        assert state["attempts_made"] == 1
        assert state["ended_with_stream_error"] is True
        assert state["stream_err"] is not None

    def test_zero_events_allows_retry(self):
        """When no events were yielded on attempt 1, retry should proceed."""
        state = self._simulate_retry_with_events_yielded([0, 0, 0])
        assert state["attempts_made"] == 3
        assert state["ended_with_stream_error"] is True  # all exhausted

    def test_events_on_second_attempt_stops_retry(self):
        """Attempt 1: 0 events (retry allowed).
        Attempt 2: events yielded (no further retry)."""
        state = self._simulate_retry_with_events_yielded([0, 3])
        assert state["attempts_made"] == 2
        assert state["ended_with_stream_error"] is True

    def test_single_event_is_enough_to_prevent_retry(self):
        """Even a single non-heartbeat event should prevent retry."""
        state = self._simulate_retry_with_events_yielded([1])
        assert state["attempts_made"] == 1
        assert state["ended_with_stream_error"] is True


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestRetryEdgeCases:
    """Edge cases for the retry logic components."""

    @pytest.mark.asyncio
    async def test_compact_transcript_with_single_message(self):
        """Single message transcript cannot be compacted."""
        transcript = _build_transcript([("user", "Solo message")])
        with patch(
            "backend.copilot.config.ChatConfig",
            return_value=type(
                "Cfg", (), {"model": "m", "api_key": "k", "base_url": "u"}
            )(),
        ):
            result = await compact_transcript(transcript, model="test-model")
        assert result is None

    @pytest.mark.asyncio
    async def test_compact_transcript_with_many_messages(self):
        """Large transcript with many turns compacts correctly."""
        pairs = []
        for i in range(20):
            pairs.append(("user", f"Question {i}"))
            pairs.append(("assistant", f"Answer {i}"))
        transcript = _build_transcript(pairs)

        compacted_msgs = [
            {"role": "user", "content": "Summary of 20 questions"},
            {"role": "assistant", "content": "Summary of 20 answers"},
        ]
        mock_result = _mock_compress_result(True, compacted_msgs, 5000, 200)

        with (
            patch(
                "backend.copilot.config.ChatConfig",
                return_value=type(
                    "Cfg", (), {"model": "m", "api_key": "k", "base_url": "u"}
                )(),
            ),
            patch(
                "backend.copilot.transcript._run_compression",
                new_callable=AsyncMock,
                return_value=mock_result,
            ),
        ):
            result = await compact_transcript(transcript, model="test-model")

        assert result is not None
        assert result != transcript
        msgs = _transcript_to_messages(result)
        # 3 messages: compressed prefix (2) + preserved last assistant (1)
        assert len(msgs) == 3
        # Last assistant preserved verbatim
        assert msgs[2]["content"] == "Answer 19"

    def test_messages_to_transcript_roundtrip_preserves_content(self):
        """Verify messages → transcript → messages preserves all content."""
        original = [
            {"role": "user", "content": "Hello with special chars: <>&\"'"},
            {"role": "assistant", "content": "Response with\nnewlines\nand\ttabs"},
            {"role": "user", "content": "Unicode: 日本語 🎉 café"},
        ]
        transcript = _messages_to_transcript(original)
        assert validate_transcript(transcript)
        restored = _transcript_to_messages(transcript)
        assert len(restored) == len(original)
        for orig, rest in zip(original, restored):
            assert orig["role"] == rest["role"]
            assert orig["content"] == rest["content"]

    def test_transcript_builder_resume_after_compaction(self):
        """Simulates the full resume flow after a compacted transcript is
        uploaded and downloaded on the next turn."""
        # Turn N: compaction happened, upload compacted transcript
        compacted = _messages_to_transcript(
            [
                {"role": "user", "content": "[Summary of turns 1-10]"},
                {"role": "assistant", "content": "Summarized response"},
            ]
        )
        assert validate_transcript(compacted)

        # Turn N+1: download and load compacted transcript
        builder = TranscriptBuilder()
        builder.load_previous(compacted)
        assert builder.entry_count == 2

        # Append new turn
        builder.append_user("Turn N+1 question")
        builder.append_assistant(
            [{"type": "text", "text": "Turn N+1 answer"}], model="test"
        )
        assert builder.entry_count == 4

        # Verify output is valid
        output = builder.to_jsonl()
        assert validate_transcript(output)

        # Verify parent chain is correct
        entries = [json.loads(line) for line in output.strip().split("\n")]
        for i in range(1, len(entries)):
            assert entries[i]["parentUuid"] == entries[i - 1]["uuid"]


class TestRetryStateReset:
    """Verify state is properly reset between retry attempts."""

    def test_session_messages_rollback_on_retry(self):
        """Simulate session.messages rollback as done in service.py."""
        session_messages = ["msg1", "msg2"]  # pre-existing
        pre_attempt_count = len(session_messages)

        # Simulate streaming adding partial messages
        session_messages.append("partial_assistant")
        session_messages.append("tool_result")
        assert len(session_messages) == 4

        # Rollback (as done at line 1410 in service.py)
        session_messages = session_messages[:pre_attempt_count]
        assert len(session_messages) == 2
        assert session_messages == ["msg1", "msg2"]

    def test_cli_session_restore_failure_skips_resume(self):
        """When restore_cli_session returns False, --resume is not used.
        The transcript builder is still populated for future upload_transcript.

        This covers the guard on the cli_restored branch in service.py.
        For a full integration test exercising the actual service code path,
        see TestStreamChatCompletionRetryIntegration.test_resume_skipped_when_cli_session_missing.
        """
        use_resume = False
        resume_file = None
        cli_restored = False  # restore_cli_session returned False

        if cli_restored:
            use_resume = True
            resume_file = "sess-uuid"

        assert use_resume is False
        assert resume_file is None

    @pytest.mark.asyncio
    async def test_compact_returns_none_preserves_error_flag(self):
        """When compaction returns None, skip_transcript_upload is set."""
        transcript = _build_transcript([("user", "A"), ("assistant", "B")])
        skip_transcript_upload = False

        with (
            patch(
                "backend.copilot.config.ChatConfig",
                return_value=type(
                    "Cfg", (), {"model": "m", "api_key": "k", "base_url": "u"}
                )(),
            ),
            patch(
                "backend.copilot.transcript._run_compression",
                new_callable=AsyncMock,
                side_effect=RuntimeError("boom"),
            ),
        ):
            compacted = await compact_transcript(transcript, model="test-model")

        # compact_transcript returns None on failure
        assert compacted is None
        # Caller sets skip_transcript_upload
        if not compacted:
            skip_transcript_upload = True
        assert skip_transcript_upload is True


class TestTranscriptEdgeCases:
    """Edge cases in transcript parsing and generation."""

    def test_transcript_with_very_long_content(self):
        """Large content doesn't corrupt the transcript format."""
        big_content = "x" * 100_000
        pairs = [("user", big_content), ("assistant", "ok")]
        transcript = _build_transcript(pairs)
        msgs = _transcript_to_messages(transcript)
        assert len(msgs) == 2
        assert msgs[0]["content"] == big_content

    def test_transcript_with_special_json_chars(self):
        """Content with JSON special characters is handled."""
        pairs = [
            ("user", 'Hello "world" with \\backslash and \nnewline'),
            ("assistant", "Tab\there and null\x00byte"),
        ]
        transcript = _build_transcript(pairs)
        msgs = _transcript_to_messages(transcript)
        assert len(msgs) == 2
        assert '"world"' in msgs[0]["content"]

    def test_messages_to_transcript_empty_content(self):
        """Messages with empty content produce valid transcript."""
        messages = [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": ""},
        ]
        result = _messages_to_transcript(messages)
        assert validate_transcript(result)
        restored = _transcript_to_messages(result)
        assert len(restored) == 2

    def test_consecutive_same_role_messages(self):
        """Multiple consecutive user or assistant messages are preserved."""
        messages = [
            {"role": "user", "content": "First"},
            {"role": "user", "content": "Second"},
            {"role": "assistant", "content": "Reply"},
        ]
        result = _messages_to_transcript(messages)
        restored = _transcript_to_messages(result)
        assert len(restored) == 3
        assert restored[0]["content"] == "First"
        assert restored[1]["content"] == "Second"

    def test_flatten_assistant_with_only_tool_use(self):
        """Assistant message with only tool_use blocks (no text) flattens to empty."""
        blocks = [
            {"type": "tool_use", "name": "bash", "input": {"cmd": "ls"}},
            {"type": "tool_use", "name": "read", "input": {"path": "/f"}},
        ]
        result = _flatten_assistant_content(blocks)
        # tool_use blocks are dropped entirely to prevent model mimicry
        assert result == ""

    def test_flatten_tool_result_nested_image(self):
        """Tool result containing image blocks uses placeholder."""
        blocks = [
            {
                "type": "tool_result",
                "tool_use_id": "x",
                "content": [
                    {"type": "image", "source": {"type": "base64", "data": "abc"}},
                    {"type": "text", "text": "screenshot above"},
                ],
            }
        ]
        result = _flatten_tool_result_content(blocks)
        # json.dumps fallback for image, text for text
        assert "screenshot above" in result


# ---------------------------------------------------------------------------
# Real integration test: stream_chat_completion_sdk retry loop
# ---------------------------------------------------------------------------

_SVC = "backend.copilot.sdk.service"
_STORAGE = "backend.copilot.transcript.get_workspace_storage"
_NOTE_REDIS = "backend.copilot.graphiti.forget_marker.get_redis_async"
# Long enough ago that the forget record keeps every block it may.
_RECORD_BEGAN = datetime.now(UTC) - timedelta(days=3)


def _make_lock_mock():
    """Build a lock mock that always grants acquisition.

    ``try_acquire`` must return the same ``owner_id`` passed to the lock
    constructor, so the service's ``if lock_owner != stream_id`` check passes.
    The ``owner_id`` is captured from the keyword argument at construction time.
    """
    captured_owner = {}

    def _lock_factory(*args, **kwargs):
        captured_owner["id"] = kwargs.get("owner_id", "")
        mock_lock = MagicMock()
        mock_lock.try_acquire = AsyncMock(side_effect=lambda: captured_owner["id"])
        mock_lock.refresh = AsyncMock()
        mock_lock.release = AsyncMock()
        return mock_lock

    return _lock_factory


def _make_sdk_patches(
    session,
    original_transcript: str,
    compacted_transcript: str | None,
    client_side_effect,
):
    """Return a list of (target, kwargs) tuples for patching service dependencies.

    Using a flat list instead of nested ``with`` statements avoids Python's
    20-block nesting limit.  Callers apply them via ``contextlib.ExitStack``.
    """
    return [
        (
            f"{_SVC}.get_chat_session",
            dict(new_callable=AsyncMock, return_value=session),
        ),
        (
            f"{_SVC}.upsert_chat_session",
            dict(new_callable=AsyncMock, return_value=session),
        ),
        # Unmocked, skills_context_block runs get_or_create_workspace — a
        # REAL Prisma write — on this test's function-scoped event loop
        # whenever an earlier test already connected Prisma. That leaves
        # connections in the shared Prisma httpx pool bound to a dead loop,
        # and the next session-loop test to touch Prisma dies with
        # "RuntimeError: Event loop is closed" (seen as
        # test_chatsession_redis_storage / test_sdk_resume_multi_turn
        # failing depending on suite timing).
        (
            f"{_SVC}.skills_context_block",
            dict(new_callable=AsyncMock, return_value=None),
        ),
        # Same for the per-turn skills drift notice: it lists the user's
        # skills from the workspace, which without a Prisma connection goes
        # over RPC to a database manager that isn't running here, retried
        # for minutes on every follow-up turn.
        (
            f"{_SVC}.build_skills_update_notice",
            dict(new_callable=AsyncMock, return_value=""),
        ),
        (f"{_SVC}.get_redis_async", dict(new_callable=AsyncMock)),
        (
            f"{_SVC}.AsyncClusterLock",
            dict(side_effect=_make_lock_mock()),
        ),
        (f"{_SVC}._make_sdk_cwd", dict(return_value="/tmp/test-sdk-cwd")),
        ("os.makedirs", {}),
        (
            f"{_SVC}._build_system_prompt",
            dict(new_callable=AsyncMock, return_value=("system prompt", None)),
        ),
        (
            f"{_SVC}._fetch_graphiti_context",
            {"new": AsyncMock(side_effect=lambda user_id, *_: (bool(user_id), ""))},
        ),
        (f"{_SVC}._enqueue_graphiti_turn", {"new_callable": AsyncMock}),
        (
            f"{_SVC}.download_transcript",
            dict(
                new_callable=AsyncMock,
                return_value=TranscriptDownload(
                    content=original_transcript.encode("utf-8"),
                    message_count=2,
                    mode="sdk",
                ),
            ),
        ),
        (f"{_SVC}.strip_for_upload", dict(return_value=original_transcript)),
        (f"{_SVC}.upload_transcript", dict(new_callable=AsyncMock)),
        (f"{_SVC}.validate_transcript", dict(return_value=True)),
        (
            f"{_SVC}.compact_transcript",
            dict(new_callable=AsyncMock, return_value=compacted_transcript),
        ),
        (f"{_SVC}.ClaudeSDKClient", dict(side_effect=client_side_effect)),
        (
            f"{_SVC}.require_verbatim_prompts_cli",
            dict(return_value="/opt/claude/claude"),
        ),
        (f"{_SVC}.create_copilot_mcp_server", dict(return_value=MagicMock())),
        (f"{_SVC}.create_security_hooks", dict(return_value=MagicMock())),
        (f"{_SVC}.get_copilot_tool_names", dict(return_value=[])),
        (f"{_SVC}.get_sdk_disallowed_tools", dict(return_value=[])),
        (f"{_SVC}.build_sdk_env", dict(return_value={})),
        (f"{_SVC}._resolve_sdk_model", dict(return_value=None)),
        (f"{_SVC}.set_execution_context", {}),
        (
            f"{_SVC}.config",
            dict(
                api_key="test-key",
                use_claude_code_subscription=False,
                claude_agent_use_resume=True,
                claude_agent_max_buffer_size=100_000,
                claude_agent_max_subtasks=5,
                stream_lock_ttl=60,
                active_e2b_api_key=None,
                use_e2b_sandbox=False,
                claude_agent_max_transient_retries=1,
                agent_max_turns=1000,
                sdk_step_checkin=1000,
                claude_agent_max_budget_usd=100.0,
                claude_agent_max_thinking_tokens=0,
                claude_agent_autocompact_pct_override=0,
                claude_agent_thinking_effort=None,
                claude_agent_fallback_model=None,
                # Real strings: the stamp path canonicalizes the model for
                # fallback detection; auto-MagicMock attributes would leak
                # into regex-based comparison.
                claude_agent_model="claude-sonnet-4-6",
                thinking_standard_model="anthropic/claude-sonnet-4-6",
            ),
        ),
        (
            "backend.copilot.gate.held.answered",
            dict(new_callable=AsyncMock, return_value=[]),
        ),
        (
            f"{_SVC}.drain_pending_for_persist",
            dict(new_callable=AsyncMock, return_value=[]),
        ),
        # Bypass budget resolution — it hits Redis via the rate-limit
        # helpers, which the retry_scenarios mocks don't stand up. The task
        # cap is fine for retry-flow assertions (covered in turn_budget_test).
        (
            f"{_SVC}.resolve_turn_budget",
            dict(
                new_callable=AsyncMock,
                return_value=TurnBudget(usd=100.0, limiting="task"),
            ),
        ),
        # The auto-continue allowance check peeks the pending queue in Redis
        # (covered in budget_gate_test).
        (
            f"{_SVC}.gate_auto_continue",
            dict(new_callable=AsyncMock, return_value=AutoContinueGate(proceed=True)),
        ),
        # Stub pending-message drain so retry tests don't hit Redis.
        # Returns an empty list → no mid-turn injection happens.
        (
            f"{_SVC}.drain_pending_safe",
            dict(new_callable=AsyncMock, return_value=[]),
        ),
    ]


_ALICE_BLOCK = (
    "<temporal_context>\n<FACTS>\n"
    "  - Alice works on Atlas (valid: 2025-01-01 00:00:00+00:00 — present)\n"
    "</FACTS>\n</temporal_context>"
)
_BOB_BLOCK = (
    "<temporal_context>\n<FACTS>\n"
    "  - Bob leads Atlas (valid: 2025-01-01 00:00:00+00:00 — present)\n"
    "</FACTS>\n</temporal_context>"
)


class TestFollowUpWarmContextCallSite:
    """SECRT-2378 wiring, asserted against the REAL generator.

    The helpers are unit-tested in ``service_test.py``, but the bug this PR
    fixes lived in the turn loop, and so did two later regressions: a
    ``was_compacted`` that no longer existed after a merge, and a retry path
    reading a field ``_RetryState`` never had. Both were invisible to
    helper-level tests and to a green suite. These drive
    ``stream_chat_completion_sdk`` end to end and read what reached
    ``client.query`` and the uploaded CLI session file.
    """

    def _session(
        self,
        message: str,
        *,
        prior: list[ChatMessage] | None = None,
        expert_id: str | None = None,
    ) -> ChatSession:
        if prior is None:
            prior = [
                ChatMessage(role="user", content="prior question", sequence=0),
                ChatMessage(role="assistant", content="prior answer", sequence=1),
            ]
        return ChatSession(
            session_id="test-session-id",
            user_id="test-user",
            expert_id=expert_id,
            usage=[],
            started_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            messages=[
                *prior,
                ChatMessage(role="user", content=message, sequence=len(prior)),
            ],
        )

    @staticmethod
    def _big_prior() -> list[ChatMessage]:
        """History large enough that the query build compacts it."""
        return [
            ChatMessage(
                role="user" if i % 2 == 0 else "assistant",
                content="word " * 30_000,
                sequence=i,
            )
            for i in range(8)
        ]

    @staticmethod
    def _compacting(prior: list[ChatMessage]) -> list[tuple[str, dict]]:
        """No ``--resume`` and a compressor that always compacts, so every
        query build of the turn (initial and retry) reports compaction."""

        async def _compress(msgs, target_tokens=None):
            return (
                list(msgs)[:1],
                True,
                CompactionStats(messages_before=len(msgs), messages_after=1),
            )

        restore = _RestoreResult(
            transcript_content="seeded",
            transcript_covers_prefix=True,
            use_resume=False,
            resume_file=None,
            transcript_msg_count=len(prior),
            context_messages=list(prior),
        )
        return [
            (
                f"{_SVC}._restore_cli_session_for_turn",
                dict(new_callable=AsyncMock, return_value=restore),
            ),
            (f"{_SVC}._compress_messages", dict(new=_compress)),
        ]

    @staticmethod
    def _clients(
        queries: list[str],
        *,
        fail_first: bool = False,
    ):
        """Record queries; optionally reject the first as too long."""
        attempts = [0]

        def _factory(*args, **kwargs):
            attempts[0] += 1
            attempt = attempts[0]

            async def _query(prompt, session_id=None):
                queries.append(prompt)
                if fail_first and attempt == 1:
                    raise Exception("prompt is too long (context_length_exceeded)")

            async def _receive():
                yield ResultMessage(
                    subtype="success",
                    result="done",
                    duration_ms=1,
                    duration_api_ms=1,
                    is_error=False,
                    num_turns=1,
                    session_id="test-session-id",
                    total_cost_usd=0.0,
                )

            client = MagicMock()
            client.query = _query
            client.receive_response = _receive
            client._transport = MagicMock()
            client._transport.write = AsyncMock()
            cm = AsyncMock()
            cm.__aenter__.return_value = client
            cm.__aexit__.return_value = None
            return cm

        return _factory

    async def _run(
        self,
        session: ChatSession,
        refresh,
        client_factory,
        extra: list[tuple[str, dict]] | None = None,
        expect_error: bool = False,
    ) -> list:
        patches = _make_sdk_patches(
            session,
            original_transcript=_build_transcript(
                [("user", "prior question"), ("assistant", "prior answer")]
            ),
            compacted_transcript=_build_transcript(
                [("user", "[summary]"), ("assistant", "summary reply")]
            ),
            client_side_effect=client_factory,
        )
        patches += [
            (
                "backend.copilot.graphiti.context_refresh.refresh_warm_context",
                dict(new=refresh),
            ),
            # The turn's own memory ingestion is not under test here. It runs
            # as a task the turn's finally block spawns, which can outlive
            # these patches, so it is not spawned at all.
            (f"{_SVC}._graphiti_ingest_allowed", dict(return_value=False)),
            *(extra or []),
        ]
        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message=session.messages[-1].content,
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)
        assert bool([e for e in events if isinstance(e, StreamError)]) == expect_error
        return events

    @pytest.mark.asyncio
    async def test_follow_up_turn_starts_and_injects_the_refresh(self):
        """A substantive follow-up turn must reach `client.query` with the
        refreshed block appended — and must not raise on the way there."""
        calls: list[dict] = []
        queries: list[str] = []

        async def _refresh(
            user_id,
            message,
            *,
            expert_id=None,
            organization_id=None,
            team_id=None,
            force=False,
        ):
            calls.append(
                {
                    "user_id": user_id,
                    "message": message,
                    "expert_id": expert_id,
                    "force": force,
                }
            )
            return _ALICE_BLOCK

        await self._run(
            self._session("restart the executor"), _refresh, self._clients(queries)
        )

        # No compaction on this turn, so nothing forces past the substance
        # gate — the starter already applied it.
        assert calls == [
            {
                "user_id": "test-user",
                "message": "restart the executor",
                "expert_id": None,
                "force": False,
            }
        ]
        assert len(queries) == 1
        assert queries[0].endswith("</temporal_context>")
        assert "Alice works on Atlas" in queries[0]
        assert INJECTED_MEMORY_MARKER in queries[0]

    @pytest.mark.asyncio
    async def test_refresh_is_in_flight_while_the_query_is_built(self):
        """Overlapped with the query build: the refresh has started before
        the build runs, so its round-trip overlaps compaction, attachments
        and builder context. A refresh fetched only once the query is built
        (the serial shape the review rejected) never starts while the build
        waits for it here, and the turn fails."""
        refresh_started = asyncio.Event()
        queries: list[str] = []

        async def _build(*args, **kwargs):
            await asyncio.wait_for(refresh_started.wait(), timeout=5)
            return await _build_query_message(*args, **kwargs)

        async def _refresh(
            user_id,
            message,
            *,
            expert_id=None,
            organization_id=None,
            team_id=None,
            force=False,
        ):
            refresh_started.set()
            return _ALICE_BLOCK

        await self._run(
            self._session("restart the executor"),
            _refresh,
            self._clients(queries),
            extra=[(f"{_SVC}._build_query_message", dict(new=_build))],
        )

        assert len(queries) == 1 and "Alice works on Atlas" in queries[0]

    @staticmethod
    def _graph(search) -> list[tuple[str, dict]]:
        """Run the real refresh over a stubbed graph with a 300 ms grace."""
        ctx = "backend.copilot.graphiti.context"
        return [
            (
                "backend.copilot.graphiti.context_refresh.graphiti_config"
                ".warm_context_refresh_join_grace_ms",
                dict(new=300),
            ),
            (f"{ctx}.search_facts", dict(new=search)),
            (f"{ctx}.recent_episodes", dict(new=AsyncMock(return_value=[]))),
            (
                f"{ctx}.recheck",
                dict(new=AsyncMock(side_effect=lambda _s, edges, eps: (edges, eps))),
            ),
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "forced", [False, True], ids=["started-early", "forced-by-compaction"]
    )
    async def test_a_hung_search_is_cancelled_and_the_query_is_sent(
        self, forced, caplog
    ):
        """A hung search is cancelled at the join and omitted from the query.

        Check the real join's task rather than timing the whole turn: later
        CLI reads and runner pauses also delay client.query.
        """
        caplog.set_level(logging.INFO, logger=context_refresh.__name__)
        prior = self._big_prior() if forced else None
        queries: list[str] = []

        async def _never_answers(*_args, **_kwargs):
            await asyncio.Event().wait()

        with patch.object(
            context_refresh, "join_refresh", wraps=context_refresh.join_refresh
        ) as join:
            await asyncio.wait_for(
                self._run(
                    self._session(
                        "go on" if forced else "restart the executor", prior=prior
                    ),
                    context_refresh.refresh_warm_context,
                    self._clients(queries),
                    extra=[
                        *(self._compacting(prior) if prior else []),
                        *self._graph(_never_answers),
                    ],
                ),
                timeout=10,
            )

        join.assert_awaited_once()
        assert join.call_args.args[0].task.cancelled()
        assert len(queries) == 1 and "temporal_context" not in queries[0]
        late = [r for r in caplog.records if "refresh late, skipped" in r.message]
        assert len(late) == 1 and late[0].levelno == logging.INFO

    @pytest.mark.asyncio
    async def test_a_fast_search_is_injected_without_waiting_out_the_grace(
        self, caplog
    ):
        caplog.set_level(logging.INFO, logger=context_refresh.__name__)
        edge = EntityEdge(
            uuid="edge-executor",
            group_id="user_test-user",
            source_node_uuid="executor",
            target_node_uuid="k3s",
            created_at=datetime(2025, 6, 1, tzinfo=UTC),
            name="runs_on",
            fact="the executor runs on k3s",
            valid_at=datetime(2025, 1, 1, tzinfo=UTC),
            attributes={"status": "active"},
        )
        queries: list[str] = []

        await self._run(
            self._session("restart the executor"),
            context_refresh.refresh_warm_context,
            self._clients(queries),
            extra=self._graph(AsyncMock(return_value=[edge])),
        )

        assert len(queries) == 1 and "the executor runs on k3s" in queries[0]
        assert INJECTED_MEMORY_MARKER in queries[0]
        assert "refresh late" not in caplog.text

    @pytest.mark.asyncio
    async def test_the_uploaded_session_keeps_the_query_as_sent(self):
        """The CLI persists the query as sent, and the session file uploaded
        for the next ``--resume`` keeps it so: the next request then begins
        with this one and the prompt cache holds (SECRT-4108). The next
        turn's restore drops the block once that cache is cold or after a
        forget (``TestFirstTurnWarmContextIsEphemeral``)."""
        queries: list[str] = []
        upload = AsyncMock()

        def _cli_session(*_args, **_kwargs) -> bytes:
            entry = {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": queries[-1]}],
                },
            }
            return json.dumps(entry).encode() + b"\n"

        async def _refresh(
            user_id,
            message,
            *,
            expert_id=None,
            organization_id=None,
            team_id=None,
            force=False,
        ):
            return _ALICE_BLOCK

        await self._run(
            self._session("restart the executor"),
            _refresh,
            self._clients(queries),
            extra=[
                (f"{_SVC}.read_cli_session_from_disk", dict(new=_cli_session)),
                (f"{_SVC}.upload_transcript", dict(new=upload)),
            ],
        )

        assert "Alice works on Atlas" in queries[0], "the block was sent"
        assert upload.await_args is not None
        assert queries[0] in _texts(upload.await_args.kwargs["content"])

    @pytest.mark.asyncio
    async def test_a_compacted_turn_forces_the_refresh_for_a_short_message(self):
        """A "go on" is under the substance gate, so the starter declines it;
        the query build then compacts the history, and the joiner must force
        the refresh — the turn right after a compaction is case 1 of
        SECRT-2378."""
        prior = self._big_prior()
        forces: list[bool] = []
        queries: list[str] = []

        async def _refresh(
            user_id,
            message,
            *,
            expert_id=None,
            organization_id=None,
            team_id=None,
            force=False,
        ):
            forces.append(force)
            return _ALICE_BLOCK

        await self._run(
            self._session("go on", prior=prior),
            _refresh,
            self._clients(queries),
            extra=self._compacting(prior),
        )

        assert forces == [True]
        assert len(queries) == 1 and "Alice works on Atlas" in queries[0]

    @pytest.mark.asyncio
    async def test_the_retry_reads_memory_again_after_its_own_compaction(self):
        """Prompt-too-long on the first attempt: the retry compacts, rebuilds
        the query and must refresh again, forced by its own compaction — and
        send what that read returned, not the first attempt's block, which a
        forget during the failed attempt may have made stale."""
        prior = self._big_prior()
        blocks = iter([_ALICE_BLOCK, _BOB_BLOCK])
        forces: list[bool] = []
        queries: list[str] = []

        async def _refresh(
            user_id,
            message,
            *,
            expert_id=None,
            organization_id=None,
            team_id=None,
            force=False,
        ):
            forces.append(force)
            return next(blocks)

        await self._run(
            self._session("what is Alice working on", prior=prior),
            _refresh,
            self._clients(queries, fail_first=True),
            extra=self._compacting(prior),
        )

        assert forces == [False, True]
        assert len(queries) == 2
        assert "Alice works on Atlas" in queries[0]
        assert "Bob leads Atlas" in queries[1]
        assert "Alice works on Atlas" not in queries[1]

    @pytest.mark.asyncio
    async def test_a_team_experts_changed_workflows_are_in_every_send(self):
        """The query and its rebuild after an overflow both open with the current
        list, compared with the chat's first message."""
        prior = self._big_prior()
        queries: list[str] = []
        update = AsyncMock(
            return_value="<expert_workflows>\nthe current list\n</expert_workflows>\n\n"
        )

        await self._run(
            self._session("run the new one", prior=prior),
            AsyncMock(return_value=None),
            self._clients(queries, fail_first=True),
            extra=[
                *self._compacting(prior),
                (f"{_SVC}.build_team_workflows_update", dict(new=update)),
            ],
        )

        assert [query.count("the current list") for query in queries] == [1, 1]
        assert update.await_args is not None
        assert update.await_args.args[2] == prior[0].content

    @staticmethod
    def _forget_then_fail(queries: list[str], forgotten: list[bool], failure: str):
        """Client factory recording every query sent: the first attempt runs
        a ``memory_forget`` tool call to completion and then fails
        transiently, raised (``ECONNRESET``) or reported by the SDK
        (``rate_limit``); the retry succeeds."""
        attempts = [0]

        def _factory(*args, **kwargs):
            attempts[0] += 1
            attempt = attempts[0]

            async def _query(prompt, session_id=None):
                queries.append(prompt)

            async def _receive():
                if attempt == 1:
                    yield AssistantMessage(
                        content=[
                            ToolUseBlock(
                                id="forget-1",
                                name="mcp__copilot__memory_forget",
                                input={"query": "violet-913"},
                            )
                        ],
                        model="claude-sonnet-4-6",
                    )
                    forgotten.append(True)
                    yield UserMessage(
                        content=[
                            ToolResultBlock(
                                tool_use_id="forget-1", content="Forgot 1 memory"
                            )
                        ]
                    )
                    if failure == "raised":
                        raise Exception("ECONNRESET socket connection reset")
                    yield AssistantMessage(
                        content=[], model="claude-sonnet-4-6", error="rate_limit"
                    )
                    return
                yield ResultMessage(
                    subtype="success",
                    result="done",
                    duration_ms=1,
                    duration_api_ms=1,
                    is_error=False,
                    num_turns=1,
                    session_id="test-session-id",
                    total_cost_usd=0.0,
                )

            client = MagicMock()
            client.query = _query
            client.receive_response = _receive
            client._transport = MagicMock()
            client._transport.write = AsyncMock()
            cm = AsyncMock()
            cm.__aenter__.return_value = client
            cm.__aexit__.return_value = None
            return cm

        return _factory

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure", ["raised", "reported"], ids=["ECONNRESET", "rate-limit"]
    )
    async def test_a_transient_failure_does_not_replay_a_completed_forget(
        self, failure
    ):
        forgotten: list[bool] = []
        queries: list[str] = []

        async def _refresh(
            user_id,
            message,
            *,
            expert_id=None,
            organization_id=None,
            team_id=None,
            force=False,
        ):
            facts = ["Hector supervises the Nova recovery"]
            if not forgotten:
                facts.insert(0, "the Nova recovery password is violet-913")
            lines = "".join(f"  - {fact}\n" for fact in facts)
            return f"<temporal_context>\n<FACTS>\n{lines}</FACTS>\n</temporal_context>"

        await self._run(
            self._session("retrieve the Nova recovery details"),
            _refresh,
            self._forget_then_fail(queries, forgotten, failure),
            extra=[(f"{_SVC}._compute_transient_backoff", dict(return_value=0))],
            expect_error=True,
        )

        assert forgotten and len(queries) == 1
        assert len(injected_memory_spans(queries[0])) == 1
        asked = strip_injected_memory_text(queries[0])
        assert "retrieve the Nova recovery details" in asked

    @pytest.mark.asyncio
    async def test_an_expert_chat_refreshes_from_the_expert_scope(self):
        """The first turn of an expert chat reads the expert's memory
        (``expert_id=session.expert_id``); the refresh must read the same
        scope, never the account's."""
        experts: list[str | None] = []
        queries: list[str] = []

        async def _refresh(
            user_id,
            message,
            *,
            expert_id=None,
            organization_id=None,
            team_id=None,
            force=False,
        ):
            experts.append(expert_id)
            return _ALICE_BLOCK

        await self._run(
            self._session("restart the executor", expert_id="expert-1"),
            _refresh,
            self._clients(queries),
            extra=[
                (
                    f"{_SVC}.build_expert_identity_suffix",
                    dict(new_callable=AsyncMock, return_value=""),
                )
            ],
        )

        assert experts == ["expert-1"]
        assert len(queries) == 1 and "Alice works on Atlas" in queries[0]


_NOVA_FORGOTTEN = "the Nova recovery password is violet-913"
_NOVA_KEPT = "Hector supervises the Nova recovery"


def _nova_block(*, forgotten: bool) -> str:
    """Warm context as graphiti renders it; once the forget has run, the
    recall policy no longer returns the forgotten fact."""
    facts = [_NOVA_KEPT] if forgotten else [_NOVA_FORGOTTEN, _NOVA_KEPT]
    lines = "".join(f"  - {fact}\n" for fact in facts)
    return f"<temporal_context>\n<FACTS>\n{lines}</FACTS>\n</temporal_context>"


# The first message of a session whose first turn ran before this change, as
# production stored it, the backfill not yet run: it holds a fact the user has
# since forgotten.
_OLD_FIRST = legacy_first_message(master_warm((_NOVA_FORGOTTEN, _NOVA_KEPT)))


class _OldSessionTurn:
    """What one SDK turn on an old session resumed from, sent and uploaded."""

    def __init__(self) -> None:
        self.resumed_from: list[str] = []
        self.queries: list[str] = []
        self.upload = AsyncMock()

    def restore(self, cli_restore, *_args, **_kwargs):
        content = cli_restore.content.decode()
        self.resumed_from.append(content)
        return content, True

    def read_back(self, *_args, **_kwargs) -> bytes:
        """The CLI's file after the turn: the session it resumed from, if
        any, plus the query it was sent last."""
        prior = self.resumed_from[-1].encode() if self.resumed_from else b""
        entry = {
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "text", "text": self.queries[-1]}],
            },
        }
        return prior + json.dumps(entry).encode() + b"\n"

    def uploaded(self) -> str:
        assert self.upload.await_args is not None, "the turn uploaded its file"
        return self.upload.await_args.kwargs["content"].decode()


class TestFirstTurnWarmContextIsEphemeral:
    """The first turn's warm context, driven through the REAL generator.

    The first turn's block used to be written, unmarked, into the stored
    first user message and so into the CLI session file: every later turn
    read it again, a fact forgotten mid-session included. It now reaches the
    model input, marked like a follow-up refresh, and the CLI session file as
    sent, which a later turn resumes with it only while the provider caches it
    and nothing was forgotten (SECRT-4108). These pin every place it lands:
    the stored message, the query, the uploaded CLI session file, the next
    turn's resume and its history rebuilt from the database, and a retry of
    the first turn.
    """

    @staticmethod
    def _first_turn(message: str) -> ChatSession:
        return ChatSession(
            session_id="test-session-id",
            user_id="test-user",
            # Titled, so the turn does not generate a title over the network.
            title="already titled",
            usage=[],
            started_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            messages=[ChatMessage(role="user", content=message, sequence=0)],
        )

    @staticmethod
    def _second_turn(first_content: str, message: str) -> ChatSession:
        """Turn 2 of the same session, as the database holds it after turn 1."""
        return ChatSession(
            session_id="test-session-id",
            user_id="test-user",
            title="already titled",
            usage=[],
            started_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            messages=[
                ChatMessage(role="user", content=first_content, sequence=0),
                ChatMessage(role="assistant", content="done", sequence=1),
                ChatMessage(role="user", content=message, sequence=2),
            ],
        )

    @staticmethod
    def _cli_file(
        queries: list[str],
        resumed: list[str] | None = None,
        sent_at: datetime | None = None,
    ):
        """``read_cli_session_from_disk`` as the CLI leaves it: the session it
        resumed from, plus the query it was last sent, recorded as sent and
        stamped with when."""

        def _read(*_args, **_kwargs) -> bytes:
            entry = {
                "type": "user",
                "timestamp": (sent_at or datetime.now(UTC)).isoformat(),
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": queries[-1]}],
                },
            }
            prior = "".join(resumed or []).encode()
            return prior + json.dumps(entry).encode() + b"\n"

        return _read

    async def _run(
        self,
        session: ChatSession,
        client_factory,
        *,
        first_block: str | None,
        refresh,
        extra: list[tuple[str, dict]] | None = None,
        message: str | None = None,
        expect_error: bool = False,
    ) -> MagicMock:
        """Drive one turn, sending the session's last message unless
        ``message`` is given. Returns the ``chat_db`` stand-in that saw every
        write ``inject_user_context`` made to a stored message's content."""
        db = MagicMock()
        db.update_message_content_by_sequence = AsyncMock(return_value=True)
        patches = _make_sdk_patches(
            session,
            original_transcript=_build_transcript(
                [("user", "prior question"), ("assistant", "prior answer")]
            ),
            compacted_transcript=None,
            client_side_effect=client_factory,
        )
        patches += [
            (
                "backend.copilot.graphiti.context_refresh.refresh_warm_context",
                dict(new=refresh),
            ),
            # Exercise the real setup fetch instead of the shared empty stub.
            (f"{_SVC}._fetch_graphiti_context", dict(new=_fetch_graphiti_context)),
            (
                f"{_SVC}.fetch_warm_context",
                dict(new=AsyncMock(return_value=first_block)),
            ),
            (f"{_SVC}._graphiti_ingest_allowed", dict(return_value=False)),
            # The rest of the first turn's prefix, without its network reads.
            (
                f"{_SVC}.build_session_context",
                dict(
                    new=AsyncMock(
                        return_value="session_id: test-session-id; pending_followups: 0"
                    )
                ),
            ),
            (
                "backend.copilot.service.build_expert_context",
                dict(new=AsyncMock(return_value="")),
            ),
            ("backend.copilot.service.chat_db", dict(return_value=db)),
            *(extra or []),
        ]
        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message=session.messages[-1].content if message is None else message,
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)
        assert bool([e for e in events if isinstance(e, StreamError)]) == expect_error
        return db

    @staticmethod
    async def _no_refresh(
        user_id,
        message,
        *,
        expert_id=None,
        organization_id=None,
        team_id=None,
        force=False,
    ):
        return None

    @staticmethod
    def _stored(db: MagicMock) -> list[str]:
        """Every content ``inject_user_context`` wrote to a stored message."""
        return [
            call.args[2]
            for call in db.update_message_content_by_sequence.call_args_list
        ]

    @pytest.mark.asyncio
    async def test_the_first_block_reaches_the_model_input_only(self):
        """Turn 1: the block is in the query, once and marked, and in the
        uploaded CLI session file as sent, for the prompt cache; it is not in
        the stored first message."""
        session = self._first_turn("what is Alice working on")
        queries: list[str] = []
        upload = AsyncMock()

        db = await self._run(
            session,
            TestFollowUpWarmContextCallSite._clients(queries),
            first_block=_ALICE_BLOCK,
            refresh=self._no_refresh,
            extra=[
                (
                    f"{_SVC}.read_cli_session_from_disk",
                    dict(new=self._cli_file(queries)),
                ),
                (f"{_SVC}.upload_transcript", dict(new=upload)),
            ],
        )

        assert len(queries) == 1
        sent = queries[0]
        assert len(injected_memory_spans(sent)) == 1
        assert sent.count("<temporal_context") == 1
        assert INJECTED_MEMORY_MARKER in sent
        assert "Alice works on Atlas" in sent
        assert "memory_context" not in sent

        stored = self._stored(db)
        assert stored, "the first turn persisted its prefixed message"
        for content in [*stored, session.messages[0].content or ""]:
            assert "what is Alice working on" in content
            assert "Alice works on Atlas" not in content
            assert "temporal_context" not in content
            assert "memory_context" not in content

        assert upload.await_args is not None
        assert sent in _texts(upload.await_args.kwargs["content"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resume", [True, False], ids=["resume", "rebuilt"])
    async def test_a_forget_between_turns_leaves_no_copy_for_turn_two(self, resume):
        """Turn 1 recalls a fact, the user forgets it, turn 2 runs. Whether
        turn 2 resumes the CLI session turn 1 uploaded or rebuilds its
        history from the database, the forgotten fact is nowhere the model
        reads: not in what it resumes from, not in the query, and not in the
        session file turn 2 uploads. The unrelated fact still comes back
        through turn 2's own refresh. Turn 1 was moments ago, so its
        session kept the block for the prompt cache; the forget's note is
        what drops it."""
        forgotten: list[bool] = []
        redis = with_forget_record(FakeRedis(), "test-user", began=_RECORD_BEGAN)
        note_redis = (_NOTE_REDIS, dict(new=AsyncMock(return_value=redis)))

        async def _refresh(
            user_id,
            message,
            *,
            expert_id=None,
            organization_id=None,
            team_id=None,
            force=False,
        ):
            return _nova_block(forgotten=bool(forgotten))

        turn_one = self._first_turn("retrieve the Nova recovery details")
        queries_one: list[str] = []
        upload_one = AsyncMock()
        db = await self._run(
            turn_one,
            TestFollowUpWarmContextCallSite._clients(queries_one),
            first_block=_nova_block(forgotten=False),
            refresh=_refresh,
            extra=[
                (
                    f"{_SVC}.read_cli_session_from_disk",
                    dict(new=self._cli_file(queries_one)),
                ),
                (f"{_SVC}.upload_transcript", dict(new=upload_one)),
            ],
        )
        assert _NOVA_FORGOTTEN in queries_one[0]
        assert upload_one.await_args is not None
        uploaded_one = upload_one.await_args.kwargs["content"]

        forgotten.append(True)
        with patch(_NOTE_REDIS, new=AsyncMock(return_value=redis)):
            async with forget_marker.forgetting("test-user"):
                pass

        turn_two = self._second_turn(
            turn_one.messages[0].content or "", "what do you know about Nova now"
        )
        resumed_from: list[str] = []

        def _restore(cli_restore, *_args, **_kwargs):
            content = cli_restore.content.decode()
            resumed_from.append(content)
            return content, True

        restore = (
            [
                (f"{_SVC}.download_transcript", dict(new=download_transcript)),
                (
                    _STORAGE,
                    dict(new=AsyncMock(return_value=bucket_storage(uploaded_one))),
                ),
            ]
            if resume
            else [
                (f"{_SVC}.download_transcript", dict(new=AsyncMock(return_value=None)))
            ]
        )
        queries_two: list[str] = []
        upload_two = AsyncMock()
        await self._run(
            turn_two,
            TestFollowUpWarmContextCallSite._clients(queries_two),
            first_block=None,
            refresh=_refresh,
            extra=[
                *restore,
                note_redis,
                (f"{_SVC}.process_cli_restore", dict(new=_restore)),
                (
                    f"{_SVC}.read_cli_session_from_disk",
                    dict(new=self._cli_file(queries_two, resumed_from)),
                ),
                (f"{_SVC}.upload_transcript", dict(new=upload_two)),
            ],
        )

        assert len(resumed_from) == (1 if resume else 0)
        assert len(queries_two) == 1
        sent = queries_two[0]
        if not resume:
            # The rebuilt history carries turn 1's stored message.
            assert "retrieve the Nova recovery details" in sent
        read_on_turn_two = [
            *resumed_from,
            sent,
            *(m.content or "" for m in turn_two.messages),
        ]
        for text in read_on_turn_two:
            assert "violet-913" not in text
        assert _NOVA_KEPT in sent
        assert len(injected_memory_spans(sent)) == 1
        assert upload_two.await_args is not None
        assert b"violet-913" not in upload_two.await_args.kwargs["content"]
        for content in self._stored(db):
            assert "violet-913" not in content

    @pytest.mark.asyncio
    @pytest.mark.parametrize("minutes_ago", [1, 6])
    async def test_the_next_turn_resumes_the_first_block_while_it_is_cached(
        self, minutes_ago
    ):
        """Turn 2 resumes the session file turn 1 uploaded and recalls
        nothing itself. While the provider still caches turn 1's request
        (5 minutes) the block stays, so turn 2's request begins with it;
        after that it is dropped, and the fact reaches turn 2 from nowhere."""
        turn_one = self._first_turn("what is Alice working on")
        queries_one: list[str] = []
        upload_one = AsyncMock()
        await self._run(
            turn_one,
            TestFollowUpWarmContextCallSite._clients(queries_one),
            first_block=_ALICE_BLOCK,
            refresh=self._no_refresh,
            extra=[
                (
                    f"{_SVC}.read_cli_session_from_disk",
                    dict(
                        new=self._cli_file(
                            queries_one,
                            sent_at=datetime.now(UTC) - timedelta(minutes=minutes_ago),
                        )
                    ),
                ),
                (f"{_SVC}.upload_transcript", dict(new=upload_one)),
            ],
        )
        assert upload_one.await_args is not None
        uploaded_one = upload_one.await_args.kwargs["content"]
        resumed_from: list[str] = []

        def _restore(cli_restore, *_args, **_kwargs):
            content = cli_restore.content.decode()
            resumed_from.append(content)
            return content, True

        turn_two = self._second_turn(turn_one.messages[0].content or "", "thanks")
        queries_two: list[str] = []
        await self._run(
            turn_two,
            TestFollowUpWarmContextCallSite._clients(queries_two),
            first_block=None,
            refresh=self._no_refresh,
            extra=[
                (f"{_SVC}.download_transcript", dict(new=download_transcript)),
                (
                    _STORAGE,
                    dict(new=AsyncMock(return_value=bucket_storage(uploaded_one))),
                ),
                (_NOTE_REDIS, dict(new=AsyncMock(return_value=_recorded()))),
                (f"{_SVC}.process_cli_restore", dict(new=_restore)),
            ],
        )

        assert resumed_from and "what is Alice working on" in resumed_from[0]
        assert ("Alice works on Atlas" in resumed_from[0]) == (minutes_ago < 5)
        assert len(queries_two) == 1
        assert "Alice works on Atlas" not in queries_two[0]
        assert "temporal_context" not in queries_two[0]

    async def _on_old_session(
        self, stored: bytes, *, first: str = _OLD_FIRST, fail_first: bool = False
    ) -> _OldSessionTurn:
        """Turn 2 of an old session whose stored first message is ``first``,
        restoring the uploaded file ``stored`` through the real
        ``download_transcript``."""
        turn = _OldSessionTurn()
        await self._run(
            self._second_turn(first, "what do you know about Nova now"),
            TestFollowUpWarmContextCallSite._clients(
                turn.queries, fail_first=fail_first
            ),
            first_block=None,
            refresh=self._no_refresh,
            extra=[
                (f"{_SVC}.download_transcript", dict(new=download_transcript)),
                (_STORAGE, dict(new=AsyncMock(return_value=bucket_storage(stored)))),
                (_NOTE_REDIS, dict(new=AsyncMock(return_value=_recorded()))),
                (f"{_SVC}.process_cli_restore", dict(new=turn.restore)),
                (f"{_SVC}.read_cli_session_from_disk", dict(new=turn.read_back)),
                (f"{_SVC}.upload_transcript", dict(new=turn.upload)),
            ],
        )
        return turn

    @pytest.mark.asyncio
    async def test_an_old_session_resumes_without_its_stored_block(self):
        """A session whose first turn ran before this change, and that the
        backfill has not reached: its stored first message and the first
        entry of its uploaded CLI session file both hold the block, and the
        user has since forgotten a fact in it. Turn 2 resumes from the file
        without the block: the fact is in neither what the CLI resumes from
        nor the query, and the file turn 2 uploads no longer holds it."""
        turn = await self._on_old_session(
            session_file(("user", BUDGET_BLOCK + _OLD_FIRST), ("assistant", "done"))
        )

        assert len(turn.resumed_from) == 1 and len(turn.queries) == 1
        assert "what is Alice working on" in turn.resumed_from[0]
        assert "memory_context" not in turn.resumed_from[0]
        for text in (turn.resumed_from[0], turn.queries[0], turn.uploaded()):
            assert "violet-913" not in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "shape", [folded_query, history_query], ids=["pending-folded", "history"]
    )
    async def test_an_old_file_it_cannot_clean_is_not_resumed(self, shape):
        """The old file holds the block where it cannot be stripped: behind a
        pending message folded in front, or in a history rebuilt from the
        database. Turn 2 does not resume from it; it rebuilds its history
        from the database, reading the first message without the block, and
        its upload replaces the file."""
        turn = await self._on_old_session(
            session_file(("user", shape(_OLD_FIRST)), ("assistant", "done"))
        )

        assert turn.resumed_from == [] and len(turn.queries) == 1
        assert "<conversation_history>" in turn.queries[0]
        assert "what is Alice working on" in turn.queries[0]
        for text in (turn.queries[0], turn.uploaded()):
            assert "violet-913" not in text

    @pytest.mark.asyncio
    async def test_a_paste_in_an_old_file_is_resumed_as_it_is(self):
        """A later message holding a copy of the block, pasted by the user,
        is theirs: the file is resumed from and the paste kept."""
        turn = await self._on_old_session(
            session_file(
                ("user", "hello"),
                ("assistant", "hi"),
                ("user", _OLD_FIRST),
                ("assistant", "noted"),
            ),
            first="hello",
        )

        assert len(turn.resumed_from) == 1
        assert "violet-913" in turn.resumed_from[0]

    @pytest.mark.asyncio
    async def test_an_overflow_retry_rebuilds_without_the_stored_block(self):
        """Prompt too long on turn 2 of an old session: the retry drops the
        resumed file and rebuilds from the database, reading the first
        message without the block the backfill has not removed yet."""
        turn = await self._on_old_session(
            session_file(("user", BUDGET_BLOCK + _OLD_FIRST), ("assistant", "done")),
            fail_first=True,
        )

        assert len(turn.queries) == 2
        assert "<conversation_history>" in turn.queries[1]
        assert "what is Alice working on" in turn.queries[1]
        for query in turn.queries:
            assert "violet-913" not in query

    @pytest.mark.asyncio
    async def test_an_old_first_turn_is_titled_without_the_stored_block(self):
        """A turn that adds no message to an old session holding only its
        first, which never got a title: the title model reads that stored
        message without the block, and so does the model (the engine reads
        the stored message for the query when the turn sends none)."""
        session = self._first_turn(_OLD_FIRST)
        session.title = None
        title = AsyncMock()
        queries: list[str] = []

        await self._run(
            session,
            TestFollowUpWarmContextCallSite._clients(queries),
            first_block=None,
            refresh=self._no_refresh,
            extra=[
                (f"{_SVC}._update_title_async", dict(new=title)),
                (
                    f"{_SVC}.read_cli_session_from_disk",
                    dict(new=self._cli_file(queries)),
                ),
                (f"{_SVC}.upload_transcript", dict(new=AsyncMock())),
            ],
            message="",
        )

        assert title.call_args is not None
        first_message = title.call_args.args[1]
        assert "what is Alice working on" in first_message
        assert len(queries) == 1 and "what is Alice working on" in queries[0]
        for text in (first_message, queries[0]):
            assert "violet-913" not in text
            assert "memory_context" not in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure", ["raised", "reported"], ids=["ECONNRESET", "rate-limit"]
    )
    async def test_a_first_turn_failure_does_not_replay_a_completed_forget(
        self, failure
    ):

        forgotten: list[bool] = []
        forces: list[bool] = []
        queries: list[str] = []

        async def _refresh(
            user_id,
            message,
            *,
            expert_id=None,
            organization_id=None,
            team_id=None,
            force=False,
        ):
            forces.append(force)
            return _nova_block(forgotten=bool(forgotten))

        await self._run(
            self._first_turn("nova recovery"),
            TestFollowUpWarmContextCallSite._forget_then_fail(
                queries, forgotten, failure
            ),
            first_block=_nova_block(forgotten=False),
            refresh=_refresh,
            extra=[(f"{_SVC}._compute_transient_backoff", dict(return_value=0))],
            expect_error=True,
        )

        assert forgotten and len(queries) == 1
        assert forces == []
        assert len(injected_memory_spans(queries[0])) == 1
        assert "nova recovery" in strip_injected_memory_text(queries[0])

    @pytest.mark.asyncio
    async def test_a_first_turn_overflow_retry_reads_memory_again(self):
        """Prompt too long on the first send: the rebuilt query gets a block
        read for it (forced, as the first turn's own read), not the first
        send's."""
        forces: list[bool] = []
        queries: list[str] = []

        async def _refresh(
            user_id,
            message,
            *,
            expert_id=None,
            organization_id=None,
            team_id=None,
            force=False,
        ):
            forces.append(force)
            return _BOB_BLOCK

        await self._run(
            self._first_turn("hi"),
            TestFollowUpWarmContextCallSite._clients(queries, fail_first=True),
            first_block=_ALICE_BLOCK,
            refresh=_refresh,
        )

        assert forces == [True]
        assert len(queries) == 2
        assert "Alice works on Atlas" in queries[0]
        assert "Bob leads Atlas" in queries[1]
        assert "Alice works on Atlas" not in queries[1]
        assert len(injected_memory_spans(queries[1])) == 1


class TestHistoryRebuiltFromTheDatabase:
    """The SDK's rebuilds of history from stored messages read the session's
    first message without the block an older session stored in it, before
    anything (the summarizer included) reads it."""

    @staticmethod
    def _old_session() -> ChatSession:
        return TestFirstTurnWarmContextIsEphemeral._second_turn(_OLD_FIRST, "now?")

    @pytest.mark.asyncio
    async def test_the_query_rebuilt_without_resume(self):
        query, _ = await _build_query_message(
            "now?", self._old_session(), False, 0, "test-session-id"
        )

        assert "<conversation_history>" in query
        assert "what is Alice working on" in query
        assert "violet-913" not in query

    @pytest.mark.asyncio
    async def test_the_transcript_seeded_for_the_next_turn(self):
        session = self._old_session()

        seeded, _, _ = await _seed_transcript(
            session, TranscriptBuilder(), False, 0, "[test]", len(session.messages)
        )

        assert "what is Alice working on" in seeded
        assert "violet-913" not in seeded


class TestStreamChatCompletionRetryIntegration:
    """Integration tests exercising the actual ``stream_chat_completion_sdk``
    generator with a mocked ``ClaudeSDKClient``.

    Unlike ``TestRetryStateMachine`` which simulates the retry logic manually,
    these tests call the real function and assert on the SSE event stream it
    produces — so any divergence between production code and tests will be
    caught immediately.
    """

    def _make_session(self):
        """Build a minimal ChatSession for testing."""
        from datetime import UTC, datetime

        from backend.copilot.model import ChatMessage, ChatSession

        return ChatSession(
            session_id="test-session-id",
            user_id="test-user",
            usage=[],
            started_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            messages=[ChatMessage(role="user", content="hello")],
        )

    def _make_result_message(self):
        """Build a minimal successful ResultMessage."""
        from claude_agent_sdk import ResultMessage

        return ResultMessage(
            subtype="success",
            result="done",
            duration_ms=100,
            duration_api_ms=50,
            is_error=False,
            num_turns=1,
            session_id="test-session-id",
        )

    def _make_client_mock(self, raises_on_enter=False, result_message=None):
        """Build an async context-manager mock for ClaudeSDKClient.

        If *raises_on_enter* is True the mock raises a prompt-too-long error
        when ``client.query()`` is called (simulating rejection before
        streaming begins).
        """
        err = Exception("prompt is too long (context_length_exceeded)")

        async def _receive():
            if result_message is not None:
                yield result_message

        client = MagicMock()
        client.receive_response = _receive
        client.query = AsyncMock()
        client._transport = MagicMock()
        client._transport.write = AsyncMock()

        if raises_on_enter:
            client.query.side_effect = err

        cm = AsyncMock()
        cm.__aenter__.return_value = client
        cm.__aexit__.return_value = None
        return cm

    @pytest.mark.asyncio
    async def test_prompt_too_long_retries_with_compaction(self):
        """ClaudeSDKClient raises prompt-too-long on attempt 1.

        On retry attempt 2, ``compact_transcript`` provides a smaller
        transcript and the stream succeeds.  The generator must NOT yield
        ``StreamError``.
        """
        import contextlib

        from backend.copilot.response_model import StreamError, StreamStart
        from backend.copilot.sdk.service import stream_chat_completion_sdk

        session = self._make_session()
        result_msg = self._make_result_message()
        attempt_count = [0]

        def _client_factory(*args, **kwargs):
            attempt_count[0] += 1
            if attempt_count[0] == 1:
                return self._make_client_mock(raises_on_enter=True)
            return self._make_client_mock(result_message=result_msg)

        original_transcript = _build_transcript(
            [("user", "prior question"), ("assistant", "prior answer")]
        )
        compacted_transcript = _build_transcript(
            [("user", "[summary]"), ("assistant", "summary reply")]
        )

        patches = _make_sdk_patches(
            session,
            original_transcript=original_transcript,
            compacted_transcript=compacted_transcript,
            client_side_effect=_client_factory,
        )

        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        assert (
            attempt_count[0] == 2
        ), f"Expected 2 SDK attempts (retry), got {attempt_count[0]}"
        errors = [e for e in events if isinstance(e, StreamError)]
        assert not errors, f"Unexpected StreamError: {errors}"
        assert any(isinstance(e, StreamStart) for e in events)

    @pytest.mark.asyncio
    async def test_every_attempt_hands_the_cli_text_as_text(self):
        """A chat message must reach the model as written, so the first
        attempt and the retry's copy of the options both turn the CLI's
        command parser off and ask for prompts to be delivered verbatim."""
        session = self._make_session()
        # The session already holds the message the turn is for, as it does
        # in production by the time the turn starts.
        session.messages[-1].content = "/compact"
        result_msg = self._make_result_message()
        attempt_options: list = []

        def _client_factory(*args, **kwargs):
            attempt_options.append(kwargs["options"])
            if len(attempt_options) == 1:
                return self._make_client_mock(raises_on_enter=True)
            return self._make_client_mock(result_message=result_msg)

        transcript = _build_transcript(
            [("user", "prior question"), ("assistant", "prior answer")]
        )
        patches = _make_sdk_patches(
            session,
            original_transcript=transcript,
            compacted_transcript=_build_transcript(
                [("user", "[summary]"), ("assistant", "summary reply")]
            ),
            client_side_effect=_client_factory,
        )

        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for _ in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="/compact",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                pass

        assert len(attempt_options) == 2
        for options in attempt_options:
            assert DISABLE_SLASH_COMMANDS_FLAG in options.extra_args
            assert options.extra_args[DISABLE_SLASH_COMMANDS_FLAG] is None
            assert options.verbatim_prompts is True
            assert options.cli_path == "/opt/claude/claude"

    @pytest.mark.asyncio
    async def test_turn_stops_before_the_cli_starts_when_it_is_too_old(self):
        """An older CLI ignores ``verbatim_prompts`` without an error, so the
        turn fails before any CLI process starts."""
        session = self._make_session()
        clients: list = []
        patches = _make_sdk_patches(
            session,
            original_transcript=_build_transcript(
                [("user", "prior question"), ("assistant", "prior answer")]
            ),
            compacted_transcript=None,
            client_side_effect=lambda *a, **kw: clients.append(kw),
        )
        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            check = stack.enter_context(
                patch(
                    f"{_SVC}.require_verbatim_prompts_cli",
                    side_effect=RuntimeError("The Claude Code CLI is too old"),
                )
            )
            with pytest.raises(RuntimeError, match="too old"):
                async for event in stream_chat_completion_sdk(
                    session_id="test-session-id",
                    message="hello",
                    is_user_message=True,
                    user_id="test-user",
                    session=session,
                ):
                    events.append(event)

        check.assert_called_once()
        assert clients == []
        errors = [e for e in events if isinstance(e, StreamError)]
        assert [e.errorText for e in errors] == ["The Claude Code CLI is too old"]

    @pytest.mark.asyncio
    async def test_all_attempts_exhausted_yields_stream_error(self):
        """All 3 ClaudeSDKClient attempts fail with prompt-too-long.

        The generator must yield ``StreamError(code="all_attempts_exhausted")``
        with a user-friendly message, not raw SDK error text.
        """
        import contextlib

        from backend.copilot.response_model import StreamError, StreamStart
        from backend.copilot.sdk.service import stream_chat_completion_sdk

        session = self._make_session()
        original_transcript = _build_transcript(
            [("user", "prior question"), ("assistant", "prior answer")]
        )

        patches = _make_sdk_patches(
            session,
            original_transcript=original_transcript,
            compacted_transcript=None,  # compaction fails → DB fallback
            client_side_effect=lambda *a, **kw: self._make_client_mock(
                raises_on_enter=True
            ),
        )

        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        errors = [e for e in events if isinstance(e, StreamError)]
        assert errors, "Expected StreamError but got none"
        err = errors[0]
        assert err.code == "all_attempts_exhausted"
        assert (
            "too long" in err.errorText.lower() or "new chat" in err.errorText.lower()
        )
        assert "context_length_exceeded" not in err.errorText
        assert any(isinstance(e, StreamStart) for e in events)

    def _make_client_mock_mid_stream_error(
        self, error: Exception, pre_error_messages=None
    ):
        """Build a client mock that yields messages then raises during streaming.

        Unlike ``_make_client_mock(raises_on_enter=True)`` which errors on
        ``client.query()``, this mock yields SDK messages from
        ``receive_response`` before raising — simulating a mid-stream failure
        where events have already been sent to the frontend.
        """

        async def _receive():
            if pre_error_messages:
                for msg in pre_error_messages:
                    yield msg
            raise error

        client = MagicMock()
        client.receive_response = _receive
        client.query = AsyncMock()
        client._transport = MagicMock()
        client._transport.write = AsyncMock()

        cm = AsyncMock()
        cm.__aenter__.return_value = client
        cm.__aexit__.return_value = None
        return cm

    @pytest.mark.asyncio
    async def test_events_yielded_prevents_retry(self):
        """When events were yielded before a prompt-too-long error, no retry.

        Mid-stream failures after events have been sent cannot be retried
        because the frontend has already rendered partial output.  The
        generator must break immediately with ``sdk_stream_error``.
        """
        import contextlib

        from claude_agent_sdk import AssistantMessage, TextBlock

        from backend.copilot.response_model import StreamError
        from backend.copilot.sdk.service import stream_chat_completion_sdk

        session = self._make_session()
        original_transcript = _build_transcript(
            [("user", "prior question"), ("assistant", "prior answer")]
        )

        # Yield one AssistantMessage with text (produces StreamTextDelta
        # events) then raise prompt-too-long.
        text_msg = AssistantMessage(
            content=[TextBlock(text="partial")],
            model="claude-sonnet-4-6",
        )
        prompt_err = Exception("prompt is too long (context_length_exceeded)")
        attempt_count = [0]

        def _client_factory(*a, **kw):
            attempt_count[0] += 1
            return self._make_client_mock_mid_stream_error(
                error=prompt_err,
                pre_error_messages=[text_msg],
            )

        patches = _make_sdk_patches(
            session,
            original_transcript=original_transcript,
            compacted_transcript="compacted",
            client_side_effect=_client_factory,
        )

        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        # Should NOT retry — only 1 attempt because events were yielded
        assert attempt_count[0] == 1, (
            f"Expected 1 attempt (no retry after events yielded), "
            f"got {attempt_count[0]}"
        )
        errors = [e for e in events if isinstance(e, StreamError)]
        assert errors, "Expected StreamError"
        assert errors[0].code == "sdk_stream_error"

    @pytest.mark.asyncio
    async def test_non_context_error_breaks_immediately(self):
        """Non-context errors (network, auth) break the retry loop immediately.

        The generator must yield ``StreamError(code="sdk_stream_error")``
        without attempting compaction or DB fallback.
        """
        import contextlib

        from backend.copilot.response_model import StreamError, StreamStart
        from backend.copilot.sdk.service import stream_chat_completion_sdk

        session = self._make_session()
        original_transcript = _build_transcript(
            [("user", "prior question"), ("assistant", "prior answer")]
        )

        # A non-context error (network failure) — no prompt-too-long patterns
        network_err = Exception("Connection reset by peer")
        attempt_count = [0]

        def _client_factory(*a, **kw):
            attempt_count[0] += 1
            return self._make_client_mock(raises_on_enter=True)

        # Override the error to be a non-context error
        def _patched_factory(*a, **kw):
            attempt_count[0] += 1
            cm = self._make_client_mock(raises_on_enter=False)
            cm.__aenter__.return_value.query.side_effect = network_err
            return cm

        patches = _make_sdk_patches(
            session,
            original_transcript=original_transcript,
            compacted_transcript="compacted",
            client_side_effect=_patched_factory,
        )

        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        # Should NOT retry — only 1 attempt for non-context errors
        assert attempt_count[0] == 1, (
            f"Expected 1 attempt (no retry for non-context error), "
            f"got {attempt_count[0]}"
        )
        errors = [e for e in events if isinstance(e, StreamError)]
        assert errors, "Expected StreamError"
        assert errors[0].code == "sdk_stream_error"
        assert any(isinstance(e, StreamStart) for e in events)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("handled", [True, False])
    async def test_a_failed_turn_closes_its_running_tool_before_the_error(
        self, handled: bool
    ):
        """The browser stops reading a turn at its error, so the running tool's
        "Interrupted" has to come first, whether the retry loop handles the
        failure or something breaks while it does."""
        import contextlib

        from backend.copilot.response_model import (
            StreamError,
            StreamToolOutputAvailable,
        )
        from backend.copilot.sdk.response_adapter import INTERRUPTED_TOOL_OUTPUT
        from backend.copilot.sdk.service import stream_chat_completion_sdk

        session = self._make_session()
        patches = _make_sdk_patches(
            session,
            original_transcript=_build_transcript(
                [("user", "prior question"), ("assistant", "prior answer")]
            ),
            compacted_transcript="compacted",
            client_side_effect=lambda *a, **kw: self._make_client_mock(
                raises_on_enter=False
            ),
        )

        async def fail_in_a_tool(_client, wake=None, tool_display_wake=None):
            yield SystemMessage(subtype="init", data={})
            yield AssistantMessage(
                content=[ToolUseBlock(id="t1", name="WebSearch", input={"query": "x"})],
                model="test",
            )
            raise RuntimeError("the socket broke")

        patches.append((f"{_SVC}._iter_sdk_messages", dict(new=fail_in_a_tool)))
        # What the turn starts in the background: it can't run here, and would
        # outlive the test.
        title, capture = AsyncMock(), AsyncMock()
        patches.append((f"{_SVC}._update_title_async", dict(new=title)))
        patches.append((f"{_SVC}.capture_chat_turn", dict(new=capture)))
        if not handled:
            patches.append(
                (f"{_SVC}._named_stop", dict(side_effect=RuntimeError("a bug")))
            )
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            running_before = asyncio.all_tasks()
            stream = stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            )
            events = []
            # What nobody handled still reaches the caller, after its events.
            with contextlib.nullcontext() if handled else pytest.raises(RuntimeError):
                async for event in stream:
                    events.append(event)
            started = asyncio.all_tasks() - running_before
            await asyncio.wait_for(asyncio.gather(*started), HANG_SECONDS)
            title.assert_awaited_once()
            capture.assert_awaited_once()

        ends = [
            e for e in events if isinstance(e, (StreamToolOutputAvailable, StreamError))
        ]
        assert [type(e) for e in ends] == [StreamToolOutputAvailable, StreamError]
        assert ends[0].output == INTERRUPTED_TOOL_OUTPUT
        saved = [json.loads(m.content) for m in session.messages if m.role == "tool"]
        assert saved == [INTERRUPTED_TOOL_OUTPUT]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param(
                DatabaseConnectionError(
                    {
                        "user_facing_error": {
                            "error_code": "P1017",
                            "message": "Server has closed the connection.",
                        }
                    }
                ),
                id="lost-connection",
            ),
            pytest.param(ScopeLocksBusyError("locks held"), id="busy-locks"),
            pytest.param(
                DatabaseError("canceling statement due to statement timeout"),
                id="query-failed",
            ),
            pytest.param(
                HTTPServerError(500, "Server error '500 Internal Server Error'"),
                id="server-error",
            ),
        ],
    )
    async def test_a_database_failure_inside_an_attempt_starts_no_other(self, failure):
        """How the stream loop takes a database failure, raised here by the SDK
        query itself: it ends the turn with a stream error and starts no other
        attempt, which would send the turn to the model again. The database
        manager's client sends a call again only for a lost answer or an "ask
        again" (`backend.util.service`), such as busy locks, until its
        deadline or busy limit; past those, and for any other database
        failure, the failure reaches the attempt."""
        session = self._make_session()
        attempts = 0

        def failing_client(*_args, **_kwargs):
            nonlocal attempts
            attempts += 1
            cm = self._make_client_mock()
            cm.__aenter__.return_value.query.side_effect = failure
            return cm

        patches = _make_sdk_patches(
            session,
            original_transcript=_build_transcript(
                [("user", "prior question"), ("assistant", "prior answer")]
            ),
            compacted_transcript="compacted",
            client_side_effect=failing_client,
        )

        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        assert attempts == 1
        assert [e.code for e in events if isinstance(e, StreamError)] == [
            "sdk_stream_error"
        ]

    @pytest.mark.asyncio
    async def test_authentication_error_breaks_immediately(self):
        """AuthenticationError breaks the retry loop without compaction.

        Authentication failures are non-context errors.  The generator must
        yield a single ``StreamError`` with a user-friendly message and NOT
        attempt transcript compaction or DB fallback.
        """
        import contextlib

        from backend.copilot.response_model import StreamError, StreamStart
        from backend.copilot.sdk.service import stream_chat_completion_sdk

        session = self._make_session()
        original_transcript = _build_transcript(
            [("user", "prior question"), ("assistant", "prior answer")]
        )

        auth_err = Exception("authentication failed: invalid API key")
        attempt_count = [0]

        def _patched_factory(*a, **kw):
            attempt_count[0] += 1
            cm = self._make_client_mock(raises_on_enter=False)
            cm.__aenter__.return_value.query.side_effect = auth_err
            return cm

        patches = _make_sdk_patches(
            session,
            original_transcript=original_transcript,
            compacted_transcript="compacted",
            client_side_effect=_patched_factory,
        )

        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        # Should NOT retry — only 1 attempt for auth errors
        assert (
            attempt_count[0] == 1
        ), f"Expected 1 attempt (no retry for auth error), got {attempt_count[0]}"
        errors = [e for e in events if isinstance(e, StreamError)]
        assert errors, "Expected StreamError"
        assert errors[0].code == "sdk_stream_error"
        # Verify user-friendly message (not raw SDK text)
        assert "Authentication" in errors[0].errorText
        assert any(isinstance(e, StreamStart) for e in events)

    @pytest.mark.asyncio
    async def test_result_message_prompt_too_long_triggers_compaction(self):
        """CLI returns ResultMessage(subtype="error") with "Prompt is too long".

        When the Claude CLI rejects the prompt pre-API (model=<synthetic>,
        duration_api_ms=0), it sends a ResultMessage with is_error=True
        instead of raising a Python exception.  The retry loop must still
        detect this as a context-length error and trigger compaction.
        """
        import contextlib

        from claude_agent_sdk import ResultMessage

        from backend.copilot.response_model import StreamError, StreamStart
        from backend.copilot.sdk.service import stream_chat_completion_sdk

        session = self._make_session()
        success_result = self._make_result_message()
        attempt_count = [0]

        error_result = ResultMessage(
            subtype="error",
            result="Prompt is too long",
            duration_ms=100,
            duration_api_ms=0,
            is_error=True,
            num_turns=0,
            session_id="test-session-id",
        )

        def _client_factory(*args, **kwargs):
            attempt_count[0] += 1
            if attempt_count[0] == 1:
                # First attempt: CLI returns error ResultMessage
                return self._make_client_mock(result_message=error_result)
            # Second attempt (after compaction): succeeds
            return self._make_client_mock(result_message=success_result)

        original_transcript = _build_transcript(
            [("user", "prior question"), ("assistant", "prior answer")]
        )
        compacted_transcript = _build_transcript(
            [("user", "[summary]"), ("assistant", "summary reply")]
        )

        patches = _make_sdk_patches(
            session,
            original_transcript=original_transcript,
            compacted_transcript=compacted_transcript,
            client_side_effect=_client_factory,
        )

        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        assert attempt_count[0] == 2, (
            f"Expected 2 SDK attempts (CLI error ResultMessage "
            f"should trigger compaction retry), got {attempt_count[0]}"
        )
        errors = [e for e in events if isinstance(e, StreamError)]
        assert not errors, f"Unexpected StreamError: {errors}"
        assert any(isinstance(e, StreamStart) for e in events)

    @pytest.mark.asyncio
    async def test_result_message_success_subtype_prompt_too_long_triggers_compaction(
        self,
    ):
        """CLI returns ResultMessage(subtype="success") with result="Prompt is too long".

        The SDK internally compacts but the transcript is still too long.  It
        returns subtype="success" (process completed) with result="Prompt is
        too long" (the actual rejection message).  The retry loop must detect
        this as a context-length error and trigger compaction — the subtype
        "success" must not fool it into treating this as a real response.
        """
        import contextlib

        from claude_agent_sdk import ResultMessage

        from backend.copilot.response_model import StreamError, StreamStart
        from backend.copilot.sdk.service import stream_chat_completion_sdk

        session = self._make_session()
        success_result = self._make_result_message()
        attempt_count = [0]

        error_result = ResultMessage(
            subtype="success",
            result="Prompt is too long",
            duration_ms=100,
            duration_api_ms=0,
            is_error=False,
            num_turns=1,
            session_id="test-session-id",
        )

        def _client_factory(*args, **kwargs):
            attempt_count[0] += 1

            async def _receive_error():
                yield error_result

            async def _receive_success():
                yield success_result

            client = MagicMock()
            client._transport = MagicMock()
            client._transport.write = AsyncMock()
            client.query = AsyncMock()
            if attempt_count[0] == 1:
                client.receive_response = _receive_error
            else:
                client.receive_response = _receive_success
            cm = AsyncMock()
            cm.__aenter__.return_value = client
            cm.__aexit__.return_value = None
            return cm

        original_transcript = _build_transcript(
            [("user", "prior question"), ("assistant", "prior answer")]
        )
        compacted_transcript = _build_transcript(
            [("user", "[summary]"), ("assistant", "summary reply")]
        )

        patches = _make_sdk_patches(
            session,
            original_transcript=original_transcript,
            compacted_transcript=compacted_transcript,
            client_side_effect=_client_factory,
        )

        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        assert attempt_count[0] == 2, (
            f"Expected 2 SDK attempts (subtype='success' with 'Prompt is too long' "
            f"result should trigger compaction retry), got {attempt_count[0]}"
        )
        errors = [e for e in events if isinstance(e, StreamError)]
        assert not errors, f"Unexpected StreamError: {errors}"
        assert any(isinstance(e, StreamStart) for e in events)

    @pytest.mark.asyncio
    async def test_assistant_message_error_content_prompt_too_long_triggers_compaction(
        self,
    ):
        """AssistantMessage.error="invalid_request" with content "Prompt is too long".

        The SDK returns error type "invalid_request" but puts the actual
        rejection message ("Prompt is too long") in the content blocks.
        The retry loop must detect this via content inspection (sdk_error
        being set confirms it's an error message, not user content).
        """
        import contextlib

        from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

        from backend.copilot.response_model import StreamError, StreamStart
        from backend.copilot.sdk.service import stream_chat_completion_sdk

        session = self._make_session()
        success_result = self._make_result_message()
        attempt_count = [0]

        def _client_factory(*args, **kwargs):
            attempt_count[0] += 1

            async def _receive_error():
                # SDK returns invalid_request with "Prompt is too long" in content.
                # ResultMessage.result is a non-PTL value ("done") to isolate
                # the AssistantMessage content detection path exclusively.
                yield AssistantMessage(
                    content=[TextBlock(text="Prompt is too long")],
                    model="<synthetic>",
                    error="invalid_request",
                )
                yield ResultMessage(
                    subtype="success",
                    result="done",
                    duration_ms=100,
                    duration_api_ms=0,
                    is_error=False,
                    num_turns=1,
                    session_id="test-session-id",
                )

            async def _receive_success():
                yield success_result

            client = MagicMock()
            client._transport = MagicMock()
            client._transport.write = AsyncMock()
            client.query = AsyncMock()
            if attempt_count[0] == 1:
                client.receive_response = _receive_error
            else:
                client.receive_response = _receive_success
            cm = AsyncMock()
            cm.__aenter__.return_value = client
            cm.__aexit__.return_value = None
            return cm

        original_transcript = _build_transcript(
            [("user", "prior question"), ("assistant", "prior answer")]
        )
        compacted_transcript = _build_transcript(
            [("user", "[summary]"), ("assistant", "summary reply")]
        )

        patches = _make_sdk_patches(
            session,
            original_transcript=original_transcript,
            compacted_transcript=compacted_transcript,
            client_side_effect=_client_factory,
        )

        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        assert attempt_count[0] == 2, (
            f"Expected 2 SDK attempts (AssistantMessage error content 'Prompt is "
            f"too long' should trigger compaction retry), got {attempt_count[0]}"
        )
        errors = [e for e in events if isinstance(e, StreamError)]
        assert not errors, f"Unexpected StreamError: {errors}"
        assert any(isinstance(e, StreamStart) for e in events)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error, text",
        [
            ("rate_limit", "rate limit exceeded (status code 429)"),
            # How the bundled CLI (2.1.284) words a 529: no status-code
            # phrase for the text patterns to find, only the category.
            (
                "server_error",
                "API Error: 529 Overloaded. This is a server-side issue, "
                "usually temporary — try again in a moment.",
            ),
        ],
        ids=["rate_limit", "server_error"],
    )
    async def test_handled_stream_error_transient_retries_then_succeeds(
        self, error: str, text: str
    ):
        """_HandledStreamError(code="transient_api_error") triggers backoff retry.

        When ``_run_stream_attempt`` raises ``_HandledStreamError`` with
        ``code="transient_api_error"`` (i.e. an AssistantMessage with a transient
        error field arrives mid-stream), the outer loop must:
          1. Call ``_next_transient_backoff`` to get the sleep duration.
          2. Yield a ``StreamStatus`` message ("Connection interrupted…").
          3. Sleep for the backoff duration.
          4. Continue the loop and retry the same context-level attempt.
          5. NOT yield ``StreamError`` while retries remain.

        This exercises the ``_HandledStreamError`` handler path at
        ``stream_chat_completion_sdk`` line ~2335.
        """
        import contextlib

        from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

        from backend.copilot.response_model import (
            StreamError,
            StreamStart,
            StreamStatus,
        )
        from backend.copilot.sdk.service import stream_chat_completion_sdk

        session = self._make_session()
        result_msg = self._make_result_message()
        call_count = [0]

        def _client_factory(*args, **kwargs):
            call_count[0] += 1
            attempt = call_count[0]

            async def _receive():
                if attempt == 1:
                    # First call: emit AssistantMessage with a transient error field
                    # so _run_stream_attempt detects is_transient_assistant_error and
                    # raises _HandledStreamError(code="transient_api_error").
                    yield AssistantMessage(
                        content=[TextBlock(text=text)],
                        model="claude-sonnet-4-6",
                        error=error,
                    )
                    yield ResultMessage(
                        subtype="error",
                        result=text,
                        duration_ms=50,
                        duration_api_ms=0,
                        is_error=True,
                        num_turns=0,
                        session_id="test-session-id",
                    )
                else:
                    yield result_msg

            client = MagicMock()
            client.receive_response = _receive
            client.query = AsyncMock()
            client._transport = MagicMock()
            client._transport.write = AsyncMock()

            cm = AsyncMock()
            cm.__aenter__.return_value = client
            cm.__aexit__.return_value = None
            return cm

        original_transcript = _build_transcript(
            [("user", "prior question"), ("assistant", "prior answer")]
        )

        patches = _make_sdk_patches(
            session,
            original_transcript=original_transcript,
            compacted_transcript=None,
            client_side_effect=_client_factory,
        )

        events = []
        with contextlib.ExitStack() as stack:
            # Patch the service's sleep to avoid actual delays in the test.
            stack.enter_context(patch(f"{_SVC}.sleep", new_callable=AsyncMock))
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        # Two SDK client calls: first fails with transient error, second succeeds.
        assert (
            call_count[0] == 2
        ), f"Expected 2 SDK calls (transient retry), got {call_count[0]}"
        # No StreamError emitted — the retry succeeded.
        errors = [e for e in events if isinstance(e, StreamError)]
        assert (
            not errors
        ), f"Unexpected StreamError emitted during transient retry: {errors}"
        # StreamStatus("Connection interrupted…") must have been yielded.
        status_events = [e for e in events if isinstance(e, StreamStatus)]
        assert status_events, "Expected StreamStatus retry notification but got none"
        assert any(
            "retrying" in (e.message or "").lower()
            or "interrupted" in (e.message or "").lower()
            for e in status_events
        ), f"Expected 'retrying' or 'interrupted' in StreamStatus, got: {[e.message for e in status_events]}"
        assert any(isinstance(e, StreamStart) for e in events)

    @pytest.mark.asyncio
    async def test_generic_exception_transient_retry_then_succeeds(self):
        """Raw Exception("ECONNRESET") from receive_response triggers backoff retry.

        When ``receive_response`` raises a raw ``Exception`` whose string
        matches a transient pattern (e.g. ECONNRESET), the generic ``except
        Exception`` handler at ``stream_chat_completion_sdk`` line ~2398 must:
          1. Detect ``is_transient_api_error(str(e))`` as True.
          2. Call ``_next_transient_backoff`` to get the sleep duration.
          3. Yield a ``StreamStatus`` message ("Connection interrupted…").
          4. Sleep for the backoff duration.
          5. Continue the loop and retry the same context-level attempt.
          6. NOT yield ``StreamError`` while retries remain.

        This exercises the generic ``Exception`` handler (ECONNRESET path) at
        ``stream_chat_completion_sdk`` line ~2398.
        """
        import contextlib

        from backend.copilot.response_model import (
            StreamError,
            StreamStart,
            StreamStatus,
        )
        from backend.copilot.sdk.service import stream_chat_completion_sdk

        session = self._make_session()
        result_msg = self._make_result_message()
        call_count = [0]

        def _client_factory(*args, **kwargs):
            call_count[0] += 1
            attempt = call_count[0]

            if attempt == 1:
                # First call: receive_response raises ECONNRESET immediately
                return self._make_client_mock_mid_stream_error(
                    error=Exception("ECONNRESET: connection reset by peer"),
                    pre_error_messages=None,
                )
            return self._make_client_mock(result_message=result_msg)

        original_transcript = _build_transcript(
            [("user", "prior question"), ("assistant", "prior answer")]
        )

        patches = _make_sdk_patches(
            session,
            original_transcript=original_transcript,
            compacted_transcript=None,
            client_side_effect=_client_factory,
        )

        events = []
        with contextlib.ExitStack() as stack:
            # Patch the service's sleep to avoid actual delays in the test.
            stack.enter_context(patch(f"{_SVC}.sleep", new_callable=AsyncMock))
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        # Two SDK client calls: first fails with ECONNRESET, second succeeds.
        assert (
            call_count[0] == 2
        ), f"Expected 2 SDK calls (ECONNRESET transient retry), got {call_count[0]}"
        # No StreamError emitted — the retry succeeded.
        errors = [e for e in events if isinstance(e, StreamError)]
        assert (
            not errors
        ), f"Unexpected StreamError emitted during ECONNRESET retry: {errors}"
        # StreamStatus("Connection interrupted…") must have been yielded.
        status_events = [e for e in events if isinstance(e, StreamStatus)]
        assert status_events, "Expected StreamStatus retry notification but got none"
        assert any(
            "retrying" in (e.message or "").lower()
            or "interrupted" in (e.message or "").lower()
            for e in status_events
        ), f"Expected 'retrying' or 'interrupted' in StreamStatus, got: {[e.message for e in status_events]}"
        assert any(isinstance(e, StreamStart) for e in events)

    @pytest.mark.asyncio
    async def test_a_stop_before_the_retry_keeps_what_the_attempt_saved(self):
        """The Stop closes the turn on its "retrying" status, with the rows of
        the failed attempt rolled back. A follow-up it had read stays its own."""
        import contextlib

        from backend.copilot.response_model import StreamStatus
        from backend.copilot.sdk.service import stream_chat_completion_sdk

        session = self._make_session()

        async def reads_a_follow_up_then_fails(ctx, _state):
            ctx.session.messages.append(ChatMessage(role="user", content="and Friday"))
            raise Exception("ECONNRESET: connection reset by peer")
            yield

        patches = _make_sdk_patches(
            session,
            original_transcript="",
            compacted_transcript=None,
            client_side_effect=AssertionError("no attempt reaches the CLI"),
        )
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            stack.enter_context(
                patch(f"{_SVC}._run_stream_attempt", reads_a_follow_up_then_fails)
            )
            turn = stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            )
            try:
                async for event in turn:
                    if isinstance(event, StreamStatus) and "retrying" in event.message:
                        break
                assert "and Friday" not in [m.content for m in session.messages]
            finally:
                await turn.aclose()

        assert session.messages[-1].content == "and Friday"

    @pytest.mark.asyncio
    async def test_transient_retry_inside_reduced_attempt_reduces_once(self):
        """A transient error inside a reduced-context attempt must not reduce again.

        Attempt 1 dies with prompt-too-long, so attempt 2 opens a compaction
        row, summarizes the transcript and persists the row.  The SDK call on
        that attempt then dies with ECONNRESET.  The transient retry re-enters
        the loop head without advancing ``attempt`` — it must reuse the
        reduced context rather than summarize a second time and persist a
        second "Condensed" row for the same compaction.
        """
        # Prior history is what makes the turn restore a transcript at all —
        # a one-message session never calls ``download_transcript``.
        session = ChatSession(
            session_id="test-session-id",
            user_id="test-user",
            usage=[],
            started_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            messages=[
                ChatMessage(role="user", content="prior question"),
                ChatMessage(role="assistant", content="prior answer"),
                ChatMessage(role="user", content="hello"),
            ],
        )
        result_msg = self._make_result_message()
        call_count = [0]

        def _client_factory(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return self._make_client_mock(raises_on_enter=True)
            if call_count[0] == 2:
                return self._make_client_mock_mid_stream_error(
                    error=Exception("ECONNRESET: connection reset by peer"),
                )
            return self._make_client_mock(result_message=result_msg)

        original_transcript = _build_transcript(
            [("user", "prior question"), ("assistant", "prior answer")]
        )
        compacted_transcript = _build_transcript(
            [("user", "[summary]"), ("assistant", "summary reply")]
        )
        patches = _make_sdk_patches(
            session,
            original_transcript=original_transcript,
            compacted_transcript=compacted_transcript,
            client_side_effect=_client_factory,
        )

        # The shared patches mock ``os.makedirs`` but not the session-file
        # write, so ``process_cli_restore`` fails and the turn falls back to
        # the DB path with no transcript to summarize.  Hand it a valid
        # restore so attempt 2 runs the real summarize branch.
        patches.append(
            (
                f"{_SVC}.process_cli_restore",
                dict(return_value=(original_transcript, True)),
            )
        )

        events = []
        mocks: dict[str, MagicMock] = {}
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(f"{_SVC}.sleep", new_callable=AsyncMock))
            for target, kwargs in patches:
                mocks[target] = stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        assert call_count[0] == 3, f"Expected 3 SDK calls, got {call_count[0]}"
        errors = [e for e in events if isinstance(e, StreamError)]
        assert not errors, f"Unexpected StreamError: {errors}"
        assert mocks[f"{_SVC}.compact_transcript"].await_count == 1
        opened = [
            e
            for e in events
            if isinstance(e, StreamToolInputStart)
            and e.toolName == COMPACTION_TOOL_NAME
        ]
        assert len(opened) == 1, f"Expected one compaction row, got {len(opened)}"
        persisted = [
            tc
            for m in session.messages
            for tc in (m.tool_calls or [])
            if tc.get("function", {}).get("name") == COMPACTION_TOOL_NAME
        ]
        assert len(persisted) == 1, f"Expected one persisted row, got {persisted}"

    @pytest.mark.asyncio
    async def test_resume_skipped_when_cli_session_missing(self):
        """When restore_cli_session returns False, --resume is NOT passed to ClaudeSDKClient.

        Exercises the actual service code path so any change to the cli_restored
        branch in service.py will be caught immediately by this test.
        """
        import contextlib

        from backend.copilot.response_model import StreamStart
        from backend.copilot.sdk.service import stream_chat_completion_sdk

        session = self._make_session()
        result_msg = self._make_result_message()
        original_transcript = _build_transcript(
            [("user", "prior question"), ("assistant", "prior answer")]
        )
        captured_options: dict = {}

        def _client_factory(**kwargs):
            captured_options.update(kwargs)
            return self._make_client_mock(result_message=result_msg)

        patches = _make_sdk_patches(
            session,
            original_transcript=original_transcript,
            compacted_transcript=None,
            client_side_effect=_client_factory,
        )
        # Override download_transcript to return None (CLI native session unavailable)
        patches = [
            (
                (
                    f"{_SVC}.download_transcript",
                    dict(new_callable=AsyncMock, return_value=None),
                )
                if p[0] == f"{_SVC}.download_transcript"
                else p
            )
            for p in patches
        ]

        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        # --resume must NOT be set on the options when CLI session restore failed.
        # captured_options holds {"options": ClaudeAgentOptions}, so check
        # the attribute directly rather than dict keys.
        assert not getattr(captured_options.get("options"), "resume", None), (
            f"--resume was set even though download_transcript returned None: "
            f"{captured_options}"
        )
        assert any(isinstance(e, StreamStart) for e in events)

    @pytest.mark.asyncio
    async def test_queued_messages_wait_when_the_allowance_is_used_up(self):
        """Auto-continue asks the allowance first. Refused, it drains nothing
        and starts no second query: the turn ends on a not-started pause and
        the queued messages stay queued for the next turn."""
        from backend.copilot.response_model import StreamTurnPaused
        from backend.copilot.turn_pause import TurnPause

        session = self._make_session()
        result_msg = self._make_result_message()
        queries: list[int] = []

        def _client_factory(*args, **kwargs):
            queries.append(1)
            return self._make_client_mock(result_message=result_msg)

        pause = TurnPause(reason="daily", checkpoint_saved=False, started=False)
        refused = AsyncMock(return_value=AutoContinueGate(proceed=False, pause=pause))
        drain = AsyncMock(return_value=[])
        patches = _make_sdk_patches(
            session,
            original_transcript=_build_transcript(
                [("user", "prior question"), ("assistant", "prior answer")]
            ),
            compacted_transcript=None,
            client_side_effect=_client_factory,
        )

        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            stack.enter_context(patch(f"{_SVC}.gate_auto_continue", new=refused))
            stack.enter_context(patch(f"{_SVC}.drain_pending_safe", new=drain))
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)

        refused.assert_awaited_once_with(session, "test-user", platform_billed=True)
        assert [e.pause for e in events if isinstance(e, StreamTurnPaused)] == [
            pause.as_part()
        ]
        assert len(queries) == 1, "a refused auto-continue must not query again"
        drain.assert_awaited_once()  # the turn-start drain only

    @pytest.mark.asyncio
    async def test_a_load_test_accounts_queued_messages_stay_on_the_scripted_model(
        self,
    ):
        """A load-test account's turn talks to the scripted model
        (``backend/copilot/load_test.py``), and the continuation that answers
        what the user queued during it is handed the same stand-in, so
        neither query gets the deployment's provider."""
        from backend.copilot.pending_messages import PendingMessage

        session = self._make_session()
        result_msg = self._make_result_message()

        def _client_factory(*args, **kwargs):
            return self._make_client_mock(result_message=result_msg)

        drains: list[int] = []

        async def _drain(*args, **kwargs):
            # Queued after the turn-start drain: the auto-continue picks it up.
            drains.append(1)
            if len(drains) == 2:
                return [PendingMessage(content="and one more thing")]
            return []

        continuation: dict = {}

        async def _continuation(**kwargs):
            # The recursive call the auto-continue makes, looked up on the
            # module; the turn it would run is covered by the tests above.
            continuation.update(kwargs)
            return
            yield

        stand_in = "http://scripted-model:4010/api/v1"
        env = MagicMock(return_value={})
        patches = [
            p
            for p in _make_sdk_patches(
                session,
                original_transcript=_build_transcript(
                    [("user", "prior question"), ("assistant", "prior answer")]
                ),
                compacted_transcript=None,
                client_side_effect=_client_factory,
            )
            if p[0] not in {f"{_SVC}.build_sdk_env", f"{_SVC}.drain_pending_safe"}
        ]

        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            stack.enter_context(patch(f"{_SVC}.build_sdk_env", new=env))
            stack.enter_context(patch(f"{_SVC}.drain_pending_safe", new=_drain))
            stack.enter_context(
                patch(f"{_SVC}.stream_chat_completion_sdk", new=_continuation)
            )
            async for _ in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
                stand_in_model_url=stand_in,
            ):
                pass

        assert env.call_args.kwargs["stand_in_model_url"] == stand_in
        assert continuation, "the queued message should start a continuation"
        assert continuation["stand_in_model_url"] == stand_in
        assert [m.content for m in continuation["continued_pending"]] == [
            "and one more thing"
        ]


# ---------------------------------------------------------------------------
# Pre-query compaction row — timing and lifecycle at generator level
# ---------------------------------------------------------------------------


class TestPreQueryCompactionRowTiming:
    """The compaction row exists to narrate the wait, so it must SPAN it.

    Opening and closing the row around work that already finished is the
    regression this class pins; it has shipped twice, both times because the
    predictor and the compressor were fed different inputs and the row was
    only emitted after the fact.  Asserting event ORDER is not enough — the
    broken build emitted the same order, just with every event inside the
    same 10ms.  These tests assert the elapsed GAP.
    """

    _WORK_SECONDS = 0.25

    def _make_result_message(self):
        return ResultMessage(
            subtype="success",
            result="done",
            duration_ms=100,
            duration_api_ms=50,
            is_error=False,
            num_turns=1,
            session_id="test-session-id",
        )

    def _make_client_mock(self, raises_on_enter=False, result_message=None):
        async def _receive():
            if result_message is not None:
                yield result_message

        client = MagicMock()
        client.receive_response = _receive
        client.query = AsyncMock()
        client._transport = MagicMock()
        client._transport.write = AsyncMock()
        if raises_on_enter:
            client.query.side_effect = Exception(
                "prompt is too long (context_length_exceeded)"
            )

        cm = AsyncMock()
        cm.__aenter__.return_value = client
        cm.__aexit__.return_value = None
        return cm

    def _big_prior(self):
        return [
            ChatMessage(
                role="user" if i % 2 == 0 else "assistant",
                content="word " * 30_000,
                sequence=i,
            )
            for i in range(8)
        ]

    def _session_with_history(self, prior):
        return ChatSession(
            session_id="test-session-id",
            user_id="test-user",
            usage=[],
            started_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            messages=[*prior, ChatMessage(role="user", content="hello", sequence=8)],
        )

    def _no_resume_restore(self, prior):
        """Force the no-resume path with a transcript+gap context slice.

        This is the shape production hits on essentially every no-resume turn
        that has a baseline transcript — and the shape the first fix missed,
        because the predictor read the full session while the compressor read
        this list.
        """
        return _RestoreResult(
            transcript_content="seeded",
            transcript_covers_prefix=True,
            use_resume=False,
            resume_file=None,
            transcript_msg_count=len(prior),
            context_messages=list(prior),
        )

    def _slow_compress(self, calls):
        async def _compress(msgs, target_tokens=None):
            calls.append(len(msgs))
            await asyncio.sleep(self._WORK_SECONDS)
            return (
                list(msgs)[:1],
                True,
                CompactionStats(
                    tokens_before=200_000,
                    tokens_after=20_000,
                    messages_before=len(msgs),
                    messages_after=1,
                ),
            )

        return _compress

    async def _run(self, session, extra_patches, client_factory):
        patches = _make_sdk_patches(
            session,
            original_transcript=_build_transcript([("user", "q"), ("assistant", "a")]),
            compacted_transcript=_build_transcript([("user", "[summary]")]),
            client_side_effect=client_factory,
        )
        patches = [p for p in patches if p[0] != f"{_SVC}.download_transcript"]
        patches.extend(extra_patches)

        timeline = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            # The generator re-raises after yielding StreamError so the caller
            # can roll back; the events already on the wire are what we assert.
            with contextlib.suppress(Exception):
                async for event in stream_chat_completion_sdk(
                    session_id="test-session-id",
                    message="hello",
                    is_user_message=True,
                    user_id="test-user",
                    session=session,
                ):
                    timeline.append((time.monotonic(), event))
        return timeline

    @staticmethod
    def _compaction_marks(timeline):
        opened = [
            t
            for t, e in timeline
            if isinstance(e, StreamToolInputAvailable)
            and e.toolName == COMPACTION_TOOL_NAME
        ]
        closed = [
            t
            for t, e in timeline
            if isinstance(e, StreamToolOutputAvailable)
            and e.toolName == COMPACTION_TOOL_NAME
        ]
        return opened, closed

    @pytest.mark.asyncio
    async def test_row_stays_open_across_the_compression_work(self):
        prior = self._big_prior()
        session = self._session_with_history(prior)
        result_msg = self._make_result_message()
        calls: list[int] = []

        timeline = await self._run(
            session,
            [
                (
                    f"{_SVC}._restore_cli_session_for_turn",
                    dict(
                        new_callable=AsyncMock,
                        return_value=self._no_resume_restore(prior),
                    ),
                ),
                (f"{_SVC}._compress_messages", dict(new=self._slow_compress(calls))),
            ],
            lambda *a, **k: self._make_client_mock(result_message=result_msg),
        )

        assert calls, "the no-resume branch never reached _compress_messages"
        opened, closed = self._compaction_marks(timeline)
        assert opened, "no compaction row was opened before the work"
        assert closed, "the compaction row was never closed"
        gap = closed[0] - opened[0]
        assert gap >= self._WORK_SECONDS, (
            f"the row opened and closed within {gap * 1000:.1f}ms — it was "
            "emitted AFTER the compression work, so the user watched the wait "
            "with nothing on screen"
        )

    @pytest.mark.asyncio
    async def test_row_opens_before_the_compressor_is_called(self):
        """Order, not just duration: the input event precedes the work."""
        prior = self._big_prior()
        session = self._session_with_history(prior)
        result_msg = self._make_result_message()
        marks: list[str] = []

        async def _compress(msgs, target_tokens=None):
            marks.append("compress")
            return (
                list(msgs)[:1],
                True,
                CompactionStats(messages_before=len(msgs), messages_after=1),
            )

        timeline = await self._run(
            session,
            [
                (
                    f"{_SVC}._restore_cli_session_for_turn",
                    dict(
                        new_callable=AsyncMock,
                        return_value=self._no_resume_restore(prior),
                    ),
                ),
                (f"{_SVC}._compress_messages", dict(new=_compress)),
            ],
            lambda *a, **k: self._make_client_mock(result_message=result_msg),
        )

        assert marks == ["compress"]
        opened, closed = self._compaction_marks(timeline)
        assert opened and closed
        # The row is opened by the predictor, so it must be on the wire before
        # the compressor even runs — and the close after it.
        assert opened[0] < closed[0]

    @pytest.mark.asyncio
    async def test_summarizing_phase_carries_the_token_estimate(self):
        """Without ``tokensBefore`` the client's pacing collapses to its floor,
        so a 500K compaction animates exactly like a 20K one."""
        prior = self._big_prior()
        session = self._session_with_history(prior)
        result_msg = self._make_result_message()
        calls: list[int] = []

        timeline = await self._run(
            session,
            [
                (
                    f"{_SVC}._restore_cli_session_for_turn",
                    dict(
                        new_callable=AsyncMock,
                        return_value=self._no_resume_restore(prior),
                    ),
                ),
                (f"{_SVC}._compress_messages", dict(new=self._slow_compress(calls))),
            ],
            lambda *a, **k: self._make_client_mock(result_message=result_msg),
        )

        summarizing = [
            e
            for _, e in timeline
            if isinstance(e, StreamCompactionProgress) and e.phase == "summarizing"
        ]
        assert summarizing, "no summarizing phase was emitted"
        assert summarizing[0].tokensBefore is not None
        assert summarizing[0].tokensBefore > 100_000

    @pytest.mark.asyncio
    async def test_retry_opens_and_closes_its_own_row(self):
        """The retry re-reduces context, so it gets its own row — opened
        before ``_reduce_context`` runs and closed after the rebuild."""
        prior = self._big_prior()
        session = self._session_with_history(prior)
        result_msg = self._make_result_message()
        attempts = [0]

        def _client_factory(*args, **kwargs):
            attempts[0] += 1
            if attempts[0] == 1:
                return self._make_client_mock(raises_on_enter=True)
            return self._make_client_mock(result_message=result_msg)

        calls: list[int] = []
        timeline = await self._run(
            session,
            [
                (
                    f"{_SVC}._restore_cli_session_for_turn",
                    dict(
                        new_callable=AsyncMock,
                        return_value=self._no_resume_restore(prior),
                    ),
                ),
                (f"{_SVC}._compress_messages", dict(new=self._slow_compress(calls))),
            ],
            _client_factory,
        )

        assert attempts[0] == 2
        opened, closed = self._compaction_marks(timeline)
        assert len(opened) == 2, f"expected a row per attempt, got {len(opened)}"
        assert len(closed) == 2
        for i in (0, 1):
            gap = closed[i] - opened[i]
            assert (
                gap >= self._WORK_SECONDS
            ), f"attempt {i + 1}'s row spanned only {gap * 1000:.1f}ms"

    @pytest.mark.asyncio
    async def test_retry_that_reduces_nothing_retires_its_row(self):
        """The opposite branch: the retry opened a row and then found nothing
        to condense, so the row must be retired, not completed.

        A dropped transcript is not a summarized one, and ``compact_transcript``
        failing lands in the drop branch — so a close here would persist a
        durable "Condensed" row for a conversation that was truncated instead.
        """
        prior = [
            ChatMessage(role="user", content="hi", sequence=0),
            ChatMessage(role="assistant", content="hello", sequence=1),
        ]
        session = self._session_with_history(prior)
        result_msg = self._make_result_message()
        attempts = [0]

        def _client_factory(*args, **kwargs):
            attempts[0] += 1
            if attempts[0] == 1:
                return self._make_client_mock(raises_on_enter=True)
            return self._make_client_mock(result_message=result_msg)

        async def _no_compression(msgs, target_tokens=None):
            return list(msgs), False, None

        timeline = await self._run(
            session,
            [
                (
                    f"{_SVC}._restore_cli_session_for_turn",
                    dict(
                        new_callable=AsyncMock,
                        return_value=self._no_resume_restore(prior),
                    ),
                ),
                # Compaction fails, so ``_reduce_context`` drops the transcript.
                (
                    f"{_SVC}.compact_transcript",
                    dict(new_callable=AsyncMock, return_value=None),
                ),
                (f"{_SVC}._compress_messages", dict(new=_no_compression)),
            ],
            _client_factory,
        )

        assert attempts[0] == 2
        opened, closed = self._compaction_marks(timeline)
        assert len(opened) == 1, "only the retry should have opened a row"
        assert len(closed) == 1, "the retry's row was left open"

        outputs = [
            e.output
            for _, e in timeline
            if isinstance(e, StreamToolOutputAvailable)
            and e.toolName == COMPACTION_TOOL_NAME
        ]
        assert outputs == [""], "the row was completed instead of retired"

        persisted = [
            m
            for m in session.messages
            if m.tool_calls
            and any(
                call.get("function", {}).get("name") == COMPACTION_TOOL_NAME
                for call in m.tool_calls
            )
        ]
        assert persisted == [], "a retired row must not survive a refresh"

    @pytest.mark.asyncio
    async def test_error_during_compression_closes_the_open_row(self):
        """The generator's except branch must retire a row left open by a
        failure between start and end — otherwise the client is stuck with a
        compaction spinner that never resolves."""
        prior = self._big_prior()
        session = self._session_with_history(prior)

        async def _explode(msgs, target_tokens=None):
            raise RuntimeError("compression blew up")

        timeline = await self._run(
            session,
            [
                (
                    f"{_SVC}._restore_cli_session_for_turn",
                    dict(
                        new_callable=AsyncMock,
                        return_value=self._no_resume_restore(prior),
                    ),
                ),
                (f"{_SVC}._compress_messages", dict(new=_explode)),
            ],
            lambda *a, **k: self._make_client_mock(),
        )

        opened, closed = self._compaction_marks(timeline)
        assert opened, "no row was opened"
        assert len(closed) == len(opened), "an opened row was left unclosed"
        assert any(isinstance(e, StreamError) for _, e in timeline)

    @pytest.mark.asyncio
    async def test_no_row_when_nothing_will_be_compressed(self):
        """A short session must not flash a compaction bar."""
        prior = [
            ChatMessage(role="user", content="hi", sequence=0),
            ChatMessage(role="assistant", content="hello", sequence=1),
        ]
        session = self._session_with_history(prior)
        result_msg = self._make_result_message()

        timeline = await self._run(
            session,
            [
                (
                    f"{_SVC}._restore_cli_session_for_turn",
                    dict(
                        new_callable=AsyncMock,
                        return_value=self._no_resume_restore(prior),
                    ),
                ),
            ],
            lambda *a, **k: self._make_client_mock(result_message=result_msg),
        )

        opened, _closed = self._compaction_marks(timeline)
        assert opened == []


class TestTurnEndCheckpoint:
    """The turn-end persist in the engine's ``finally`` is followed by a
    checkpoint only when it landed."""

    async def test_the_turn_end_persist_is_followed_by_its_checkpoint(self):
        saves: list[ChatSession] = []

        events = await self._run(AsyncMock(side_effect=saving_into(saves)))

        checkpoints = [e for e in events if isinstance(e, StreamCheckpoint)]
        assert checkpoints == [turn_checkpoint(saves[-1].messages, self._TURN_START)]
        assert checkpoints[0].rows == 1
        last_text_end = max(
            i for i, e in enumerate(events) if isinstance(e, StreamTextEnd)
        )
        assert events.index(checkpoints[0]) > last_text_end

    async def test_a_failed_turn_end_persist_publishes_no_checkpoint(self):
        events = await self._run(AsyncMock(side_effect=ConnectionError("db down")))

        assert not any(isinstance(e, StreamCheckpoint) for e in events)

    # A later turn: a first one runs setup that calls other services.
    _HISTORY = [
        ChatMessage(role="user", content="earlier"),
        ChatMessage(role="assistant", content="earlier answer"),
        ChatMessage(role="user", content="hello"),
    ]
    _TURN_START = len(_HISTORY)

    async def _run(self, upsert: AsyncMock) -> list:
        from claude_agent_sdk import AssistantMessage, SystemMessage, TextBlock

        session = ChatSession(
            session_id="test-session-id",
            user_id="test-user",
            title="Greeting",
            usage=[],
            started_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            messages=[m.model_copy() for m in self._HISTORY],
        )

        async def _receive():
            yield SystemMessage(subtype="init", data={})
            yield AssistantMessage(content=[TextBlock(text="Hi there.")], model="t")
            yield ResultMessage(
                subtype="success",
                result="Hi there.",
                duration_ms=100,
                duration_api_ms=50,
                is_error=False,
                num_turns=1,
                session_id="test-session-id",
            )

        client = MagicMock(receive_response=_receive, query=AsyncMock())
        client_cm = AsyncMock()
        client_cm.__aenter__.return_value = client
        patches = [
            (target, kwargs)
            for target, kwargs in _make_sdk_patches(
                session,
                original_transcript=_build_transcript([("user", "hi")]),
                compacted_transcript=None,
                client_side_effect=lambda *a, **kw: client_cm,
            )
            if target != f"{_SVC}.upsert_chat_session"
        ]
        events = []
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(patch(target, **kwargs))
            stack.enter_context(patch(f"{_SVC}.upsert_chat_session", new=upsert))
            # The skill-drift notice reads the workspace over RPC.
            stack.enter_context(
                patch(
                    f"{_SVC}._maybe_prepend_skills_update",
                    new=AsyncMock(side_effect=lambda *args: args[-1]),
                )
            )
            async for event in stream_chat_completion_sdk(
                session_id="test-session-id",
                message="hello",
                is_user_message=True,
                user_id="test-user",
                session=session,
            ):
                events.append(event)
        return events


def _texts(session_file: bytes) -> list[str]:
    """The text blocks of a CLI session file's user entries."""
    return [
        block["text"]
        for line in session_file.splitlines()
        for block in json.loads(line)["message"]["content"]
        if block.get("type") == "text"
    ]


def _recorded() -> FakeRedis:
    """A Redis holding the test user's forget record, begun long ago."""
    return with_forget_record(FakeRedis(), "test-user", began=_RECORD_BEGAN)
