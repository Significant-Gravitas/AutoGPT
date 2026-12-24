import json
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

from backend.copilot.graphiti.context_marker import append_injected_memory_block
from backend.copilot.graphiti.forget_marker import forgetting
from backend.copilot.graphiti.recall_fake_redis import FakeRedis, with_forget_record
from backend.copilot.sdk import service
from backend.copilot.transcript import cli_session_path

from .retry_scenarios_test import TestFollowUpWarmContextCallSite as _Turn

_SVC = "backend.copilot.sdk.service"
_NOTE_REDIS = "backend.copilot.graphiti.forget_marker.get_redis_async"
_BACKOFF = 7


class _Clock(datetime):
    """Stands still, so a slow run can't age a block past the cache."""

    @classmethod
    def now(cls, tz=UTC) -> datetime:
        return datetime(2026, 1, 15, 12, tzinfo=tz)


_OLD = "<temporal_context>forgotten before retry</temporal_context>"
_FRESH = "<temporal_context>current memory</temporal_context>"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "handled"])
@pytest.mark.parametrize("scrub_write_fails", [False, True])
async def test_retry_scrubs_the_file_before_the_next_cli_resumes(
    tmp_path, monkeypatch, failure, scrub_write_fails
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    path = Path(cli_session_path("/tmp/test-sdk-cwd", "test-session-id"))
    path.parent.mkdir(parents=True)
    prior = b'{"type":"assistant","message":{"role":"assistant","content":"prior answer"}}\n'
    path.write_bytes(prior)
    restored: list[bytes] = []
    queries: list[str] = []

    launch = _launch_failing_once(path, restored, queries, failure)

    with (
        pytest.raises(RuntimeError, match="Cannot save the session for retry")
        if scrub_write_fails
        else nullcontext()
    ):
        await _Turn()._run(
            _Turn()._session("restart the executor"),
            AsyncMock(side_effect=[_OLD, _FRESH]),
            launch,
            extra=[
                _restored(prior),
                (f"{_SVC}.strip_for_upload", dict(new=lambda text: text)),
                (f"{_SVC}._compute_transient_backoff", dict(return_value=0)),
                (f"{_SVC}.persist_and_record_usage", dict(new=AsyncMock())),
                *(
                    [(f"{_SVC}._write_cli_session_to_disk", dict(return_value=False))]
                    if scrub_write_fails
                    else []
                ),
            ],
        )

    if scrub_write_fails:
        assert len(restored) == len(queries) == 1
        return
    assert len(restored) == len(queries) == 2
    assert "forgotten before retry" in queries[0]
    assert "current memory" in queries[1]
    assert "forgotten before retry" not in queries[1]
    assert b"forgotten before retry" not in restored[1]
    assert b"restart the executor" in restored[1]
    assert restored[1].startswith(prior)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("forgets", "is_multiplayer", "kept"),
    [(False, False, True), (True, False, False), (False, True, False)],
    ids=["no-forget", "forget", "chat-with-others"],
)
async def test_the_relaunch_keeps_earlier_blocks_as_a_restore_would(
    tmp_path, monkeypatch, forgets, is_multiplayer, kept
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    path = Path(cli_session_path("/tmp/test-sdk-cwd", "test-session-id"))
    path.parent.mkdir(parents=True)
    now = _Clock.now()
    earlier = append_injected_memory_block("an earlier question", _OLD)
    prior = _entry("user", earlier, now - timedelta(seconds=60))
    prior += _entry("assistant", "prior answer", now - timedelta(seconds=30))
    path.write_bytes(prior)
    record = with_forget_record(FakeRedis(), "test-user", began=now - timedelta(days=9))
    restored: list[bytes] = []
    queries: list[str] = []

    async def wait(seconds: float) -> None:
        if seconds == _BACKOFF and forgets:
            async with forgetting("test-user"):
                pass

    session = _Turn()._session("restart the executor")
    session.is_multiplayer = is_multiplayer
    await _Turn()._run(
        session,
        AsyncMock(return_value=_FRESH),
        _launch_failing_once(path, restored, queries, "exception"),
        extra=[
            _restored(prior),
            (f"{_SVC}.sleep", dict(new=wait)),
            (f"{_SVC}.multiplayer_supplement", dict(new=AsyncMock(return_value=""))),
            (f"{_SVC}._compute_transient_backoff", dict(return_value=_BACKOFF)),
            (f"{_SVC}.persist_and_record_usage", dict(new=AsyncMock())),
            (_NOTE_REDIS, dict(new=AsyncMock(return_value=record))),
            ("backend.copilot.session_hints.datetime", dict(new=_Clock)),
            ("backend.copilot.graphiti.forget_marker.datetime", dict(new=_Clock)),
        ],
    )

    first, relaunch = restored
    assert first == prior
    assert b"an earlier question" in relaunch
    assert (b"forgotten before retry" in relaunch) is kept


def test_retry_leaves_an_unmarked_file_byte_for_byte(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    path = Path(cli_session_path("/tmp/test-sdk-cwd", "active-resume"))
    path.parent.mkdir(parents=True)
    content = b'{"type":"user", "message":{"role":"user","content":"unchanged"}}\r\n'
    path.write_bytes(content)

    with patch.object(service, "_write_cli_session_to_disk") as write:
        service._scrub_resumed_memory_for_retry(
            "/tmp/test-sdk-cwd", "active-resume", "[test]"
        )

    write.assert_not_called()
    assert path.read_bytes() == content


def test_retry_stops_when_the_resume_file_cannot_be_read(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    with (
        patch.object(Path, "read_bytes", side_effect=PermissionError),
        pytest.raises(RuntimeError, match="Cannot read the session for retry"),
    ):
        service._scrub_resumed_memory_for_retry(
            "/tmp/test-sdk-cwd", "active-resume", "[test]"
        )


def _launch_failing_once(
    path: Path, restored: list[bytes], queries: list[str], failure: str
):
    """A CLI that records what it resumes and what it is sent, and whose first
    call fails with a transient error."""

    def launch(*args, **kwargs):
        assert kwargs["options"].resume == "test-session-id"
        restored.append(path.read_bytes())
        attempt = len(restored)

        async def query(prompt, session_id=None):
            queries.append(prompt)
            entry = {"type": "user", "message": {"role": "user", "content": prompt}}
            with path.open("ab") as stream:
                stream.write(json.dumps(entry).encode() + b"\n")
            if attempt == 1 and failure == "exception":
                raise ConnectionError("ECONNRESET")

        async def receive():
            if attempt == 1 and failure == "handled":
                yield AssistantMessage(
                    content=[TextBlock(text="API Error: 529 Overloaded")],
                    model="anthropic/claude-sonnet-4-6",
                    error="server_error",
                )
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

        client = MagicMock(query=query, receive_response=receive)
        client._transport.write = AsyncMock()
        manager = AsyncMock()
        manager.__aenter__.return_value = client
        manager.__aexit__.return_value = None
        return manager

    return launch


def _restored(prior: bytes) -> tuple[str, dict]:
    return (
        f"{_SVC}._restore_cli_session_for_turn",
        dict(
            new=AsyncMock(
                return_value=service._RestoreResult(
                    transcript_content=prior.decode(),
                    transcript_covers_prefix=True,
                    use_resume=True,
                    resume_file="test-session-id",
                    transcript_msg_count=2,
                    context_messages=[],
                )
            )
        ),
    )


def _entry(role: str, text: str, sent: datetime) -> bytes:
    entry = {
        "type": role,
        "timestamp": sent.isoformat(),
        "message": {"role": role, "content": text},
    }
    return json.dumps(entry).encode() + b"\n"
