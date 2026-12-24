"""Each request a chat sends begins with the previous request's messages.

The provider caches a request's prefix and bills the next request's read of it
at a fraction of a write, so a turn that edits a message it already sent makes
the next request miss from that message on (SECRT-4108). These turns run the
bundled CLI with ``--resume`` against the fake provider, every query carrying a
recalled memory block and a matched-skills hint. They skip where there is no
CLI (the Windows wheel ships without one); CI runs them on Linux.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.capabilities.models import CapabilityEntry
from backend.copilot.graphiti import forget_marker
from backend.copilot.graphiti.recall_fake_redis import FakeRedis, with_forget_record
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.sdk import service as sdk_service
from backend.copilot.sdk.chat_text_e2e_test import _RecordingProvider
from backend.copilot.sdk.cli_openrouter_compat_test import _resolve_cli_path
from backend.copilot.session_hints import without_stale_send_hints
from backend.copilot.tools import skill_matching
from backend.copilot.transcript import TranscriptDownload

from .ledger import PlatformLedger
from .scenarios import SCENARIOS
from .sdk_turns import SdkTurns
from .thread_billing_test import _config, _session

PROMPTS = (
    "Find a partner contact for the Contoso account.",
    "Draft a short intro email to that partner contact.",
    "Remind me to follow up with them next Tuesday morning.",
)
# The second turn starts on another pod, from the session the first uploaded.
NEW_POD_TURN = 1
_USER = "billing-e2e-user"
_DAYS = timedelta(days=3)
RECALLED = "<temporal_context>\n<FACTS>\n  - Contoso prefers email\n</FACTS>\n</temporal_context>"


@pytest.fixture(autouse=True)
def no_memory_services(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replaces the suite's fixture of this name: here every query recalls."""
    monkeypatch.setattr(
        sdk_service, "fetch_warm_context", AsyncMock(return_value=RECALLED)
    )
    monkeypatch.setattr(
        sdk_service.context_refresh,
        "refresh_warm_context",
        AsyncMock(return_value=RECALLED),
    )
    monkeypatch.setattr(sdk_service, "_enqueue_graphiti_turn", AsyncMock())
    # A forget record begun long ago: one begun now keeps every block out.
    record = with_forget_record(FakeRedis(), _USER, began=datetime.now(UTC) - _DAYS)
    monkeypatch.setattr(
        forget_marker, "get_redis_async", AsyncMock(return_value=record)
    )
    hint = skill_matching._render_matches(
        [
            CapabilityEntry(
                id="skill:partner-lookup",
                kind="skill",
                name="partner-lookup",
                purpose="Find a partner contact in the CRM.",
            )
        ]
    )
    monkeypatch.setattr(
        sdk_service, "build_matched_skills_notice", AsyncMock(return_value=hint)
    )


@pytest.mark.asyncio(loop_scope="function")
async def test_each_request_begins_with_the_previous_requests_messages(
    ledger: PlatformLedger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if _resolve_cli_path() is None:
        pytest.skip("No Claude Code CLI binary available")
    [scenario] = [s for s in SCENARIOS if s.id == "sdk-openrouter"]
    async with _RecordingProvider() as provider:
        run_turn = _RecallingTurns(
            tmp_path,
            monkeypatch,
            provider,
            _config(sdk_service.config, scenario, provider),
        )
        session = _session(scenario)
        for turn, prompt in enumerate(PROMPTS):
            provider.turn = ledger.turn = turn
            session.messages.append(ChatMessage(role="user", content=prompt))
            await run_turn(session, prompt, new_pod=turn == NEW_POD_TURN)
            await ledger.settle()

    sent = [_as_the_cache_reads_it(body["messages"]) for _, body in provider.bodies]
    assert len(sent) == len(PROMPTS)
    for messages in sent:
        query = json.dumps([m for m in messages if m["role"] == "user"][-1])
        assert "data-agpt-injected" in query and "<matched_skills>" in query
    for previous, current in zip(sent, sent[1:]):
        assert current[: len(previous)] == previous


class _RecallingTurns(SdkTurns):
    def _stubs(self, session: ChatSession) -> dict[str, Any]:
        return {
            **super()._stubs(session),
            "_graphiti_enabled": MagicMock(return_value=True),
        }

    async def _download(
        self,
        user_id: str,
        session_id: str,
        *args: Any,
        keep_cached_hints: bool = False,
        **kwargs: Any,
    ) -> TranscriptDownload | None:
        """The stored file with the hints a restore drops, as the real
        ``download_transcript`` returns it."""
        stored = await super()._download(user_id, session_id, *args, **kwargs)
        if stored is None:
            return None
        content = await without_stale_send_hints(
            stored.content, user_id, keep_cached=keep_cached_hints
        )
        return TranscriptDownload(
            content=content, message_count=stored.message_count, mode=stored.mode
        )


def _as_the_cache_reads_it(node: Any) -> Any:
    """Messages as the cache compares them: ``cache_control`` moves with the
    last message, and string content is the same as one text block."""
    if isinstance(node, dict):
        if isinstance(node.get("content"), str):
            node = {**node, "content": [{"type": "text", "text": node["content"]}]}
        return {
            key: _as_the_cache_reads_it(value)
            for key, value in node.items()
            if key != "cache_control"
        }
    if isinstance(node, list):
        return [_as_the_cache_reads_it(value) for value in node]
    return node
