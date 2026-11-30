"""A ChatGPT plan whose quota is spent ends the turn on ChatGPT's first answer.

The bundled CLI, the gateway in front of ChatGPT and the turn's own retry loop
all run for real; only ChatGPT is played, by a server that answers the way it
does once a plan's weekly quota is spent.

Every layer used to retry that answer as a passing glitch: the CLI asked the
gateway eleven times and the turn relaunched the CLI three more times, so one
turn here asked 44 times in thirteen minutes for a quota that resets days
later, and then told the person the Anthropic connection had been interrupted.

The tests run the bundled Claude Code CLI, so they skip where there is none
(the Windows wheel ships without one); CI runs them on Linux.
"""

import logging
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from aiohttp import web

from backend.copilot.config import ChatConfig
from backend.copilot.constants import COPILOT_ERROR_PREFIX
from backend.copilot.executor.scheduled_turn_alert import ScheduledTurnWatch
from backend.copilot.executor.utils import CoPilotExecutionEntry, ScheduledTurnOrigin
from backend.copilot.markers import provider_failure_of
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamError,
    StreamProviderFailure,
    StreamStatus,
    StreamTextDelta,
)
from backend.copilot.sdk import service as sdk_service
from backend.copilot.sdk.cli_openrouter_compat_test import _resolve_cli_path
from backend.copilot.sdk.codex_compat_gateway import CodexAnthropicGateway

from .ledger import PlatformLedger
from .provider import FakeProvider
from .sdk_turns import CODEX_CREDENTIAL_ID, SdkTurns

_RESETS_AT = 1796587534  # Sunday 6 December 2026, 20:05:34 UTC
# What ChatGPT answers once a plan's weekly quota is spent (AUTOGPT-SERVER-9RQ).
_SPENT_QUOTA = (
    429,
    {
        "error": {
            "type": "usage_limit_reached",
            "message": "The usage limit has been reached",
            "plan_type": "self_serve_business_prolite",
            "resets_at": _RESETS_AT,
            "eligible_promo": None,
            "limit_window_minutes": 10080,
            "resets_in_seconds": 568228,
        }
    },
)
# Requests arriving too fast, which a few seconds' wait clears.
_SHORT_RATE_LIMIT = (
    429,
    {"error": {"type": "rate_limit_exceeded", "message": "Too many requests"}},
)
_OVERLOADED = (503, {"error": {"message": "The server is overloaded"}})
# The OpenAI client under the gateway asks again twice before giving up.
_ASKS_PER_GATEWAY_CALL = 3
_ROUTINE = ScheduledTurnOrigin(
    schedule_id="schedule-1", routine_id="routine-1", cron="0 */6 * * *"
)


@pytest.mark.asyncio(loop_scope="function")
async def test_a_spent_quota_ends_the_turn_on_chatgpts_first_answer(
    ledger: PlatformLedger,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _require_cli()
    caplog.set_level(logging.WARNING)
    asked_gateway = _count_gateway_requests(monkeypatch)
    async with _ChatGPT(_SPENT_QUOTA) as chatgpt:
        # The CLI keeps its own retry count (ten), as in production.
        turns = SdkTurns(tmp_path, monkeypatch, chatgpt, _config(), codex=True)
        session = _session("Check my inbox")
        await turns(session, "Check my inbox", new_pod=False)
        await ledger.settle()

    # Asked once: the CLI is told not to ask again, and the turn is not
    # relaunched.
    assert len(asked_gateway) == 1
    assert len(turns.resumed) == 1
    assert chatgpt.requests == _ASKS_PER_GATEWAY_CALL
    assert not _retry_notices(turns.events)

    # The person is told which limit, on which account, and when it lifts,
    # live and on reload, and is offered no Try Again that cannot work.
    errors = [e for e in turns.events if isinstance(e, StreamError)]
    envelopes = [e for e in turns.events if isinstance(e, StreamProviderFailure)]
    assert [e.code for e in errors] == ["usage_limit"]
    assert len(envelopes) == 1
    failure = envelopes[0].failure
    assert turns.events.index(envelopes[0]) < turns.events.index(errors[0])
    assert failure["kind"] == "usage_limit"
    assert failure["retryable"] is False
    assert failure["authProvider"] == "codex"
    assert failure["credentialId"] == CODEX_CREDENTIAL_ID
    assert failure["resetsAt"] == _RESETS_AT
    assert "Sunday 6 December at 20:05 UTC" in failure["message"]
    assert errors[0].errorText == failure["message"]
    marker = session.messages[-1]
    assert marker.content == f"{COPILOT_ERROR_PREFIX} {failure['message']}"
    assert provider_failure_of(marker) == failure

    # The person's own state, not ours: nothing at error level, which
    # Sentry's logging integration would file as an issue.
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []
    # A routine's run records what actually stopped it.
    assert _scheduled_turn_error_type(turns.events) == "usage_limit"


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize(
    "refusal",
    [
        pytest.param(_SHORT_RATE_LIMIT, id="short-rate-limit"),
        pytest.param(_OVERLOADED, id="overloaded"),
    ],
)
async def test_a_passing_refusal_is_still_retried(
    refusal: tuple[int, dict[str, Any]],
    ledger: PlatformLedger,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refused for the whole of the first gateway call, then served. The CLI
    gives up at once here, so the retry seen is the turn's own relaunch."""
    _require_cli()
    async with _ChatGPT(refusal, refusals=_ASKS_PER_GATEWAY_CALL) as chatgpt:
        turns = SdkTurns(
            tmp_path, monkeypatch, chatgpt, _config(), codex=True, cli_max_retries=0
        )
        session = _session("Say hello.")
        await turns(session, "Say hello.", new_pod=False)
        await ledger.settle()

    assert len(turns.resumed) == 2
    assert chatgpt.requests == _ASKS_PER_GATEWAY_CALL + 1
    assert _retry_notices(turns.events)
    assert not [e for e in turns.events if isinstance(e, StreamError)]
    assert [e for e in turns.events if isinstance(e, StreamTextDelta)]


class _ChatGPT(FakeProvider):
    """ChatGPT's Responses endpoint, answering ``refusal`` to the first
    ``refusals`` requests (to every request when None) and serving the rest."""

    def __init__(
        self, refusal: tuple[int, dict[str, Any]], *, refusals: int | None = None
    ) -> None:
        super().__init__()
        self._refusal = refusal
        self._refusals = refusals
        self.requests = 0

    async def _responses(self, request: web.Request) -> web.StreamResponse:
        self.requests += 1
        if self._refusals is None or self.requests <= self._refusals:
            status, body = self._refusal
            return web.json_response(body, status=status)
        return await super()._responses(request)


def _count_gateway_requests(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every request the CLI sends the gateway for a model reply."""
    seen: list[str] = []
    handle = CodexAnthropicGateway._handle_messages

    async def counted(
        self: CodexAnthropicGateway, request: web.Request
    ) -> web.StreamResponse:
        seen.append(request.path)
        return await handle(self, request)

    monkeypatch.setattr(CodexAnthropicGateway, "_handle_messages", counted)
    return seen


def _scheduled_turn_error_type(events: list[StreamBaseResponse]) -> str | None:
    """What a routine's failed run reports, fed the turn's events as the
    executor feeds them: up to the first error."""
    entry = CoPilotExecutionEntry(
        session_id="routine-session",
        turn_id="routine-turn",
        user_id="billing-e2e-user",
        message="Check my inbox",
        is_user_message=False,
        scheduled=_ROUTINE,
    )
    watch = ScheduledTurnWatch(entry, _ROUTINE)
    error: str | None = None
    for event in events:
        watch.observe(event)
        if isinstance(event, StreamError):
            error = event.errorText
            break
    with patch("backend.copilot.executor.scheduled_turn_alert.sentry_sdk") as sentry:
        watch.report(error)
    if not sentry.capture_message.called:
        return None
    scope = sentry.new_scope.return_value.__enter__.return_value
    _, context = scope.set_context.call_args.args
    return context["turn_error_type"]


def _config() -> ChatConfig:
    # Pinned so the deployment's own settings cannot change the path the
    # turn takes. Three relaunches is the deployment's default.
    return sdk_service.config.model_copy(
        update={
            "use_local": False,
            "use_openrouter": False,
            "api_key": "sk-ant-billing-e2e",
            "use_claude_code_subscription": False,
            "use_e2b_sandbox": False,
            "claude_agent_fallback_model": None,
            "claude_agent_cli_path": None,
            "claude_agent_use_resume": True,
            "claude_agent_max_transient_retries": 3,
        }
    )


def _session(prompt: str) -> ChatSession:
    session = ChatSession.new(
        "billing-e2e-user",
        dry_run=False,
        llm_auth_provider="codex",
        llm_credential_id=CODEX_CREDENTIAL_ID,
    )
    # A titled chat skips title generation, a model call of its own.
    session.title = "Spent quota"
    session.messages.append(ChatMessage(role="user", content=prompt))
    return session


def _require_cli() -> None:
    if _resolve_cli_path() is None:
        pytest.skip("No Claude Code CLI binary available")


def _retry_notices(events: list[StreamBaseResponse]) -> list[str]:
    """The "retrying in Ns" notices the person saw."""
    return [
        e.message
        for e in events
        if isinstance(e, StreamStatus) and "retrying" in e.message
    ]
