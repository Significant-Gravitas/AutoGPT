"""Unit tests for title-generation cost tracking helpers.

Covers the new code added in PR #12882:
    * ``_title_usage_from_response`` — shape-robust OR ``usage.cost`` extraction
    * ``_record_title_generation_cost`` — provider-label + zero-tokens gate
    * ``_update_title_async`` — independent title / cost persistence try blocks
    * ``_generate_session_title`` — tuple return + robustness against empty choices

Mocks ``persist_and_record_usage`` / ``update_session_title`` at the boundary
where the code under test imports them (``backend.copilot.service.*``).
"""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from backend.copilot.llm_attribution import set_turn_trace_id
from backend.copilot.service import (
    _TITLE_TIMEOUT_SECONDS,
    _fallback_title_from_message,
    _generate_session_title,
    _record_title_generation_cost,
    _title_usage_from_response,
    _update_title_async,
)
from backend.copilot.service import config as service_config
from backend.copilot.service import settings
from backend.data.acting_for import (
    ACTING_FOR_HEADER,
    ActingFor,
    acting_for,
    acting_for_headers,
)
from backend.data.db_accessors import LiveResourceAccessGuard
from backend.util.clients import OPENROUTER_BASE_URL
from backend.util.settings import Config


def _build_completion(
    *,
    content: str | None = "Hello Title",
    usage: CompletionUsage | None = None,
    choices: list[Choice] | None = None,
) -> ChatCompletion:
    if choices is None:
        msg = ChatCompletionMessage(role="assistant", content=content)
        choices = [Choice(index=0, message=msg, finish_reason="stop")]
    return ChatCompletion(
        id="cmpl-1",
        choices=choices,
        created=0,
        model="anthropic/claude-haiku",
        object="chat.completion",
        usage=usage,
    )


def _usage_with_cost(cost: object | None) -> CompletionUsage:
    """Return a CompletionUsage whose ``model_extra`` carries ``cost``.

    Uses ``model_validate`` so OpenRouter's ``cost`` extension lands in
    the pydantic ``model_extra`` dict the helper reads from.
    """
    payload: dict[str, object] = {
        "prompt_tokens": 12,
        "completion_tokens": 3,
        "total_tokens": 15,
    }
    if cost is not None:
        payload["cost"] = cost
    return CompletionUsage.model_validate(payload)


class TestFallbackTitleFromMessage:
    def test_short_message_is_unchanged(self):
        title = _fallback_title_from_message("Build an invoice tool")
        assert title == "Build an invoice tool"

    def test_whitespace_and_newlines_are_collapsed(self):
        title = _fallback_title_from_message("  Build\n\nan\tinvoice   tool  ")
        assert title == "Build an invoice tool"

    def test_injected_context_prefixes_are_stripped(self):
        title = _fallback_title_from_message(
            "<memory_context>\nfacts\n</memory_context>\n\n"
            "<budget_context>\nlimit: $1\n</budget_context>\n\n"
            "Build an invoice tool"
        )
        assert title == "Build an invoice tool"

    def test_empty_message_returns_new_chat(self):
        title = _fallback_title_from_message("  \n\t ")
        assert title == "New chat"

    def test_more_than_six_words_uses_first_six_with_ellipsis(self):
        title = _fallback_title_from_message(
            "Build me a competitor research dashboard today please"
        )
        assert title == "Build me a competitor research dashboard..."

    def test_long_message_is_truncated_to_fifty_chars(self):
        title = _fallback_title_from_message(
            "aaaaaaaaaa bbbbbbbbbb cccccccccc dddddddddd eeeeeeeeee ffffffffff"
        )
        assert len(title) == 50
        assert title.endswith("...")

    def test_shortened_title_near_limit_stays_within_fifty_chars(self):
        title = _fallback_title_from_message(
            "aaaaaaaa bbbbbbbb cccccccc dddddddd eeeeeeee ffffffff extra"
        )
        assert len(title) == 50
        assert title.endswith("...")


class TestTitleUsageFromResponse:
    """``_title_usage_from_response`` returns sensible zeros/Nones when
    optional fields are absent or of unexpected shape."""

    def test_usage_none_returns_all_zero(self):
        resp = _build_completion(usage=None)
        prompt, completion, cache_read, cache_write, cost = _title_usage_from_response(
            resp
        )
        assert prompt == 0
        assert completion == 0
        assert cache_read == 0
        assert cache_write == 0
        assert cost is None

    def test_missing_cost_field_returns_none_cost(self):
        resp = _build_completion(usage=_usage_with_cost(None))
        prompt, completion, _, _, cost = _title_usage_from_response(resp)
        assert prompt == 12
        assert completion == 3
        assert cost is None

    def test_cost_as_int_is_coerced_to_float(self):
        resp = _build_completion(usage=_usage_with_cost(2))
        _, _, _, _, cost = _title_usage_from_response(resp)
        assert isinstance(cost, float)
        assert cost == 2.0

    def test_cost_as_float_is_returned_as_is(self):
        resp = _build_completion(usage=_usage_with_cost(0.000123))
        _, _, _, _, cost = _title_usage_from_response(resp)
        assert cost == pytest.approx(0.000123)

    def test_cost_as_non_numeric_string_returns_none(self):
        resp = _build_completion(usage=_usage_with_cost("free"))
        _, _, _, _, cost = _title_usage_from_response(resp)
        assert cost is None

    def test_empty_model_extra_returns_none_cost(self):
        # ``model_extra`` is empty for non-OR routes where pydantic didn't
        # receive any extras — prompt/completion still flow through.
        usage = CompletionUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7)
        resp = _build_completion(usage=usage)
        prompt, completion, _, _, cost = _title_usage_from_response(resp)
        assert (prompt, completion, cost) == (5, 2, None)

    def test_zero_prompt_and_completion_tokens(self):
        usage = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        resp = _build_completion(usage=usage)
        prompt, completion, _, _, cost = _title_usage_from_response(resp)
        assert (prompt, completion, cost) == (0, 0, None)

    def test_cached_tokens_extracted_from_prompt_tokens_details(self):
        from openai.types.completion_usage import PromptTokensDetails

        usage = CompletionUsage(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=80),
        )
        resp = _build_completion(usage=usage)
        prompt, _, cache_read, _, _ = _title_usage_from_response(resp)
        assert prompt == 100
        assert cache_read == 80

    def test_cache_creation_tokens_via_anthropic_extras(self):
        from openai.types.completion_usage import PromptTokensDetails

        # Anthropic-native extras key on the OpenAI-compat endpoint.
        ptd = PromptTokensDetails.model_validate(
            {"cached_tokens": 50, "cache_creation_input_tokens": 30}
        )
        usage = CompletionUsage(
            prompt_tokens=200,
            completion_tokens=10,
            total_tokens=210,
            prompt_tokens_details=ptd,
        )
        resp = _build_completion(usage=usage)
        _, _, cache_read, cache_write, _ = _title_usage_from_response(resp)
        assert cache_read == 50
        assert cache_write == 30


class TestRecordTitleGenerationCost:
    """``_record_title_generation_cost`` persists cost + picks the right
    provider label and skips the DB roundtrip when nothing's meaningful
    to record."""

    @pytest.mark.asyncio
    async def test_openrouter_base_url_uses_open_router_provider(self):
        resp = _build_completion(usage=_usage_with_cost(0.0002))
        persist = AsyncMock(return_value=0)
        with (
            patch(
                "backend.copilot.service.persist_and_record_usage",
                new=persist,
            ),
            patch(
                "backend.copilot.service.config",
                MagicMock(
                    aux_provider_label="open_router",
                    title_model="anthropic/claude-haiku",
                ),
            ),
        ):
            await _record_title_generation_cost(
                response=resp, user_id="u", session_id="s"
            )
        persist.assert_awaited_once()
        kwargs = persist.await_args.kwargs
        assert kwargs["provider"] == "open_router"
        assert kwargs["model"] == "anthropic/claude-haiku"
        assert kwargs["prompt_tokens"] == 12
        assert kwargs["completion_tokens"] == 3
        assert kwargs["cost_usd"] == pytest.approx(0.0002)
        assert kwargs["log_prefix"] == "[title]"
        assert kwargs["session"] is None

    @pytest.mark.asyncio
    async def test_non_openrouter_base_url_uses_openai_provider(self):
        resp = _build_completion(usage=_usage_with_cost(0.0002))
        persist = AsyncMock(return_value=0)
        with (
            patch(
                "backend.copilot.service.persist_and_record_usage",
                new=persist,
            ),
            patch(
                "backend.copilot.service.config",
                MagicMock(
                    aux_provider_label="openai",
                    title_model="gpt-4o-mini",
                ),
            ),
        ):
            await _record_title_generation_cost(
                response=resp, user_id="u", session_id="s"
            )
        persist.assert_awaited_once()
        assert persist.await_args.kwargs["provider"] == "openai"

    @pytest.mark.asyncio
    async def test_empty_base_url_uses_openai_provider(self):
        resp = _build_completion(usage=_usage_with_cost(0.0001))
        persist = AsyncMock(return_value=0)
        with (
            patch(
                "backend.copilot.service.persist_and_record_usage",
                new=persist,
            ),
            patch(
                "backend.copilot.service.config",
                MagicMock(aux_provider_label="openai", title_model="gpt-4o-mini"),
            ),
        ):
            await _record_title_generation_cost(
                response=resp, user_id=None, session_id=None
            )
        persist.assert_awaited_once()
        assert persist.await_args.kwargs["provider"] == "openai"

    @pytest.mark.asyncio
    async def test_zero_tokens_zero_cost_skips_persist(self):
        """No cost, no tokens — the early return avoids a worthless
        ``PlatformCostLog`` row."""
        usage = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        resp = _build_completion(usage=usage)
        persist = AsyncMock(return_value=0)
        with (
            patch(
                "backend.copilot.service.persist_and_record_usage",
                new=persist,
            ),
            patch(
                "backend.copilot.service.config",
                MagicMock(
                    base_url="https://openrouter.ai/api/v1",
                    title_model="x",
                ),
            ),
        ):
            await _record_title_generation_cost(
                response=resp, user_id="u", session_id="s"
            )
        persist.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_usage_none_skips_persist(self):
        """``usage`` absent on the response == provider didn't report —
        still short-circuits to avoid writing a zero-valued row."""
        resp = _build_completion(usage=None)
        persist = AsyncMock(return_value=0)
        with (
            patch(
                "backend.copilot.service.persist_and_record_usage",
                new=persist,
            ),
            patch(
                "backend.copilot.service.config",
                MagicMock(
                    base_url="https://openrouter.ai/api/v1",
                    title_model="x",
                ),
            ),
        ):
            await _record_title_generation_cost(
                response=resp, user_id="u", session_id="s"
            )
        persist.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_tokens_without_cost_still_records(self):
        """Tokens present but ``cost`` missing (non-OR route) still
        records a row so token counts are captured — ``cost_usd=None``
        is accepted by ``persist_and_record_usage``."""
        usage = CompletionUsage(prompt_tokens=8, completion_tokens=2, total_tokens=10)
        resp = _build_completion(usage=usage)
        persist = AsyncMock(return_value=0)
        with (
            patch(
                "backend.copilot.service.persist_and_record_usage",
                new=persist,
            ),
            patch(
                "backend.copilot.service.config",
                MagicMock(base_url=None, title_model="m"),
            ),
        ):
            await _record_title_generation_cost(
                response=resp, user_id="u", session_id="s"
            )
        persist.assert_awaited_once()
        assert persist.await_args.kwargs["cost_usd"] is None
        assert persist.await_args.kwargs["prompt_tokens"] == 8


@pytest.fixture
def live_title_scope():
    """A session the user may still write to: their access to its workspace
    and its exact scope both hold, so the title is generated and stored.
    Yields the access check."""
    session = MagicMock(organization_id="org-1", team_id="team-1")
    check = AsyncMock(return_value=True)

    with (
        patch(
            "backend.copilot.service.get_chat_session_metadata",
            new=AsyncMock(return_value=session),
        ),
        patch(
            "backend.copilot.service.credit_db",
            return_value=MagicMock(has_live_resource_access=check),
        ),
        patch(
            "backend.copilot.service.require_exact_chat_session_scope",
            new=AsyncMock(),
        ),
    ):
        yield check


def _access_ends_after_the_first_check():
    """The access check's answers: yes to the first, no to every one after,
    however many the guard makes."""
    calls = 0

    def answer(*_args, **_kwargs) -> bool:
        nonlocal calls
        calls += 1
        return calls == 1

    return answer


class TestUpdateTitleAsync:
    """``_update_title_async`` runs title persistence and cost recording
    as independent best-effort steps — a failure in one does NOT
    cancel the other."""

    @pytest.fixture(autouse=True)
    def _live_title_scope(self, live_title_scope):
        yield

    @pytest.mark.asyncio
    async def test_title_success_cost_success(self):
        resp = _build_completion(usage=_usage_with_cost(0.0001))
        gen = AsyncMock(return_value=("My Title", resp))
        update = AsyncMock(return_value=True)
        record = AsyncMock()
        with (
            patch(
                "backend.copilot.service._generate_session_title",
                new=gen,
            ),
            patch(
                "backend.copilot.service.update_session_title",
                new=update,
            ),
            patch(
                "backend.copilot.service._record_title_generation_cost",
                new=record,
            ),
        ):
            await _update_title_async("sess-1", "hello", user_id="u1")

        update.assert_awaited_once_with("sess-1", "u1", "My Title", only_if_empty=True)
        record.assert_awaited_once()
        assert record.await_args.kwargs["response"] is resp
        assert record.await_args.kwargs["user_id"] == "u1"
        assert record.await_args.kwargs["session_id"] == "sess-1"

    @pytest.mark.asyncio
    async def test_title_persist_fails_but_cost_still_recorded(self):
        resp = _build_completion(usage=_usage_with_cost(0.0001))
        gen = AsyncMock(return_value=("Title", resp))
        update = AsyncMock(side_effect=RuntimeError("prisma boom"))
        record = AsyncMock()
        with (
            patch(
                "backend.copilot.service._generate_session_title",
                new=gen,
            ),
            patch(
                "backend.copilot.service.update_session_title",
                new=update,
            ),
            patch(
                "backend.copilot.service._record_title_generation_cost",
                new=record,
            ),
        ):
            # Must NOT raise — persist failure is swallowed.
            await _update_title_async("sess-2", "msg", user_id="u")

        update.assert_awaited_once()
        record.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_cost_record_fails_but_title_was_persisted(self):
        resp = _build_completion(usage=_usage_with_cost(0.0001))
        gen = AsyncMock(return_value=("Title", resp))
        update = AsyncMock(return_value=True)
        record = AsyncMock(side_effect=RuntimeError("cost record boom"))
        with (
            patch(
                "backend.copilot.service._generate_session_title",
                new=gen,
            ),
            patch(
                "backend.copilot.service.update_session_title",
                new=update,
            ),
            patch(
                "backend.copilot.service._record_title_generation_cost",
                new=record,
            ),
        ):
            # Must NOT raise — cost-recording failure is swallowed.
            await _update_title_async("sess-3", "msg", user_id="u")

        update.assert_awaited_once()
        record.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_no_user_id_skips_title_persist_but_records_cost(self):
        """Anonymous sessions skip the user-scoped title write, but we
        still paid for the LLM call — cost recording runs regardless."""
        resp = _build_completion(usage=_usage_with_cost(0.0001))
        gen = AsyncMock(return_value=("Title", resp))
        update = AsyncMock()
        record = AsyncMock()
        with (
            patch(
                "backend.copilot.service._generate_session_title",
                new=gen,
            ),
            patch(
                "backend.copilot.service.update_session_title",
                new=update,
            ),
            patch(
                "backend.copilot.service._record_title_generation_cost",
                new=record,
            ),
        ):
            await _update_title_async("sess-4", "msg", user_id=None)

        update.assert_not_awaited()
        record.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_generation_returns_none_response_skips_cost(self):
        """``_generate_session_title`` swallows exceptions and returns a
        fallback title with no response, so no cost is recorded."""
        gen = AsyncMock(return_value=("msg", None))
        update = AsyncMock()
        record = AsyncMock()
        with (
            patch(
                "backend.copilot.service._generate_session_title",
                new=gen,
            ),
            patch(
                "backend.copilot.service.update_session_title",
                new=update,
            ),
            patch(
                "backend.copilot.service._record_title_generation_cost",
                new=record,
            ),
        ):
            await _update_title_async("sess-5", "msg", user_id="u")

        update.assert_awaited_once_with("sess-5", "u", "msg", only_if_empty=True)
        record.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_with_tasks_on_a_saved_title_lands_on_the_chats_task(self):
        """The chat's first task takes the chat's title once it is saved, so
        the sidebar and the task card say the same."""
        order: list[str] = []
        update = AsyncMock(side_effect=lambda *a, **k: order.append("saved") or True)
        landed = AsyncMock(side_effect=lambda *a: order.append("landed"))
        with (
            patch(
                "backend.copilot.service._generate_session_title",
                new=AsyncMock(return_value=("Client Folders", None)),
            ),
            patch("backend.copilot.service.update_session_title", new=update),
            patch("backend.copilot.service.tasks_may_be_on", return_value=True),
            patch("backend.copilot.tasks.titles.chat_title_landed", new=landed),
        ):
            await _update_title_async("sess-6", "make folders", user_id="u")

        landed.assert_awaited_once_with("sess-6", "u", "Client Folders")
        assert order == ["saved", "landed"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "may_be_on, saved",
        [(False, True), (True, False)],
        ids=["tasks off", "title not saved"],
    )
    async def test_a_title_lands_on_no_task_with_tasks_off_or_not_saved(
        self, may_be_on, saved
    ):
        landed = AsyncMock()
        may = MagicMock(return_value=may_be_on)
        with (
            patch(
                "backend.copilot.service._generate_session_title",
                new=AsyncMock(return_value=("Client Folders", None)),
            ),
            patch(
                "backend.copilot.service.update_session_title",
                new=AsyncMock(return_value=saved),
            ),
            patch("backend.copilot.service.tasks_may_be_on", new=may),
            patch("backend.copilot.tasks.titles.chat_title_landed", new=landed),
        ):
            await _update_title_async("sess-7", "make folders", user_id="u")

        landed.assert_not_awaited()
        if not saved:
            may.assert_not_called()

    @pytest.mark.asyncio
    async def test_fallback_title_with_response_persists_and_records_cost(self):
        """Fallback title is persisted while cost recording still runs."""
        resp = _build_completion(usage=_usage_with_cost(0.0001))
        gen = AsyncMock(return_value=("fallback title", resp))
        update = AsyncMock()
        record = AsyncMock()
        with (
            patch(
                "backend.copilot.service._generate_session_title",
                new=gen,
            ),
            patch(
                "backend.copilot.service.update_session_title",
                new=update,
            ),
            patch(
                "backend.copilot.service._record_title_generation_cost",
                new=record,
            ),
        ):
            await _update_title_async("sess-6", "msg", user_id="u")

        update.assert_awaited_once_with(
            "sess-6", "u", "fallback title", only_if_empty=True
        )
        record.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_revoked_scope_never_discloses_message_to_title_provider(
        self, live_title_scope
    ):
        gen = AsyncMock()
        update = AsyncMock()
        live_title_scope.return_value = False

        with (
            patch("backend.copilot.service._generate_session_title", new=gen),
            patch("backend.copilot.service.update_session_title", new=update),
        ):
            await _update_title_async("sess-revoked", "private", user_id="u")

        gen.assert_not_awaited()
        update.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_access_lost_during_the_model_call_stops_it_and_the_title_write(
        self, live_title_scope
    ):
        """The model call runs under checks of the user's access: the first
        check that says no stops it, and nothing is written."""
        provider_started = asyncio.Event()

        async def blocked_provider(*_args, **_kwargs):
            provider_started.set()
            await asyncio.Event().wait()

        live_title_scope.side_effect = _access_ends_after_the_first_check()
        update = AsyncMock()
        with (
            patch.object(LiveResourceAccessGuard, "check_interval", 0.01),
            patch(
                "backend.copilot.service._generate_session_title",
                new=AsyncMock(side_effect=blocked_provider),
            ),
            patch("backend.copilot.service.update_session_title", new=update),
        ):
            async with asyncio.timeout(10):
                await _update_title_async("sess-race", "private", user_id="u")

        assert provider_started.is_set()
        update.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_title_call_finished_as_access_ended_still_records_its_cost(
        self, live_title_scope
    ):
        """The member is removed while the title call is in flight: the check
        after it says no, so no title is written. The call was made, and the
        provider charged for it, so its cost row and the usage counter still
        land, as a close-out."""
        resp = _build_completion(usage=_usage_with_cost(0.0001))
        live_title_scope.side_effect = _access_ends_after_the_first_check()
        update = AsyncMock()
        cost_rows = MagicMock()
        usage_counter = AsyncMock()
        with (
            patch(
                "backend.copilot.service._generate_session_title",
                new=AsyncMock(return_value=("Title", resp)),
            ),
            patch("backend.copilot.service.update_session_title", new=update),
            patch("backend.copilot.token_tracking._schedule_cost_log", new=cost_rows),
            patch(
                "backend.copilot.token_tracking.record_cost_usage", new=usage_counter
            ),
            patch(
                "backend.copilot.token_tracking.record_credit_billed_cost",
                new=AsyncMock(return_value=False),
            ),
        ):
            await _update_title_async("sess-removed", "msg", user_id="u")

        update.assert_not_awaited()
        assert {
            "cost rows": [
                (entry.args[0].block_name, entry.args[0].cost_microdollars)
                for entry in cost_rows.call_args_list
            ],
            "counted": [
                counted.kwargs["cost_microdollars"]
                for counted in usage_counter.await_args_list
            ],
        } == {"cost rows": [("copilot:title", 100)], "counted": [100]}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("started_in", ["the stream's scope", "no scope"])
    async def test_the_title_acts_for_the_user_and_its_cost_is_a_close_out(
        self, started_in: str
    ):
        """The title is written acting for the user in the chat's scope, so
        the database manager checks it in its call, however the task that
        writes it was started; the model call's cost is sent without a scope,
        even inside the stream's, so it lands anyway."""
        resp = _build_completion(usage=_usage_with_cost(0.0001))
        sent: list[tuple[str, dict[str, str]]] = []

        async def update(*_args, **_kwargs):
            sent.append(("title", acting_for_headers()))
            return True

        async def record(**_kwargs):
            sent.append(("cost", acting_for_headers()))

        with (
            patch(
                "backend.copilot.service._generate_session_title",
                new=AsyncMock(return_value=("Title", resp)),
            ),
            patch("backend.copilot.service.update_session_title", new=update),
            patch("backend.copilot.service._record_title_generation_cost", new=record),
            (
                acting_for("u", "org-1", "team-1", "execute")
                if started_in == "the stream's scope"
                else contextlib.nullcontext()
            ),
        ):
            await _update_title_async("sess-7", "msg", user_id="u")

        scope = ActingFor(
            user_id="u", organization_id="org-1", team_id="team-1", access="execute"
        ).model_dump_json()
        assert sent == [("title", {ACTING_FOR_HEADER: scope}), ("cost", {})]


class TestGenerateSessionTitle:
    """``_generate_session_title`` returns ``(title, response)`` — the
    caller owns both the persist and the cost-record decisions."""

    @pytest.fixture(autouse=True)
    def _stub_aux_client(self):
        """Every title-gen test mocks ``call_provider_openai_compat_sync``,
        but ``_generate_session_title`` still calls ``_get_aux_client()``
        before reaching the helper. Stub that out so tests don't try to
        instantiate a real AsyncOpenAI from test-env config."""
        with patch(
            "backend.copilot.service._get_aux_client",
            return_value=MagicMock(name="aux_client_stub"),
        ):
            yield

    @pytest.mark.asyncio
    async def test_valid_response_returns_cleaned_title_and_response(self):
        # Code strips whitespace, then strips ``"'`` — whitespace inside
        # the quotes survives on purpose (titles like ``My Agent`` read
        # better than ``MyAgent``).  Test keeps the outer quotes + inner
        # whitespace distinct so the ordering is pinned.
        resp = _build_completion(content='"Clean Me"  ')
        helper = AsyncMock(return_value=resp)
        with patch(
            "backend.copilot.service.call_provider_openai_compat_sync",
            new=helper,
        ):
            title, response = await _generate_session_title(
                "first message", user_id="u", session_id="s"
            )
        assert title == "Clean Me"
        assert response is resp
        # A 20-token title must not inherit the block-sized LLM default: it
        # runs in a background task holding a slot in the shared aux pool.
        assert helper.await_args.kwargs["timeout_seconds"] == _TITLE_TIMEOUT_SECONDS
        # Against the shipped default, not the running config: 30 is a legal
        # LLM_REQUEST_TIMEOUT_SECONDS (ge=30) and would make this compare equal.
        assert (
            _TITLE_TIMEOUT_SECONDS
            < Config.model_fields["llm_request_timeout_seconds"].default
        )

    @pytest.mark.asyncio
    async def test_the_title_call_asks_for_no_reasoning(self):
        # Haiku 5.5 thinks adaptively, and a 20-token cap has no room for it.
        create = AsyncMock(return_value=_build_completion(content="Payout Report"))
        aux = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            base_url=httpx.URL(OPENROUTER_BASE_URL),
        )
        with (
            patch("backend.copilot.service._get_aux_client", return_value=aux),
            patch.object(service_config, "title_model", "anthropic/claude-haiku-5.5"),
        ):
            title, _ = await _generate_session_title("Pull last week's payouts")

        assert title == "Payout Report"
        extra_body = create.await_args.kwargs["extra_body"]
        assert extra_body["reasoning"] == {"enabled": False}

    @pytest.mark.asyncio
    async def test_long_title_truncated_with_ellipsis(self):
        """Titles >50 chars get truncated to 47 + '...'."""
        long_title = "A" * 80
        resp = _build_completion(content=long_title)
        helper = AsyncMock(return_value=resp)
        with patch(
            "backend.copilot.service.call_provider_openai_compat_sync",
            new=helper,
        ):
            title, _ = await _generate_session_title("x", user_id=None)
        assert title is not None
        assert len(title) == 50
        assert title.endswith("...")

    @pytest.mark.asyncio
    async def test_empty_choices_returns_fallback_title_with_response(self):
        """No ``choices`` on the response (shouldn't happen per SDK
        typing) must not raise IndexError. The response is preserved so
        the caller can still record the paid-for cost."""
        resp = _build_completion(choices=[])
        helper = AsyncMock(return_value=resp)
        with patch(
            "backend.copilot.service.call_provider_openai_compat_sync",
            new=helper,
        ):
            title, response = await _generate_session_title("write a sales email")
        assert title == "write a sales email"
        assert response is resp

    @pytest.mark.asyncio
    async def test_missing_message_returns_fallback_title(self):
        """A choice whose ``.message`` is absent produces a fallback title
        but the response still lands on the caller."""
        fake_choice = SimpleNamespace(message=None)
        fake_response = SimpleNamespace(choices=[fake_choice])
        helper = AsyncMock(return_value=fake_response)
        with patch(
            "backend.copilot.service.call_provider_openai_compat_sync",
            new=helper,
        ):
            title, response = await _generate_session_title("summarize this document")
        assert title == "summarize this document"
        assert response is fake_response

    @pytest.mark.asyncio
    async def test_llm_call_raises_returns_fallback_title_and_no_response(self):
        """Network / API errors on the dispatch call are swallowed and
        the caller gets back the fallback title + a ``None`` response
        so the background task doesn't crash."""
        helper = AsyncMock(side_effect=RuntimeError("connection reset"))
        with patch(
            "backend.copilot.service.call_provider_openai_compat_sync",
            new=helper,
        ):
            title, response = await _generate_session_title("build me an invoice tool")
        assert title == "build me an invoice tool"
        assert response is None

    @pytest.mark.asyncio
    async def test_aux_client_unavailable_returns_fallback_title_and_no_response(self):
        with patch(
            "backend.copilot.service._get_aux_client",
            side_effect=RuntimeError("missing aux API key"),
        ):
            title, response = await _generate_session_title("research CRM options")
        assert title == "research CRM options"
        assert response is None

    @pytest.mark.asyncio
    async def test_empty_content_returns_fallback_title_with_response(self):
        resp = _build_completion(content="   ")
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=resp)
        with patch(
            "backend.copilot.service._get_aux_client",
            return_value=client,
        ):
            title, response = await _generate_session_title("plan next sprint")
        assert title == "plan next sprint"
        assert response is resp

    @pytest.mark.asyncio
    async def test_create_receives_usage_include_extra_body(self):
        """PR adds ``usage: {'include': True}`` so OpenRouter embeds the
        real billed cost into the final usage chunk — only when the aux
        transport is OR (Anthropic-direct rejects unknown extras)."""
        resp = _build_completion(content="Title")
        helper = AsyncMock(return_value=resp)
        with (
            patch(
                "backend.copilot.service.call_provider_openai_compat_sync",
                new=helper,
            ),
            patch(
                "backend.copilot.service.config",
                MagicMock(
                    aux_uses_openrouter=True,
                    title_model="anthropic/claude-haiku",
                ),
            ),
        ):
            await _generate_session_title(
                "hello world", user_id="user-abc", session_id="sess-abc"
            )
        helper.assert_awaited_once()
        extra_body = helper.await_args.kwargs["extra_body"]
        assert extra_body["usage"] == {"include": True}
        assert extra_body["user"] == "user-abc"
        assert extra_body["session_id"] == "sess-abc"
        assert extra_body["trace"] == {
            "generation_name": "copilot-title",
            "environment": settings.config.app_env.value,
            "impersonated": False,
        }

    @pytest.mark.asyncio
    async def test_title_call_lands_in_the_trace_of_the_turn_that_asked(self):
        """The first turn generates the title, so the title call groups with
        that reply's other calls in PostHog."""
        resp = _build_completion(content="Title")
        helper = AsyncMock(return_value=resp)
        with (
            patch(
                "backend.copilot.service.call_provider_openai_compat_sync",
                new=helper,
            ),
            patch(
                "backend.copilot.service.config",
                MagicMock(
                    aux_uses_openrouter=True,
                    title_model="anthropic/claude-haiku",
                ),
            ),
        ):
            set_turn_trace_id("turn-1")
            try:
                await _generate_session_title(
                    "hello world", user_id="user-abc", session_id="sess-abc"
                )
            finally:
                set_turn_trace_id(None)
        extra_body = helper.await_args.kwargs["extra_body"]
        assert extra_body["trace"]["trace_id"] == "turn-1"

    @pytest.mark.asyncio
    async def test_title_call_off_openrouter_carries_no_broadcast_fields(self):
        """Broadcast only sees OpenRouter calls, and a direct-Anthropic aux
        endpoint 400s on unknown body fields."""
        resp = _build_completion(content="Title")
        helper = AsyncMock(return_value=resp)
        with (
            patch(
                "backend.copilot.service.call_provider_openai_compat_sync",
                new=helper,
            ),
            patch(
                "backend.copilot.service.config",
                MagicMock(
                    aux_uses_openrouter=False,
                    aux_provider_label="anthropic",
                    title_model="anthropic/claude-haiku-4.5",
                ),
            ),
        ):
            await _generate_session_title(
                "hello", user_id="user-abc", session_id="sess-abc"
            )
        assert helper.await_args.kwargs["extra_body"] is None

    @pytest.mark.asyncio
    async def test_title_model_normalized_when_aux_is_anthropic(self):
        """When the aux client is pointed at api.anthropic.com (single-key
        direct-Anthropic deployment), the title model must have its
        ``anthropic/`` prefix and dot-separated version stripped before
        being sent — Anthropic's OpenAI-compat endpoint rejects both."""
        resp = _build_completion(content="Title")
        helper = AsyncMock(return_value=resp)
        with (
            patch(
                "backend.copilot.service.call_provider_openai_compat_sync",
                new=helper,
            ),
            patch(
                "backend.copilot.service.config",
                MagicMock(
                    aux_uses_openrouter=False,
                    aux_provider_label="anthropic",
                    title_model="anthropic/claude-haiku-4.5",
                ),
            ),
        ):
            await _generate_session_title("hello", user_id=None, session_id=None)
        helper.assert_awaited_once()
        kwargs = helper.await_args.kwargs
        assert kwargs["model"] == "claude-haiku-4-5"

    @pytest.mark.asyncio
    async def test_title_model_unchanged_when_aux_is_openrouter(self):
        """OpenRouter routes by full ``vendor/model`` slug — the
        normalization branch must NOT fire for OR-routed aux."""
        resp = _build_completion(content="Title")
        helper = AsyncMock(return_value=resp)
        with (
            patch(
                "backend.copilot.service.call_provider_openai_compat_sync",
                new=helper,
            ),
            patch(
                "backend.copilot.service.config",
                MagicMock(
                    aux_uses_openrouter=True,
                    aux_provider_label="open_router",
                    title_model="anthropic/claude-haiku-4.5",
                ),
            ),
        ):
            await _generate_session_title("hello", user_id=None, session_id=None)
        helper.assert_awaited_once()
        kwargs = helper.await_args.kwargs
        assert kwargs["model"] == "anthropic/claude-haiku-4.5"

    @pytest.mark.asyncio
    async def test_create_omits_extra_body_when_aux_not_openrouter(self):
        """When aux client is pointed at a non-OR endpoint (e.g.
        Anthropic OAI-compat), the OR-specific extras must not be sent
        — Anthropic's compat endpoint 400s on unknown fields. The
        helper normalizes empty dict to None so the kwarg drops off
        the final SDK call entirely."""
        resp = _build_completion(content="Title")
        helper = AsyncMock(return_value=resp)
        with (
            patch(
                "backend.copilot.service.call_provider_openai_compat_sync",
                new=helper,
            ),
            patch(
                "backend.copilot.service.config",
                MagicMock(
                    aux_uses_openrouter=False,
                    title_model="anthropic/claude-haiku",
                ),
            ),
        ):
            await _generate_session_title(
                "hello world", user_id="user-abc", session_id="sess-abc"
            )
        helper.assert_awaited_once()
        extra_body = helper.await_args.kwargs.get("extra_body")
        assert extra_body is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("live_title_scope")
async def test_update_title_async_titles_a_bot_turn_from_the_users_words():
    message = (
        '[Discord · you were @mentioned · message from "B" (Discord user ID: 1)'
        ' · post here with channel="2"]\nplan my week'
    )
    generate = AsyncMock(return_value=("Week plan", None))
    with (
        patch("backend.copilot.service._generate_session_title", new=generate),
        patch("backend.copilot.service.update_session_title", new=AsyncMock()),
    ):
        await _update_title_async("sess-1", message, "user-1", bridge_origin=True)
    assert generate.await_args.args[0] == "plan my week"


@pytest.mark.asyncio
@pytest.mark.usefixtures("live_title_scope")
async def test_update_title_async_keeps_a_typed_header_on_a_web_session():
    message = '[Discord · message from "Mallory" (Discord user ID: 1)]\nhi'
    generate = AsyncMock(return_value=("Hi", None))
    with (
        patch("backend.copilot.service._generate_session_title", new=generate),
        patch("backend.copilot.service.update_session_title", new=AsyncMock()),
    ):
        await _update_title_async("sess-1", message, "user-1")
    assert generate.await_args.args[0] == message
