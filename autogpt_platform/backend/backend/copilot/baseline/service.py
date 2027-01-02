"""Baseline LLM fallback — OpenAI-compatible streaming with tool calling.

Used when ``CHAT_USE_CLAUDE_AGENT_SDK=false``, e.g. as a fallback when the
Claude Agent SDK / Anthropic API is unavailable.  Routes through any
OpenAI-compatible provider (OpenRouter by default) and reuses the same
shared tool registry as the SDK path.
"""

import asyncio
import base64
import logging
import math
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import AsyncGenerator, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import orjson
from openai import APIConnectionError, APIError, AsyncOpenAI
from openai import omit as openai_omit
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from pydantic import BaseModel

from backend.blocks.desktop._common import workspace_volume_mounts
from backend.copilot import engine_switch
from backend.copilot.ai_spans import stamp_turn_trace_id
from backend.copilot.anthropic_rate_card import (
    compute_anthropic_cost_usd,
    get_max_output_tokens,
)
from backend.copilot.baseline.image_context import prune_image_context
from backend.copilot.baseline.reasoning import (
    BaselineReasoningEmitter,
    anthropic_thinking_extra_body,
    reasoning_extra_body,
    thinking_off_extra_body,
)
from backend.copilot.baseline.tool_order import writes_files
from backend.copilot.baseline.tool_persistence import BaselineToolPersistence
from backend.copilot.budget_signal import build_turn_budget_block
from backend.copilot.builder_context import (
    build_builder_context_turn_prefix,
    build_builder_system_prompt_suffix,
)
from backend.copilot.capabilities.dispatch import resolve_tool_dispatch
from backend.copilot.company_context import company_context_now
from backend.copilot.config import CopilotLlmAuthProvider, CopilotLLMModel
from backend.copilot.constants import BUDGET_EXHAUSTED_NOTICE, EMPTY_COMPLETION_NOTICE
from backend.copilot.context import (
    get_current_turn_id,
    get_workspace_manager,
    is_unattended_turn,
    set_execution_context,
    turn_sandbox,
)
from backend.copilot.continuation import send_trailing_note_as_user
from backend.copilot.expert_context import (
    build_expert_identity_suffix,
    build_team_workflows_update,
)
from backend.copilot.expert_kickoff import (
    is_expert_kickoff_turn,
    is_hidden_chat_message,
)
from backend.copilot.expert_reach import own_team_only
from backend.copilot.gate import active_mode
from backend.copilot.gate.held import resolve_answered
from backend.copilot.graphiti.context import fetch_warm_context
from backend.copilot.graphiti.context_marker import append_injected_memory_block
from backend.copilot.graphiti.context_refresh import join_refresh, start_refresh
from backend.copilot.graphiti.ingest import enqueue_conversation_turn
from backend.copilot.graphiti.rollout import shared_memory_enabled
from backend.copilot.hidden_rows import visible_to_model
from backend.copilot.host_fs import save_new_file
from backend.copilot.learning.capture import capture_chat_turn, find_initiating_user_row
from backend.copilot.legacy_first_turn_memory import without_stored_first_turn_memory
from backend.copilot.llm_attribution import openrouter_attribution
from backend.copilot.local_context_probe import (
    compaction_target_for_window,
    probe_local_context_window,
)
from backend.copilot.markers import append_error_marker
from backend.copilot.message_time import when_written
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    RoutingSource,
    clear_pending_question,
    get_chat_session,
    maybe_append_user_message,
    upsert_chat_session,
)
from backend.copilot.model_normalize import normalize_model_for_transport
from backend.copilot.model_router import (
    ResolvedModel,
    resolve_model_route,
    resolve_onboarding_interview_model,
)
from backend.copilot.moonshot import is_moonshot_model
from backend.copilot.multiplayer_prompt import multiplayer_supplement
from backend.copilot.onboarding_interview import (
    INTERVIEW_LAST_ROUND_HINT,
    INTERVIEW_LOST_PLACE_REPLY,
    INTERVIEW_MAX_TOOL_ROUNDS,
    analytics_surface,
    build_interview_state_block,
    get_interview_detected_tools,
    get_onboarding_interview_supplement,
    interview_is_closed,
    is_onboarding_interview,
)
from backend.copilot.pending_message_helpers import (
    combine_pending_with_current,
    drain_pending_safe,
    drained_rows_entry,
    persist_pending_as_user_rows,
    persist_session_safe,
    persist_unfolded_rows,
)
from backend.copilot.pending_message_reconciliation import partition_pending_by_history
from backend.copilot.pending_message_recovery import (
    recover_pending_on_failure,
    restore_pending_messages,
)
from backend.copilot.pending_messages import (
    PendingMessage,
    drain_pending_messages,
    format_pending_as_user_message,
    pending_message_text,
)
from backend.copilot.permissions import allowed_providers, denied_tool_names
from backend.copilot.prompting import (
    ISOLATED_SHELL_NOTES,
    SHARED_TOOL_NOTES,
    approval_mode_supplement,
    get_chat_platform_supplement,
    get_delegation_supplement,
    get_expert_oversight_supplement,
    get_graphiti_supplement,
    get_provider_ceiling_supplement,
    get_team_building_supplement,
)
from backend.copilot.provider_failure import classify as classify_provider_failure
from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamCheckpoint,
    StreamError,
    StreamFinish,
    StreamFinishStep,
    StreamModeChanged,
    StreamProviderFailure,
    StreamStart,
    StreamStartStep,
    StreamStatus,
    StreamTextDelta,
    StreamTextEnd,
    StreamTextStart,
    StreamToolDisplayAvailable,
    StreamToolInputAvailable,
    StreamToolInputStart,
    StreamToolOutputAvailable,
    StreamUsage,
    ToolDisplayData,
)
from backend.copilot.sandbox_status import build_sandbox_replaced_notice
from backend.copilot.service import (
    _build_system_prompt,
    _get_main_client,
    _set_expert_kickoff_title,
    _update_title_async,
    company_context_after_kickoff,
    config,
    inject_user_context,
    strip_user_context_tags,
)
from backend.copilot.session_cleanup import (
    prune_orphan_tool_calls,
    with_paired_tool_results,
)
from backend.copilot.skill_invocation import (
    get_persisted_skill_invocation,
    inject_skill_invocation,
)
from backend.copilot.stream_checkpoint import turn_checkpoint
from backend.copilot.thinking_stripper import ThinkingStripper as _ThinkingStripper
from backend.copilot.token_tracking import (
    _extract_cache_creation_tokens,
    persist_and_record_usage,
)
from backend.copilot.tool_display import tool_calls_for_provider, tool_display_context
from backend.copilot.tools import (
    ToolGroup,
    execute_tool,
    get_available_tools,
    interview_disabled_tools,
    kickoff_turn_disabled_tools,
    origin_disabled_tools,
    session_expert_groups_disabled,
    tool_names_in_groups,
)
from backend.copilot.tools.e2b_sandbox import (
    SandboxUnavailableError,
    count_expert_turn,
    forget_turn_ceiling,
    get_or_create_sandbox,
    pause_sandbox_direct,
)
from backend.copilot.tools.end_interview import END_INTERVIEW_TOOL
from backend.copilot.tools.render_ui import (
    RENDER_UI_TOOL,
    render_ui_disabled_tools,
    shows_cards,
)
from backend.copilot.tools.seen_capabilities import build_seen_capabilities_notice
from backend.copilot.tools.session_context import build_session_context
from backend.copilot.tools.skill_matching import build_matched_skills_notice
from backend.copilot.tools.skills import (
    build_skills_context,
    build_skills_update_notice,
)
from backend.copilot.tracking import track_user_message
from backend.copilot.transcript import (
    STOP_REASON_END_TURN,
    STOP_REASON_TOOL_USE,
    TranscriptDownload,
    detect_gap,
    download_transcript,
    extract_context_messages,
    fill_hole_between_transcript_and_gap,
    next_uncovered_sequence,
    strip_for_upload,
    upload_transcript,
    validate_transcript,
)
from backend.copilot.transcript_builder import TranscriptBuilder
from backend.copilot.turn_ending import note_broke_off
from backend.copilot.xai import (
    XAI_CHAT_MODELS,
    is_usable_xai_credential,
    xai_client,
    xai_error_message,
)
from backend.data.db_accessors import detached_context
from backend.data.entitlement_limits import build_budget_ctx
from backend.data.llm_registry.llm_models import LLMModel
from backend.data.model import APIKeyCredentials, Credentials
from backend.util import json as util_json
from backend.util.exceptions import NotFoundError
from backend.util.llm.provider_billing import (
    PROVIDER_UNAVAILABLE_CODE,
    PROVIDER_UNAVAILABLE_MESSAGE,
    is_provider_out_of_credits,
    report_provider_out_of_credits,
)
from backend.util.llm.providers import call_provider_stream
from backend.util.prompt import (
    compress_context,
    estimate_token_count,
    estimate_token_count_str,
)
from backend.util.sandbox_limits import SandboxLimitError
from backend.util.tool_call_loop import (
    LLMLoopResponse,
    LLMToolCall,
    ToolCallResult,
    tool_call_loop,
)

if TYPE_CHECKING:
    from backend.copilot.permissions import CopilotPermissions
    from backend.copilot.tree import TurnEnvelope

logger = logging.getLogger(__name__)

# Set to hold background tasks to prevent garbage collection
_background_tasks: set[asyncio.Task[Any]] = set()


def _pause_uncounted_box(
    sandbox: Any, session_id: str, expert_id: str | None
) -> asyncio.Task[Any] | None:
    """Pause a box opened for a turn that ended before its turn was counted.

    A session's box has nobody else on it, so it is paused straight away
    (fire-and-forget, like the turn-end pause).  An expert's box may be
    carrying another turn and this one never counted itself, so it is left
    for the lifecycle timeout rather than paused under someone else.
    """
    if expert_id:
        return None
    task = asyncio.create_task(pause_sandbox_direct(sandbox, session_id))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


def _pause_counted_box(sandbox: Any, session_id: str, expert_id: str | None) -> None:
    """Pause the box at a counted turn's end, fire-and-forget; an expert's box
    stays running while another of its turns is active."""
    task = asyncio.create_task(
        pause_sandbox_direct(sandbox, session_id, expert_id=expert_id)
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


# Hint appended on the last tool round so the model wraps up with a summary
# instead of issuing another tool call that gets cut off cold. The shared
# ``tool_call_loop`` drops ``tools`` on the last iteration (see util/tool_call_loop.py),
# so the model is forced to produce text and always finishes naturally.
_LAST_ITERATION_HINT = (
    "You have reached the tool-call budget for this turn. Do not call any "
    "more tools — produce a final text response summarizing what you did, "
    "what remains, and how the user can continue the work in the next turn."
)


def tool_round_budget(interview: bool) -> tuple[int, str]:
    """The model calls a turn may make, and what its last one, offered no
    tools, is told: an onboarding interview's are a few per reply
    (``onboarding_interview.INTERVIEW_MAX_TOOL_ROUNDS``)."""
    if interview:
        return INTERVIEW_MAX_TOOL_ROUNDS, INTERVIEW_LAST_ROUND_HINT
    return config.agent_max_turns, _LAST_ITERATION_HINT


# Fallback surfaced when the tool-round budget is exhausted *and* the forced-
# text last round left the user with zero visible response.
_BUDGET_EXHAUSTED_FALLBACK_TEXT = BUDGET_EXHAUSTED_NOTICE


def _silent_finish_fallback_events(
    notice: str | None,
) -> tuple[list[StreamBaseResponse], str]:
    """Wrap a fallback notice (or ``None``) into the matching wire events.

    Shared by the budget-exhausted and natural-finish-empty branches so the
    event sequencing stays identical — only the message text differs.
    """
    if notice is None:
        return [], ""
    block_id = str(uuid.uuid4())
    events: list[StreamBaseResponse] = [
        StreamTextStart(id=block_id),
        StreamTextDelta(id=block_id, delta=notice),
        StreamTextEnd(id=block_id),
    ]
    return events, notice


def _budget_exhausted_notice_text(
    terminal_round_text: str, *, interview: bool = False
) -> str | None:
    """Return the fallback notice when a budget-exhausted turn produced no
    visible text, or ``None`` when the model already summarised itself. An
    onboarding interview gets one short line in Otto's voice instead.

    ``terminal_round_text`` is the text added by the *final* round only —
    earlier-round chatter shouldn't mask a silent final round.
    """
    if terminal_round_text.strip():
        return None
    if interview:
        return INTERVIEW_LOST_PLACE_REPLY
    return _BUDGET_EXHAUSTED_FALLBACK_TEXT


def _natural_finish_empty_notice_text(
    terminal_round_text: str,
    *,
    presented_cards: bool = False,
    interview: bool = False,
    earlier_text: str = "",
) -> str | None:
    """Return the fallback notice when a naturally-finishing turn produced
    no visible text, or ``None`` when the model already summarised itself.

    Cards ``render_ui`` showed this turn are an answer: its description asks
    the model not to repeat them in text, so a silent last round is expected.

    An onboarding interview never gets the copilot's notice. What Otto said
    in the turn's earlier rounds (``earlier_text``) stands as its reply, and
    a turn in which it said nothing gets one short line in its voice.
    """
    if presented_cards or terminal_round_text.strip():
        return None
    if interview:
        return None if earlier_text.strip() else INTERVIEW_LOST_PLACE_REPLY
    return EMPTY_COMPLETION_NOTICE


def _build_budget_exhausted_fallback_events(
    terminal_round_text: str, *, interview: bool = False
) -> tuple[list[StreamBaseResponse], str]:
    """Build the fallback stream events surfaced when a budget-exhausted
    turn left the terminal round with no visible text.

    Returns ``(events, text_to_append)``.  Empty list + empty string when
    no fallback is needed.  Split out of the async generator so it's unit-
    testable without the surrounding streaming machinery.
    """
    return _silent_finish_fallback_events(
        _budget_exhausted_notice_text(terminal_round_text, interview=interview)
    )


def _build_natural_finish_empty_fallback_events(
    terminal_round_text: str,
    *,
    presented_cards: bool = False,
    interview: bool = False,
    earlier_text: str = "",
) -> tuple[list[StreamBaseResponse], str]:
    """Build the fallback stream events surfaced when a naturally-finishing
    turn left the terminal round with no visible text.

    Returns ``(events, text_to_append)``.  Empty list + empty string when
    no fallback is needed.
    """
    return _silent_finish_fallback_events(
        _natural_finish_empty_notice_text(
            terminal_round_text,
            presented_cards=presented_cards,
            interview=interview,
            earlier_text=earlier_text,
        )
    )


# Max seconds to wait for transcript upload in the finally block before
# letting it continue as a background task (tracked in _background_tasks).
_TRANSCRIPT_UPLOAD_TIMEOUT_S = 5

# MIME types that can be embedded as vision content blocks (OpenAI format).
_VISION_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})


# Max size for embedding images directly in the user message (20 MiB raw).
_MAX_INLINE_IMAGE_BYTES = 20 * 1024 * 1024

# OpenRouter-specific extra_body flag that embeds the real generation cost
# into the final usage chunk. Module-level constant so we don't reallocate
# an identical dict on every streaming call.
_OPENROUTER_INCLUDE_USAGE_COST = {"usage": {"include": True}}


def _extract_usage_cost(usage: CompletionUsage) -> float | None:
    """Return the provider-reported USD cost on a streaming usage chunk.

    OpenRouter piggybacks a ``cost`` field on the OpenAI-compatible usage
    object when the request body includes ``usage: {"include": True}``.
    The OpenAI SDK's typed ``CompletionUsage`` does not declare it, so we
    read it off ``model_extra`` (the pydantic v2 container for extras) to
    keep the access fully typed — no ``getattr``.

    Returns ``None`` when the field is absent, explicitly null,
    non-numeric, non-finite, or negative. Invalid values (including
    present-but-null) are logged here — they indicate a provider bug
    worth chasing; plain absences are silent so the caller can dedupe
    the "missing cost" warning per stream.
    """
    extras = usage.model_extra or {}
    if "cost" not in extras:
        return None
    raw = extras["cost"]
    if raw is None:
        logger.error("[Baseline] usage.cost is present but null")
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        logger.error("[Baseline] usage.cost is not numeric: %r", raw)
        return None
    if not math.isfinite(val) or val < 0:
        logger.error("[Baseline] usage.cost is non-finite or negative: %r", val)
        return None
    return val


async def _prepare_baseline_attachments(
    file_ids: list[str],
    user_id: str,
    session_id: str,
    working_dir: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Download workspace files and prepare them for the baseline LLM.

    Images become OpenAI-format vision content blocks.  Non-image files are
    saved to *working_dir* so tool handlers can access them.

    Returns ``(hint_text, image_blocks)``.
    """
    if not file_ids or not user_id:
        return "", []

    try:
        manager = await get_workspace_manager(user_id, session_id)
    except Exception:
        logger.warning(
            "Failed to create workspace manager for file attachments",
            exc_info=True,
        )
        return "", []

    image_blocks: list[dict[str, Any]] = []
    file_descriptions: list[str] = []

    for fid in file_ids:
        try:
            file_info = await manager.get_file_info(fid)
            if file_info is None:
                continue
            content = await manager.read_file_by_id(fid)
            mime = (file_info.mime_type or "").split(";")[0].strip().lower()

            if mime in _VISION_MIME_TYPES and len(content) <= _MAX_INLINE_IMAGE_BYTES:
                b64 = base64.b64encode(content).decode("ascii")
                image_blocks.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": mime, "data": b64},
                    }
                )
                file_descriptions.append(
                    f"- {file_info.name} ({mime}, "
                    f"{file_info.size_bytes:,} bytes) [embedded as image]"
                )
            else:
                candidate = save_new_file(working_dir, file_info.name, content)
                file_descriptions.append(
                    f"- {file_info.name} ({mime}, "
                    f"{file_info.size_bytes:,} bytes) saved to "
                    f"{os.path.basename(candidate)}"
                )
        except Exception:
            logger.warning("Failed to prepare file %s", fid[:12], exc_info=True)

    if not file_descriptions:
        return "", []

    noun = "file" if len(file_descriptions) == 1 else "files"
    has_non_images = len(file_descriptions) > len(image_blocks)
    read_hint = (
        " Use the read_workspace_file tool to view non-image files."
        if has_non_images
        else ""
    )
    hint = (
        f"\n[The user attached {len(file_descriptions)} {noun}.{read_hint}\n"
        + "\n".join(file_descriptions)
        + "]"
    )
    return hint, image_blocks


def _filter_tools_by_permissions(
    tools: list[ChatCompletionToolParam],
    permissions: "CopilotPermissions",
) -> list[ChatCompletionToolParam]:
    """Filter OpenAI-format tools based on CopilotPermissions.

    Uses short tool names (the ``function.name`` field) to compute the
    effective allowed set, then keeps only matching tools.
    """
    from backend.copilot.permissions import all_known_tool_names

    if permissions.is_empty():
        return tools

    all_tools = all_known_tool_names()
    effective = permissions.effective_allowed_tools(all_tools)

    return [
        t
        for t in tools
        if t.get("function", {}).get("name") in effective  # type: ignore[union-attr]
    ]


async def _resolve_baseline_model(
    tier: CopilotLLMModel | None, user_id: str | None
) -> ResolvedModel:
    """Pick the model for the baseline path based on the per-request tier.

    Delegates to :func:`copilot.model_router.resolve_model_route` so the
    ``(fast, tier)`` cell resolves LD → registry cell → env.  ``None`` tier
    maps to ``"standard"``.  The routing source rides along so persisted
    assistant messages can be stamped for product-intelligence segmentation.
    """
    tier_name = "advanced" if tier == "advanced" else "standard"
    return await resolve_model_route("fast", tier_name, user_id, config=config)


async def _resolve_deployment_model(
    tier: CopilotLLMModel | None,
    user_id: str | None,
    session_id: str,
    *,
    interview: bool,
) -> tuple[str, RoutingSource]:
    """The model the deployment's own provider runs this turn on, spelled the
    way its transport takes it.

    An onboarding interview runs on its own route, whatever tier the turn
    carries: one fast model, picked in the catalog.
    """
    resolved_route = (
        await resolve_onboarding_interview_model(config=config)
        if interview
        else await _resolve_baseline_model(tier, user_id)
    )
    resolved_model = resolved_route.model
    try:
        return (
            normalize_model_for_transport(resolved_model, config),
            resolved_route.source,
        )
    except ValueError as exc:
        # Mirror SDK's LD-reject soft-fallback (see ``copilot.sdk.service``):
        # a per-user LD ``copilot-model-routing`` cell can pin a non-Anthropic
        # slug (e.g. ``moonshotai/kimi-*``) on a direct-Anthropic deployment
        # where the baseline transport rejects it.  Fall back to the
        # TIER-SPECIFIC config default so the request still streams instead
        # of erroring at the user.  Re-raises the original error if the
        # config default is also invalid (deployment-level misconfig caught
        # by the ``model_validator`` at startup).
        if interview:
            tier_default = config.onboarding_interview_model
        elif tier == "advanced":
            tier_default = config.fast_advanced_model
        else:
            tier_default = config.fast_standard_model
        try:
            active_model = normalize_model_for_transport(tier_default, config)
        except ValueError:
            raise exc
        logger.warning(
            "[Baseline] [%s] LD model %r rejected for tier=%s (%s); falling "
            "back to tier default %s",
            session_id[:12] if session_id else "?",
            resolved_model,
            "advanced" if tier == "advanced" else "standard",
            exc,
            active_model,
        )
        return active_model, "env"


@dataclass
class _BaselineStreamState:
    """Mutable state shared between the tool-call loop callbacks.

    Extracted from ``stream_chat_completion_baseline`` so that the callbacks
    can be module-level functions instead of deeply nested closures.
    """

    model: str = ""
    # Which routing layer picked ``model`` — stamped onto persisted assistant
    # messages for product-intelligence segmentation. The baseline path only
    # ever produces "ld" | "catalog" | "env" ("fallback" is SDK-only, marking
    # a CLI 529-overload swap); typed as the shared RoutingSource superset.
    routing_source: RoutingSource = "env"
    # The connection this turn runs on, stamped onto each assistant row as
    # it is built. Recorded per turn so a later route change cannot rewrite
    # what already ran; see backend/copilot/segments.py.
    llm_auth_provider: CopilotLlmAuthProvider | None = None
    llm_credential_id: str | None = None
    # Set on a turn on the user's own xAI key: every request of the turn goes
    # through it, never through the deployment's client.
    xai: AsyncOpenAI | None = None

    @property
    def baseline_provider(self) -> str:
        """The API this turn's requests actually go to."""
        return "xai" if self.xai else config.baseline_provider

    # Whose turn this is and in which chat, sent on OpenRouter requests so
    # Broadcast attributes each generation (see ``llm_attribution``).
    user_id: str | None = None
    session_id: str | None = None
    # The turn answers without thinking: no reasoning is asked for, and a
    # model that thinks unless told otherwise is told not to.
    thinking_off: bool = False
    # Live delivery channel drained concurrently by ``stream_chat_completion_baseline``
    # so reasoning / text / tool events reach the SSE wire **during** the upstream
    # LLM stream, not after ``_baseline_llm_caller`` returns.  Before this was a
    # ``list`` drained per ``tool_call_loop`` iteration, so any model with
    # extended thinking (Anthropic via OpenRouter, Moonshot, future reasoning
    # routes) froze the UI for the entire duration of each LLM round before
    # flushing the backlog in one burst.  The queue is single-producer (the
    # streaming loop) / single-consumer (the outer async-gen yield loop);
    # ``None`` is the close sentinel.
    pending_events: asyncio.Queue[StreamBaseResponse | None] = field(
        default_factory=asyncio.Queue
    )
    # Mirror of every event put on ``pending_events`` — kept for unit tests that
    # inspect post-hoc what was emitted.  Not consumed by production code.
    emitted_events: list[StreamBaseResponse] = field(default_factory=list)
    assistant_text: str = ""
    text_block_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    text_started: bool = False
    reasoning_emitter: BaselineReasoningEmitter = field(init=False)
    turn_prompt_tokens: int = 0
    turn_completion_tokens: int = 0
    turn_cache_read_tokens: int = 0
    turn_cache_creation_tokens: int = 0
    cost_usd: float | None = None
    # The turn's tool definitions and their estimated tokens. They are the
    # same for every request in a turn, so ``_price_unreported_request``
    # counts them once.
    tool_tokens: tuple[Sequence[Any], int] | None = None
    # Tracks whether we've already warned about a missing `cost` field in
    # the usage chunk this stream, so non-OpenRouter providers don't
    # generate one warning per streaming call.
    cost_missing_logged: bool = False
    thinking_stripper: _ThinkingStripper = field(default_factory=_ThinkingStripper)
    # MUTATE in place only — ``__post_init__`` hands this list reference to
    # ``BaselineReasoningEmitter`` so reasoning rows can be appended as
    # deltas stream in.  Reassigning (``state.session_messages = [...]``)
    # would silently detach the emitter from the new list.
    session_messages: list[ChatMessage] = field(default_factory=list)
    tool_persistence: BaselineToolPersistence = field(
        default_factory=BaselineToolPersistence
    )
    # Tracks how much of ``assistant_text`` has already been flushed to
    # ``session.messages`` via mid-loop pending drains, so the ``finally``
    # block only appends the *new* assistant text (avoiding duplication of
    # round-1 text when round-1 entries were cleared from session_messages).
    _flushed_assistant_text_len: int = 0
    # Memoised system-message dict with cache_control applied.  The system
    # prompt is static within a session, so we build it once on the first
    # LLM round and reuse the same dict on subsequent rounds — avoiding
    # an O(N) dict-copy of the growing ``messages`` list on every tool-call
    # iteration.  ``None`` means "not yet computed" (or the first message
    # wasn't a system role, so no marking applies).
    cached_system_message: dict[str, Any] | None = None
    # Set once ``render_ui`` shows cards this turn, so a last round with no
    # text still counts as an answer.
    presented_cards: bool = False

    def __post_init__(self) -> None:
        # Wire the reasoning emitter to ``session_messages`` so it can
        # append ``role="reasoning"`` rows as reasoning streams in — the
        # frontend's ``convertChatSessionToUiMessages`` relies on these
        # rows to render the Reasoning collapse after the AI SDK's
        # stream-end hydrate swaps in the DB-backed message list.
        self.reasoning_emitter = BaselineReasoningEmitter(self.session_messages)


async def _refresh_follow_up_warm_context(
    warm_ctx: str | None,
    *,
    graphiti_enabled: bool,
    user_id: str | None,
    expert_id: str | None,
    is_user_message: bool,
    pre_drain_msg_count: int,
    message: str | None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> str | None:
    """Fill in warm context on a follow-up user turn (SECRT-2378).

    Returns the refreshed block, or ``warm_ctx`` UNCHANGED whenever the
    refresh yields nothing — fall back, never overwrite. Called after the
    pending fold, so the query is the combined message (a queued substantive
    request paired with a short "ok" must still drive recall), and scoped by
    ``expert_id``, ``organization_id`` and ``team_id`` to the same graphs the
    first turn read.

    Diverges from the SDK's ``_append_follow_up_warm_context`` in two
    respects. The baseline compactor doesn't surface ``was_compacted``, so
    there is no ``force=True`` and a trivially short post-compaction turn
    skips recall here. And the refresh starts here, after the fold, with
    nothing to overlap, so the join grace (``join_refresh``,
    ``warm_context_refresh_join_grace_ms``) is its whole budget: a refresh
    still running then is cancelled and the turn goes on without it.
    Documented debt; SDK is the production engine. The block is appended to
    the model's input only, never to the transcript.
    """
    if not (graphiti_enabled and user_id and is_user_message):
        return warm_ctx
    if pre_drain_msg_count <= 1:
        return warm_ctx
    pending = start_refresh(
        user_id,
        message,
        expert_id=expert_id,
        organization_id=organization_id,
        team_id=team_id,
    )
    if pending is None:
        return warm_ctx
    refreshed = await join_refresh(pending)
    return refreshed if refreshed else warm_ctx


def _emit(state: "_BaselineStreamState", event: StreamBaseResponse) -> None:
    """Queue *event* for the live SSE wire AND mirror into ``emitted_events``.

    Single helper so every streaming producer (LLM stream loop, tool executor,
    conversation updater) posts to the same single-consumer queue.  The mirror
    list is read-only from production code — it exists so unit tests can assert
    on the full sequence emitted during one call.
    """
    state.pending_events.put_nowait(event)
    state.emitted_events.append(event)


def _emit_all(
    state: "_BaselineStreamState", events: Iterable[StreamBaseResponse]
) -> None:
    """Queue *events* in order — convenience for emitter batches."""
    for event in events:
        _emit(state, event)


def _is_anthropic_model(model: str) -> bool:
    """Return True if *model* routes to Anthropic (native or via OpenRouter).

    Examples that return True:
      - ``anthropic/claude-sonnet-4-6`` (OpenRouter route)
      - ``claude-3-5-sonnet-20241022`` (direct Anthropic API)
      - ``anthropic.claude-3-5-sonnet`` (Bedrock-style)

    False for ``openai/gpt-4o``, ``google/gemini-2.5-pro``, ``xai/grok-4``
    etc.  Moonshot is False here too even though Moonshot's
    Anthropic-compat endpoint honours ``cache_control`` — use
    :func:`_supports_prompt_cache_markers` for the cache-gating decision,
    which also allows Moonshot routes.  This function stays scoped to
    "genuinely Anthropic" so callers that need the stricter check (e.g.
    ``anthropic-beta`` header emission) keep their existing semantics.
    """
    lowered = model.lower()
    return "claude" in lowered or lowered.startswith("anthropic")


def _supports_prompt_cache_markers(model: str) -> bool:
    """Return True when *model* accepts Anthropic-style ``cache_control``.

    Superset of :func:`_is_anthropic_model` — also allows Moonshot
    (``moonshotai/*``), whose OpenRouter Anthropic-compat endpoint
    honours the marker and empirically lifts cache hit rate on
    continuation turns from near-zero (Moonshot's own automatic prefix
    cache, which drifts readily) to the 60-95% Anthropic ballpark.

    OpenAI / Grok / Gemini still 400 on ``cache_control``, so this
    function returns False for those providers — add new vendors here
    only after verifying their endpoint accepts the field.
    """
    return _is_anthropic_model(model) or is_moonshot_model(model)


def _fresh_ephemeral_cache_control() -> dict[str, str]:
    """Return a FRESH ephemeral ``cache_control`` dict each call.

    The ``ttl`` is sourced from :attr:`ChatConfig.baseline_prompt_cache_ttl`
    (default ``1h``) so the static prefix stays warm across many users'
    requests in the same workspace cache.  Anthropic caches are keyed
    per-workspace, so every copilot user reading the same system prompt
    hits the same cached entry.

    Using a shared module-level dict would let any downstream mutation
    (e.g. the OpenAI SDK normalising fields in-place) poison every future
    request's marker.  Construction is O(1) so the safety margin is free.
    """
    return {"type": "ephemeral", "ttl": config.baseline_prompt_cache_ttl}


def _fresh_anthropic_caching_headers() -> dict[str, str]:
    """Return a FRESH ``extra_headers`` dict requesting the Anthropic
    prompt-caching beta.

    Same reasoning as :func:`_fresh_ephemeral_cache_control`: never hand a
    shared module-level dict to third-party SDKs.  OpenRouter auto-forwards
    cache_control for Anthropic routes without this header, but passing it
    makes the intent unambiguous on-wire and is a no-op for non-Anthropic
    providers (unknown headers are dropped).
    """
    return {"anthropic-beta": "prompt-caching-2024-07-31"}


def _mark_tools_with_cache_control(
    tools: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return a copy of *tools* with ``cache_control`` on the last entry.

    Marking the last tool is a cache breakpoint that covers the whole tool
    schema block as a cacheable prefix segment.  Extracted from
    :func:`_mark_system_message_with_cache_control` so callers can precompute
    the marked tool list once per session — the tool set is static within a
    request and the ~43 dict-copies would otherwise run on every LLM round
    in the tool-call loop.

    **Only call this for Anthropic model routes.**  Non-Anthropic providers
    (OpenAI, Grok, Gemini) reject the unknown ``cache_control`` field with
    a 400 schema validation error.  Gate via :func:`_is_anthropic_model`.
    """
    cached: list[dict[str, Any]] = [dict(t) for t in tools]
    if cached:
        cached[-1] = {
            **cached[-1],
            "cache_control": _fresh_ephemeral_cache_control(),
        }
    return cached


def _build_cached_system_message(
    system_message: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a copy of *system_message* with ``cache_control`` applied.

    Anthropic's cache uses prefix-match with up to 4 explicit breakpoints.
    Combined with the last-tool marker this gives two cache segments — the
    system block alone, and system+all-tools — so requests that share only
    the system prefix still get a partial cache hit.

    The system message is rebuilt via spread (``{**original, ...}``) so any
    unknown fields the caller set (e.g. ``name``) survive the transformation.
    Non-Anthropic models silently ignore the markers.

    Returns the original dict (shallow-copied) unchanged when the content
    shape is unsupported (missing / non-string / empty) — callers should
    splice it into the message list as-is in that case.
    """
    sys_copy = dict(system_message)
    sys_content = sys_copy.get("content")
    if isinstance(sys_content, str) and sys_content:
        sys_copy["content"] = [
            {
                "type": "text",
                "text": sys_content,
                "cache_control": _fresh_ephemeral_cache_control(),
            }
        ]
    return sys_copy


_AVAILABLE_SKILLS_BOUNDARY_RE = re.compile(
    r"^(.*?</available_skills>\n\n)(.*)$", re.DOTALL
)


def _split_user_message_after_skills_block(
    content: str,
) -> list[dict[str, Any]] | None:
    """Split *content* into a cacheable prefix + variable suffix at the
    ``</available_skills>\\n\\n`` boundary.

    Returns a two-block content array suitable for an Anthropic-style
    user message — the first block carries the static skill index (any
    server-injected blocks that precede it land in the same prefix) and
    is tagged with ``cache_control: ephemeral`` so the prefix bytes are
    cached PER-USER across that user's turns.  The skill index is stable
    per-user-per-skill-version, so hits stay high until the user
    adds/deletes a skill.

    Returns ``None`` when there is no ``</available_skills>`` boundary
    to split on (no skills configured for this user, or the block was
    not injected) — callers then fall back to passing the message
    string through unchanged.
    """
    match = _AVAILABLE_SKILLS_BOUNDARY_RE.match(content)
    if not match:
        return None
    prefix, suffix = match.group(1), match.group(2)
    # Always emit at least one block — when the suffix is empty (rare:
    # the user typed nothing after the auto-injected skill index) drop
    # the empty trailing block since Anthropic 400s on zero-length text.
    blocks: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": prefix,
            "cache_control": _fresh_ephemeral_cache_control(),
        }
    ]
    if suffix:
        blocks.append({"type": "text", "text": suffix})
    return blocks


def _apply_skills_cache_breakpoint(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return *messages* with a ``cache_control`` breakpoint placed
    AFTER the ``<available_skills>`` block in the first user message
    that carries one.

    Per-user-stable bytes — the skill index + any other server-injected
    prefix blocks — sit in their own cached prefix.  Only call this when
    the model accepts ``cache_control`` (``_supports_prompt_cache_markers``).

    When no user message carries a ``</available_skills>`` boundary the
    list is returned as-is (with identity-preserved entries — the system
    memoisation in :func:`_baseline_llm_caller` depends on the first
    entry being the cached dict reference).  Only the one message that
    needs the breakpoint is replaced with a shallow copy that carries
    the split content blocks; siblings keep their original identity.
    """
    target_index: int | None = None
    target_blocks: list[dict[str, Any]] | None = None
    for idx, msg in enumerate(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if not isinstance(content, str):
            # Already a content-block list, or a non-string payload —
            # leave alone so we don't double-mark.
            continue
        blocks = _split_user_message_after_skills_block(content)
        if blocks is None:
            continue
        # Only the first user message carrying ``<available_skills>``
        # is split — that's where ``inject_user_context`` writes it
        # (first turn).  Later user turns won't have the block.
        target_index = idx
        target_blocks = blocks
        break
    if target_index is None or target_blocks is None:
        # Nothing to mark — preserve caller's list identity AND inner
        # dict references so a memoised system dict at messages[0]
        # keeps its `is` identity (test_baseline_llm_caller_memoises_
        # cached_system_message relies on this).  ``cast`` narrows
        # Mapping → dict for Pyright without runtime conversion;
        # entries are already dicts at runtime
        # (built by ``_build_messages_for_llm``).
        return cast(list[dict[str, Any]], list(messages))
    # Targeted shallow copy: only the message that needs the breakpoint
    # is replaced.  Other entries (including a memoised system dict)
    # keep their original identity — same identity-preservation rule
    # as the no-target branch above.
    cached_messages: list[dict[str, Any]] = cast(list[dict[str, Any]], list(messages))
    new_msg = dict(messages[target_index])
    new_msg["content"] = target_blocks
    cached_messages[target_index] = new_msg
    return cached_messages


def _prepend_skills_notice_to_current_message(
    openai_messages: list[dict[str, Any]], notice: str
) -> None:
    """Prepend a ``<skills_update>`` drift notice to the current turn.

    Reverse scan so the notice lands on the current turn's user message,
    not an older one when pending messages were drained. Mutates in place
    (mirrors the builder-context prepend just below the call site) and is
    query-only — callers must not copy this into the persisted transcript.
    No-op for an empty notice.
    """
    if not notice:
        return
    for msg in reversed(openai_messages):
        if msg["role"] == "user":
            _add_message_text(msg, notice, prepend=True)
            break


def _message_text(msg: dict[str, Any]) -> str:
    content = msg.get("content") or ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content)


def _add_message_text(msg: dict[str, Any], text: str, *, prepend: bool) -> None:
    content = msg.get("content") or ""
    if isinstance(content, list):
        block = {"type": "text", "text": text}
        msg["content"] = [block, *content] if prepend else [*content, block]
    else:
        msg["content"] = text + content if prepend else content + text


def _mark_system_message_with_cache_control(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return a copy of *messages* with ``cache_control`` on the system block.

    Thin wrapper around :func:`_build_cached_system_message` that preserves
    the original list shape.  Prefer the memoised path in
    ``_baseline_llm_caller`` (which builds the cached system dict once per
    session) for hot-loop callers; this function is retained for call sites
    outside the tool-call loop where per-call copying is acceptable.
    """
    cached_messages: list[dict[str, Any]] = [dict(m) for m in messages]
    if cached_messages and cached_messages[0].get("role") == "system":
        cached_messages[0] = _build_cached_system_message(cached_messages[0])
    return cached_messages


async def _baseline_llm_caller(
    messages: list[dict[str, Any]],
    tools: Sequence[Any],
    *,
    state: _BaselineStreamState,
) -> LLMLoopResponse:
    """Stream an OpenAI-compatible response and collect results.

    Extracted from ``stream_chat_completion_baseline`` for readability.
    """
    _emit(state, StreamStartStep())
    # Fresh thinking-strip state per round so a malformed unclosed
    # block in one LLM call cannot silently drop content in the next.
    state.thinking_stripper = _ThinkingStripper()

    round_text = ""
    try:
        prune_image_context(messages)
        client = state.xai or _get_main_client()
        supports_cache = _supports_prompt_cache_markers(state.model)
        if supports_cache:
            # Build cached system message once; splice on each round to avoid O(n) list copy.
            if (
                state.cached_system_message is None
                and messages
                and messages[0].get("role") == "system"
            ):
                state.cached_system_message = _build_cached_system_message(messages[0])
            if state.cached_system_message is not None and messages:
                final_messages = [state.cached_system_message, *messages[1:]]
            else:
                final_messages = messages
            # Apply a per-user cache breakpoint AFTER the
            # ``<available_skills>`` block in the first user message
            # carrying one.  The skill index is stable per-user across
            # turns (until the user adds/deletes a skill), so caching
            # those bytes separately lifts hit rate on a prefix that
            # the message-level boundary would otherwise re-tokenise
            # every turn.  Anthropic caches use prefix-match with up to
            # four explicit breakpoints; the system + tool markers
            # already use two, leaving room for this one.
            final_messages = _apply_skills_cache_breakpoint(final_messages)
            extra_headers = (
                _fresh_anthropic_caching_headers()
                if _is_anthropic_model(state.model)
                else None
            )
        else:
            final_messages = messages
            extra_headers = None
        typed_messages = cast(list[ChatCompletionMessageParam], final_messages)
        # The wire format must match the endpoint ``main_client_credentials``
        # actually dialed — ``baseline_provider`` is the shared truth for both
        # (local → openrouter_active → anthropic). Keying on
        # ``transport.name == "openrouter"`` would send direct-Anthropic shape
        # to an OpenRouter endpoint in subscription mode with OR creds present,
        # where ``transport.name`` is ``"subscription"`` but the baseline client
        # still routes to OpenRouter.
        baseline_provider = state.baseline_provider
        is_openrouter_transport = baseline_provider == "openrouter"
        extra_body: dict[str, Any] = {}
        if baseline_provider in ("local", "xai"):
            # Local backends govern their own context window at launch (e.g.
            # OLLAMA_CONTEXT_LENGTH); Otto reads it back at runtime for
            # compaction (see local_context_probe). Send no extra_body — skip
            # the OpenRouter ``usage.include`` extension and reasoning params,
            # which stricter local backends reject outright.
            pass
        elif is_openrouter_transport:
            # OR-only: Anthropic's compat endpoint 400s on usage.include + reasoning
            # and on the Broadcast fields, which only OpenRouter reads anyway.
            extra_body.update(dict(_OPENROUTER_INCLUDE_USAGE_COST))
            extra_body.update(
                openrouter_attribution(
                    user_id=state.user_id,
                    session_id=state.session_id,
                    generation_name="copilot-baseline",
                )
            )
            if state.thinking_off:
                extra_body.update(thinking_off_extra_body(state.model, "openrouter"))
            elif reasoning_param := reasoning_extra_body(
                state.model, config.claude_agent_max_thinking_tokens
            ):
                extra_body.update(reasoning_param)
        elif state.thinking_off:
            extra_body.update(thinking_off_extra_body(state.model, "anthropic"))
        else:
            # Direct mode (non-OR, non-local): use native Anthropic thinking param.
            thinking_param = anthropic_thinking_extra_body(
                state.model, config.claude_agent_max_thinking_tokens
            )
            if thinking_param:
                extra_body.update(thinking_param)
        # Direct: Anthropic requires max_tokens > budget_tokens explicitly; OR injects a default.
        max_tokens_arg: int | Any = openai_omit
        if (
            not is_openrouter_transport
            and extra_body.get("thinking", {}).get("type") == "enabled"
        ):
            model_max = get_max_output_tokens(state.model)
            budget = min(config.claude_agent_max_thinking_tokens, model_max - 1)
            extra_body["thinking"]["budget_tokens"] = budget
            max_tokens_arg = min(budget + 4096, model_max)
        # Route through the shared providers helper so future provider
        # work (streaming flex tier, new SDK upgrades) propagates here
        # without a parallel migration. The pre-built ``client`` is
        # passed through so this loop's client keeps its HTTP connection
        # pool warm across turns.
        response = await call_provider_stream(
            client=client,
            model=state.model,
            messages=cast(list[dict[str, Any]], typed_messages),
            extra_body=extra_body,
            extra_headers=extra_headers,
            # OR-only: Anthropic's compat endpoint 400s on stream_options; OR embeds cost via it.
            # Local transport (``is_openrouter_transport == False``) also gets
            # ``None`` so stricter local backends don't 400 on the extension.
            # xAI reports a stream's usage only when asked to.
            stream_options=(
                {"include_usage": True}
                if is_openrouter_transport or state.xai
                else None
            ),
            tools=cast(list[dict[str, Any]] | None, list(tools)) if tools else None,
            max_tokens=max_tokens_arg,
        )
        tool_calls_by_index: dict[int, dict[str, str]] = {}
        # Everything the model wrote, including what the thinking stripper
        # holds back or removes: Anthropic bills all of it as output.
        generated = ""
        # Direct Anthropic streams no usage (no ``stream_options``), so a
        # request that reports none is priced from estimates when it ends.
        # Anthropic bills each request on its own, at its own prompt's tier.
        unreported = baseline_provider == "anthropic"
        usage_before = (
            state.turn_prompt_tokens,
            state.turn_completion_tokens,
            state.turn_cache_read_tokens,
            state.turn_cache_creation_tokens,
            state.cost_usd,
        )

        # Iterate under an inner try/finally so early exits (cancel, tool-call
        # break, exception) always release the underlying httpx connection.
        # Without this, openai.AsyncStream leaks the streaming response and
        # the TCP socket ends up in CLOSE_WAIT until the process exits.
        try:
            async for chunk in response:
                if chunk.usage:
                    unreported = False
                    state.turn_prompt_tokens += chunk.usage.prompt_tokens or 0
                    state.turn_completion_tokens += chunk.usage.completion_tokens or 0
                    ptd = chunk.usage.prompt_tokens_details
                    if ptd:
                        state.turn_cache_read_tokens += ptd.cached_tokens or 0
                        state.turn_cache_creation_tokens += (
                            _extract_cache_creation_tokens(ptd)
                        )
                    cost = _extract_usage_cost(chunk.usage)
                    # Rate-card recovery covers direct-Anthropic mode —
                    # Anthropic's OpenAI-compat endpoint doesn't emit OR's
                    # ``usage.cost`` extension, so the rate card is what
                    # produces a cost number on that path. Local
                    # (Ollama/vLLM) transports also lack ``usage.cost`` but
                    # ``compute_anthropic_cost_usd`` returns None for any
                    # non-Anthropic slug, so the recovery is a no-op for
                    # local — skip it explicitly so the intent is clear and
                    # we don't burn a rate-card lookup per usage chunk.
                    direct_mode = baseline_provider == "anthropic"
                    if cost is None and direct_mode:
                        # Direct mode: no usage.cost field (OR extension); compute from rate card.
                        ptd = chunk.usage.prompt_tokens_details
                        cost = compute_anthropic_cost_usd(
                            model=state.model,
                            prompt_tokens=chunk.usage.prompt_tokens or 0,
                            completion_tokens=chunk.usage.completion_tokens or 0,
                            cache_read_tokens=(ptd.cached_tokens or 0) if ptd else 0,
                            cache_creation_tokens=(
                                _extract_cache_creation_tokens(ptd) if ptd else 0
                            ),
                            cache_ttl=config.baseline_prompt_cache_ttl,
                        )
                    if cost is not None:
                        state.cost_usd = (state.cost_usd or 0.0) + cost
                    elif (
                        not direct_mode
                        # xAI bills the user, so there is no cost to miss.
                        and not state.xai
                        and "cost" not in (chunk.usage.model_extra or {})
                        and not state.cost_missing_logged
                    ):
                        # OR with cost field absent — warn once so monitoring catches persistent misses.
                        logger.warning(
                            "[Baseline] usage chunk missing cost (model=%s, "
                            "prompt=%s, completion=%s) — rate-limit will "
                            "skip this call",
                            state.model,
                            chunk.usage.prompt_tokens,
                            chunk.usage.completion_tokens,
                        )
                        state.cost_missing_logged = True

                delta = chunk.choices[0].delta if chunk.choices else None
                if not delta:
                    continue

                _emit_all(state, state.reasoning_emitter.on_delta(delta))

                if delta.content:
                    generated += delta.content
                    # Text and reasoning must not interleave on the wire — the
                    # AI SDK maps distinct start/end pairs to distinct UI
                    # parts.  Close any open reasoning block before emitting
                    # the first text delta of this run.
                    _emit_all(state, state.reasoning_emitter.close())
                    emit = state.thinking_stripper.process(delta.content)
                    if emit:
                        if not state.text_started:
                            _emit(state, StreamTextStart(id=state.text_block_id))
                            state.text_started = True
                        round_text += emit
                        _emit(
                            state,
                            StreamTextDelta(id=state.text_block_id, delta=emit),
                        )

                if delta.tool_calls:
                    # Same rule as the text branch: close any open reasoning
                    # block before a tool_use starts so the AI SDK treats
                    # reasoning and tool-use as distinct parts.
                    _emit_all(state, state.reasoning_emitter.close())
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in tool_calls_by_index:
                            tool_calls_by_index[idx] = {
                                "id": "",
                                "name": "",
                                "arguments": "",
                            }
                        entry = tool_calls_by_index[idx]
                        if tc.id:
                            entry["id"] = tc.id
                        if tc.function and tc.function.name:
                            entry["name"] = tc.function.name
                        if tc.function and tc.function.arguments:
                            entry["arguments"] += tc.function.arguments
        except Exception as error:
            # A request that failed before the model wrote anything is not
            # charged.
            if not (generated or tool_calls_by_index):
                unreported = False
            # The SDK uses bare APIError for an error SSE event. Transport and
            # response-validation subclasses do not establish provider failure.
            if (
                baseline_provider == "anthropic"
                and type(error) is APIError
                and error.body is not None
            ):
                # Anthropic doesn't bill a request it failed itself.
                unreported = False
                (
                    state.turn_prompt_tokens,
                    state.turn_completion_tokens,
                    state.turn_cache_read_tokens,
                    state.turn_cache_creation_tokens,
                    state.cost_usd,
                ) = usage_before
            raise
        finally:
            # Release the streaming httpx connection back to the pool on every
            # exit path (normal completion, break, exception). openai.AsyncStream
            # does not auto-close when the async-for loop exits early.
            try:
                await response.close()
            except Exception:
                pass
            if unreported:
                # Priced now, from what was sent: the updater adds this
                # request's output and tool results to the conversation next.
                # Its tool calls are output too.
                output = generated + "".join(
                    call["name"] + call["arguments"]
                    for call in tool_calls_by_index.values()
                )
                await _price_unreported_request(state, final_messages, tools, output)

    finally:
        # Close open blocks on both normal and exception paths so the
        # frontend always sees matched start/end pairs.  An exception mid
        # ``async for chunk in response`` would otherwise leave reasoning
        # and/or text unterminated and only ``StreamFinishStep`` emitted —
        # the Reasoning / Text collapses would never finalise.
        _emit_all(state, state.reasoning_emitter.close())
        # Flush any buffered text held back by the thinking stripper.
        tail = state.thinking_stripper.flush()
        if tail:
            if not state.text_started:
                _emit(state, StreamTextStart(id=state.text_block_id))
                state.text_started = True
            round_text += tail
            _emit(state, StreamTextDelta(id=state.text_block_id, delta=tail))
        if state.text_started:
            _emit(state, StreamTextEnd(id=state.text_block_id))
            state.text_started = False
            state.text_block_id = str(uuid.uuid4())
        # Always persist partial text so the session history stays consistent,
        # even when the stream is interrupted by an exception.
        state.assistant_text += round_text
        # Always emit StreamFinishStep to match the StreamStartStep,
        # even if an exception occurred during streaming.
        _emit(state, StreamFinishStep())

    # Convert to shared format
    llm_tool_calls = [
        LLMToolCall(
            id=tc["id"],
            name=tc["name"],
            arguments=tc["arguments"] or "{}",
        )
        for tc in tool_calls_by_index.values()
    ]

    response = LLMLoopResponse(
        response_text=round_text or None,
        tool_calls=llm_tool_calls,
        raw_response=None,  # Not needed for baseline conversation updater
        prompt_tokens=0,  # Tracked via state accumulators
        completion_tokens=0,
    )
    if response.tool_calls:
        _begin_baseline_tool_round(state, response)
    return response


class _PricedRequest(BaseModel):
    """One request's estimated tokens and their rate-card cost."""

    prompt_tokens: int
    completion_tokens: int
    tool_tokens: int
    cost_usd: float | None


async def _price_unreported_request(
    state: _BaselineStreamState,
    messages: list[dict[str, Any]],
    tools: Sequence[Any],
    output: str,
) -> None:
    """Add one direct-Anthropic request that reported no usage to the turn.

    Its prompt is estimated from the messages and tool definitions it sent,
    and its output from everything the model wrote, text and tool calls, so
    the rate card prices it at the tier of its own prompt, the way Anthropic
    bills each request. The whole prompt is priced as fresh input: direct
    mode calls Anthropic's OpenAI-compatible endpoint, which doesn't support
    prompt caching, so it ignores the ``cache_control`` markers and bills no
    cache reads or writes. The tokens are counted on a worker thread: a turn
    can send up to ``agent_max_turns`` prompts of 100K+ tokens.
    """
    counted = state.tool_tokens
    estimate = partial(
        _estimate_request,
        state.model,
        messages,
        tools,
        counted[1] if counted is not None and counted[0] is tools else None,
        output,
    )
    try:
        priced = await asyncio.to_thread(estimate)
    except asyncio.CancelledError:
        # Stopped while counting. The request still ran, so it is counted
        # here, blocking the loop this once, and billed before the stop
        # goes on.
        _add_priced_request(state, tools, estimate())
        raise
    _add_priced_request(state, tools, priced)


def _estimate_request(
    model: str,
    messages: list[dict[str, Any]],
    tools: Sequence[Any],
    tool_tokens: int | None,
    output: str,
) -> _PricedRequest | None:
    """Estimate and price one request; ``tool_tokens`` is None until counted.

    Never raises: it runs in the request's ``finally``, where an error would
    replace the request's own exception or fail a request that succeeded. A
    request it can't price is logged and not billed.
    """
    try:
        if tool_tokens is None:
            tool_tokens = (
                estimate_token_count_str(list(tools), model=model) if tools else 0
            )
        prompt_tokens = max(
            estimate_token_count(messages, model=model) + tool_tokens, 1
        )
        completion_tokens = (
            estimate_token_count_str(output, model=model) if output else 0
        )
        return _PricedRequest(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tool_tokens=tool_tokens,
            cost_usd=compute_anthropic_cost_usd(
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cache_ttl=config.baseline_prompt_cache_ttl,
            ),
        )
    except Exception:
        logger.exception(
            f"[Baseline] Could not price a {model} request that reported no "
            "usage; it is not billed"
        )
        return None


def _add_priced_request(
    state: _BaselineStreamState,
    tools: Sequence[Any],
    priced: _PricedRequest | None,
) -> None:
    if priced is None:
        return
    if tools:
        state.tool_tokens = (tools, priced.tool_tokens)
    state.turn_prompt_tokens += priced.prompt_tokens
    state.turn_completion_tokens += priced.completion_tokens
    if priced.cost_usd is not None:
        state.cost_usd = (state.cost_usd or 0.0) + priced.cost_usd


async def _baseline_tool_executor(
    tool_call: LLMToolCall,
    tools: Sequence[Any],
    *,
    state: _BaselineStreamState,
    user_id: str | None,
    session: ChatSession,
    disabled_groups: Sequence[ToolGroup],
    disabled_tools: frozenset[str],
) -> ToolCallResult:
    """Execute a tool via the copilot tool registry.

    Extracted from ``stream_chat_completion_baseline`` for readability.

    ``disabled_groups`` and ``disabled_tools`` are the same values used to
    build the turn's schema list; passing them here makes the capability and
    kickoff gates an enforcement boundary rather than a presentation filter.
    """
    tool_call_id = tool_call.id
    tool_name = tool_call.name
    raw_args = tool_call.arguments or "{}"

    try:
        tool_args = orjson.loads(raw_args)
    except orjson.JSONDecodeError as parse_err:
        parse_error = f"Invalid JSON arguments for tool '{tool_name}': {parse_err}"
        logger.warning("[Baseline] %s", parse_error)
        _emit(
            state,
            StreamToolOutputAvailable(
                toolCallId=tool_call_id,
                toolName=tool_name,
                output=parse_error,
                success=False,
            ),
        )
        return state.tool_persistence.record_result(
            ToolCallResult(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                content=parse_error,
                is_error=True,
            )
        )

    # A dispatch of a platform tool IS a call to that tool, so everything below
    # names the tool that runs rather than the dispatcher it arrived through.
    # ``execute_tool`` still gets the call the model made: refusing a deferred
    # tool named directly is a judgement about that call, not this one.
    called_name, called_args = tool_name, tool_args
    if dispatch := resolve_tool_dispatch(tool_name, tool_args):
        called_name, called_args = dispatch.name, dispatch.args

    _emit(
        state,
        StreamToolInputStart(toolCallId=tool_call_id, toolName=called_name),
    )
    _emit(
        state,
        StreamToolInputAvailable(
            toolCallId=tool_call_id,
            toolName=called_name,
            input=called_args,
        ),
    )

    def on_display_name(name: str) -> None:
        state.tool_persistence.set_display_name(tool_call_id, name)
        _emit(
            state,
            StreamToolDisplayAvailable(
                id=tool_call_id,
                data=ToolDisplayData(toolCallId=tool_call_id, displayName=name),
            ),
        )

    try:
        with tool_display_context(on_display_name):
            result: StreamToolOutputAvailable = await execute_tool(
                tool_name=tool_name,
                parameters=tool_args,
                user_id=user_id,
                session=session,
                tool_call_id=tool_call_id,
                disabled_groups=disabled_groups,
                disabled_tools=disabled_tools,
            )
        _emit(state, result)
        if called_name == RENDER_UI_TOOL and shows_cards(result.output):
            state.presented_cards = True
        tool_output = (
            result.output if isinstance(result.output, str) else str(result.output)
        )
        return state.tool_persistence.record_result(
            ToolCallResult(
                tool_call_id=tool_call_id,
                tool_name=called_name,
                content=tool_output,
                is_error=not result.success,
                image_blocks=[result.image.anthropic()] if result.image else [],
            )
        )
    except Exception as e:
        error_output = f"Tool execution error: {e}"
        logger.error(
            "[Baseline] Tool %s failed: %s",
            called_name,
            error_output,
            exc_info=True,
        )
        _emit(
            state,
            StreamToolOutputAvailable(
                toolCallId=tool_call_id,
                toolName=called_name,
                output=error_output,
                success=False,
            ),
        )
        return state.tool_persistence.record_result(
            ToolCallResult(
                tool_call_id=tool_call_id,
                tool_name=called_name,
                content=error_output,
                is_error=True,
            )
        )


def _mutate_openai_messages(
    messages: list[dict[str, Any]],
    response: LLMLoopResponse,
    tool_results: list[ToolCallResult] | None,
) -> None:
    """Append assistant / tool-result entries to the OpenAI message list.

    This is the side-effect boundary for the next LLM call — no transcript
    mutation happens here.
    """
    if tool_results:
        assistant_msg: dict[str, Any] = {"role": "assistant"}
        if response.response_text:
            assistant_msg["content"] = response.response_text
        assistant_msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in response.tool_calls
        ]
        messages.append(assistant_msg)
        for tr in tool_results:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tr.tool_call_id,
                    "content": tr.content,
                }
            )
        image_content = [
            block
            for tr in tool_results
            if tr.image_blocks
            for block in (
                {
                    "type": "text",
                    "text": f"Image returned by {tr.tool_name} ({tr.tool_call_id}):",
                },
                *[
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{image['source']['media_type']};base64,{image['source']['data']}"
                        },
                    }
                    for image in tr.image_blocks
                ],
            )
        ]
        if image_content:
            messages.append({"role": "user", "content": image_content})
    elif response.response_text:
        messages.append({"role": "assistant", "content": response.response_text})


def _record_turn_to_transcript(
    response: LLMLoopResponse,
    tool_results: list[ToolCallResult] | None,
    *,
    transcript_builder: TranscriptBuilder,
    model: str,
) -> None:
    """Append assistant + tool-result entries to the transcript builder.

    Kept separate from :func:`_mutate_openai_messages` so the two
    concerns (next-LLM-call payload vs. durable conversation log) can
    evolve independently.
    """
    if tool_results:
        content_blocks: list[dict[str, Any]] = []
        if response.response_text:
            content_blocks.append({"type": "text", "text": response.response_text})
        for tc in response.tool_calls:
            try:
                args = orjson.loads(tc.arguments) if tc.arguments else {}
            except (ValueError, TypeError, orjson.JSONDecodeError) as parse_err:
                logger.debug(
                    "[Baseline] Failed to parse tool_call arguments "
                    "(tool=%s, id=%s): %s",
                    tc.name,
                    tc.id,
                    parse_err,
                )
                args = {}
            content_blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": args,
                }
            )
        if content_blocks:
            transcript_builder.append_assistant(
                content_blocks=content_blocks,
                model=model,
                stop_reason=STOP_REASON_TOOL_USE,
            )
        for tr in tool_results:
            # Record tool result to transcript AFTER the assistant tool_use
            # block to maintain correct Anthropic API ordering:
            # assistant(tool_use) → user(tool_result)
            transcript_builder.append_tool_result(
                tool_use_id=tr.tool_call_id,
                content=(
                    [{"type": "text", "text": tr.content}, *tr.image_blocks]
                    if tr.image_blocks
                    else tr.content
                ),
            )
    elif response.response_text:
        transcript_builder.append_assistant(
            content_blocks=[{"type": "text", "text": response.response_text}],
            model=model,
            stop_reason=STOP_REASON_END_TURN,
        )


def _baseline_conversation_updater(
    messages: list[dict[str, Any]],
    response: LLMLoopResponse,
    tool_results: list[ToolCallResult] | None = None,
    *,
    transcript_builder: TranscriptBuilder,
    model: str = "",
    state: _BaselineStreamState | None = None,
) -> None:
    """Update OpenAI message list with assistant response + tool results.

    Also finishes the pending tool round for session persistence.
    """
    _mutate_openai_messages(messages, response, tool_results)
    _record_turn_to_transcript(
        response,
        tool_results,
        transcript_builder=transcript_builder,
        model=model,
    )
    if state is not None and tool_results:
        state.tool_persistence.finish(state.session_messages)


def _begin_baseline_tool_round(
    state: _BaselineStreamState, response: LLMLoopResponse
) -> None:
    state.tool_persistence.begin(
        ChatMessage(
            role="assistant",
            model=state.model,
            routing_source=state.routing_source,
            llm_auth_provider=state.llm_auth_provider,
            llm_credential_id=state.llm_credential_id,
            content=response.response_text or "",
            tool_calls=[
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in response.tool_calls
            ],
        ),
        state.session_messages,
    )


async def _compress_session_messages(
    messages: list[ChatMessage],
    model: str,
    xai: AsyncOpenAI | None = None,
) -> list[ChatMessage]:
    """Compress session messages if they exceed the model's token limit.

    Uses the shared compress_context() utility which supports LLM-based
    summarization of older messages while keeping recent ones intact,
    with progressive truncation and middle-out deletion as fallbacks.
    """
    messages_dict = []
    for msg in messages:
        msg_dict: dict[str, Any] = {"role": msg.role}
        if msg.content:
            msg_dict["content"] = msg.content
        if msg.tool_calls:
            msg_dict["tool_calls"] = tool_calls_for_provider(msg.tool_calls)
        if msg.tool_call_id:
            msg_dict["tool_call_id"] = msg.tool_call_id
        messages_dict.append(msg_dict)

    # Under the local transport the model slug isn't in the cloud model
    # registry, so compress_context()'s default target would fall back to
    # ~120k and never fire before the (much smaller) local window overflows.
    # Probe the backend for its real window and target compaction at it.
    target_tokens: int | None = None
    if xai:
        # xAI bills the user double past this many input tokens, so compact
        # short of it rather than of the model's much larger window.
        cap = LLMModel(model).max_input_tokens
        target_tokens = compaction_target_for_window(cap) if cap else None
    elif config.effective_transport == "local" and config.base_url:
        window = await probe_local_context_window(config.base_url, model)
        target_tokens = compaction_target_for_window(window)

    try:
        result = await compress_context(
            messages=messages_dict,
            target_tokens=target_tokens,
            model=model,
            client=xai or _get_main_client(),
        )
    except Exception as e:
        logger.warning("[Baseline] Context compression with LLM failed: %s", e)
        result = await compress_context(
            messages=messages_dict,
            target_tokens=target_tokens,
            model=model,
            client=None,
        )

    if result.was_compacted:
        logger.info(
            "[Baseline] Context compacted: %d -> %d tokens (%d summarized, %d dropped)",
            result.original_token_count,
            result.token_count,
            result.messages_summarized,
            result.messages_dropped,
        )
        return [
            ChatMessage(
                role=m["role"],
                content=m.get("content"),
                tool_calls=m.get("tool_calls"),
                tool_call_id=m.get("tool_call_id"),
            )
            for m in result.messages
        ]

    return messages


def _humanize_baseline_error(e: Exception, auth_provider: str | None = None) -> str:
    """Map a raw streaming exception to a user-facing message.

    A connection error under the local transport almost always means the
    operator's LLM backend (Ollama/vLLM/…) isn't running — say so, instead of
    surfacing a bare "Connection error.".
    """
    if auth_provider == "xai" and (said := xai_error_message(e)):
        return said
    if (
        isinstance(e, APIConnectionError)
        and auth_provider != "xai"
        and config.effective_transport == "local"
    ):
        return (
            f"Can't reach the local LLM backend at {config.base_url}. Make sure "
            "your model server is running — for Ollama, start it with "
            "`ollama serve` (or check CHAT_BASE_URL)."
        )
    return str(e) or type(e).__name__


def _is_platform_out_of_credits(e: Exception, auth_provider: str | None) -> bool:
    """An out-of-credits refusal on the account the platform pays for.

    A linked subscription (Codex) running out is the user's own limit and
    keeps its typed envelope; only the platform route is our outage.
    """
    return auth_provider in (None, "platform") and is_provider_out_of_credits(e)


def should_upload_transcript(user_id: str | None, upload_safe: bool) -> bool:
    """Return ``True`` when the caller should upload the final transcript.

    Uploads require a logged-in user (for the storage key) *and* a safe
    upload signal from ``_load_prior_transcript`` — i.e. GCS does not hold a
    newer version that we'd be overwriting.
    """
    return bool(user_id) and upload_safe


def _append_gap_to_builder(
    gap: list[ChatMessage],
    builder: TranscriptBuilder,
) -> None:
    """Append gap messages from chat-db into the TranscriptBuilder.

    Converts ChatMessage (OpenAI format) to TranscriptBuilder entries
    (Claude CLI JSONL format) so the uploaded transcript covers all turns.

    Every call gets exactly one result (``with_paired_tool_results``), as a
    model provider requires. The gap can start with the results of the calls
    the loaded transcript ends on, so those calls are paired along with it.
    """
    open_calls = ChatMessage(
        role="assistant", tool_calls=[{"id": call} for call in builder.open_tool_calls]
    )
    for msg in with_paired_tool_results([open_calls, *gap])[1:]:
        if msg.role == "user":
            builder.append_user(msg.content or "")
        elif msg.role == "assistant":
            content_blocks: list[dict] = []
            if msg.content:
                content_blocks.append({"type": "text", "text": msg.content})
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                    input_data = util_json.loads(fn.get("arguments", "{}"), fallback={})
                    content_blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.get("id", "") if isinstance(tc, dict) else "",
                            "name": fn.get("name", "unknown"),
                            "input": input_data,
                        }
                    )
            if not content_blocks:
                # An assistant entry without blocks would be dropped.
                content_blocks.append({"type": "text", "text": ""})
            builder.append_assistant(content_blocks=content_blocks)
        elif msg.role == "tool" and msg.tool_call_id:
            builder.append_tool_result(
                tool_use_id=msg.tool_call_id,
                content=msg.content or "",
            )


async def _load_prior_transcript(
    user_id: str,
    session_id: str,
    session_messages: list[ChatMessage],
    transcript_builder: TranscriptBuilder,
) -> tuple[bool, "TranscriptDownload | None"]:
    """Download and load the prior CLI session into ``transcript_builder``.

    Returns a tuple of (upload_safe, transcript_download):
    - ``upload_safe`` is ``True`` when it is safe to upload at the end of this
      turn.  Upload is suppressed only for **download errors** (unknown GCS
      state) — missing and invalid files return ``True`` because there is
      nothing in GCS worth protecting against overwriting.
    - ``transcript_download`` is a ``TranscriptDownload`` with str content
      (pre-decoded and stripped) when available, or ``None`` when no valid
      transcript could be loaded.  Callers pass this to
      ``extract_context_messages`` to build the LLM context.
    """
    try:
        restore = await download_transcript(
            user_id, session_id, log_prefix="[Baseline]"
        )
    except Exception as e:
        logger.warning("[Baseline] Session restore failed: %s", e)
        # Unknown GCS state — be conservative, skip upload.
        return False, None

    if restore is None:
        logger.debug("[Baseline] No CLI session available — will upload fresh")
        # Nothing in GCS worth keeping (no file, or one the restore would
        # not resume from): allow upload, with the session's history so far
        # in the builder so the upload covers every turn, not just this one.
        _append_gap_to_builder(
            _history_before_turn(session_messages), transcript_builder
        )
        return True, None

    content_bytes = restore.content
    try:
        raw_str = (
            content_bytes.decode("utf-8")
            if isinstance(content_bytes, bytes)
            else content_bytes
        )
    except UnicodeDecodeError:
        logger.warning("[Baseline] CLI session content is not valid UTF-8")
        # Corrupt file in GCS; overwriting with a valid one is better.
        return True, None

    try:
        stripped = strip_for_upload(raw_str)
    except ValueError:
        logger.warning("[Baseline] CLI session content could not be scrubbed")
        # Corrupt file in GCS; overwriting with a valid one is better.
        return True, None
    if not validate_transcript(stripped):
        logger.warning("[Baseline] CLI session content invalid after strip")
        # Corrupt file in GCS; overwriting with a valid one is better.
        return True, None

    transcript_builder.load_previous(stripped, log_prefix="[Baseline]")
    logger.info(
        "[Baseline] Loaded CLI session: %dB, msg_count=%d",
        len(content_bytes) if isinstance(content_bytes, bytes) else len(raw_str),
        restore.message_count,
    )

    gap = detect_gap(restore, session_messages)
    # Hole-fill: when the cap engaged AND the windowed view starts above the
    # transcript watermark, the sequences in between live in DB but neither
    # the transcript nor the loaded gap.  Persisting them to the builder here
    # (so the next-turn upload includes them) closes the loop — without this,
    # detect_gap on every subsequent turn would re-discover the same hole.
    hole: list[ChatMessage] = []
    if restore.message_count > 0:
        hole = await fill_hole_between_transcript_and_gap(
            session_id, restore.message_count, gap
        )
    # The transcript is what later turns read back as their own history,
    # so a row kept from the model never enters it. The upload's
    # watermark still counts it, so it is not found again as a gap.
    # Without a gap this still answers a call the transcript was cut off at.
    _append_gap_to_builder(visible_to_model(hole + gap), transcript_builder)
    if hole or gap:
        logger.info(
            "[Baseline] Filled gap: loaded %d transcript msgs + %d hole msgs "
            "+ %d gap msgs from DB",
            restore.message_count,
            len(hole),
            len(gap),
        )

    # Return a str-content version so extract_context_messages receives a
    # pre-decoded, stripped transcript (avoids redundant decode + strip).
    # TranscriptDownload.content is typed as bytes | str; we pass str here
    # to avoid a redundant encode + decode round-trip.
    str_restore = TranscriptDownload(
        content=stripped,
        message_count=restore.message_count,
        mode=restore.mode,
    )
    return True, str_restore


def _history_before_turn(session_messages: list[ChatMessage]) -> list[ChatMessage]:
    """The session's messages before the current turn, as the model reads
    them (``extract_context_messages`` without a transcript): a row kept
    from the model is dropped after the slice, so it never seeds the
    transcript later turns read back as their own history."""
    return visible_to_model(
        without_stored_first_turn_memory(
            [m for m in session_messages if m.role != "reasoning"][:-1]
        )
    )


async def _upload_final_transcript(
    user_id: str,
    session_id: str,
    transcript_builder: TranscriptBuilder,
    session_msg_count: int,
) -> None:
    """Serialize and upload the transcript for next-turn continuity.

    Uses the builder's own invariants to decide whether to upload,
    avoiding a JSONL re-parse.  A builder that ends with an assistant
    entry is structurally complete; a builder that doesn't (empty, or
    ends mid-turn) is skipped.
    """
    try:
        if transcript_builder.last_entry_type != "assistant":
            logger.debug(
                "[Baseline] No complete assistant turn to upload (last_entry=%s)",
                transcript_builder.last_entry_type,
            )
            return
        content = transcript_builder.to_jsonl()
        if not content:
            logger.debug("[Baseline] Empty transcript content, skipping upload")
            return
        # Track the upload as a background task so a timeout doesn't leak an
        # orphaned coroutine; shield it so cancellation of this caller doesn't
        # abort the in-flight GCS write.
        upload_task = asyncio.create_task(
            upload_transcript(
                user_id=user_id,
                session_id=session_id,
                content=content.encode("utf-8"),
                message_count=session_msg_count,
                mode="baseline",
                log_prefix="[Baseline]",
            )
        )
        _background_tasks.add(upload_task)
        upload_task.add_done_callback(_background_tasks.discard)
        # Bound the wait: a hung storage backend must not block the response
        # from finishing. The task keeps running in _background_tasks on
        # timeout and will be cleaned up when it resolves.
        await asyncio.wait_for(
            asyncio.shield(upload_task), timeout=_TRANSCRIPT_UPLOAD_TIMEOUT_S
        )
    except asyncio.TimeoutError:
        # Upload is still running in _background_tasks; we just stopped waiting.
        logger.info(
            "[Baseline] Transcript upload exceeded %ss wait — continuing as background task",
            _TRANSCRIPT_UPLOAD_TIMEOUT_S,
        )
    except Exception as upload_err:
        logger.error("[Baseline] Transcript upload failed: %s", upload_err)


async def _fetch_graphiti_context(
    user_id: str,
    session: ChatSession,
    message: str | None,
) -> str | None:
    return await fetch_warm_context(
        user_id,
        message or "",
        expert_id=session.expert_id,
        organization_id=session.organization_id,
        team_id=session.team_id,
    )


async def _enqueue_graphiti_turn(
    user_id: str,
    session: ChatSession,
    session_id: str,
    message: str,
    written_at: datetime,
) -> None:
    await enqueue_conversation_turn(
        user_id,
        session_id,
        message,
        expert_id=session.expert_id,
        organization_id=session.organization_id,
        bridge_origin=session.metadata.source_platform is not None,
        written_at=written_at,
    )


async def stream_chat_completion_baseline(
    session_id: str,
    message: str | None = None,
    is_user_message: bool = True,
    user_id: str | None = None,
    session: ChatSession | None = None,
    file_ids: list[str] | None = None,
    permissions: "CopilotPermissions | None" = None,
    envelope: "TurnEnvelope | None" = None,
    context: dict[str, str] | None = None,
    model: CopilotLLMModel | None = None,
    request_arrival_at: float = 0.0,
    organization_id: str | None = None,
    team_id: str | None = None,
    message_metadata: dict[str, Any] | None = None,
    xai_credentials: Credentials | None = None,
    **_kwargs: Any,
) -> AsyncGenerator[StreamBaseResponse, None]:
    """Baseline LLM with tool calling via OpenAI-compatible API.

    Designed as a fallback when the Claude Agent SDK is unavailable.
    Uses the same tool registry as the SDK path but routes through any
    OpenAI-compatible provider (e.g. OpenRouter).

    Flow: stream response -> if tool_calls, execute them -> feed results back -> repeat.
    """
    written_at = when_written(request_arrival_at)
    if session is None:
        session = await get_chat_session(session_id, user_id, participants=True)

    if not session:
        raise NotFoundError(
            f"Session {session_id} not found. Please create a new session first."
        )

    # Only the SDK engine is bound to the user's machine; running a Local PC
    # chat here would put its tools in a cloud sandbox.
    if session.metadata.execution_target.kind == "local":
        yield StreamError(
            errorText=(
                "This chat runs on your Local PC, which this deployment's "
                "chat engine cannot reach. Start a Cloud chat instead."
            ),
            code="local_pc_requires_sdk_engine",
        )
        return

    # An xAI chat runs on the user's key or not at all: never on a model the
    # platform pays for.
    xai_key: APIKeyCredentials | None = None
    if session.metadata.llm_auth_provider == "xai":
        if not is_usable_xai_credential(xai_credentials):
            unavailable = (
                "This chat runs on an xAI API key that isn't available any more. "
                "Connect a key in Settings, then start a new chat."
            )
            # Saved, so a reloaded chat still says why the turn did not run.
            if append_error_marker(session, unavailable, retryable=False):
                try:
                    await upsert_chat_session(session)
                except Exception as marker_err:
                    logger.error(
                        "[Baseline] Failed to persist the error marker: %s", marker_err
                    )
            yield StreamError(errorText=unavailable, code="xai_credential_required")
            return
        xai_key = xai_credentials

    expert_session_suffix = await build_expert_identity_suffix(
        session.user_id,
        session.expert_id,
        organization_id=session.organization_id,
        team_id=session.team_id,
    )

    # Drop orphan tool_use + trailing stop-marker rows left by a previous
    # Stop mid-tool-call so the new turn starts from a well-formed message list.
    prune_orphan_tool_calls(
        session.messages, log_prefix=f"[Baseline] [{session_id[:12]}]"
    )

    # Strip any user-injected <user_context> tags on every turn.
    # Only the server-injected prefix on the first message is trusted.
    if message:
        message = strip_user_context_tags(message)

    # A reply is the only thing that clears a Home "Needs You" question.
    # Unconditional on the append result: the HTTP path pre-saves the user
    # message, so the append is a no-op dedup there.
    if is_user_message and message and message.strip():
        await clear_pending_question(session)

    persisted_invocation = (
        get_persisted_skill_invocation(message, session.messages)
        if is_user_message
        else None
    )
    if persisted_invocation is None and maybe_append_user_message(
        session, message, is_user_message, message_metadata
    ):
        if is_user_message:
            track_user_message(
                user_id=user_id,
                session_id=session_id,
                message_length=len(message or ""),
                expert_id=session.expert_id,
                origin=session.metadata.origin,
                source_platform=session.metadata.source_platform,
                surface=analytics_surface(session),
            )

    # Capture count *before* the pending drain so is_first_turn and the
    # transcript staleness check are not skewed by queued messages.
    _pre_drain_msg_count = len(session.messages)
    learning_initiating_user = find_initiating_user_row(session, message)
    learning_initiating_text = message
    # A hidden row (a kickoff the server wrote) is not the user's words, so
    # this turn is not remembered or learned from as if it were.
    from_hidden_row = is_hidden_chat_message(message_metadata) or (
        learning_initiating_user is not None
        and is_hidden_chat_message(learning_initiating_user.metadata)
    )
    # The stream's rows start after the message that triggered it; the rows
    # appended before the turn's first yield are announced once it opens.
    turn_start = _pre_drain_msg_count
    opening_entries: list[StreamBaseResponse] = []

    # Drain any messages the user queued via POST /messages/pending
    # while this session was idle (or during a previous turn whose
    # mid-loop drains missed them).
    # The drained content is appended after ``message`` so the user's submitted
    # message remains the leading context (better UX: the user sent their primary
    # message first, queued follow-ups second).  The already-saved user message
    # in the DB is updated via update_message_content_by_sequence rather than
    # inserting a new row, because routes.py has already saved the user message
    # before the executor picks up the turn (using insert_pending_before_last +
    # persist_session_safe would add a duplicate row at sequence N+1).
    # A redelivered turn reruns under the same turn id, possibly here after
    # an SDK attempt closed the queue at its last look and died, so this
    # first look reopens it for the turn (#17247).
    async with recover_pending_on_failure(
        session_id,
        drain_pending_safe(
            session_id,
            "[Baseline]",
            drain_backlog=True,
            open_for_turn=get_current_turn_id(),
        ),
    ) as drained_at_start_pending:
        drained_at_start_pending, recovered_in_history = partition_pending_by_history(
            session, drained_at_start_pending
        )
        recovered_images = [
            message.model_image
            for message in recovered_in_history
            if message.model_image is not None
        ]
        if drained_at_start_pending:
            logger.info(
                "[Baseline] Draining %d pending message(s) at turn start for session %s",
                len(drained_at_start_pending),
                session_id,
            )
            # NOTE: combine + per-row persist both happen *after*
            # ``inject_user_context`` below — see the comment near that
            # call for the ordering rationale.  At this point ``message``
            # is still the original turn-starting send.

        # Select model based on the per-request tier toggle (standard / advanced).
        # The path (fast vs extended_thinking) is already decided — we're in the
        # baseline (fast) path; ``mode`` is accepted for logging parity only.
        # Normalize immediately so EVERY downstream helper (E2B context,
        # ``_compress_session_messages``, the streaming caller) sees the
        # transport-correct slug — otherwise compaction in direct-Anthropic
        # mode silently falls back to the non-LLM path because the OR slug
        # would be rejected by the direct client.  Pass the baseline-side
        # ``config`` so monkeypatch fixtures targeting this module's
        # ``config`` symbol drive the decision.
        # An onboarding interview runs on its own route, whatever tier the turn
        # carries: one fast model, picked in the catalog.
        interview = is_onboarding_interview(session)
        if xai_key:
            # The user's own key runs xAI's models, whatever the deployment
            # routes its tiers to.
            active_model = XAI_CHAT_MODELS[model or "standard"]
            routing_source: RoutingSource = "catalog"
        else:
            active_model, routing_source = await _resolve_deployment_model(
                model, user_id, session_id, interview=interview
            )

        # --- E2B sandbox setup (feature parity with SDK path) ---
        # An onboarding interview has no tool that runs in a sandbox, so it
        # starts its reply without waiting on one.
        e2b_sandbox = None
        e2b_api_key = config.active_e2b_api_key
        if e2b_api_key and not interview:
            refusal: SandboxLimitError | SandboxUnavailableError | None = None
            try:
                # An expert session runs on the expert's own persistent box;
                # everything else gets a per-session sandbox.
                e2b_sandbox = await get_or_create_sandbox(
                    session_id,
                    api_key=e2b_api_key,
                    template=config.e2b_sandbox_template,
                    timeout=config.e2b_sandbox_timeout,
                    on_timeout=config.e2b_sandbox_on_timeout,
                    volume_mounts=workspace_volume_mounts(
                        user_id,
                        session.expert_id,
                        team_expert=session.metadata.team_expert,
                    ),
                    expert_id=session.box_expert_id,
                    teams_expert=session.box_teams_expert_id,
                    user_id=user_id,
                    providers=allowed_providers(permissions),
                    # Counted just before the try/finally that releases it, below:
                    # everything between here and there can still fail or be
                    # stopped, and a count with no release keeps the expert's box
                    # unpaused at every later turn end.
                    count_turn=False,
                )
            except SandboxLimitError as limit:
                refusal = limit
            except Exception:
                logger.exception("[Baseline] E2B sandbox setup failed")
                refusal = SandboxUnavailableError()
            if refusal is not None:
                # E2B is configured but the box did not start: the turn ends
                # here rather than running its commands on the local fallback.
                await forget_turn_ceiling(session_id, session.box_expert_id)
                await _requeue_pending(session_id, drained_at_start_pending)
                # Saved before the yield, as on the outer error path, so a
                # reloaded chat still shows why the turn did not run.
                if append_error_marker(session, str(refusal), retryable=True):
                    stamp_turn_trace_id(session.messages, turn_start)
                    try:
                        await upsert_chat_session(session)
                    except Exception:
                        logger.exception(
                            "[Baseline] Could not record the sandbox refusal"
                        )
                yield StreamError(errorText=str(refusal), code=refusal.code)
                return

        # --- Transcript support (feature parity with SDK path) ---
        transcript_builder = TranscriptBuilder()
        transcript_upload_safe = True

        # Build system prompt only on the first turn to avoid mid-conversation
        # changes from concurrent chats updating business understanding.
        # Use the pre-drain count so queued pending messages don't incorrectly
        # flip is_first_turn to False on an actual first turn.
        is_first_turn = _pre_drain_msg_count <= 1
        # Gate context fetch on both first turn AND user message so that assistant-
        # role calls (e.g. tool-result submissions) on the first turn don't trigger
        # a needless DB lookup for user understanding.
        should_inject_user_context = (
            is_first_turn and is_user_message and persisted_invocation is None
        )

        # What the person told Otto about themselves isn't for a team's expert.
        if should_inject_user_context and not session.metadata.team_expert:
            prompt_task = _build_system_prompt(user_id)
        else:
            prompt_task = _build_system_prompt(None)

        # Run download + prompt build concurrently — both are independent I/O
        # on the request critical path.  Use the pre-drain count so pending
        # messages drained at turn start don't spuriously trigger a transcript
        # load on an actual first turn.
        transcript_download: TranscriptDownload | None = None
        if user_id and _pre_drain_msg_count > 1:
            (
                (transcript_upload_safe, transcript_download),
                (base_system_prompt, understanding),
            ) = await asyncio.gather(
                _load_prior_transcript(
                    user_id=user_id,
                    session_id=session_id,
                    session_messages=session.messages,
                    transcript_builder=transcript_builder,
                ),
                prompt_task,
            )
        else:
            base_system_prompt, understanding = await prompt_task

        # Append user message to transcript after context injection below so the
        # transcript receives the prefixed message when user context is available.

        # NOTE: drained pending messages are folded into the current user
        # message's content (see the turn-start drain above), so the single
        # ``transcript_builder.append_user`` call below records the combined
        # text in the transcript. Do NOT also append drained items
        # individually here — on the ``transcript_download is None`` path
        # that would produce N separate pending entries plus the combined
        # entry, duplicating the pending content in the JSONL uploaded for
        # the next turn's ``--resume``.

        # Generate title for new sessions. The title model reads the first
        # message without the memory block an older session stored in it.
        if is_user_message and not session.title:
            user_messages = [
                m
                for m in without_stored_first_turn_memory(session.messages)
                if m.role == "user"
            ]
            if len(user_messages) == 1:
                first_message = user_messages[0].content or message or ""
                # A hire's kickoff is a prompt the server wrote: the chat is
                # titled after the expert instead of from that prompt.
                if is_expert_kickoff_turn(session):
                    task = asyncio.create_task(
                        _set_expert_kickoff_title(
                            session_id, user_id, session.expert_id
                        )
                    )
                    _background_tasks.add(task)
                    task.add_done_callback(_background_tasks.discard)
                elif first_message:
                    task = asyncio.create_task(
                        _update_title_async(
                            session_id,
                            first_message,
                            user_id,
                            bridge_origin=session.metadata.source_platform is not None,
                        ),
                        context=detached_context(),
                    )
                    _background_tasks.add(task)
                    task.add_done_callback(_background_tasks.discard)

        message_id = str(uuid.uuid4())

        graphiti_enabled = (
            bool(user_id) and session.has_private_memory and not interview
        )

        shared_memory = graphiti_enabled and await shared_memory_enabled(user_id)
        graphiti_supplement = (
            get_graphiti_supplement(shared_memory=shared_memory)
            if graphiti_enabled
            else ""
        )
        auto_mode_supplement = approval_mode_supplement(
            await active_mode(user_id, session),
            interactive=not is_unattended_turn(),
        )
        # A team's expert works alone: it neither has nor builds a team.
        experts_enabled = bool(user_id) and not session.metadata.team_expert
        delegation_supplement = get_delegation_supplement() if experts_enabled else ""
        oversight_supplement = get_expert_oversight_supplement(
            experts_enabled=experts_enabled, expert_id=session.expert_id
        )
        team_building_supplement = get_team_building_supplement(
            experts_enabled=experts_enabled, expert_id=session.expert_id
        )
        chat_platform_supplement = get_chat_platform_supplement(
            session.metadata.source_platform
        )
        # Append the builder-session block (graph id+name + full building guide)
        # AFTER the shared supplements so the system prompt is byte-identical
        # across turns of the same builder session — Claude's prompt cache keeps
        # the ~20KB guide warm for the whole session.  Empty string for
        # non-builder sessions keeps the cross-user cache hot.
        builder_session_suffix = await build_builder_system_prompt_suffix(session)
        system_prompt = (
            base_system_prompt
            + SHARED_TOOL_NOTES
            # An interview has no shell to explain.
            + ("" if interview or e2b_sandbox is not None else ISOLATED_SHELL_NOTES)
            # Empty unless the run's permissions restrict connected accounts.
            + get_provider_ceiling_supplement(permissions)
            + delegation_supplement
            + oversight_supplement
            + team_building_supplement
            + chat_platform_supplement
            # Empty unless the session is an onboarding interview.
            + get_onboarding_interview_supplement(session.metadata.kind)
            + graphiti_supplement
            + auto_mode_supplement
            + builder_session_suffix
            + expert_session_suffix
            + await multiplayer_supplement(session, user_id)
        )

        # Warm context: pre-load relevant facts from Graphiti on first turn.
        # Use the pre-drain count so pending messages drained at turn start
        # don't prevent warm context injection on an actual first turn.
        # Stored here but injected into the user message (not the system prompt)
        # after openai_messages is built — keeps system prompt static for caching.
        warm_ctx: str | None = None
        if graphiti_enabled and user_id and _pre_drain_msg_count <= 1:
            warm_ctx = await _fetch_graphiti_context(user_id, session, message)
        # NOTE: the follow-up-turn refresh (SECRT-2378) runs after the pending
        # drain — see ``_refresh_follow_up_warm_context`` below for why.

        # Context path: transcript content (compacted, isCompactSummary preserved) +
        # gap (DB messages after watermark) + current user turn.
        # This avoids re-reading the full session history from DB on every turn.
        # See extract_context_messages() in transcript.py for the shared primitive.
        # The last stored message stands for the current turn. A turn that stored
        # none of its own reads an earlier one, maybe the session's first, which
        # is read without the memory block an older session stored in it.
        prior_context = await extract_context_messages(
            transcript_download, session.messages, session_id=session.session_id
        )
        # Its own client: setup can end the turn before the reply's cleanup.
        async with (
            xai_client(xai_key, session_id) if xai_key else nullcontext()
        ) as summarizer:
            messages_for_context = await _compress_session_messages(
                prior_context + without_stored_first_turn_memory(session.messages[-1:]),
                model=active_model,
                xai=summarizer,
            )

        # Build OpenAI message list from session history.
        # Include tool_calls on assistant messages and tool-role results so the
        # model retains full context of what tools were invoked and their outcomes.
        openai_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]
        for msg in with_paired_tool_results(messages_for_context):
            if msg.role == "assistant":
                entry: dict[str, Any] = {"role": "assistant"}
                if msg.content:
                    entry["content"] = msg.content
                if msg.tool_calls:
                    entry["tool_calls"] = tool_calls_for_provider(msg.tool_calls)
                if msg.content or msg.tool_calls:
                    openai_messages.append(entry)
            elif msg.role == "tool" and msg.tool_call_id:
                openai_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id,
                        "content": msg.content or "",
                    }
                )
            elif msg.role == "user" and msg.content:
                openai_messages.append({"role": msg.role, "content": msg.content})
        # Before anything is appended below: this reads the last entry, and the
        # per-turn blocks then land on the note as they would on a typed message.
        send_trailing_note_as_user(openai_messages)

        # Inject user context into the first user message on first turn.
        # Done before attachment/URL injection so the context prefix lands at
        # the very start of the message content.
        turn_text = persisted_invocation or message or ""
        if not turn_text and session.messages and session.messages[-1].role == "user":
            turn_text = session.messages[-1].content or ""
        user_message_for_transcript = turn_text
        transcript_context_prefix = ""
        if should_inject_user_context:
            user_message_for_transcript = strip_user_context_tags(turn_text)
            # Mirror the SDK path's "model knows about budget" behaviour by
            # injecting a per-turn ``<budget_context>`` block — the baseline
            # path has no equivalent of the SDK CLI's native
            # ``max_budget_usd`` running-cost reminder, so this is the only
            # signal the model gets about how much USD spend headroom the
            # user has left. An onboarding interview draws on no plan's
            # allowance, so it is told nothing about one.
            budget_ctx = (
                ""
                if interview
                else await build_budget_ctx(
                    user_id=user_id,
                    org_id=session.organization_id,
                    default_daily_cost_limit=config.daily_cost_limit_microdollars,
                    default_weekly_cost_limit=config.weekly_cost_limit_microdollars,
                )
            )
            # Per-session follow-up awareness — gives the baseline model the
            # current session_id + a snapshot of the pending follow-ups on its
            # first turn; ``list_schedules`` has the current list for "cancel
            # that" / "what did I schedule".  Lands in the per-turn user
            # message (after the last cache breakpoint) so injection does NOT
            # bust the prefix cache.
            session_ctx_content = ""
            if user_id:
                session_ctx_content = await build_session_context(
                    session_id=session_id,
                    user_id=user_id,
                    organization_id=session.organization_id,
                    team_id=session.team_id,
                    expert_id=session.expert_id,
                )
            # Skill index — same content/contract as the SDK path.  Failures
            # here MUST NOT block the turn; log and proceed with empty index.
            skills_ctx = ""
            try:
                skills_ctx = await build_skills_context(
                    user_id,
                    expert_id=session.expert_id,
                    organization_id=session.organization_id,
                )
            except Exception:
                logger.exception(
                    "[skills] failed to build skills_ctx — proceeding without it"
                )
            prefixed = await inject_user_context(
                understanding,
                user_message_for_transcript,
                session_id,
                session.messages,
                budget_ctx=budget_ctx,
                session_ctx=session_ctx_content,
                skills_ctx=skills_ctx,
                user_id=user_id,
                expert_id=session.expert_id,
                organization_id=session.organization_id,
                company_organization_id=session.company_organization_id,
                team_id=session.team_id,
                others_read=own_team_only(session, envelope),
            )
            if prefixed is not None:
                # Reverse scan so we update the current turn's user message, not
                # the first (oldest) one when pending messages were drained.
                for msg in reversed(openai_messages):
                    if msg["role"] == "user":
                        msg["content"] = prefixed
                        break
                transcript_context_prefix = prefixed.removesuffix(
                    user_message_for_transcript
                )
            else:
                logger.warning("[Baseline] No user message found for context injection")
        elif is_user_message and persisted_invocation is None:
            transcript_context_prefix = await company_context_after_kickoff(
                session_id,
                session.messages,
                user_id=user_id,
                company_organization_id=session.company_organization_id,
            )
            if transcript_context_prefix:
                user_message_for_transcript = strip_user_context_tags(turn_text)
                for msg in reversed(openai_messages):
                    if msg["role"] == "user":
                        # A turn that runs again reads it on the row already.
                        if not _message_text(msg).startswith(transcript_context_prefix):
                            _add_message_text(
                                msg, transcript_context_prefix, prepend=True
                            )
                        break
        # A ``/skill-name arguments`` send carries the skill's instructions into
        # this turn and every later one; same row, and same ordering reason, as
        # the injection above.
        if is_user_message:
            current_user = next(
                (msg for msg in reversed(openai_messages) if msg["role"] == "user"),
                None,
            )
            if current_user is not None and isinstance(
                current_user.get("content"), str
            ):
                # A user skill's package is copied into the model's working
                # directory, which is the sandbox's when the turn has one; the
                # execution context that names it is set further down.
                with turn_sandbox(e2b_sandbox):
                    invoked = await inject_skill_invocation(
                        str(current_user["content"]),
                        session_id,
                        session.messages,
                        user_id=user_id,
                        expert_id=session.expert_id,
                        organization_id=session.organization_id,
                    )
                if invoked is not None:
                    current_user["content"] = invoked
                if invoked is not None or persisted_invocation is not None:
                    user_message_for_transcript = str(
                        current_user["content"]
                    ).removeprefix(transcript_context_prefix)

        # Now that ``inject_user_context`` has wrapped + persisted the
        # original turn-starting send into its row, fold pending into the
        # model's current-turn input AND persist each pending message as
        # its own raw-text user row.  Three things to keep in sync:
        #
        #  1. ``openai_messages`` (what the model sees this round) — append
        #     each pending as a separate user entry, matching the mid-turn
        #     drain pattern below.
        #  2. ``message`` and ``user_message_for_transcript`` — combine.
        #  3. ``session.messages`` + DB — one raw row per pending via
        #     ``persist_pending_as_user_rows(transcript_builder=None)``.
        #
        # Order matters: persist must run after inject so inject targets
        # the routes.py-saved row, not a pending row.
        if drained_at_start_pending:
            # Persist FIRST.  Only fold pending into the model's prompt
            # (``message`` for transcript fallback + ``openai_messages`` for
            # the live LLM call) when persistence succeeded — if the helper
            # rolled back and re-queued the pending into Redis, leaving
            # those untouched ensures the NEXT turn's drain doesn't
            # double-combine (re-queued pending + combined-from-this-turn)
            # into the model's context.
            persisted_ok = await persist_pending_as_user_rows(
                session,
                None,
                drained_at_start_pending,
                log_prefix="[Baseline]",
            )
            if persisted_ok:
                opening_entries.append(drained_rows_entry(drained_at_start_pending))
                user_message_for_transcript = combine_pending_with_current(
                    drained_at_start_pending,
                    user_message_for_transcript,
                    request_arrival_at=request_arrival_at,
                )
                message = combine_pending_with_current(
                    drained_at_start_pending,
                    message,
                    request_arrival_at=request_arrival_at,
                )
                turn_text = combine_pending_with_current(
                    drained_at_start_pending,
                    turn_text,
                    request_arrival_at=request_arrival_at,
                )
                # Memory gets them as one, dated by the last to come in.
                written_at = max(
                    written_at, when_written(queued=drained_at_start_pending)
                )
                for pm in drained_at_start_pending:
                    openai_messages.append(format_pending_as_user_message(pm))

    if is_user_message:
        for msg in reversed(openai_messages):
            if msg["role"] == "user":
                matched_skills_notice = await build_matched_skills_notice(
                    user_id, session, turn_text, permissions=permissions
                )
                if matched_skills_notice:
                    _add_message_text(msg, matched_skills_notice, prepend=False)
                break

    # What the company says about itself now, when that changed since the chat began
    # or a compaction dropped the message that has it. For this turn's model input
    # only.
    company_now = await company_context_now(
        user_id,
        session,
        [_message_text(msg) for msg in openai_messages if msg["role"] == "user"],
    )
    if company_now:
        for msg in reversed(openai_messages):
            if msg["role"] == "user":
                _add_message_text(msg, company_now, prepend=True)
                break

    # Live budget, every turn — the first-turn ``<budget_context>`` above is
    # stale from turn two onward and says nothing about the tree. After the
    # pending fold so it lands on the message the model reads last, and never
    # on ``user_message_for_transcript``: that would persist one stale figure
    # per turn, the same trap the warm-context injection below names. Not on
    # an onboarding interview, which spends no plan's budget.
    budget_status = (
        ""
        if interview
        else await build_turn_budget_block(envelope, user_id, session.organization_id)
    )
    if e2b_sandbox is not None:
        budget_status += await build_sandbox_replaced_notice(session_id)
    if budget_status:
        for msg in reversed(openai_messages):
            if msg["role"] == "user":
                _add_message_text(msg, budget_status, prepend=True)
                break

    warm_ctx = await _refresh_follow_up_warm_context(
        warm_ctx,
        graphiti_enabled=graphiti_enabled,
        user_id=user_id,
        expert_id=session.expert_id,
        is_user_message=is_user_message,
        pre_drain_msg_count=_pre_drain_msg_count,
        message=message,
        organization_id=session.organization_id,
        team_id=session.team_id,
    )

    # Inject Graphiti warm context into the current turn's user message (not
    # the system prompt) so the system prompt stays static and cacheable.
    # warm_ctx is already wrapped in <temporal_context>: the first turn's
    # fetch, or a follow-up's refresh. Appended AFTER user_context so
    # <user_context> stays at the very start, and stamped with the injection
    # mark the SDK engine's blocks carry (``graphiti/context_marker.py``).
    # Reverse scan so we update the current turn's user message, not the
    # oldest one when pending messages were drained.
    if memory_block := append_injected_memory_block("", warm_ctx):
        for msg in reversed(openai_messages):
            if msg["role"] == "user":
                _add_message_text(msg, memory_block, prepend=False)
                break
        # Model input only: NOT the stored user message (``inject_user_context``
        # never takes it) nor ``user_message_for_transcript``, so no later
        # turn reads it again, a fact forgotten after this turn included.

    # Inject the per-turn ``<builder_context>`` prefix when the session is
    # bound to a graph via ``metadata.builder_graph_id``.  Runs on every
    # user turn (not just the first) so the LLM always sees the live graph
    # snapshot — if the user edits the graph between turns, the next turn
    # carries the updated nodes/links. Only version + nodes + links here;
    # the static guide + graph id live in the system prompt via
    # ``build_builder_system_prompt_suffix`` (session-stable, prompt-cached).
    # Prepended AFTER any <user_context>/<env_context> blocks — same trust
    # tier as those server-injected prefixes. Not persisted to the
    # transcript: the snapshot is stale-by-definition after the turn ends.
    if is_user_message and session.metadata.builder_graph_id:
        builder_block = await build_builder_context_turn_prefix(session, user_id)
        if builder_block:
            for msg in reversed(openai_messages):
                if msg["role"] == "user":
                    _add_message_text(msg, builder_block, prepend=True)
                    break

    # An onboarding interview's per-turn ``<interview_state>`` prefix: which
    # reply this is and, at the end, the wrap-up and the goodbye. Same
    # query-only contract as the builder block above, and empty for every
    # other session. On every turn the interview runs, not only user turns,
    # so no turn reaches the model without its place in the interview.
    if is_onboarding_interview(session):
        detected_tools = await get_interview_detected_tools(user_id)
        if interview_block := build_interview_state_block(
            session, detected_tools=detected_tools
        ):
            for msg in reversed(openai_messages):
                if msg["role"] == "user":
                    _add_message_text(msg, interview_block, prepend=True)
                    break

    # Skill-drift notice — same query-only contract as the builder block
    # above: prepended to the live model input, never to
    # ``user_message_for_transcript``, so the persisted history keeps the
    # session-start baseline the next turn diffs against. On the first
    # turn ``inject_user_context`` just wrote a fresh index into history,
    # so the diff is empty by construction and this is a no-op. Not on an
    # onboarding interview, which has no skill to use and no index to diff.
    if is_user_message and user_id and not interview:
        try:
            skills_notice = await build_skills_update_notice(
                user_id,
                session_id=session.session_id,
                expert_id=session.expert_id,
                prior_contents=[
                    m.content or "" for m in session.messages if m.role == "user"
                ],
                organization_id=organization_id,
            )
        except Exception:
            logger.exception("[skills] failed to build skills update notice")
            skills_notice = ""
        _prepend_skills_notice_to_current_message(openai_messages, skills_notice)
        # NOTE: keep the helper above in sync with _maybe_prepend_skills_update
        # in sdk/service.py — both engines share the query-only contract.
        # What a team's expert may run, when that changed — same contract, see
        # _maybe_prepend_workflows_update in sdk/service.py.
        _prepend_skills_notice_to_current_message(
            openai_messages,
            await build_team_workflows_update(
                user_id,
                session.expert_id,
                next((m.content for m in session.messages if m.role == "user"), None),
            ),
        )
        # Already-seen capability record (SECRT-2791) — same contract, see
        # _maybe_prepend_seen_capabilities in sdk/service.py.
        _prepend_skills_notice_to_current_message(
            openai_messages, build_seen_capabilities_notice(session)
        )

    # Append user message to transcript.
    # Always append when the message is present and is from the user,
    # even on duplicate-suppressed retries (is_new_message=False).
    # The loaded transcript may be stale (uploaded before the previous
    # attempt stored this message), so skipping it would leave the
    # transcript without the user turn, creating a malformed
    # assistant-after-assistant structure when the LLM reply is added.
    # Keep trusted context ahead of user text, including older pending messages.
    if user_message_for_transcript and is_user_message:
        transcript_builder.append_user(
            content=(
                [
                    {
                        "type": "text",
                        "text": transcript_context_prefix + user_message_for_transcript,
                    },
                    *(image.anthropic() for image in recovered_images),
                ]
                if recovered_images
                else transcript_context_prefix + user_message_for_transcript
            )
        )
    elif recovered_images:
        transcript_builder.append_user(
            content=[image.anthropic() for image in recovered_images]
        )

    working_dir: str | None = None
    if file_ids and user_id:
        working_dir = tempfile.mkdtemp(prefix=f"copilot-baseline-{session_id[:8]}-")

    # Propagate execution context so tool handlers can read session-level
    # flags. This must precede attachment resolution: the workspace manager
    # derives the expert's file scope from the session set here.
    set_execution_context(
        user_id,
        session,
        sandbox=e2b_sandbox,
        sdk_cwd=working_dir,
        permissions=permissions,
        envelope=envelope,
    )

    # --- File attachments (feature parity with SDK path) ---
    attachment_hint = ""
    image_blocks: list[dict[str, Any]] = []
    if file_ids and user_id and working_dir:
        attachment_hint, image_blocks = await _prepare_baseline_attachments(
            file_ids, user_id, session_id, working_dir
        )
    image_blocks.extend(image.anthropic() for image in recovered_images)

    # --- URL context ---
    context_hint = ""
    if context and context.get("url"):
        url = context["url"]
        content_text = context.get("content", "")
        if content_text:
            context_hint = (
                f"\n[The user shared a URL: {url}\nContent:\n{content_text[:8000]}]"
            )
        else:
            context_hint = f"\n[The user shared a URL: {url}]"

    # Append attachment + context hints and image blocks to the last user
    # message in a single reverse scan.
    extra_hint = attachment_hint + context_hint
    if extra_hint or image_blocks:
        for msg in reversed(openai_messages):
            if msg.get("role") == "user":
                if extra_hint:
                    _add_message_text(msg, "\n" + extra_hint, prepend=False)
                if image_blocks:
                    content = msg.get("content") or ""
                    parts = (
                        content
                        if isinstance(content, list)
                        else [{"type": "text", "text": content}]
                    )
                    msg["content"] = [
                        *parts,
                        *[
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": (
                                        f"data:{img['source']['media_type']};"
                                        f"base64,{img['source']['data']}"
                                    )
                                },
                            }
                            for img in image_blocks
                        ],
                    ]
                break

    disabled_tool_groups: list[ToolGroup] = []
    if not graphiti_enabled:
        disabled_tool_groups.append("graphiti")
    disabled_tool_groups.extend(session_expert_groups_disabled(user_id, session))
    # A hire's kickoff turn is a server-sent control message, so nothing on
    # it was asked for: narrow it to the onboarding card and nothing else.
    # Otherwise hide what the origin gate would refuse anyway. The onboarding
    # interview's own tools are hidden from every other kind of session.
    disabled_tools = (
        kickoff_turn_disabled_tools()
        if is_expert_kickoff_turn(session)
        else origin_disabled_tools(session.metadata.origin)
        | render_ui_disabled_tools(session)
    ) | interview_disabled_tools(session.metadata.kind)
    tools = get_available_tools(
        disabled_groups=disabled_tool_groups,
        disabled_tools=disabled_tools,
        shared_memory=shared_memory,
    )

    # --- Permission filtering ---
    if permissions is not None:
        tools = _filter_tools_by_permissions(tools, permissions)

    # run_capability reaches deferred tools by id; bound it with the same
    # hidden set that shaped the schema list above.
    set_execution_context(
        user_id,
        session,
        sandbox=e2b_sandbox,
        sdk_cwd=working_dir,
        permissions=permissions,
        envelope=envelope,
        hidden_tools=(
            tool_names_in_groups(disabled_tool_groups)
            | disabled_tools
            | denied_tool_names(permissions)
        ),
    )

    # Pre-mark cache_control on the last tool schema once per session.  The
    # tool set is static within a request, so doing this here (instead of in
    # _baseline_llm_caller) avoids re-copying ~43 tool dicts on every LLM
    # round of the tool-call loop.
    #
    # Applies to Anthropic AND Moonshot routes — OpenAI/Grok/Gemini 400
    # on the unknown ``cache_control`` field inside tool definitions, so
    # the gate stays narrow (see :func:`_supports_prompt_cache_markers`).
    if _supports_prompt_cache_markers(active_model):
        tools = cast(
            list[ChatCompletionToolParam], _mark_tools_with_cache_control(tools)
        )

    try:
        yield StreamStart(messageId=message_id, sessionId=session_id)
    except BaseException:
        # Closed or cancelled while suspended on the first yield: the finally
        # that pauses the box sits further down and would never run.
        if e2b_sandbox is not None:
            _pause_uncounted_box(e2b_sandbox, session_id, session.box_expert_id)
        raise

    if e2b_sandbox is not None:
        # From here the finally below always runs, so the turn can be counted.
        await count_expert_turn(session_id, session.box_expert_id)

    # After the execution context: an approved held call runs here, in this
    # turn's sandbox and tool bounds, and its result opens the turn.
    unsaved_held: list[PendingMessage] = []
    held_results: list[PendingMessage] = []
    try:
        async for held_status in resolve_answered(
            user_id, session, unsaved_held.append
        ):
            yield held_status
        held_results = [*unsaved_held]
        folded = bool(held_results) and await persist_pending_as_user_rows(
            session, transcript_builder, held_results, log_prefix="[Baseline]"
        )
        unsaved_held.clear()
    except BaseException:
        # Stopped before the finally below: save what already ran, its approval
        # spent, and end the counted turn on the box.
        await persist_unfolded_rows(session, unsaved_held, log_prefix="[Baseline]")
        if held_results:
            await persist_session_safe(session, "[Baseline]")
        if e2b_sandbox is not None:
            _pause_counted_box(e2b_sandbox, session_id, session.box_expert_id)
        raise
    if folded:
        opening_entries.append(drained_rows_entry(held_results))
        openai_messages.extend(
            format_pending_as_user_message(pm) for pm in held_results
        )

    _stream_error = False  # Track whether an error occurred during streaming
    # Until the reply is through: a failed, stopped or closed turn never gets there.
    _broke_off = True
    state = _BaselineStreamState(
        model=active_model,
        routing_source=routing_source,
        # Opens no connection until the reply, whose cleanup closes it.
        xai=xai_client(xai_key, session_id) if xai_key else None,
        llm_auth_provider=(
            session.metadata.llm_auth_provider if session is not None else None
        ),
        llm_credential_id=(
            session.metadata.llm_credential_id if session is not None else None
        ),
        user_id=user_id,
        session_id=session_id,
        # An interview's turns answer at once; its prompt asks for nothing
        # that needs thinking.
        thinking_off=interview,
    )

    # Queued, not yielded: the loop below yields them inside the try whose
    # finally pauses the sandbox.
    for opening in opening_entries:
        _emit(state, opening)

    # Bind extracted module-level callbacks to this request's state/session
    # using functools.partial so they satisfy the Protocol signatures.
    _bound_llm_caller = partial(_baseline_llm_caller, state=state)

    # ``session`` is reassigned after each mid-turn ``persist_session_safe``
    # call (``upsert_chat_session`` returns a fresh ``model_copy``).  Holding
    # the object via ``partial(session=session)`` would pin tool executions
    # to the *original* object — any post-persist ``session.successful_agent_runs``
    # mutation from a run_agent tool call would then land on the stale copy
    # and be lost on the final persist.  Wrap in a 1-element holder and read
    # the current binding lazily so the executor always sees the latest session.
    _session_holder: list[ChatSession] = [session]
    final_checkpoint: StreamCheckpoint | None = None

    async def _bound_tool_executor(
        tool_call: LLMToolCall, tools: Sequence[Any]
    ) -> ToolCallResult:
        return await _baseline_tool_executor(
            tool_call,
            tools,
            state=state,
            user_id=user_id,
            session=_session_holder[0],
            disabled_groups=disabled_tool_groups,
            disabled_tools=disabled_tools,
        )

    _bound_conversation_updater = partial(
        _baseline_conversation_updater,
        transcript_builder=transcript_builder,
        model=active_model,
        state=state,
    )

    # Run the tool-call loop concurrently with the event consumer so
    # ``StreamReasoning*`` / ``StreamText*`` deltas emitted inside
    # ``_baseline_llm_caller`` reach the SSE wire DURING the upstream LLM
    # stream instead of only at iteration boundaries.  Any reasoning route
    # that streams for several minutes per round (extended thinking on
    # Anthropic / Moonshot / future providers) would otherwise freeze the
    # UI for the whole window before flushing the backlog in one burst.
    loop_result_holder: list[Any] = [None]
    loop_task: asyncio.Task[None] | None = None
    # Length of ``state.assistant_text`` at the end of the last non-final
    # yield — used as an anchor by the budget-exhausted fallback to check
    # whether the *terminal* round produced any visible text, not the whole
    # turn. Without this, earlier-round chatter would suppress a fallback
    # that should fire.
    text_len_before_final_round: list[int] = [0]
    # Set when an onboarding interview's end signal closed it during the
    # turn, which then ends at that round.
    ended_by_end_signal: list[bool] = [False]
    # What Otto said in this turn's rounds that called the end signal,
    # whether the call closed the interview or was refused: the goodbye
    # comes with the call.
    said_with_end_signal: list[str] = [""]

    async def _say_goodbye_if_unsaid() -> None:
        """Run one last round, with no tools offered, when no round that
        called the end signal said anything: the call came before any
        goodbye, and Otto says it there, in the person's language.

        Only those rounds count. Text said with a call that was refused is
        the goodbye, so it is not said again after the call that closes the
        interview; text from a round without the call is not a goodbye, so
        it never stands in for one.

        The interview is already closed, so a round that fails leaves the
        turn ending without a goodbye rather than on an error.
        """
        if said_with_end_signal[0].strip():
            return
        try:
            goodbye = await _bound_llm_caller(openai_messages, [])
            _bound_conversation_updater(openai_messages, goodbye)
        except Exception:
            logger.warning(
                "[Baseline] Goodbye round after the end signal failed for %s",
                session_id[:12],
                exc_info=True,
            )

    async def _save_messages_queued_before_the_close() -> None:
        """Save what the person queued during the turn that closed the
        interview as their own rows, with no model call.

        The interview takes no more turns, so no later drain would reach
        them, and the queue route has already admitted and charged them.
        Saved as user rows they are part of what the person said, so the
        hand-off reads them (``onboarding_dump.interview``). Persisted the way
        the mid-turn drain persists them: after the rows this turn wrote
        before them, so the chat stays in order.
        """
        try:
            pending = await drain_pending_messages(session_id)
        except Exception:
            logger.warning(
                "[Baseline] drain after the end signal failed for session %s",
                session_id,
                exc_info=True,
            )
            return
        if not pending:
            return
        current_session = _session_holder[0]
        # This turn's rows so far, then the text no row holds yet (the
        # goodbye round's), as the turn's final save would write them.
        unwritten_text = state.assistant_text[state._flushed_assistant_text_len :]
        recorded_text = "".join(
            m.content or "" for m in state.session_messages if m.role == "assistant"
        )
        if unwritten_text.startswith(recorded_text):
            unwritten_text = unwritten_text[len(recorded_text) :]
        current_session.messages.extend(state.session_messages)
        state.session_messages.clear()
        if unwritten_text.strip():
            current_session.messages.append(
                ChatMessage(
                    role="assistant",
                    content=unwritten_text,
                    model=state.model,
                    routing_source=state.routing_source,
                    llm_auth_provider=state.llm_auth_provider,
                    llm_credential_id=state.llm_credential_id,
                )
            )
        state._flushed_assistant_text_len = len(state.assistant_text)
        stamp_turn_trace_id(current_session.messages, turn_start)
        current_session = await persist_session_safe(current_session, "[Baseline]")
        _session_holder[0] = current_session
        if await persist_pending_as_user_rows(
            current_session,
            transcript_builder,
            pending,
            log_prefix="[Baseline]",
            content_of=pending_message_text,
        ):
            _emit(state, drained_rows_entry(pending, pending_message_text))
        checkpoint = turn_checkpoint(current_session.messages, turn_start)
        if checkpoint is not None:
            _emit(state, checkpoint)

    async def _drain_pending_mid_loop() -> list[PendingMessage]:
        try:
            return await drain_pending_messages(session_id)
        except Exception:
            logger.warning(
                "[Baseline] mid-loop drain_pending_messages failed for session %s",
                session_id,
                exc_info=True,
            )
            return []

    async def _run_tool_call_loop() -> None:
        # Read/write the current session via ``_session_holder`` so this
        # closure doesn't need to ``nonlocal session`` — pyright can't narrow
        # the outer ``session: ChatSession | None`` through a nested scope,
        # but the holder is typed non-optional after the preflight guard
        # above.
        try:
            max_tool_rounds, last_round_hint = tool_round_budget(interview)
            async for loop_result in tool_call_loop(
                messages=openai_messages,
                tools=tools,
                llm_call=_bound_llm_caller,
                execute_tool=_bound_tool_executor,
                update_conversation=_bound_conversation_updater,
                max_iterations=max_tool_rounds,
                last_iteration_message=last_round_hint,
                runs_alone=writes_files,
            ):
                loop_result_holder[0] = loop_result
                # Engine switch requested (enter_agent_building_mode): end
                # the loop at this iteration boundary — the round's tool
                # results are already folded into the conversation, so the
                # tool-call rows persist and the processor's derived
                # building-mode signal holds. The processor dispatches the
                # SDK continuation turn after the slot is released.
                if engine_switch.is_pending(session_id):
                    logger.info(
                        f"[Baseline] Engine switch pending for "
                        f"{session_id[:12]} — ending tool loop"
                    )
                    break
                # What this round said, when it called the end signal: the
                # goodbye, which ``_say_goodbye_if_unsaid`` looks for.
                if interview and any(
                    call.name == END_INTERVIEW_TOOL
                    for call in loop_result.last_tool_calls
                ):
                    said_with_end_signal[0] += state.assistant_text[
                        text_len_before_final_round[0] :
                    ]
                # The end signal (``end_interview``) closed the interview in
                # this round: the turn ends here, with no further model call,
                # so Otto says goodbye once. Messages queued during the turn
                # are saved below, as the interview takes no more turns.
                if interview and interview_is_closed(_session_holder[0]):
                    ended_by_end_signal[0] = True
                    break
                # Inject any messages the user queued while the turn was
                # running.  ``tool_call_loop`` mutates ``openai_messages``
                # in-place, so appending here means the model sees the new
                # messages on its next LLM call.
                #
                # IMPORTANT: skip when the loop has already finished (no
                # more LLM calls are coming).  ``tool_call_loop`` yields
                # a final ``ToolCallLoopResult`` on both paths:
                #   - natural finish: ``finished_naturally=True``
                #   - hit max_iterations: ``finished_naturally=False``
                #                         and ``iterations >= max_iterations``
                # In either case the loop is about to return on the next
                # ``async for`` step, so draining here would silently
                # lose the message (the user sees 202 but the model never
                # reads the text).  Those messages stay in the buffer and
                # get picked up at the start of the next turn.
                is_final_yield = (
                    loop_result.finished_naturally
                    or loop_result.iterations >= max_tool_rounds
                )
                if is_final_yield:
                    continue
                # Non-final yield: the next round may be the last one, so
                # record where ``assistant_text`` ends now.  If that next
                # round hits the budget without adding any text, the outer
                # fallback uses this anchor to detect a silent finish.
                text_len_before_final_round[0] = len(state.assistant_text)
                async with recover_pending_on_failure(
                    session_id, _drain_pending_mid_loop()
                ) as pending:
                    if pending:
                        # Flush any buffered assistant/tool messages from completed
                        # rounds into session.messages BEFORE appending the pending
                        # user message.  ``_baseline_conversation_updater`` only
                        # records assistant+tool rounds into ``state.session_messages``
                        # — they are normally batch-flushed in the finally block.
                        # Without this in-order flush, the mid-loop pending user
                        # message lands before the preceding round's assistant/tool
                        # entries, producing chronologically-wrong session.messages
                        # on persist (user interposed between an assistant tool_call
                        # and its tool-result), which breaks OpenAI tool-call ordering
                        # invariants on the next turn's replay.
                        #
                        # Also persist any assistant text from text-only rounds (rounds
                        # with no tool calls, which ``_baseline_conversation_updater``
                        # does NOT record in session_messages).  If we only update
                        # ``_flushed_assistant_text_len`` without persisting the text,
                        # that text is silently lost: the finally block only appends
                        # assistant_text[_flushed_assistant_text_len:], so text generated
                        # before this drain never reaches session.messages.
                        recorded_text = "".join(
                            m.content or ""
                            for m in state.session_messages
                            if m.role == "assistant"
                        )
                        unflushed_text = state.assistant_text[
                            state._flushed_assistant_text_len :
                        ]
                        text_only_text = (
                            unflushed_text[len(recorded_text) :]
                            if unflushed_text.startswith(recorded_text)
                            else unflushed_text
                        )
                        current_session = _session_holder[0]
                        if text_only_text.strip():
                            current_session.messages.append(
                                ChatMessage(
                                    role="assistant",
                                    content=text_only_text,
                                    model=state.model,
                                    routing_source=state.routing_source,
                                    llm_auth_provider=state.llm_auth_provider,
                                    llm_credential_id=state.llm_credential_id,
                                )
                            )
                        for _buffered in state.session_messages:
                            current_session.messages.append(_buffered)
                        state.session_messages.clear()
                        # Record how much assistant_text has been covered by the
                        # structured entries just flushed, so the finally block's
                        # final-text dedup doesn't re-append rounds already persisted.
                        state._flushed_assistant_text_len = len(state.assistant_text)

                        # Persist the assistant/tool flush BEFORE the pending append
                        # so a later pending-persist failure can roll back the
                        # pending rows without also discarding LLM output.
                        stamp_turn_trace_id(current_session.messages, turn_start)
                        current_session = await persist_session_safe(
                            current_session, "[Baseline]"
                        )
                        # ``upsert_chat_session`` may return a *new* ``ChatSession``
                        # instance (e.g. when a concurrent title update has written a
                        # newer title to Redis, it returns ``session.model_copy``).
                        # Keep ``_session_holder`` in sync so subsequent tool rounds
                        # executed via ``_bound_tool_executor`` see the fresh session
                        # — any tool-side mutations on the stale object would be
                        # discarded when the new one is persisted in the ``finally``.
                        _session_holder[0] = current_session

                        # Image blocks go only to the model; persisted chat rows
                        # keep the same formatted text and attachment/context hints.
                        # Rollback trims the model messages to the recorded anchor.
                        formatted_by_pm = {
                            id(pm): format_pending_as_user_message(pm) for pm in pending
                        }

                        def _formatted(pm: PendingMessage) -> str:
                            return pending_message_text(pm)

                        _openai_anchor = len(openai_messages)
                        for pm in pending:
                            openai_messages.append(formatted_by_pm[id(pm)])

                        def _trim_openai_on_rollback(_session_anchor: int) -> None:
                            del openai_messages[_openai_anchor:]

                        if await persist_pending_as_user_rows(
                            current_session,
                            transcript_builder,
                            pending,
                            log_prefix="[Baseline]",
                            content_of=_formatted,
                            on_rollback=_trim_openai_on_rollback,
                        ):
                            matched_skills_notice = await build_matched_skills_notice(
                                user_id,
                                current_session,
                                "\n\n".join(pm.content for pm in pending),
                                permissions=permissions,
                            )
                            if matched_skills_notice:
                                _add_message_text(
                                    openai_messages[-1],
                                    matched_skills_notice,
                                    prepend=False,
                                )
                            _emit(state, drained_rows_entry(pending, _formatted))
                        checkpoint = turn_checkpoint(
                            current_session.messages, turn_start
                        )
                        if checkpoint is not None:
                            _emit(state, checkpoint)
            if ended_by_end_signal[0]:
                await _say_goodbye_if_unsaid()
                await _save_messages_queued_before_the_close()
        finally:
            # Always post the sentinel so the outer consumer exits — even if
            # ``tool_call_loop`` raised.  ``_baseline_llm_caller``'s own
            # finally block has already pushed ``StreamReasoningEnd`` /
            # ``StreamTextEnd`` / ``StreamFinishStep`` at this point, so the
            # sentinel only terminates the consumer; it does not suppress
            # any still-unflushed events.
            state.pending_events.put_nowait(None)

    loop_task = asyncio.create_task(_run_tool_call_loop())
    try:
        while True:
            evt = await state.pending_events.get()
            if evt is None:
                break
            yield evt
        # Sentinel received — surface any exception the inner task hit.
        await loop_task
        # A turn the end signal ended gets neither notice below: its goodbye
        # is Otto's own, in the person's language.
        loop_result = None if ended_by_end_signal[0] else loop_result_holder[0]
        # Budget was reached when iterations hit the configured cap. This
        # covers both exit paths out of ``tool_call_loop``:
        #   - ``finished_naturally=True``: the last iteration ran with
        #     ``tools=[]`` and the model returned text (may be empty)
        #   - ``finished_naturally=False``: a non-compliant model still
        #     emitted tool calls despite the empty tool list, so the loop
        #     fell through the ``while`` guard
        # Either way, we check the terminal round's text contribution — an
        # empty one means the user got no explanation and we need to emit
        # the fallback notice.
        budget_reached = bool(
            loop_result and loop_result.iterations >= tool_round_budget(interview)[0]
        )
        if budget_reached:
            if loop_result and not loop_result.finished_naturally:
                logger.warning(
                    "[Baseline] Hit %d-round tool budget without natural finish; "
                    "ending turn gracefully",
                    loop_result.iterations,
                )
            terminal_round_text = state.assistant_text[text_len_before_final_round[0] :]
            fallback_events, fallback_text = _build_budget_exhausted_fallback_events(
                terminal_round_text, interview=interview
            )
            for evt in fallback_events:
                yield evt
            state.assistant_text += fallback_text
        elif loop_result and loop_result.finished_naturally:
            # mirrors SDK's empty_completion surface — prevents blank bubble on thinking-only turns
            terminal_round_text = state.assistant_text[text_len_before_final_round[0] :]
            fallback_events, fallback_text = (
                _build_natural_finish_empty_fallback_events(
                    terminal_round_text,
                    presented_cards=state.presented_cards,
                    interview=interview,
                    earlier_text=state.assistant_text[: text_len_before_final_round[0]],
                )
            )
            if fallback_events:
                logger.warning(
                    "[Baseline] Natural finish with empty terminal round (%d "
                    "iterations); surfacing fallback notice",
                    loop_result.iterations,
                )
            for evt in fallback_events:
                yield evt
            state.assistant_text += fallback_text
        _broke_off = False
    except Exception as e:
        _stream_error = True
        out_of_credits = _is_platform_out_of_credits(
            e, session.metadata.llm_auth_provider if session else None
        )
        error_msg = (
            PROVIDER_UNAVAILABLE_MESSAGE
            if out_of_credits
            else _humanize_baseline_error(e, state.llm_auth_provider)
        )
        logger.error("[Baseline] Streaming error: %s", error_msg, exc_info=True)
        if out_of_credits:
            report_provider_out_of_credits(
                provider=config.effective_transport,
                model=active_model,
                surface="copilot_baseline",
                error=e,
                session_id=session_id,
                user_id=user_id,
            )
        # Drain any queued tail events (reasoning/text close + finish step)
        # that ``_baseline_llm_caller``'s finally block pushed before the
        # sentinel arrived — without this the frontend would be missing the
        # matching end / finish parts for the partial round.
        while not state.pending_events.empty():
            evt = state.pending_events.get_nowait()
            if evt is not None:
                yield evt
        # An empty platform account is not the user's limit, so it must not
        # reach the "switch connection / wait for your limit" envelope.
        failure = (
            None
            if out_of_credits
            else classify_provider_failure(
                e,
                auth_provider=(session.metadata.llm_auth_provider if session else None),
                credential_id=session.metadata.llm_credential_id if session else None,
                message=error_msg,
            )
        )
        # Written before the error is yielded, and deliberately not in
        # ``finally``. The consumer breaks out of its loop the moment it sees
        # a StreamError and closes this generator, so the tail of ``finally``
        # -- including its session upsert -- is cut short at the first await.
        # A marker appended there is built correctly and then thrown away.
        #
        # ``_session_holder[0]`` rather than ``session``: the inner task can
        # replace the binding mid-turn, and the marker has to land on the
        # object that is actually current.
        _failed_session = _session_holder[0]
        if append_error_marker(
            _failed_session,
            error_msg,
            retryable=failure.retryable if failure is not None else True,
            failure=failure.as_part() if failure is not None else None,
        ):
            stamp_turn_trace_id(_failed_session.messages, turn_start)
            try:
                await upsert_chat_session(_failed_session)
            except Exception as marker_err:
                logger.error(
                    "[Baseline] Failed to persist the error marker: %s", marker_err
                )
        if failure is not None:
            # Before the error, so a client that acts on the envelope has it
            # in hand by the time the turn is reported failed.
            yield StreamProviderFailure(failure=failure.as_part())
            yield StreamError(errorText=error_msg, code=failure.kind.value)
        elif out_of_credits:
            yield StreamError(errorText=error_msg, code=PROVIDER_UNAVAILABLE_CODE)
        else:
            yield StreamError(errorText=error_msg, code="baseline_error")
    finally:
        # Cancel the inner task if we're unwinding early (client disconnect,
        # unexpected error in the consumer) so it doesn't keep streaming
        # tokens into a dead queue.
        if loop_task is not None and not loop_task.done():
            loop_task.cancel()
            try:
                await loop_task
            except (asyncio.CancelledError, Exception):
                pass
        # Re-sync the outer ``session`` binding in case the inner task
        # reassigned it via a mid-loop ``persist_session_safe`` call.
        session = _session_holder[0]

        # In-flight tool-call announcements are only meaningful for the
        # current turn; clear at the top of the outer finally so the next
        # turn starts with a clean scratch buffer even if one of the
        # awaited cleanup steps below (usage persistence, session upsert,
        # transcript upload) raises.  The buffer is a process-local scratch
        # set — if we leak it into the next turn the guide-read guard would
        # observe a phantom in-flight call and skip its gate, so this must
        # run unconditionally.
        session.clear_inflight_tool_calls()
        state.tool_persistence.finish(state.session_messages)

        # --- Pause E2B sandbox to stop billing between turns (parity with
        # the SDK path). Fire-and-forget: best-effort and must not block the
        # cleanup below. An expert's box is left running while another of
        # its turns is still active.
        if e2b_sandbox is not None:
            _pause_counted_box(e2b_sandbox, session_id, session.box_expert_id)

        # Pending messages are drained atomically at turn start and
        # between tool rounds, so there's nothing to clear in finally.
        # Any message pushed after the final drain window stays in the
        # buffer and gets picked up at the start of the next turn.

        # Fallback: estimate tokens via tiktoken when the provider does
        # not honour stream_options={"include_usage": True}.
        # ``openai_messages`` is mutated in-place by tool_call_loop so it
        # contains the full accumulated conversation (system + history + all
        # tool-call rounds) by this point — the estimate covers the complete
        # prompt, not just the final round. Direct Anthropic is not estimated
        # here: each of its requests that reported no usage was priced when it
        # ended (``_price_unreported_request``). OpenRouter and local turns get
        # tokens but no cost: OR's markup differs from raw Anthropic pricing,
        # and local Ollama/vLLM models have no rate card (self-hosted, and
        # ``persist_and_record_usage`` charges nothing when cost is None).
        # Skip fallback when an error occurred and no output was produced —
        # charging rate-limit tokens for completely failed requests is unfair.
        baseline_provider = state.baseline_provider
        if (
            baseline_provider != "anthropic"
            and state.turn_prompt_tokens == 0
            and state.turn_completion_tokens == 0
            and not (_stream_error and not state.assistant_text)
        ):
            state.turn_prompt_tokens = max(
                estimate_token_count(openai_messages, model=active_model), 1
            )
            state.turn_completion_tokens = estimate_token_count_str(
                state.assistant_text, model=active_model
            )
            logger.info(
                "[Baseline] No streaming usage reported; estimated tokens: "
                "prompt=%d, completion=%d",
                state.turn_prompt_tokens,
                state.turn_completion_tokens,
            )

        # OAI-compat prompt_tokens includes cache buckets; subtract to keep the three buckets disjoint.
        uncached_prompt = max(
            0,
            state.turn_prompt_tokens
            - state.turn_cache_read_tokens
            - state.turn_cache_creation_tokens,
        )
        # Before the writes below, any of which can fail.
        if state.xai:
            try:
                await state.xai.close()
            except Exception as close_err:
                logger.warning("[Baseline] Failed to close the client: %s", close_err)
        await persist_and_record_usage(
            session=session,
            user_id=user_id,
            prompt_tokens=uncached_prompt,
            completion_tokens=state.turn_completion_tokens,
            cache_read_tokens=state.turn_cache_read_tokens,
            cache_creation_tokens=state.turn_cache_creation_tokens,
            log_prefix="[Baseline]",
            cost_usd=state.cost_usd,
            model=active_model,
            provider=(
                "open_router"
                if baseline_provider == "openrouter"
                else "xai" if state.xai else config.transport.cost_log_provider
            ),
            # xAI bills the key's owner; the row says whose key paid.
            credential_id_override=state.llm_credential_id if state.xai else None,
            extra_metadata=(
                {"billing_mode": "user_subscription"} if state.xai else None
            ),
            # The platform pays for the onboarding interview, which draws on
            # no plan: its turns are logged and leave the plan alone. So is a
            # turn on the user's own xAI key.
            charge_plan=not (interview or state.xai),
        )

        # Persist structured tool-call history (assistant + tool messages)
        # collected by the conversation updater, then the final text response.
        for msg in state.session_messages:
            session.messages.append(msg)
        # Append the final assistant text (from the last LLM call that had
        # no tool calls, i.e. the natural finish).  Only add it if the
        # conversation updater didn't already record it as part of a
        # tool-call round (which would have empty response_text).
        # Only consider assistant text produced AFTER the last mid-loop
        # flush.  ``_flushed_assistant_text_len`` tracks the prefix already
        # persisted via structured session_messages during mid-loop pending
        # drains; including it here would duplicate those rounds.
        final_text = state.assistant_text[state._flushed_assistant_text_len :]
        if state.session_messages:
            # Strip text already captured in tool-call round messages
            recorded = "".join(
                m.content or "" for m in state.session_messages if m.role == "assistant"
            )
            if final_text.startswith(recorded):
                final_text = final_text[len(recorded) :]
        if final_text.strip():
            session.messages.append(
                ChatMessage(
                    role="assistant",
                    content=final_text,
                    model=state.model,
                    routing_source=state.routing_source,
                    llm_auth_provider=state.llm_auth_provider,
                    llm_credential_id=state.llm_credential_id,
                )
            )
        stamp_turn_trace_id(session.messages, turn_start)
        if _broke_off:
            note_broke_off(session.messages[turn_start:])
        try:
            await upsert_chat_session(session)
            final_checkpoint = turn_checkpoint(session.messages, turn_start)
        except Exception as persist_err:
            logger.error("[Baseline] Failed to persist session: %s", persist_err)

        # --- Graphiti: ingest conversation turn for temporal memory ---
        if (
            graphiti_enabled
            and user_id
            and message
            and is_user_message
            and not from_hidden_row
        ):
            _ingest_task = asyncio.create_task(
                _enqueue_graphiti_turn(
                    user_id,
                    session,
                    session_id,
                    message,
                    written_at,
                ),
                context=detached_context(),
            )
            _background_tasks.add(_ingest_task)
            _ingest_task.add_done_callback(_background_tasks.discard)

        # --- Skill learning: record this turn as a learning source ---
        # Independent of Graphiti; honors the user's learning preferences.
        if user_id and message and is_user_message and not from_hidden_row:
            _capture_task = asyncio.create_task(
                capture_chat_turn(
                    user_id,
                    session,
                    list(session.messages[turn_start:]),
                    message,
                    initiating_user=learning_initiating_user,
                    initiating_text=learning_initiating_text,
                )
            )
            _background_tasks.add(_capture_task)
            _capture_task.add_done_callback(_background_tasks.discard)

        # --- Upload transcript for next-turn continuity ---
        # Backfill partial assistant text that wasn't recorded by the
        # conversation updater (e.g. when the stream aborted mid-round).
        # Without this, mode-switching after a failed turn would lose
        # the partial assistant response from the transcript.
        if _stream_error and state.assistant_text:
            if transcript_builder.last_entry_type != "assistant":
                transcript_builder.append_assistant(
                    content_blocks=[{"type": "text", "text": state.assistant_text}],
                    model=active_model,
                    stop_reason=STOP_REASON_END_TURN,
                )

        if user_id and should_upload_transcript(user_id, transcript_upload_safe):
            # Watermark = the next uncovered DB sequence (= max non-reasoning
            # sequence + 1).  Stays accurate on cap-engaged sessions because
            # the loaded window always includes the most-recent rows; the
            # max(sequence) is the last assistant just appended this turn.
            await _upload_final_transcript(
                user_id=user_id,
                session_id=session_id,
                transcript_builder=transcript_builder,
                session_msg_count=next_uncovered_sequence(session.messages),
            )

        # Clean up the ephemeral working directory used for file attachments.
        if working_dir is not None:
            shutil.rmtree(working_dir, ignore_errors=True)

    # Yield usage and finish AFTER try/finally (not inside finally).
    # PEP 525 prohibits yielding from finally in async generators during
    # aclose() — doing so raises RuntimeError on client disconnect.
    # On GeneratorExit the client is already gone, so unreachable yields
    # are harmless; on normal completion they reach the SSE stream.
    if final_checkpoint is not None:
        yield final_checkpoint
    if state.turn_prompt_tokens > 0 or state.turn_completion_tokens > 0:
        # Report uncached prompt tokens to match what was billed — both
        # cache_read and cache_creation are excluded so the three
        # buckets emitted on ``StreamUsage`` are disjoint and the
        # frontend can sum them without double-counting cache writes.
        billed_prompt = max(
            0,
            state.turn_prompt_tokens
            - state.turn_cache_read_tokens
            - state.turn_cache_creation_tokens,
        )
        yield StreamUsage(
            prompt_tokens=billed_prompt,
            completion_tokens=state.turn_completion_tokens,
            total_tokens=billed_prompt + state.turn_completion_tokens,
            cache_read_tokens=state.turn_cache_read_tokens,
            cache_creation_tokens=state.turn_cache_creation_tokens,
        )

    for event in _engine_switch_finish_events(session_id):
        yield event
    yield StreamFinish()


async def _requeue_pending(session_id: str, messages: list[PendingMessage]) -> None:
    """Put back messages a turn drained but will not run, for the next turn,
    ahead of anything queued since and without duplicating any of them."""
    try:
        await restore_pending_messages(session_id, messages)
    except Exception:
        logger.exception(f"[Baseline] Could not re-queue messages for {session_id}")


def _engine_switch_finish_events(session_id: str) -> "list[StreamBaseResponse]":
    """Terminal events for a turn that registered an engine switch.

    Emitted right before StreamFinish so the frontend learns the engine
    changed (StreamModeChanged) and narrates the handoff (StreamStatus)
    exactly once, at the turn boundary where the baseline loop stopped.
    There is no mode picker to flip any more — the client uses this only to
    widen its post-finish refetch window, since a switch takes longer to
    settle.
    """
    if not engine_switch.is_pending(session_id):
        return []
    return [
        StreamModeChanged(mode="extended_thinking"),
        StreamStatus(message="Switching engines for agent building…"),
    ]
