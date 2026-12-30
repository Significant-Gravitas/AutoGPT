"""Security hooks for Claude Agent SDK integration.

This module provides security hooks that validate tool calls before execution,
ensuring multi-user isolation and preventing unauthorized operations.
"""

import logging
from collections.abc import Awaitable, Callable, Collection, Iterable
from typing import Any, cast

from claude_agent_sdk.types import HookEvent, HookMatcher

from backend.api.features.local_executor.organization import organization_rule
from backend.copilot.ai_spans import ToolSpanTimer
from backend.copilot.context import get_execution_context, is_allowed_local_path
from backend.copilot.model import ChatSession
from backend.copilot.pending_messages import (
    drain_and_format_for_injection,
    peek_pending_count,
)
from backend.copilot.tasks.todo_note import todo_list_note
from backend.copilot.tasks.whose import keeps_tasks
from backend.copilot.tools import deferred_name_message, is_deferred_name_slip
from backend.copilot.tools.capability_gates import tool_refused_message

from .after_compaction_handout import after_compaction_matcher
from .governor import TurnGovernor
from .tool_adapter import (
    BLOCKED_TOOLS,
    MCP_TOOL_PREFIX,
    WORKSPACE_SCOPED_TOOLS,
    stash_pending_tool_output,
)
from .tool_display import SDKToolDisplayBridge

logger = logging.getLogger(__name__)

# ``SessionStart`` is missing from the Python SDK's ``HookEvent`` literal, but
# the CLI runs SDK callback hooks for it: with matcher ``compact`` it fires
# right after the CLI compacts the conversation, and its
# ``additionalContext`` is saved into the session (an ``attachment`` line that
# ``strip_for_upload`` keeps), so later ``--resume`` turns still carry it.
# ``after_compaction_cli_test.py`` drives the pinned CLI through compactions.
_SESSION_START_EVENT = cast(HookEvent, "SessionStart")

# The SDK CLI uses "Task" in older versions and "Agent" in v2.x+.
# Shared across all sessions — used by security hooks for sub-agent detection.
_SUBAGENT_TOOLS: frozenset[str] = frozenset({"Task", "Agent"})

# Unicode ranges stripped by _sanitize():
#   - BiDi overrides (U+202A-U+202E, U+2066-U+2069) can trick reviewers
#     into misreading code/logs.
#   - Zero-width characters (U+200B-U+200F, U+FEFF) can hide content.
_BIDI_AND_ZW_CHARS = set(
    chr(c)
    for r in (range(0x202A, 0x202F), range(0x2066, 0x206A), range(0x200B, 0x2010))
    for c in r
) | {"\ufeff"}


def _sanitize(value: str, max_len: int = 200) -> str:
    """Strip control characters and truncate for safe logging.

    Removes C0 (U+0000-U+001F), DEL (U+007F), C1 (U+0080-U+009F),
    Unicode BiDi overrides, and zero-width characters to prevent
    log injection and visual spoofing.
    """
    cleaned = "".join(
        c
        for c in value
        if c >= " "
        and c != "\x7f"
        and not ("\x80" <= c <= "\x9f")
        and c not in _BIDI_AND_ZW_CHARS
    )
    return cleaned[:max_len]


async def _takes_follow_ups(session: ChatSession) -> bool:
    """Whether a message sent meanwhile joins this turn. One that works on the
    person's computer takes none once the chat's organization doesn't allow
    that, or can't be asked: the message waits for the next turn, which says so."""
    if session.metadata.execution_target.kind != "local":
        return True
    try:
        # Asked after every tool call, when nearly always nobody has written.
        if not await peek_pending_count(session.session_id):
            return False
    except Exception:
        logger.warning(
            f"[SDK] Could not see whether a message waits in {session.session_id}",
            exc_info=True,
        )
        return False
    return (await organization_rule(session.organization_id)).computers == "on"


def _deny(reason: str) -> dict[str, Any]:
    """Return a hook denial response."""
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


async def _landing_refusal(governor: TurnGovernor | None) -> str | None:
    """The governor's refusal for the next tool call, if it is landing the turn.

    A governor failure lets the call run: the CLI's own budget and turn limits
    still stop the turn, and failing every tool call would strand it instead.
    """
    if governor is None:
        return None
    try:
        await governor.keep_up()
        return governor.refusal()
    except Exception:
        logger.warning("[SDK] Turn governor could not decide a refusal", exc_info=True)
        return None


def _validate_workspace_path(
    tool_name: str, tool_input: dict[str, Any], sdk_cwd: str | None
) -> dict[str, Any]:
    """Restrict Glob/Grep to the workspace and session's SDK artifact paths."""
    path = tool_input.get("file_path") or tool_input.get("path") or ""
    if not path:
        # Glob/Grep without a path default to cwd which is already sandboxed
        return {}

    if is_allowed_local_path(path, sdk_cwd):
        return {}

    logger.warning(f"Blocked {tool_name} outside workspace: {path}")
    workspace_hint = f" Allowed workspace: {sdk_cwd}" if sdk_cwd else ""
    return _deny(
        f"[SECURITY] Tool '{tool_name}' can only access files within the workspace "
        f"directory.{workspace_hint} "
        "This is enforced by the platform and cannot be bypassed."
    )


def _validate_tool_access(
    tool_name: str,
    tool_input: dict[str, Any],
    sdk_cwd: str | None = None,
    allowed_tools: Collection[str] = frozenset(),
) -> dict[str, Any]:
    """Validate that a tool call is allowed.

    A tool outside *allowed_tools* is denied: ``allowed_tools`` on
    ``ClaudeAgentOptions`` only pre-approves, so a CLI built-in that needs no
    permission runs unless this hook refuses it.

    Returns:
        Empty dict to allow, or dict with hookSpecificOutput to deny
    """
    # Block forbidden tools
    if tool_name in BLOCKED_TOOLS:
        logger.warning(f"Blocked tool access attempt: {tool_name}")
        return _deny(
            f"[SECURITY] Tool '{tool_name}' is blocked for security. "
            "This is enforced by the platform and cannot be bypassed. "
            "Use the CoPilot-specific MCP tools instead."
        )

    if tool_name not in allowed_tools:
        return _deny_unlisted(tool_name)

    if tool_name in WORKSPACE_SCOPED_TOOLS:
        return _validate_workspace_path(tool_name, tool_input, sdk_cwd)

    return {}


def _deny_unlisted(tool_name: str) -> dict[str, Any]:
    logger.warning(f"Blocked tool outside the session's allowed set: {tool_name}")
    name = tool_name.removeprefix(MCP_TOOL_PREFIX)
    # Defensive: deferred tools are never registered on the MCP server, so
    # the CLI is likely to answer a named one before this hook runs.
    if is_deferred_name_slip(name):
        return _deny(deferred_name_message(name))
    return _deny(
        f"[SECURITY] {tool_refused_message(name)} This is enforced by the "
        "platform and cannot be bypassed."
    )


def _validate_user_isolation(
    tool_name: str, tool_input: dict[str, Any], user_id: str | None
) -> dict[str, Any]:
    """Validate that tool calls respect user isolation."""
    # For workspace file tools, ensure path doesn't escape
    if "workspace" in tool_name.lower():
        # The "path" param is a cloud storage key (e.g. "/ASEAN/report.md")
        # where a leading "/" is normal.  Only check for ".." traversal.
        # Filesystem paths (source_path, save_to_path) are validated inside
        # the tool itself via workdir.validate_ephemeral_path.
        path = tool_input.get("path", "") or tool_input.get("file_path", "")
        if path and ".." in path:
            logger.warning(f"Blocked path traversal attempt: {path} by user {user_id}")
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": "Path traversal not allowed",
                }
            }

    return {}


# Tools whose display name (block, agent, MCP tool) streams to the UI before
# the call finishes; the bridge tags their input with a call token.
_DISPLAY_BRIDGED_TOOLS: frozenset[str] = frozenset(
    {"run_agent", "run_capability", "resume_capability"}
)


def create_security_hooks(
    user_id: str | None,
    sdk_cwd: str | None = None,
    max_subtasks: int = 3,
    on_compact: Callable[[str], None] | None = None,
    tool_display_bridge: SDKToolDisplayBridge | None = None,
    governor: TurnGovernor | None = None,
    builtin_tool_spans: bool = True,
    *,
    allowed_tools: Iterable[str],
    context_after_compaction: Callable[[], Awaitable[list[str]]] | None = None,
) -> dict[HookEvent, list[HookMatcher]]:
    """Create the security hooks configuration for Claude Agent SDK.

    Includes security validation and observability hooks:
    - PreToolUse: Security validation before tool execution
    - PostToolUse: Log successful tool executions
    - PostToolUseFailure: Log and handle failed tool executions
    - PreCompact: Log context compaction events (SDK handles compaction automatically)
    - SessionStart (``compact``): Re-send the context the compaction summary
      dropped (``context_after_compaction``)
    - SubagentStart: Log sub-agent lifecycle start
    - SubagentStop: Log sub-agent lifecycle end

    Args:
        user_id: Current user ID for isolation validation
        sdk_cwd: SDK working directory for workspace-scoped tool validation
        max_subtasks: Maximum concurrent sub-agent spawns allowed per session
        on_compact: Callback invoked when SDK starts compacting context.
            Receives the transcript_path from the hook input.
        governor: The turn's spend and step governor. Once it is landing the
            turn, every tool call -- the main agent's and its sub-agents' --
            is refused with a reason that asks for a checkpoint.
        builtin_tool_spans: Send a PostHog span for each call of the CLI's
            built-in tools (``ChatConfig.posthog_builtin_tool_spans``).
        allowed_tools: The ``allowed_tools`` passed to ``ClaudeAgentOptions``;
            every other tool is denied.
        context_after_compaction: Returns what to hand the model right after
            the CLI compacts the conversation, as parts within the CLI's
            hook-output cap; ``None`` registers no ``SessionStart`` hook.

    Returns:
        Hooks configuration dict for ClaudeAgentOptions
    """
    allowed = frozenset(allowed_tools)
    try:
        from claude_agent_sdk import HookMatcher
        from claude_agent_sdk.types import HookContext, HookInput, SyncHookJSONOutput

        # Per-session tracking for sub-agent concurrency.
        # Set of tool_use_ids that consumed a slot — len() is the active count.
        # Sub-agents run in the foreground (build_sdk_env sets
        # CLAUDE_CODE_DISABLE_BACKGROUND_TASKS), so the Agent/Task call lasts
        # as long as the sub-agent and PostToolUse releases the slot when it
        # finishes.
        subagent_tool_use_ids: set[str] = set()
        # The CLI runs its built-in tools (Bash, Task, WebSearch, ...) itself,
        # so they never pass through ``BaseTool``; their PostHog spans are
        # timed from these hooks. Our MCP tools get theirs in ``BaseTool``.
        builtin_spans = ToolSpanTimer(enabled=builtin_tool_spans)

        def _finish_builtin_span(
            tool_name: str, tool_use_id: str | None, *, is_error: bool
        ) -> None:
            if tool_use_id is None or tool_name.startswith(MCP_TOOL_PREFIX):
                return
            _, session = get_execution_context()
            builtin_spans.finish(
                tool_use_id,
                tool_name,
                user_id=user_id,
                session_id=session.session_id if session is not None else None,
                is_error=is_error,
            )

        async def pre_tool_use_hook(
            input_data: HookInput,
            tool_use_id: str | None,
            context: HookContext,
        ) -> SyncHookJSONOutput:
            """Combined pre-tool-use validation hook."""
            _ = context  # unused but required by signature
            tool_name = cast(str, input_data.get("tool_name", ""))
            tool_input = cast(dict[str, Any], input_data.get("tool_input", {}))

            refusal = await _landing_refusal(governor)
            if governor is not None and refusal is not None:
                logger.info(
                    "[SDK] Refusing %s: turn is landing (%s), user=%s",
                    tool_name,
                    governor.landing,
                    user_id,
                )
                return cast(SyncHookJSONOutput, _deny(refusal))

            # Rate-limit sub-agent spawns per session.
            # The SDK CLI renamed "Task" → "Agent" in v2.x; handle both.
            if tool_name in _SUBAGENT_TOOLS:
                if len(subagent_tool_use_ids) >= max_subtasks:
                    logger.warning(
                        f"[SDK] Sub-agent limit reached ({max_subtasks}), "
                        f"user={user_id}"
                    )
                    return cast(
                        SyncHookJSONOutput,
                        _deny(
                            f"Maximum {max_subtasks} concurrent sub-agents. "
                            "Wait for running sub-agents to finish, "
                            "or continue in the main conversation."
                        ),
                    )

            # Strip MCP prefix for consistent validation
            is_copilot_tool = tool_name.startswith(MCP_TOOL_PREFIX)
            clean_name = tool_name.removeprefix(MCP_TOOL_PREFIX)

            # Our MCP tools sandbox themselves, so they skip the path checks —
            # but not the allowed set.
            if not is_copilot_tool:
                result = _validate_tool_access(
                    clean_name, tool_input, sdk_cwd, allowed_tools=allowed
                )
                if result:
                    return cast(SyncHookJSONOutput, result)
            elif tool_name not in allowed:
                return cast(SyncHookJSONOutput, _deny_unlisted(tool_name))

            # Validate user isolation
            result = _validate_user_isolation(clean_name, tool_input, user_id)
            if result:
                return cast(SyncHookJSONOutput, result)

            # Reserve the sub-agent slot only after all validations pass
            if tool_name in _SUBAGENT_TOOLS and tool_use_id is not None:
                subagent_tool_use_ids.add(tool_use_id)
            if not is_copilot_tool and tool_use_id is not None:
                builtin_spans.start(tool_use_id, tool_name)

            logger.debug(f"[SDK] Tool start: {tool_name}, user={user_id}")
            if (
                is_copilot_tool
                and clean_name in _DISPLAY_BRIDGED_TOOLS
                and tool_use_id is not None
                and tool_display_bridge is not None
            ):
                return {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "updatedInput": tool_display_bridge.prepare_call(
                            clean_name, tool_input, tool_use_id
                        ),
                    }
                }
            return cast(SyncHookJSONOutput, {})

        def _release_subagent_slot(tool_name: str, tool_use_id: str | None) -> None:
            """Release a sub-agent concurrency slot if one was reserved."""
            if tool_name in _SUBAGENT_TOOLS and tool_use_id in subagent_tool_use_ids:
                subagent_tool_use_ids.discard(tool_use_id)
                logger.info(
                    "[SDK] Sub-agent slot released, active=%d/%d, user=%s",
                    len(subagent_tool_use_ids),
                    max_subtasks,
                    user_id,
                )

        async def post_tool_use_hook(
            input_data: HookInput,
            tool_use_id: str | None,
            context: HookContext,
        ) -> SyncHookJSONOutput:
            """Log successful tool executions and stash SDK built-in tool outputs.

            MCP tools stash their output in ``_execute_tool_sync`` before the
            SDK can truncate it.  SDK built-in tools (WebSearch, Read, etc.)
            are executed by the CLI internally — this hook captures their
            output so the response adapter can forward it to the frontend.
            """
            _ = context
            tool_name = cast(str, input_data.get("tool_name", ""))

            _release_subagent_slot(tool_name, tool_use_id)
            _finish_builtin_span(tool_name, tool_use_id, is_error=False)
            is_builtin = not tool_name.startswith(MCP_TOOL_PREFIX)
            safe_tool_use_id = _sanitize(str(tool_use_id or ""), max_len=12)
            logger.info(
                "[SDK] PostToolUse: %s (builtin=%s, tool_use_id=%s)",
                tool_name,
                is_builtin,
                safe_tool_use_id,
            )

            # Stash output for SDK built-in tools so the response adapter can
            # emit StreamToolOutputAvailable even when the CLI doesn't surface
            # a separate UserMessage with ToolResultBlock content.
            if is_builtin:
                tool_response = input_data.get("tool_response")
                if tool_response is not None:
                    resp_preview = _sanitize(str(tool_response), max_len=100)
                    logger.info(
                        "[SDK] Stashing builtin output for %s (%d chars): %s...",
                        tool_name,
                        len(str(tool_response)),
                        resp_preview,
                    )
                    # Key by the call's input so the response adapter pops the
                    # output for the RIGHT tool_call_id when the model fired
                    # several same-name calls in parallel (OPEN-3158).
                    tool_input = input_data.get("tool_input")
                    stash_pending_tool_output(tool_name, tool_response, tool_input)
                else:
                    logger.warning(
                        "[SDK] PostToolUse for builtin %s but tool_response is None",
                        tool_name,
                    )

            # Mid-turn drain: after ANY tool finishes (MCP or built-in), pull
            # any queued user follow-up messages and attach them to the
            # tool_result as ``additionalContext``.  This is the
            # protocol-legal mid-turn injection slot — Claude reads the
            # follow-up on the next LLM round without starting a new turn.
            # The drain helper also stashes a persist-queue copy so
            # ``sdk/service.py`` can append a matching user row to the UI.
            _, session = get_execution_context()
            followup = ""
            if (
                session is not None
                and session.session_id
                and await _takes_follow_ups(session)
            ):
                followup = await drain_and_format_for_injection(
                    session.session_id,
                    log_prefix="[SDK][PostToolUse]",
                )
            # With tasks on, a step the CLI's TodoWrite named with a short
            # form such as PM is pointed out in the same turn
            # (``tasks/todo_note.py``); "" otherwise, so nothing changes. Only
            # in a turn that keeps tasks: the creator's own, not a team's chat.
            note = ""
            if (
                tool_name == "TodoWrite"
                and session is not None
                and keeps_tasks(session, user_id)
            ):
                note = await todo_list_note(user_id, input_data.get("tool_input"))
            context_text = "\n\n".join(part for part in (followup, note) if part)
            if context_text:
                return cast(
                    SyncHookJSONOutput,
                    {
                        "hookSpecificOutput": {
                            "hookEventName": "PostToolUse",
                            "additionalContext": context_text,
                        }
                    },
                )
            return cast(SyncHookJSONOutput, {})

        async def post_tool_failure_hook(
            input_data: HookInput,
            tool_use_id: str | None,
            context: HookContext,
        ) -> SyncHookJSONOutput:
            """Log failed tool executions for debugging."""
            _ = context
            tool_name = cast(str, input_data.get("tool_name", ""))
            error = _sanitize(str(input_data.get("error", "Unknown error")))
            safe_tool_use_id = _sanitize(str(tool_use_id or ""))
            logger.warning(
                "[SDK] Tool failed: %s, error=%s, user=%s, tool_use_id=%s",
                tool_name,
                error,
                user_id,
                safe_tool_use_id,
            )

            _release_subagent_slot(tool_name, tool_use_id)
            _finish_builtin_span(tool_name, tool_use_id, is_error=True)

            return cast(SyncHookJSONOutput, {})

        async def pre_compact_hook(
            input_data: HookInput,
            tool_use_id: str | None,
            context: HookContext,
        ) -> SyncHookJSONOutput:
            """Log when SDK triggers context compaction.

            The SDK automatically compacts conversation history when it grows too large.
            This hook provides visibility into when compaction happens.
            """
            _ = context, tool_use_id
            trigger = _sanitize(str(input_data.get("trigger", "auto")), max_len=50)
            # Sanitize untrusted input: strip control chars for logging AND
            # for the value passed downstream.  read_compacted_entries()
            # validates against projects_base() as defence-in-depth, but
            # sanitizing here prevents log injection and rejects obviously
            # malformed paths early.
            transcript_path = _sanitize(
                str(input_data.get("transcript_path", "")), max_len=500
            )
            logger.info(
                "[SDK] Context compaction triggered: %s, user=%s, transcript_path=%s",
                trigger,
                user_id,
                transcript_path,
            )
            if on_compact is not None:
                on_compact(transcript_path)
            return cast(SyncHookJSONOutput, {})

        async def subagent_start_hook(
            input_data: HookInput,
            tool_use_id: str | None,
            context: HookContext,
        ) -> SyncHookJSONOutput:
            """Log when a sub-agent starts execution."""
            _ = context, tool_use_id
            agent_id = _sanitize(str(input_data.get("agent_id", "?")))
            agent_type = _sanitize(str(input_data.get("agent_type", "?")))
            logger.info(
                "[SDK] SubagentStart: agent_id=%s, type=%s, user=%s",
                agent_id,
                agent_type,
                user_id,
            )
            return cast(SyncHookJSONOutput, {})

        async def subagent_stop_hook(
            input_data: HookInput,
            tool_use_id: str | None,
            context: HookContext,
        ) -> SyncHookJSONOutput:
            """Log when a sub-agent stops."""
            _ = context, tool_use_id
            agent_id = _sanitize(str(input_data.get("agent_id", "?")))
            agent_type = _sanitize(str(input_data.get("agent_type", "?")))
            transcript = _sanitize(
                str(input_data.get("agent_transcript_path", "")), max_len=500
            )
            logger.info(
                "[SDK] SubagentStop: agent_id=%s, type=%s, user=%s, transcript=%s",
                agent_id,
                agent_type,
                user_id,
                transcript,
            )
            return cast(SyncHookJSONOutput, {})

        hooks: dict[HookEvent, list[HookMatcher]] = {
            "PreToolUse": [HookMatcher(matcher="*", hooks=[pre_tool_use_hook])],
            "PostToolUse": [HookMatcher(matcher="*", hooks=[post_tool_use_hook])],
            "PostToolUseFailure": [
                HookMatcher(matcher="*", hooks=[post_tool_failure_hook])
            ],
            "PreCompact": [HookMatcher(matcher="*", hooks=[pre_compact_hook])],
            "SubagentStart": [HookMatcher(matcher="*", hooks=[subagent_start_hook])],
            "SubagentStop": [HookMatcher(matcher="*", hooks=[subagent_stop_hook])],
        }
        if context_after_compaction is not None:
            hooks[_SESSION_START_EVENT] = [
                after_compaction_matcher(context_after_compaction, user_id)
            ]
        return hooks
    except ImportError:
        # Fallback for when SDK isn't available - return empty hooks
        logger.warning("claude-agent-sdk not available, security hooks disabled")
        return {}
