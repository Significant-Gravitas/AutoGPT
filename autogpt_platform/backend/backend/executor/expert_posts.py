"""Post run results into the owning expert's CoPilot thread.

Runs in the executor's completion path (same spot as the run notification),
so it must never raise and must work Prisma-less — all DB access goes
through the sync DatabaseManagerClient. Dedup is a deterministic message id
per execution; the daily cap keeps a chatty schedule from flooding the
thread (the activity strip is the overflow surface).
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, cast

from backend.blocks import get_output_block_ids
from backend.copilot.briefing.outcome import DEFAULT_AGENT_NAME
from backend.data.db_accessors import LiveResourceAccessRevoked
from backend.data.execution import ExecutionStatus, GraphExecutionEntry
from backend.data.expert_run_output import (
    OutputType,
    classify_run_output,
    reconstruct_run_outputs,
)
from backend.data.model import GraphExecutionStats
from backend.data.redis_client import get_redis
from backend.util.tenancy_urls import library_agent_path

if TYPE_CHECKING:
    from backend.data.db_manager import DatabaseManagerClient

logger = logging.getLogger(__name__)

_POST_NAMESPACE = uuid.UUID("0b7c8a52-3d1e-4f6a-9c0d-7e5b2a91c4d8")
# Documented in docs/platform/rate-limits.md: update it with any change here.
_DAILY_POST_CAP = 10
_CAP_KEY_TTL_SECONDS = 2 * 24 * 3600
_MAX_ERROR_LENGTH = 500

# Discriminator the frontend keys on to render a WorkCard instead of a raw
# markdown wall. Rides in the message's per-row JSONB metadata bag.
RUN_METADATA_KIND = "expert_run"


def handle_expert_run_post(
    db_client: "DatabaseManagerClient",
    graph_exec: GraphExecutionEntry,
    status: ExecutionStatus,
    exec_stats: GraphExecutionStats,
) -> None:
    """Best-effort: a failed post must never affect execution handling. A
    refusal (`LiveResourceAccessRevoked`: the run's user lost access where it
    ran) is passed on, so the caller stops the run's completion posts there."""
    try:
        _post_run_result(db_client, graph_exec, status, exec_stats)
    except LiveResourceAccessRevoked:
        raise
    except Exception as e:
        logger.warning(
            f"Failed to post expert run result for execution "
            f"#{graph_exec.graph_exec_id}: {type(e).__name__}: {e}"
        )


def _post_run_result(
    db_client: "DatabaseManagerClient",
    graph_exec: GraphExecutionEntry,
    status: ExecutionStatus,
    exec_stats: GraphExecutionStats,
) -> None:
    expert_id = completed_expert_id(graph_exec, status)
    if expert_id is None:
        return
    context = graph_exec.execution_context
    if not context or not context.organization_id:
        logger.warning("Skipping expert run post without tenant scope")
        return
    organization_id = context.organization_id
    team_id = context.team_id
    # The key is captured once at admission and reused for release — a UTC
    # midnight rollover between the two must not decrement the new day's
    # counter (which would mint extra slots).
    cap_key = _cap_key(graph_exec.user_id, expert_id)
    if not _under_daily_cap(cap_key):
        logger.info(
            f"Expert #{expert_id} hit the daily thread-post cap; "
            f"run #{graph_exec.graph_exec_id} stays on the activity feed only"
        )
        return

    # The cap slot was consumed by the check above; give it back whenever no
    # message actually lands (failure or retry-dedup), so failed attempts
    # and re-fired completions can't silently eat the day's budget.
    try:
        metadata = db_client.get_graph_metadata(
            graph_exec.graph_id, graph_exec.graph_version
        )
        agent_name = metadata.name if metadata else DEFAULT_AGENT_NAME
        # A step that fails without a typed reason (a bad credential, say)
        # leaves the run COMPLETED (executor/manager.py), but a run with a
        # failed step must never read as done.
        failed_steps = exec_stats.node_error_count
        succeeded = status == ExecutionStatus.COMPLETED and failed_steps == 0
        library_agent_id = db_client.get_library_agent_id_by_graph_id(
            graph_exec.user_id,
            graph_exec.graph_id,
            organization_id,
            team_id,
        )
        content = build_expert_run_message(
            agent_name=agent_name,
            succeeded=succeeded,
            summary=exec_stats.activity_status,
            error=str(exec_stats.error) if exec_stats.error else None,
            library_agent_id=library_agent_id,
            organization_id=organization_id,
            team_id=team_id,
            failed_steps=failed_steps if status == ExecutionStatus.COMPLETED else 0,
            asked_in_chat=context.files_session_id is not None,
        )
        output_type: OutputType
        output_key: str | None
        if succeeded:
            output_type, output_key = _resolve_run_output(db_client, graph_exec)
        else:
            output_type, output_key = "unknown", None
        posted_session = db_client.append_expert_run_message(
            user_id=graph_exec.user_id,
            expert_id=expert_id,
            content=content,
            organization_id=organization_id,
            team_id=team_id,
            message_id=str(
                uuid.uuid5(_POST_NAMESPACE, f"run-post:{graph_exec.graph_exec_id}")
            ),
            metadata={
                "kind": RUN_METADATA_KIND,
                "execution_id": graph_exec.graph_exec_id,
                "graph_id": graph_exec.graph_id,
                "library_agent_id": library_agent_id,
                "graph_name": agent_name,
                "status": "completed" if succeeded else "failed",
                "output_type": output_type,
                "output_key": output_key,
                "organization_id": organization_id,
                "team_id": team_id,
            },
            # Into the chat a team's expert ran it from. Sent only then, so a
            # database manager from before this takes every other post.
            **(
                {"session_id": context.files_session_id}
                if context.files_session_id
                else {}
            ),
        )
    except Exception:
        _release_cap_slot(cap_key, expert_id)
        raise
    if posted_session is None:
        _release_cap_slot(cap_key, expert_id)


def completed_expert_id(
    graph_exec: GraphExecutionEntry, status: ExecutionStatus
) -> str | None:
    context = graph_exec.execution_context
    expert_id = context.expert_id if context else None
    if not expert_id or (context and context.dry_run):
        return None
    if context and context.parent_execution_id is not None:
        return None
    if status not in (ExecutionStatus.COMPLETED, ExecutionStatus.FAILED):
        return None
    return expert_id


def build_expert_run_message(
    agent_name: str,
    succeeded: bool,
    summary: str | None = None,
    error: str | None = None,
    library_agent_id: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    failed_steps: int = 0,
    asked_in_chat: bool = False,
) -> str:
    """The summary and error both derive from workflow output — untrusted
    text that this message replays into the thread's conversation history.
    Both are blockquoted with explicit provenance instead of being emitted
    in the expert's own voice, so scraped "ignore previous instructions"
    content stays attributed to the run rather than reading as assistant
    speech; errors are also capped so one failed run can't persist a
    multi-MB message that reloads on every later turn.

    *failed_steps* marks a run that ran to the end with steps that failed:
    it carries no run-level error, so the summary says what went wrong.

    *asked_in_chat* marks a run of a team's expert, which has no schedule and
    whose workflows the team's managers look after."""
    link = (
        f"\n\n[View the run]({library_agent_path(library_agent_id, organization_id, team_id)})"
        if library_agent_id
        else ""
    )
    if succeeded:
        body = (
            f"\n\nHere's the summary it generated:\n\n{_quote(summary)}"
            if summary
            else " It finished without any problems."
        )
        return f"I ran **{agent_name}** in the background.{body}{link}"
    if failed_steps > 0:
        steps = "1 step" if failed_steps == 1 else f"{failed_steps} steps"
        outcome = f"{steps} failed"
        error = error or summary
    else:
        outcome = "it didn't finish"
    detail = (
        f"\n\nThe reported error:\n\n{_quote(_truncate(error, _MAX_ERROR_LENGTH))}"
        if error
        else ""
    )
    what_next = (
        "Ask me if you want to run it again. If this keeps happening, someone who "
        "manages your team's experts can check the workflow's setup."
        if asked_in_chat
        else "I'll try again on the next schedule — if this keeps happening, "
        "check the workflow's setup in your library."
    )
    return (
        f"I ran **{agent_name}** in the background, but {outcome}."
        f"{detail}\n\n{what_next}{link}"
    )


def _resolve_run_output(
    db_client: "DatabaseManagerClient", graph_exec: GraphExecutionEntry
) -> tuple[OutputType, str | None]:
    """Best-effort output classification; any retrieval failure degrades to
    ``("unknown", None)`` so a thread post never hinges on fetching run
    outputs."""
    try:
        node_execs = db_client.get_node_executions(
            graph_exec_id=graph_exec.graph_exec_id,
            block_ids=list(get_output_block_ids()),
        )
        outputs = reconstruct_run_outputs(
            (node.queue_time, node.add_time, node.input_data, node.output_data)
            for node in node_execs
            if node.status != ExecutionStatus.INCOMPLETE
        )
        return classify_run_output(outputs)
    except Exception as e:
        logger.warning(
            f"Failed to classify output for run #{graph_exec.graph_exec_id}: "
            f"{type(e).__name__}: {e}"
        )
        return "unknown", None


def _quote(text: str) -> str:
    return "\n".join(f"> {line}" for line in text.splitlines() or [""])


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit]}… (truncated)"


def _cap_key(user_id: str, expert_id: str) -> str:
    today = datetime.now(timezone.utc).date().isoformat()
    return f"expert-thread-posts:{user_id}:{expert_id}:{today}"


def _release_cap_slot(key: str, expert_id: str) -> None:
    try:
        get_redis().decr(key)
    except Exception as e:
        logger.warning(
            f"Failed to release post-cap slot for expert #{expert_id}: "
            f"{type(e).__name__}: {e}"
        )


def _under_daily_cap(key: str) -> bool:
    """INCR-first so concurrent completions can't slip past the cap; errs
    open on Redis failure (a missed cap beats a silent thread)."""
    try:
        redis = get_redis()
        # The sync client is typed ResponseT (sync|async union); this call
        # path always uses the sync client, which returns int.
        count = cast(int, redis.incr(key))
        redis.expire(key, _CAP_KEY_TTL_SECONDS)
        return count <= _DAILY_POST_CAP
    except Exception as e:
        logger.warning(
            f"Daily post cap check failed for {key}: {type(e).__name__}: {e}"
        )
        return True
