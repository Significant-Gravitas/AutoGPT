"""Which problem a skipped scheduled run has, and what its owner's alert says
(#17245).

``schedule_skips`` keeps a schedule's notice and its alert in step. This
module decides which problem a failure at fire time is, what identifies it,
and the alert's copy. It reads and writes no store.
"""

import hashlib
import json
from typing import TYPE_CHECKING
from urllib.parse import quote

from pydantic import BaseModel

from backend.blocks import get_block
from backend.blocks._platform_credentials import is_platform_credential
from backend.data.model import provider_label
from backend.executor.utils import (
    CRED_ERR_UNKNOWN_PREFIX,
    is_credential_validation_error_message,
)
from backend.notifications.alert_causes import (
    EndedShare,
    ScheduleProblem,
    ScheduleSkippedCause,
)
from backend.util.exceptions import BlockDisabledError, GraphValidationError

if TYPE_CHECKING:
    from backend.executor.scheduler import GraphExecutionJobArgs


class SkipDiagnosis(BaseModel):
    """What a skipped run failed on."""

    problem: ScheduleProblem
    # Which fields fail and how, so another problem of the same kind is news.
    fingerprint: str
    removed_key_ids: list[str] = []
    step_block_id: str | None = None
    ended_share: EndedShare | None = None


def diagnose_invalid_run(error: GraphValidationError) -> SkipDiagnosis:
    """A removed key first, as the error the issue names; then any other
    key the check refused; then the inputs."""
    failing = sorted(
        (node_id, field, message)
        for node_id, errors in error.node_errors.items()
        for field, message in errors.items()
    )
    unknown = {
        message.removeprefix(CRED_ERR_UNKNOWN_PREFIX)
        for _, _, message in failing
        if message.startswith(CRED_ERR_UNKNOWN_PREFIX)
    }
    # A platform key goes missing when the process lacks its secret, not
    # because the owner removed it: it counts as a key it can't use.
    removed = sorted(key for key in unknown if not is_platform_credential(key))
    problem: ScheduleProblem
    if removed:
        problem = "key_removed"
    elif any(is_credential_validation_error_message(m) for _, _, m in failing):
        problem = "key_unusable"
    else:
        problem = "inputs_invalid"
    # Fields, not messages: a message's wording, which another release can
    # change, doesn't make the same problem news. A key store that couldn't
    # be read never gets here (``credentials_lookup_failed``).
    fields = [f"{node_id}/{field}" for node_id, field, _ in failing]
    return SkipDiagnosis(
        problem=problem,
        fingerprint=_fingerprint(problem, fields + removed),
        removed_key_ids=removed,
    )


def diagnose_disabled_step(error: BlockDisabledError) -> SkipDiagnosis:
    """The workflow's version the schedule runs uses a switched-off block."""
    return SkipDiagnosis(
        problem="step_disabled",
        fingerprint=_fingerprint("step_disabled", [error.block_id or ""]),
        step_block_id=error.block_id,
    )


def diagnose_ended_share(ended: EndedShare, team_id: str | None) -> SkipDiagnosis:
    """The schedule's team may no longer run the workflow, or only view it."""
    return SkipDiagnosis(
        problem=ended.problem,
        # By the team's id: a team renamed isn't news.
        fingerprint=_fingerprint(ended.problem, [team_id or ""]),
        ended_share=ended,
    )


def alert_cause(
    args: "GraphExecutionJobArgs",
    schedule_id: str,
    diagnosis: SkipDiagnosis,
    *,
    graph_name: str | None,
    library_agent_id: str | None,
) -> ScheduleSkippedCause:
    """The owner's alert: the key that was removed, the step that is off, and
    where its button goes."""
    removed = next(
        (
            meta
            for meta in args.input_credentials.values()
            if meta.id in diagnosis.removed_key_ids
        ),
        None,
    )
    step = get_block(diagnosis.step_block_id) if diagnosis.step_block_id else None
    return ScheduleSkippedCause(
        cta_path=_cta_path(args, schedule_id, diagnosis.problem, library_agent_id),
        agent=graph_name or "Your workflow",
        problem=diagnosis.problem,
        schedule=args.agent_name,
        provider=_provider_name(removed.provider.value) if removed else None,
        key_title=removed.title if removed else None,
        step=step.display_name if step else None,
        for_expert=args.expert_id is not None,
        ended_share=diagnosis.ended_share,
    )


def _cta_path(
    args: "GraphExecutionJobArgs",
    schedule_id: str,
    problem: ScheduleProblem,
    library_agent_id: str | None,
) -> str:
    """The step is replaced in the builder, in the version the schedule runs;
    anything else starts from the schedule, which the Library lists with its
    workflow."""
    if problem == "step_disabled":
        return f"/build?flowID={quote(args.graph_id)}&flowVersion={args.graph_version}"
    if library_agent_id is None:
        return "/library"
    return (
        f"/library/agents/{quote(library_agent_id)}"
        f"?activeTab=scheduled&activeItem={quote(schedule_id)}"
    )


def _fingerprint(problem: ScheduleProblem, parts: list[str]) -> str:
    text = json.dumps([problem, parts])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _provider_name(provider: str) -> str:
    label = provider_label(provider)
    return label if label != provider else provider.replace("_", " ").title()
