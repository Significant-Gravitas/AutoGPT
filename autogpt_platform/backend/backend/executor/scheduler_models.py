"""Lightweight Pydantic models for scheduler job arguments and info payloads.

Kept separate from :mod:`backend.executor.scheduler` so callers that only need
the serialized schedule shapes (REST routes, approval-gate reference cards,
schedule visibility filters) do not pull in APScheduler, SQLAlchemy, or
scheduler job implementations at import time.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from backend.copilot.credential_selection import CredentialPins
from backend.copilot.permissions import CopilotPermissions
from backend.data.model import CredentialsMetaInput, GraphInput
from backend.executor.schedule_skip_notice import (
    RunsSkipped,
    SkippedRunsView,
    skipped_runs_view,
)

if TYPE_CHECKING:
    from apscheduler.job import Job as JobObj


class GraphExecutionJobArgs(BaseModel):
    # ``kind`` defaults to ``"graph"`` so existing persisted job kwargs
    # (which predate the discriminator) deserialize as graph schedules.
    kind: Literal["graph"] = "graph"
    schedule_id: str | None = None
    user_id: str
    graph_id: str
    graph_version: int
    agent_name: str | None = None
    cron: str
    input_data: GraphInput
    input_credentials: dict[str, CredentialsMetaInput] = Field(default_factory=dict)
    organization_id: str = ""
    team_id: str | None = None
    # Expert attribution: set when the schedule belongs to a hired expert
    # (install-time schedule, manual schedule of an expert-installed
    # workflow, or a schedule created from the expert's chat). Stamped onto
    # every execution this schedule fires. Optional for backward compat
    # with rows persisted before expert attribution.
    expert_id: str | None = None
    # Generated only on creation. Reusing a deleted job's request ID does
    # not authorize an old resume against a replacement with the same inputs.
    generation: str | None = None
    # True while the job is paused only because its expert was let go: set
    # when the archive pauses a running job, and re-hiring resumes exactly
    # the jobs carrying it. Any other pause or resume clears it, so one the
    # user paused stays paused across the re-hire. Jobs stored without the
    # field read False, so re-hire leaves them paused.
    paused_by_expert_archive: bool = False
    # The notice of the runs it skips because they fail the workflow's checks,
    # and of the alert about them (``schedule_skips``). Released by the next
    # run that starts, and dropped by an edit of its inputs or keys.
    # The scheduler's own state: out of the API's schema, and the schedule
    # routes leave it out of their answers. A client sees ``skipped_runs``.
    runs_skipped: SkipJsonSchema[RunsSkipped | None] = None

    @field_validator("runs_skipped", mode="wrap")
    @classmethod
    def _a_notice_this_build_cannot_read_is_none(
        cls, value: Any, read: ValidatorFunctionWrapHandler
    ) -> RunsSkipped | None:
        """A notice this build can't parse, such as one with no generation or
        in a state a newer build names, reads as none: the notice is state
        about the schedule, not part of it, and the schedule still lists,
        fires, and can be edited or deleted. Its alert is out of date to this
        build's alert engine, which finds no notice naming it. A problem a
        newer build names still parses: ``RunsSkipped`` keeps it as written."""
        try:
            return read(value)
        except ValidationError:
            return None


class CopilotTurnJobArgs(BaseModel):
    kind: Literal["copilot_turn"] = "copilot_turn"
    schedule_id: str | None = None
    user_id: str
    # ``None`` means "create a fresh chat at fire-time" — the executor calls
    # ``create_chat_session`` and routes the turn into the newly-minted
    # session. A non-null value pins the followup to an existing session
    # owned by the same user and in the persisted persona scope.
    session_id: str | None = None
    message: str
    cron: str | None = None
    run_at: datetime | None = None
    # Independent persisted retry depths for transient failures. Keeping these
    # separate prevents an expert-lookup retry from consuming the later
    # concurrency-cap retry (or vice versa).
    cap_retry_count: int = 0
    expert_lookup_retry_count: int = 0
    plan_lookup_retry_count: int = 0
    limits_retry_count: int = 0
    # How often a one-shot has already waited for a used-up limit to reset.
    usage_wait_count: int = 0
    # How often a one-shot has already waited for its organization's ended
    # plan to be renewed.
    plan_ended_wait_count: int = 0
    # How often a one-shot has already waited for organizations to be on for
    # its owner there again (`background_start_refusal`).
    rollout_wait_count: int = 0
    # Persisted so ``_reschedule_one_shot_after_cap`` can preserve the user's
    # timezone when re-creating a one-shot job after a concurrency-cap miss —
    # otherwise the rescheduled job's trigger defaults to UTC and the timezone
    # surfaced in ``CopilotTurnJobInfo`` / logs / UI no longer matches what
    # the user originally requested. Optional for backward compat with rows
    # persisted before this field was added.
    user_timezone: str | None = None
    # Org/team captured at schedule time so a fresh session minted at
    # fire time lands in the same tenant as the chat that scheduled it.
    # Optional for backward compat with rows persisted before org tagging.
    organization_id: str | None = None
    team_id: str | None = None
    # Expert captured at schedule time so a fresh session minted at fire time
    # is scoped to the same expert as the chat that scheduled the follow-up —
    # its runs then count toward the expert's budget, surface on her thread,
    # and read/write her isolated memory scope. None keeps legacy schedules
    # and Otto follow-ups in the user's account scope. Optional for
    # backward compat with rows persisted before this field was added.
    expert_id: str | None = None
    # Set when this job is one fire time of an ``ExpertRoutine``. The row is
    # what makes a routine more than a followup: it owns the durable thread a
    # THREAD routine reuses (minted here on the first fire) and the flag that
    # decides whether the turn may touch a connected service at all. None keeps
    # ordinary ``schedule_followup`` jobs on their existing path.
    routine_id: str | None = None
    # The routine row's id for this job when it is a one-shot's retry, which
    # gets a schedule_id of its own that the row does not hold.
    routine_schedule_id: str | None = None
    # ``{provider: pin}``: the account the user chose for each provider when
    # the follow-up was made, which every fire runs on (SECRT-2804). A routine
    # keeps its pins on its row instead. Empty on rows persisted before pins.
    credential_pins: CredentialPins = Field(default_factory=dict)
    # Every job is a follow-up but the two a user sets on an out-of-budget
    # chat: "Resume at reset" and "Send at reset" (``copilot/at_reset.py``).
    # Those keep one id per chat, stay out of the agent's schedule tools, and
    # check the budget when they fire. Rows from before this load as followups.
    purpose: Literal["followup", "resume", "send"] = "followup"
    # When the job was first set, kept when it is put back for a retry; a
    # resume stands down if the user carried the chat on after it.
    created_at: datetime | None = None
    # The filter of the turn that set the job, which every fire runs under.
    # None when it had none, and on rows persisted before this field.
    permissions: CopilotPermissions | None = None


def _timezone_from_job(job_obj: "JobObj") -> str:
    if hasattr(job_obj.trigger, "timezone"):
        return str(job_obj.trigger.timezone)
    return "UTC"


def _next_run_time_iso(job_obj: "JobObj") -> str:
    """Render APScheduler's next_run_time. Returns "" for jobs already fired
    (one-shot DateTrigger jobs have ``next_run_time=None`` post-fire)."""
    return job_obj.next_run_time.isoformat() if job_obj.next_run_time else ""


def _job_info_fields(job_obj: "JobObj") -> dict[str, str]:
    """The id/name/next_run_time/timezone block both JobInfo classes need.

    Extracted so the per-kind ``from_db`` factories don't duplicate it.
    """
    return {
        "id": job_obj.id,
        "name": job_obj.name,
        "next_run_time": _next_run_time_iso(job_obj),
        "timezone": _timezone_from_job(job_obj),
    }


# The private job kwarg naming the removal whose workflow's install-time job
# this is (see ``Scheduler.pause_execution_schedule``).
REMOVING_INSTALL = "_removing_install"
# The private job kwarg holding a workflow removal's receipt for its pause
# (see ``WorkflowRemovalReceipt``).
WORKFLOW_REMOVAL = "_workflow_removal"


class WorkflowRemovalReceipt(BaseModel):
    """The receipt a workflow removal leaves on a graph job it paused, so
    only that removal's undo restarts the job, or its delete removes it.

    It is pickled with the job, so the job's kwargs never hold this model:
    ``read`` and ``stored`` are the only reader and writer of the stored
    shape, a plain tuple ``(removal_id, paused_by_expert_archive,
    removal_workflow)``. A tuple keeps the job readable by every Scheduler
    that may run during a rollout or a rollback: one that indexes the tuple,
    and one that predates receipts and has no class to unpickle. ``read``
    also accepts the older two-entry tuple, which names no installation.
    """

    model_config = ConfigDict(frozen=True)

    removal_id: str
    # Whether the job carried the re-hire mark when the removal paused it,
    # so its undo gives the mark back.
    paused_by_expert_archive: bool
    # The installation being removed; None on a two-entry receipt.
    removal_workflow: str | None = None

    @classmethod
    def read(cls, kwargs: Mapping[str, Any]) -> WorkflowRemovalReceipt | None:
        """The receipt in a job's *kwargs*, or None when it carries none."""
        stored = kwargs.get(WORKFLOW_REMOVAL)
        if not stored:
            return None
        if isinstance(stored, (tuple, list)) and len(stored) in (2, 3):
            removal_id, paused_by_expert_archive, *rest = stored
            return cls(
                removal_id=removal_id,
                paused_by_expert_archive=paused_by_expert_archive,
                removal_workflow=rest[0] if rest else None,
            )
        raise ValueError(f"Unreadable workflow removal receipt: {stored!r}")

    def stored(self) -> tuple[str, bool, str | None]:
        """The value to keep under ``WORKFLOW_REMOVAL`` in the job's kwargs."""
        return (self.removal_id, self.paused_by_expert_archive, self.removal_workflow)


# State a pause, a resume or a skipped run changes, not the configuration.
_FINGERPRINT_STATE = {"paused_by_expert_archive", "runs_skipped"}


def schedule_fingerprint(job_args: GraphExecutionJobArgs, info: dict[str, str]) -> str:
    """Digest of a stored graph schedule's configuration.

    Covers its id, name, timezone and every argument but its state, including
    the generation a new job gets, so an edit or a replacement job under a
    reused id changes it. The scheduler computes it from its own copy each
    time, so the browser never has to echo the configuration losslessly.
    """
    config = job_args.model_dump(mode="json", exclude=_FINGERPRINT_STATE)
    config.update(id=info["id"], name=info["name"], timezone=info["timezone"])
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


class GraphExecutionJobInfo(GraphExecutionJobArgs):
    id: str
    name: str
    next_run_time: str
    timezone: str = Field(default="UTC", description="Timezone used for scheduling")
    # Why the schedule skips its runs, and since when, while its page should
    # say so: always read from ``runs_skipped``, which no client sees.
    skipped_runs: SkippedRunsView | None = None
    # Opaque digest of an expert schedule's stored configuration. The Team
    # page sends it back to resume exactly the schedule it showed; see
    # ``schedule_fingerprint``.
    fingerprint: str | None = None
    # True for the install-time job of a workflow a removal stopped. Only a
    # resume through the installation that still records it as its schedule
    # restarts it; once that removal commits, nothing does.
    removal_pending: bool = False

    @model_validator(mode="after")
    def _show_skipped_runs(self) -> "GraphExecutionJobInfo":
        self.skipped_runs = skipped_runs_view(self.runs_skipped)
        return self

    @staticmethod
    def from_db(
        job_args: GraphExecutionJobArgs, job_obj: "JobObj"
    ) -> "GraphExecutionJobInfo":
        fields = _job_info_fields(job_obj)
        private = getattr(job_obj, "kwargs", None)
        return GraphExecutionJobInfo(
            **fields,
            **job_args.model_dump(),
            fingerprint=(
                schedule_fingerprint(job_args, fields) if job_args.expert_id else None
            ),
            removal_pending=isinstance(private, dict)
            and bool(private.get(REMOVING_INSTALL)),
        )


class CopilotTurnJobInfo(CopilotTurnJobArgs):
    id: str
    name: str
    next_run_time: str
    timezone: str = Field(default="UTC", description="Timezone used for scheduling")

    @staticmethod
    def from_db(
        job_args: CopilotTurnJobArgs, job_obj: "JobObj"
    ) -> "CopilotTurnJobInfo":
        return CopilotTurnJobInfo(**_job_info_fields(job_obj), **job_args.model_dump())


# Polymorphic schedule info — the kind discriminator picks the right shape
# during deserialization on the client side.
ScheduleInfo = Annotated[
    Union[GraphExecutionJobInfo, CopilotTurnJobInfo],
    Field(discriminator="kind"),
]
