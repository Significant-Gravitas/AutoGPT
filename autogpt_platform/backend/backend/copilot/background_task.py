"""Persisted identity and context for one background subtask and its continuation."""

from datetime import datetime
from typing import Any, Literal
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field, Json
from pydantic.alias_generators import to_camel

from backend.copilot.config import CopilotLlmAuthProvider
from backend.copilot.credential_selection import CredentialPins
from backend.copilot.model import ChatMessage
from backend.copilot.permissions import CopilotPermissions
from backend.copilot.tree import ENVELOPE_KEY, TREE_KEY, TurnEnvelope
from backend.copilot.trial_cost_context import TrialCostContext

BACKGROUND_TASK_KEY = "background_task_id"
# On what a finished subtask leaves in the chat that started it: the follow-up, or a
# note that there is none.
BACKGROUND_NOTICE_KEY = "background_task_notice"
BACKGROUND_STAGE_KEY = "background_task_stage"
BACKGROUND_TIMEOUT_MESSAGE = "Background work reached its deadline."

BackgroundOutcome = Literal["completed", "failed", "cancelled", "timed_out"]
BackgroundStage = Literal["child", "followup"]


class BackgroundChildScope(BaseModel):
    """Where a delegated child lives when that is not the parent's scope: a
    teammate's thread belongs to the teammate, so the record checks the child
    against this while the parent still matches the launching chat."""

    organization_id: str | None = None
    team_id: str | None = None
    expert_id: str | None = None


class BackgroundContext(BaseModel):
    envelope: TurnEnvelope
    child_envelope: TurnEnvelope
    permissions: CopilotPermissions | None = None
    cost_context: TrialCostContext
    organization_id: str | None = None
    team_id: str | None = None
    expert_id: str | None = None
    llm_auth_provider: CopilotLlmAuthProvider
    llm_credential_id: str | None = None
    credential_pins: CredentialPins = Field(default_factory=dict)
    impersonated: bool = False
    # None for a child in the parent's own scope (run_sub_session). Set for a
    # background delegation to a teammate.
    child_scope: BackgroundChildScope | None = None


class BackgroundTask(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    id: str
    user_id: str
    parent_session_id: str
    child_session_id: str
    launch_turn_id: str
    child_turn_id: str
    context: BackgroundContext | Json[BackgroundContext]
    # Only a deadline the launching turn already had; the work has no clock of its own.
    deadline: datetime | None = None
    outcome: BackgroundOutcome | None = None
    # The sequence of the child's answer row, recorded when its turn ends.
    result_sequence: int | None = None
    started_at: datetime | None = None
    followup_started_at: datetime | None = None
    followup_state: Literal["waiting", "queued", "finished", "suppressed"] = "waiting"
    wake_suppressed: bool = False

    @property
    def wake_id(self) -> str:
        return operation_id(self.id, "followup")


class BackgroundChildResult(BaseModel):
    """A background child's recorded state: its outcome once the turn ended,
    and then the answer and tool calls of that turn."""

    outcome: BackgroundOutcome | None = None
    response_text: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    # What the turn's calls gave back, an approval card among them, and the
    # late results of the cards answered within it.
    turn_results: list[ChatMessage] = Field(default_factory=list)
    # The turn's window: from its launch row to the next user row after its
    # answer, if any. The files the sub wrote in it are the result's.
    written_from: datetime | None = None
    written_until: datetime | None = None
    # The chat whose completion follow-up this record wakes.
    parent_session_id: str | None = None


class BackgroundSessionState(BaseModel):
    """What a chat shows about background work without its transcript."""

    outcome: BackgroundOutcome | None = None
    # A parent whose continuation has not run yet; an open chat polls while this holds.
    pending: bool = False


def operation_id(parent: str, operation: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"background-subtask:{parent}:{operation}"))


def task_metadata(
    task: BackgroundTask, stage: BackgroundStage, envelope: TurnEnvelope
) -> dict[str, Any]:
    return {
        BACKGROUND_TASK_KEY: task.id,
        BACKGROUND_STAGE_KEY: stage,
        "turn_id": task.child_turn_id if stage == "child" else task.wake_id,
        ENVELOPE_KEY: envelope.model_dump(mode="json"),
        TREE_KEY: envelope.tree_id,
        "permissions": (
            permissions.model_dump(mode="json")
            if (permissions := task.context.permissions)
            else None
        ),
        "cost_context": task.context.cost_context.model_dump(mode="json"),
        "credential_pins": (
            {}
            if stage == "child" and task.context.child_scope is not None
            else {
                key: pin.model_dump(mode="json")
                for key, pin in task.context.credential_pins.items()
            }
        ),
        "llm_auth_provider": task.context.llm_auth_provider,
        "llm_credential_id": task.context.llm_credential_id,
        "impersonated": task.context.impersonated,
        "tool_name": (
            ("delegate_to_expert" if task.context.child_scope else "run_sub_session")
            if stage == "child"
            else "background_subtask_followup"
        ),
        "tool_call_id": task.id,
    }
