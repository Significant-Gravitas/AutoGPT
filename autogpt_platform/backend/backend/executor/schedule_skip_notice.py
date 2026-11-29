"""The notice a schedule keeps of the runs it skips, and of the alert about
them (#17245), and what a client is shown of it.

The notice is the scheduler's own state, kept in the job's kwargs; the
protocol that writes it is ``schedule_skips``. A client sees only
``SkippedRunsView``, so the notice can change without changing the API.
"""

from datetime import datetime
from typing import Literal, get_args

from pydantic import BaseModel, ValidationError, field_validator

from backend.notifications.alert_causes import ScheduleProblem

# raising: written, its alert not raised yet (or the raise failed).
# told: its alert is raised.
# withdrawing: a cleanup started, and its alert may already be withdrawn.
NoticeState = Literal["raising", "told", "withdrawing"]
_NOTICE_STATES = get_args(NoticeState)


class RunsSkipped(BaseModel):
    """Why a schedule's runs are being skipped, and the alert about it."""

    # A ScheduleProblem; one a newer release names is kept as it was written.
    problem: str
    # Which fields fail and how, so another problem of the same kind is news.
    fingerprint: str
    since: datetime
    # Names this notice's alert, so a cleanup withdraws only its own.
    generation: str
    state: NoticeState
    # The generations it replaced whose alerts aren't withdrawn yet.
    replaced: list[str] = []

    @field_validator("state", mode="before")
    @classmethod
    def _a_state_named_later_is_withdrawing(cls, value: object) -> object:
        """Read as ``withdrawing``, a state a newer release names never stops a
        retell, and its generations still lead every cleanup to its alerts."""
        return value if value in _NOTICE_STATES else "withdrawing"


class SkippedRunsView(BaseModel):
    """What a schedule's page says about the runs it skips."""

    problem: ScheduleProblem
    since: datetime


def skipped_runs_view(notice: RunsSkipped | None) -> SkippedRunsView | None:
    """Shown while runs are being skipped, the notice raising or told. Hidden
    while it withdraws: a run started, or new inputs or keys may have fixed
    it. A problem this build has no copy for is shown as nothing."""
    if notice is None or notice.state == "withdrawing":
        return None
    try:
        return SkippedRunsView.model_validate(
            {"problem": notice.problem, "since": notice.since}
        )
    except ValidationError:
        return None


def alert_key(schedule_id: str, generation: str) -> str:
    return f"schedule_skipped:{schedule_id}:{generation}"
