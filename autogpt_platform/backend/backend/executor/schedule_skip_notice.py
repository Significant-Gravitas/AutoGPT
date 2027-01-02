"""The notice a schedule keeps of the runs it skips, and of the alert about
them (#17245), and what a client is shown of it.

The notice is the scheduler's own state, kept in the job's kwargs; the
protocol that writes it is ``schedule_skips``. A client sees only
``SkippedRunsView``, so the notice can change without changing the API.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ValidationError

from backend.notifications.alert_causes import EndedShare, ScheduleProblem

# raising: written, its alert not raised yet (or the raise failed).
# told: its alert is raised.
# released: a run started, so the notice is over. It is kept so that a notice
#   write sent again from before that run finds it changed and is refused.
NoticeState = Literal["raising", "told", "released"]


class RunsSkipped(BaseModel):
    """Why a schedule's runs are being skipped, and the alert about it."""

    # A ScheduleProblem; one a newer release names is kept as it was written.
    problem: str
    # Which fields fail and how, so another problem of the same kind is news.
    fingerprint: str
    since: datetime
    # Names this notice's alert: the alert engine sends only the alert its
    # schedule's notice names.
    generation: str
    state: NoticeState
    # The workflow's version its alert links to. None, as in a notice from before this
    # was kept, is the schedule's own.
    linked_version: int | None = None
    ended_share: EndedShare | None = None


class SkippedRunsView(BaseModel):
    """What a schedule's page says about the runs it skips."""

    problem: ScheduleProblem
    since: datetime
    # Names, where a share with the schedule's team ended or is only to view now.
    ended_share: EndedShare | None = None


def skipped_runs_view(notice: RunsSkipped | None) -> SkippedRunsView | None:
    """Shown while runs are being skipped, not once a run has started. A
    problem this build has no copy for is shown as nothing."""
    if notice is None or notice.state == "released":
        return None
    try:
        return SkippedRunsView.model_validate(
            {
                "problem": notice.problem,
                "since": notice.since,
                "ended_share": notice.ended_share,
            }
        )
    except ValidationError:
        return None
