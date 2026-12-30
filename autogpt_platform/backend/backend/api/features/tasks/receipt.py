"""The trial-end receipt on Home (SECRT-3923).

In the last day of a trial that is set to turn into a paid plan, Home leads
with what the trial added up to: tasks finished, tasks now on a schedule, and
the rows behind both (the newest finished, the repeating ones set up first,
up to ``LISTED`` of each: the card shows a few, "See all" the rest). Every
number is counted from the task records on the
server, never from a list the page happens to hold. The trial, its end and
the plan that starts then come from the billing state the billing page reads
(``get_subscription_trial``); nothing here knows a price. The trial is the
person's own, so only their personal Home shows it, counted from the tasks
of that Home.

Left out on purpose: "decisions you made" (a question answered in the chat
leaves no task record, so a count would miss some) and "apps connected"
(a saved connection carries no time it was made, so none can be counted for
the trial).
"""

import asyncio
import logging
from datetime import datetime, timedelta

from pydantic import BaseModel

from backend.data import expert_task_reads
from backend.data.expert_task_models import ExpertTask
from backend.data.expert_task_scope import TaskScope
from backend.data.subscription_trial import TrialState, get_subscription_trial
from backend.data.subscription_trial_config import trial_is_active

from .models import HomeIdea, ReceiptScheduledTask, TrialReceipt, TrialReceiptPlan
from .views import ViewInputs, task_view

logger = logging.getLogger(__name__)

WINDOW = timedelta(days=1)
"""The receipt shows from this long before the trial ends."""
LISTED = 50
"""How many finished, and how many scheduled, tasks the receipt sends."""
_LOG_ID_CHARS = 12


class ReceiptTrial(BaseModel):
    started_at: datetime
    ends_at: datetime
    duration_days: int
    plan: TrialReceiptPlan


class ReceiptReads(BaseModel):
    trial: ReceiptTrial
    finished: int
    scheduled: int
    started: int
    has_had_task: bool
    finished_tasks: list[ExpertTask]
    """Newest first."""
    scheduled_tasks: list[ExpertTask]
    """The first set up first."""

    @property
    def tasks(self) -> list[ExpertTask]:
        return [*self.finished_tasks, *self.scheduled_tasks]

    @property
    def is_empty(self) -> bool:
        """Nothing finished and nothing repeats: the week to start one."""
        return not self.finished and not self.scheduled


async def read_receipt(
    user_id: str, now: datetime, scope: TaskScope
) -> ReceiptReads | None:
    """The receipt's counts and rows from the tasks in *scope*, or None
    outside the trial's last day. A failed read costs the receipt, never the
    feed."""
    try:
        trial = receipt_trial(await get_subscription_trial(user_id), now)
        if trial is None:
            return None
        return await _read_counts(user_id, trial, scope)
    except Exception:
        logger.warning(
            f"Tasks could not load the trial receipt for {user_id[:_LOG_ID_CHARS]}"
        )
        return None


def receipt_trial(trial: TrialState | None, now: datetime) -> ReceiptTrial | None:
    """The trial Home shows a receipt for at *now*: one that runs with a card
    on file, will charge it when it ends (not cancelled, not paid already),
    and ends within ``WINDOW``."""
    if (
        trial is None
        or trial.ends_at is None
        or trial.cancel_at_period_end
        or trial.converted_at is not None
        or not trial_is_active(
            status=trial.status,
            trial_end=trial.ends_at,
            card_verified=trial.card_verified_at is not None,
            now=now,
        )
        or trial.ends_at - WINDOW > now
    ):
        return None
    offer = trial.offer
    return ReceiptTrial(
        started_at=trial.started_at
        or trial.ends_at - timedelta(days=offer.duration_days),
        ends_at=trial.ends_at,
        duration_days=offer.duration_days,
        plan=TrialReceiptPlan(
            tier=offer.tier,
            billing_cycle=offer.billing_cycle,
            unit_amount=offer.unit_amount,
            currency=offer.currency,
        ),
    )


def compose_receipt(
    reads: ReceiptReads, inputs: ViewInputs, starter: HomeIdea | None
) -> TrialReceipt:
    """The receipt as Home shows it: each repeating task with how often it
    runs, and a starter only for a trial with nothing to show."""
    trial = reads.trial
    return TrialReceipt(
        started_at=trial.started_at,
        ends_at=trial.ends_at,
        duration_days=trial.duration_days,
        plan=trial.plan,
        finished=reads.finished,
        scheduled=reads.scheduled,
        started=reads.started,
        has_had_task=reads.has_had_task,
        finished_tasks=[task_view(task, inputs) for task in reads.finished_tasks],
        scheduled_tasks=[
            _scheduled_view(task, inputs) for task in reads.scheduled_tasks
        ],
        starter=starter if reads.is_empty else None,
    )


async def _read_counts(
    user_id: str, trial: ReceiptTrial, scope: TaskScope
) -> ReceiptReads:
    since = trial.started_at
    finished, scheduled, started, had_task, finished_tasks, scheduled_tasks = (
        await asyncio.gather(
            expert_task_reads.count_finished_tasks(user_id, since, scope=scope),
            expert_task_reads.count_scheduled_tasks(user_id, scope=scope),
            expert_task_reads.count_tasks_started(user_id, since, scope=scope),
            expert_task_reads.has_tasks(user_id, scope=scope),
            expert_task_reads.list_finished_since(
                user_id, since, scope=scope, limit=LISTED
            ),
            expert_task_reads.list_scheduled_tasks(user_id, scope=scope, limit=LISTED),
        )
    )
    return ReceiptReads(
        trial=trial,
        finished=finished,
        scheduled=scheduled,
        started=started,
        has_had_task=had_task,
        finished_tasks=finished_tasks,
        scheduled_tasks=scheduled_tasks,
    )


def _scheduled_view(task: ExpertTask, inputs: ViewInputs) -> ReceiptScheduledTask:
    cadence = inputs.cadences.get(task.id)
    return ReceiptScheduledTask(
        **task_view(task, inputs).model_dump(),
        crons=cadence.crons if cadence else [],
        timezone=cadence.timezone if cadence else None,
    )
