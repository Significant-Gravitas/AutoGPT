"""Weekly, daily and 5-hour credit gates for an expert's runs and chat turns.

Split out of ``scheduling`` so both files stay within the size guideline.
The schedule lifecycle (install, pause, resume) stays in ``scheduling``.
"""

import logging
import uuid
from datetime import datetime, timezone

import prisma.models
from prisma.enums import ResourceVisibility

from backend.api.features.experts.scheduling import (
    WEEKLY_PAUSE_REASON_PREFIX,
    effective_daily_budget,
    effective_five_hour_budget,
    effective_weekly_budget,
    pause_expert_schedules,
)
from backend.copilot import db as chat_db
from backend.data.expert_spend import (
    SpendWindow,
    get_reset_count,
    get_spend,
    get_weekly_spend,
    spend_now,
    window_end,
    window_start,
)
from backend.util.exceptions import ExpertRunPausedError

logger = logging.getLogger(__name__)

# Documented in docs/platform/rate-limits.md: update it with any change here.
_BUDGET_WARN_FRACTION = 0.8
# Namespace for deterministic post ids: one warning / one pause message per
# expert per ISO week, deduplicated by append_expert_run_message.
_POST_NAMESPACE = uuid.UUID("6f9c1f6e-8f4b-4c6e-9be1-a1b2c3d4e5f6")

_WINDOW_LABELS: dict[SpendWindow, str] = {
    "day": "daily",
    "fivehour": "5-hour",
}


async def enforce_expert_run_budget(
    user_id: str, expert_id: str, *, short_windows: bool = True
) -> None:
    """Run-start gate for expert-attributed executions: schedules, triggers,
    and agent runs launched from an expert's chat (``run_agent`` passes the
    session's expert_id). Chat turns and ``run_block`` are not executions.

    Raises ExpertRunPausedError when the expert is archived, paused, has
    hit her weekly credit budget — breaching pauses her and posts an
    in-thread message — or has spent a daily or 5-hour limit, which only
    blocks the run. Approaching the budget posts a once-per-week warning.

    A spent daily or 5-hour limit stops new runs only. A run already started,
    resumed after its review or requeued, passes ``short_windows=False``: the
    weekly budget and a pause still stop it, but those limits don't hold it up.

    The spend read is a snapshot, not an atomic reservation: N runs firing
    in the same instant can each pass the check before any of them meters
    cost. That overshoot is bounded by per-run cost × concurrent firings,
    the next gate check pauses her, and the durable wallet (credit system)
    is charged correctly regardless — this gate is a churn guardrail, not
    the billing ledger, so the simpler check is the deliberate trade-off.
    """
    expert = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            "ownerUserId": user_id,
            "isTemplate": False,
            "visibility": ResourceVisibility.PRIVATE,
        }
    )
    if expert is None:
        raise ExpertRunPausedError("Expert is unavailable.", expert_id)
    if expert.isArchived:
        raise ExpertRunPausedError(
            f"{expert.name} is archived; her schedules do not run.", expert_id
        )
    if expert.schedulesPausedAt is not None:
        raise ExpertRunPausedError(f"{expert.name}'s schedules are paused.", expert_id)
    # The weekly budget first: its breach pauses the schedules until the
    # owner resumes them, which a spent daily or 5-hour limit, lifting on its
    # own, must not hide.
    await _enforce_weekly_budget(user_id, expert)
    if short_windows:
        await _enforce_short_windows(user_id, expert)


async def enforce_expert_chat_budget(user_id: str, expert_id: str) -> None:
    """Turn-start gate for an expert's chat: the same weekly, daily and 5-hour
    limits as ``enforce_expert_run_budget``, without its pause checks.

    A chat turn spends the expert's credits like a run does, but a paused
    schedule must not stop the owner from talking to her, so only the spend
    limits apply here. Breaching the weekly budget still pauses her schedules
    and posts the thread message (so the owner sees one reason in one place),
    and Resume, which forgives the counters, lifts the block for chat too.

    Raises ExpertRunPausedError when a limit is spent. An expert that is gone
    or archived is left to the route's own ownership check. The spend read is
    a snapshot, as in ``enforce_expert_run_budget``: a turn already running
    is not cut off, only the next one is refused.
    """
    expert = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            "ownerUserId": user_id,
            "isTemplate": False,
            "isArchived": False,
            "visibility": ResourceVisibility.PRIVATE,
        }
    )
    if expert is None:
        return
    await _enforce_weekly_budget(user_id, expert)
    await _enforce_short_windows(user_id, expert)


async def _enforce_weekly_budget(user_id: str, expert: prisma.models.Expert) -> None:
    budget = effective_weekly_budget(expert)
    if budget is None:
        return
    now = spend_now()
    spent = await get_weekly_spend(expert.id)
    if spent >= budget:
        await pause_expert_schedules(
            user_id,
            expert.id,
            reason=f"{WEEKLY_PAUSE_REASON_PREFIX} ({spent}/{budget})",
        )
        await _post_budget_message(user_id, expert, spent, budget, breached=True)
        raise ExpertRunPausedError(
            f"{expert.name} hit her weekly credit budget ({spent}/{budget}); "
            "schedules are paused and new chat turns are refused until you "
            "resume or reset the weekly budget. Resetting the weekly budget "
            "does not clear a daily or 5-hour limit.",
            expert.id,
            window_end("week", now),
        )
    if spent >= int(budget * _BUDGET_WARN_FRACTION):
        await _post_budget_message(user_id, expert, spent, budget, breached=False)


async def _enforce_short_windows(user_id: str, expert: prisma.models.Expert) -> None:
    """Block a new run when a daily or 5-hour cap is spent. These caps never
    pause the schedules: the counter restarts on its own when the window
    rolls over, so runs resume then (or at once on the owner's reset), and
    the blocked fires are simply skipped. A run already started isn't
    checked here. One thread message per window, and one more each time the
    owner resets it.

    The spend and the message read one clock, taken before the reads, so a
    read that runs past the end of a window is reported as that window's."""
    caps: list[tuple[SpendWindow, int | None]] = [
        ("fivehour", effective_five_hour_budget(expert)),
        ("day", effective_daily_budget(expert)),
    ]
    now = spend_now()
    for window, cap in caps:
        if cap is None:
            continue
        spent = await get_spend(expert.id, window, now)
        if spent < cap:
            continue
        await _post_window_message(user_id, expert, window, spent, cap, now)
        label = _WINDOW_LABELS[window]
        raise ExpertRunPausedError(
            f"{expert.name} hit her {label} credit limit ({spent}/{cap}); "
            "new chat turns and runs can start again when it resets. "
            "Resetting the weekly budget does not clear this limit.",
            expert.id,
            window_end(window, now),
        )


async def _post_window_message(
    user_id: str,
    expert: prisma.models.Expert,
    window: SpendWindow,
    spent: int,
    cap: int,
    now: datetime,
) -> None:
    """Tell the owner a short limit stopped a run, in the window *now* falls
    in, the one its spend was read from. Deduped via the deterministic
    message id: once per expert per window, and once more each time the
    owner resets it there, so a limit reset and used up again in the same
    window is said again. Never raises."""
    if expert.organizationId is None:
        return
    label = _WINDOW_LABELS[window]
    bucket = window_start(window, now).isoformat()
    resets_so_far = await get_reset_count(expert.id, window, now)
    message_id = str(
        uuid.uuid5(
            _POST_NAMESPACE,
            f"budget-{window}:{expert.id}:{bucket}:{resets_so_far}",
        )
    )
    resets = window_end(window, now).strftime("%H:%M UTC")
    content = (
        f"I've reached my {label} credit limit ({spent} of {cap} credits), "
        f"so new chat turns and runs are skipped until it resets at {resets}. "
        "You can also reset it on my page, which you can open from the Team "
        "page. Resetting the weekly budget does not clear this limit."
    )
    try:
        await chat_db.append_expert_run_message(
            user_id=user_id,
            expert_id=expert.id,
            content=content,
            message_id=message_id,
            organization_id=expert.organizationId,
            team_id=expert.teamId,
        )
    except Exception as e:
        logger.warning(
            f"Failed to post {window} limit message for expert #{expert.id}: "
            f"{type(e).__name__}: {e}"
        )


async def _post_budget_message(
    user_id: str,
    expert: prisma.models.Expert,
    spent: int,
    budget: int,
    breached: bool,
) -> None:
    """Post the warning/pause message into the expert's thread. Deduped to
    once per expert per week per kind via the deterministic message id.
    Never raises — a failed post must not affect the run decision."""
    if expert.organizationId is None:
        return
    year, week, _ = datetime.now(timezone.utc).isocalendar()
    kind = "pause" if breached else "warn"
    message_id = str(
        uuid.uuid5(_POST_NAMESPACE, f"budget-{kind}:{expert.id}:{year}-W{week:02d}")
    )
    if breached:
        content = (
            f"I've hit my weekly credit budget ({spent} of {budget} credits), "
            "so my scheduled runs and triggers are paused, and new chat turns "
            "are refused. Resume me or reset the weekly budget on my page to "
            "chat and run again. Resetting the weekly budget does not clear a "
            "daily or 5-hour limit."
        )
    else:
        content = (
            f"Heads up — I've used {spent} of my {budget} weekly credits. "
            "If I reach the cap, my scheduled runs pause and new chat turns "
            "are refused until you raise the budget, reset it, or resume me "
            "from the Team page."
        )
    try:
        await chat_db.append_expert_run_message(
            user_id=user_id,
            expert_id=expert.id,
            content=content,
            message_id=message_id,
            organization_id=expert.organizationId,
            team_id=expert.teamId,
        )
    except Exception as e:
        logger.warning(
            f"Failed to post budget {kind} message for expert #{expert.id}: "
            f"{type(e).__name__}: {e}"
        )
