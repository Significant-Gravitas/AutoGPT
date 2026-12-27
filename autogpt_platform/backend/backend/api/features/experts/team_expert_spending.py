"""What those who manage a team's experts decide about one's spending.

Its limits and the approval to go past the threshold count the work of every
member together (`scheduling.enforce_expert_run_budget`, `spend_approval`), so
one member's answer can't stand for the rest: these are for whoever manages the
team's experts, and each leaves an audit row.

The counters are in Redis, which no transaction takes back, so each is changed last,
just before the commit. When the record or the pause can't be written, no counter has
changed, and when the counter can't be, neither is written. Two cases leave a changed
counter without its record: `resume` resets several, and one may fail after another
was reset, and the commit after them may fail.
"""

from backend.api.features.experts import scheduling
from backend.api.features.experts.errors import BudgetResetFailedError
from backend.api.features.experts.spend_approval import approval_window
from backend.api.features.experts.team_expert_writes import changing_team_experts
from backend.data.expert_spend import (
    SpendWindow,
    approve_spend,
    reset_weekly_spend,
    reset_window_spend,
)


async def restart_window(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    window: SpendWindow,
) -> None:
    """Count one of the expert's limits from zero again. The weekly one also
    ends a pause the weekly budget caused; one made by hand stays. Billing is
    unaffected.

    Raises:
        BudgetResetFailedError: the counter couldn't be reached; nothing changed.
    """
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        await change.lock_expert(expert_id)
        if window == "week" and await scheduling.has_open_weekly_budget_pause(
            expert_id, change.tx
        ):
            await change.clear_pause(expert_id)
        await change.record("TEAM_EXPERT_BUDGET_RESET", expert_id, window=window)
        if not await reset_window_spend(expert_id, window):
            raise BudgetResetFailedError(expert_id)


async def resume(
    user_id: str, organization_id: str, team_id: str, expert_id: str
) -> None:
    """End the expert's pause and count every limit from zero, or the next run
    would find the weekly budget still spent and pause it again.

    Raises:
        BudgetResetFailedError: a counter couldn't be reached; it stays paused.
    """
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        if (await change.expert(expert_id)).schedulesPausedAt is None:
            return
        await change.clear_pause(expert_id)
        await change.record("TEAM_EXPERT_RESUMED", expert_id)
        if not await reset_weekly_spend(expert_id):
            raise BudgetResetFailedError(expert_id)


async def approve_more(
    user_id: str, organization_id: str, team_id: str, expert_id: str
) -> None:
    """Let the expert spend past the threshold for the rest of the window,
    whichever member it works for. Its limits still hold.

    Raises:
        BudgetResetFailedError: the approval couldn't be kept.
    """
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        await change.expert(expert_id)
        window = approval_window()
        await change.record("TEAM_EXPERT_SPENDING_APPROVED", expert_id, window=window)
        if not await approve_spend(expert_id, window):
            raise BudgetResetFailedError(expert_id)
