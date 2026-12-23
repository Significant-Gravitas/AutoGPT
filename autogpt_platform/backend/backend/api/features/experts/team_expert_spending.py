"""What those who manage a team's experts decide about one's spending.

Its limits and the approval to go past the threshold count the work of every
member together (`scheduling.enforce_expert_run_budget`, `spend_approval`), so
one member's answer can't stand for the rest: these are for whoever manages the
team's experts, and each leaves an audit row.
"""

from backend.api.features.experts import scheduling
from backend.api.features.experts.errors import BudgetResetFailedError
from backend.api.features.experts.spend_approval import (
    approval_threshold,
    approval_window,
)
from backend.api.features.experts.team_expert_writes import changing_team_experts
from backend.data.expert_spend import (
    SpendWindow,
    approve_spend,
    get_spend,
    reset_weekly_spend,
    reset_window_spend,
    spend_approved,
)
from backend.util.settings import Settings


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
        await change.expert(expert_id)
        if not await reset_window_spend(expert_id, window):
            raise BudgetResetFailedError(expert_id)
        if window == "week" and await scheduling.has_open_weekly_budget_pause(
            expert_id
        ):
            await change.clear_pause(expert_id)
        await change.record("TEAM_EXPERT_BUDGET_RESET", expert_id, window=window)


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
        if not await reset_weekly_spend(expert_id):
            raise BudgetResetFailedError(expert_id)
        await change.clear_pause(expert_id)
        await change.record("TEAM_EXPERT_RESUMED", expert_id)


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
        if not await approve_spend(expert_id, window):
            raise BudgetResetFailedError(expert_id)
        await change.record("TEAM_EXPERT_SPENDING_APPROVED", expert_id, window=window)


async def waits_for_approval(expert_id: str) -> bool:
    """Whether its members' paid work is refused until somebody approves more."""
    threshold = approval_threshold()
    if threshold is None or not Settings().config.enable_credit:
        return False
    window = approval_window()
    return await get_spend(expert_id, window) >= threshold and not await spend_approved(
        expert_id, window
    )
