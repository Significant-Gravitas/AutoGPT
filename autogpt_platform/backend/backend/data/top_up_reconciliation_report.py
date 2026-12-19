"""What one run of `reconcile_paid_top_ups` found and did, the one alert it
posts about it, and the top-ups it names for a person, each once."""

import logging
from collections.abc import Sequence
from datetime import timedelta

from prisma.models import CreditTransaction
from pydantic import BaseModel

from backend.data.top_up_candidates import WINDOW_DAYS
from backend.data.top_up_payment import attempt_of, send_top_up_alert
from backend.data.top_up_reconciliation_run import remember_named

logger = logging.getLogger(__name__)

# Discord takes 2,000 characters a message. The alert's lines about single
# top-ups share this much of it, those for a person first; the ones that don't
# fit are counted in the alert and written to the log.
_ITEM_LINES_BUDGET = 1_500


class ActivatedTopUp(BaseModel):
    transaction_key: str
    payment_intent_id: str
    amount: int


class TopUpNeedingAttention(BaseModel):
    transaction_key: str
    payment_intent_ids: list[str]
    reason: str


class TopUpReconciliationSummary(BaseModel):
    """What one run of the job found and did."""

    candidates: int = 0
    activated: list[ActivatedTopUp] = []
    unpaid: int = 0
    left_to_webhooks: int = 0
    needs_attention: list[TopUpNeedingAttention] = []
    # Top-ups an earlier run named for a person, left to them.
    left_for_a_person: int = 0
    errors: int = 0
    not_reached: int = 0
    # Top-ups of a customer a whole run could not finish: a person's.
    unchecked: list[str] = []
    # Whether the next run starts where this one stopped (see `not_reached`).
    resume_saved: bool = True


async def name_for_a_person(
    transactions: list[CreditTransaction],
    named: set[str],
    reason: str,
    summary: TopUpReconciliationSummary,
    payment_ids: Sequence[str] = (),
) -> None:
    """Name *transactions*, top-ups of one user the job can't settle on its
    own, for a person, with *reason*, in this run's alert: once, as later runs
    leave them to that person (`named_before`). *named* gains their
    attempts."""
    summary.needs_attention.extend(
        TopUpNeedingAttention(
            transaction_key=t.transactionKey,
            payment_intent_ids=list(payment_ids),
            reason=reason,
        )
        for t in transactions
    )
    named.update(attempt for t in transactions if (attempt := attempt_of(t)))
    await remember_named(transactions[0].userId, named, timedelta(days=WINDOW_DAYS))


async def alert_run(summary: TopUpReconciliationSummary) -> None:
    """One message a run: what needs a person, what was activated, and how
    many customers wait for the next run, which is no one's to do."""
    needs_a_person = bool(
        summary.needs_attention or summary.errors or summary.unchecked
    )
    if not (summary.activated or needs_a_person or summary.not_reached):
        return
    named = [_named_line(n) for n in summary.needs_attention]
    unchecked = [
        f"- `{key}`: not checked; its customer took a whole run. Settle it by"
        " hand if this repeats"
        for key in summary.unchecked
    ]
    activated = [
        f"- `{a.transaction_key}` paid by `{a.payment_intent_id}`: activated"
        for a in summary.activated
    ]
    lines = _within_budget(named + unchecked + activated)
    if summary.errors:
        lines.append(
            f"- {summary.errors} user(s) could not be reconciled; see the logs"
            " for reconcile_paid_top_ups"
        )
    if summary.not_reached:
        lines.append(
            f"- {summary.not_reached} customer(s) not reached this run; "
            + (
                "the next run starts with them"
                if summary.resume_saved
                else "where it stopped could not be saved, so the next run may"
                " start from the top"
            )
        )
    await send_top_up_alert(
        f"💳 **Paid top-ups reconciled: {len(summary.activated)} activated"
        + (", some need a person**\n" if needs_a_person else "**\n")
        + "\n".join(lines),
        logging.ERROR if needs_a_person else logging.WARNING,
    )


def _named_line(needing: TopUpNeedingAttention) -> str:
    payments = ", ".join(f"`{p}`" for p in needing.payment_intent_ids)
    return (
        f"- `{needing.transaction_key}`: {needing.reason}"
        + (f" ({payments})" if payments else "")
        + ". Named this once: settle it by hand"
    )


def _within_budget(lines: list[str]) -> list[str]:
    """As many of *lines* as fit in `_ITEM_LINES_BUDGET`, then how many more
    there are, which are logged."""
    kept: list[str] = []
    used = 0
    for line in lines:
        used += len(line) + 1
        if used > _ITEM_LINES_BUDGET:
            break
        kept.append(line)
    rest = lines[len(kept) :]
    if rest:
        logger.info(
            "reconcile_paid_top_ups: the alert's other lines:\n" + "\n".join(rest)
        )
        kept.append(f"- and {len(rest)} more; see the logs for reconcile_paid_top_ups")
    return kept
