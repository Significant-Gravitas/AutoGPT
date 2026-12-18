"""What one run of `reconcile_paid_top_ups` found and did, and the one alert
it posts about it."""

import logging

from pydantic import BaseModel

from backend.data.top_up_payment import send_top_up_alert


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
    errors: int = 0
    not_reached: int = 0


async def alert_run(summary: TopUpReconciliationSummary) -> None:
    """One message a run: what was activated, and what needs a person."""
    needs_a_person = bool(
        summary.needs_attention or summary.errors or summary.not_reached
    )
    if not (summary.activated or needs_a_person):
        return
    lines = [
        f"- `{a.transaction_key}` paid by `{a.payment_intent_id}`: activated"
        for a in summary.activated
    ] + [
        f"- `{n.transaction_key}`: {n.reason} "
        + ", ".join(f"`{p}`" for p in n.payment_intent_ids)
        for n in summary.needs_attention
    ]
    if summary.errors:
        lines.append(
            f"- {summary.errors} user(s) could not be reconciled; see the logs"
            " for reconcile_paid_top_ups"
        )
    if summary.not_reached:
        lines.append(f"- {summary.not_reached} customer(s) not reached this run")
    await send_top_up_alert(
        f"💳 **Paid top-ups reconciled: {len(summary.activated)} activated"
        + (", some need a person**\n" if needs_a_person else "**\n")
        + "\n".join(lines),
        logging.ERROR if needs_a_person else logging.WARNING,
    )
