"""What one run of `reconcile_paid_top_ups` found and did, and the one alert
it posts about it."""

import logging

from pydantic import BaseModel

from backend.data.top_up_payment import send_top_up_alert

# Unchecked top-ups named in one alert; the rest are counted.
_UNCHECKED_NAMED = 10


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


async def alert_run(summary: TopUpReconciliationSummary) -> None:
    """One message a run: what was activated, what needs a person, and how
    many customers wait for the next run, which is no one's to do."""
    needs_a_person = bool(
        summary.needs_attention or summary.errors or summary.unchecked
    )
    if not (summary.activated or needs_a_person or summary.not_reached):
        return
    lines = [
        f"- `{a.transaction_key}` paid by `{a.payment_intent_id}`: activated"
        for a in summary.activated
    ] + [
        f"- `{n.transaction_key}`: {n.reason} "
        + ", ".join(f"`{p}`" for p in n.payment_intent_ids)
        for n in summary.needs_attention
    ]
    lines += [
        f"- `{key}`: not checked; its customer took a whole run. Settle it by"
        " hand if this repeats"
        for key in summary.unchecked[:_UNCHECKED_NAMED]
    ]
    if len(summary.unchecked) > _UNCHECKED_NAMED:
        lines.append(f"- and {len(summary.unchecked) - _UNCHECKED_NAMED} more")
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
