"""Account erasure for tests: they clean up the accounts they make with it,
and read back what it leaves."""

from backend.data.account_erasure.models import Subject
from backend.data.account_erasure.preflight import load_subject
from backend.data.account_erasure.routine import _erasure_steps
from backend.data.account_erasure.shared_agents import plan_transfer

# The erasure's steps that change only this database's rows. The others reach
# another service (the scheduler, email, Stripe, the buckets, FalkorDB,
# MailerLite, PostHog), keep a ban record or record the request;
# `routine_test` names each of them, so a new step is one or the other.
ROW_STEPS = frozenset({"other_members", "shared_agents", "marketplace", "database"})


async def erase_account_rows(user_id: str) -> Subject:
    """What erasing *user_id* hands over and deletes in the database: the
    erasure's row steps (`ROW_STEPS`), in the order the routine runs them
    (`routine._erasure_steps`)."""
    subject = await load_subject(user_id)
    plan = await plan_transfer(user_id, leaving=subject.sole_org_ids)
    subject.shared_graph_ids = plan.graph_ids
    subject.kept_listing_ids = plan.listing_ids
    for name, step in _erasure_steps():
        if name in ROW_STEPS:
            await step(subject, dry_run=False)
    return subject
