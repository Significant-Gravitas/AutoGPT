"""What the store needs to know about rules on every write: which rule's run is
writing, and how many rules on a collection are listening."""

from typing import Any

from prisma.models import AgentGraphExecution, CollectionRule, CollectionRuleFire

from backend.data.db import execute_raw_with_schema

from .rule_model import NO_CAUSE, RuleCause

# ExecutionTrigger.COLLECTION, written here so the store needn't import the executor.
RULE_TRIGGER = "collection"


async def cause_of_write(
    tx: Any, user_id: str, run: str | None, session: str | None
) -> RuleCause:
    """What made a write: *run*, if it is the user's, and the rule that started
    it, and *session*, the chat writing, which comes from the server's own session."""
    cause = await cause_of_run(tx, user_id, run)
    return cause.model_copy(update={"session_id": session}) if session else cause


async def cause_of_run(tx: Any, user_id: str, run: str | None) -> RuleCause:
    """*run*, if it is the user's, and the rule that started it, read from the
    run's own trigger, which is stored before the run starts and outlives a resume."""
    if not run:
        return NO_CAUSE
    execution = await AgentGraphExecution.prisma(tx).find_first(
        where={"id": run, "userId": user_id}
    )
    if execution is None:
        return NO_CAUSE
    if execution.triggerSource != RULE_TRIGGER or not execution.triggerRef:
        return RuleCause(run_id=run)
    fire = await CollectionRuleFire.prisma(tx).find_first(
        where={"id": execution.triggerRef, "userId": user_id}
    )
    if fire is None:
        return RuleCause(run_id=run)
    return RuleCause(rule_id=fire.ruleId, depth=fire.depth, run_id=run)


async def pause(tx: Any, rule: CollectionRule, reason: str) -> None:
    await CollectionRule.prisma(tx).update(
        where={"id": rule.id}, data={"pausedReason": reason}
    )
    await refresh_active(tx, rule.collectionId)


async def refresh_active(tx: Any, collection_id: str) -> None:
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"Collection" SET "activeRules" = (SELECT count(*) '
        'FROM {schema_prefix}"CollectionRule" WHERE "collectionId" = $1 '
        'AND "enabled" AND "pausedReason" IS NULL '
        # A date rule waits for its morning pass, not for a row to change.
        'AND "event" <> \'date_reached\') WHERE "id" = $1',
        collection_id,
        client=tx,
    )
