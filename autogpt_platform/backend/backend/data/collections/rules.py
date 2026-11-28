"""What the store needs to know about rules on every write: which rule's run is
writing, and how many rules on a collection are listening."""

from typing import Any

from prisma.models import AgentGraphExecution, CollectionRule, CollectionRuleFire

from backend.data.db import execute_raw_with_schema

from .rule_model import NO_CAUSE, RuleCause

# ExecutionTrigger.COLLECTION, written here so the store needn't import the executor.
RULE_TRIGGER = "collection"


async def cause_of_run(tx: Any, user_id: str, run: str | None) -> RuleCause:
    """The rule that started *run*, read from the run's own trigger, which is
    stored before the run starts and outlives a resume."""
    if not run:
        return NO_CAUSE
    execution = await AgentGraphExecution.prisma(tx).find_first(
        where={"id": run, "userId": user_id}
    )
    if (
        execution is None
        or execution.triggerSource != RULE_TRIGGER
        or not execution.triggerRef
    ):
        return NO_CAUSE
    fire = await CollectionRuleFire.prisma(tx).find_first(
        where={"id": execution.triggerRef, "userId": user_id}
    )
    if fire is None:
        return NO_CAUSE
    return RuleCause(rule_id=fire.ruleId, depth=fire.depth)


async def pause(tx: Any, rule: CollectionRule, reason: str) -> None:
    await CollectionRule.prisma(tx).update(
        where={"id": rule.id}, data={"pausedReason": reason}
    )
    await refresh_active(tx, rule.collectionId)


async def refresh_active(tx: Any, collection_id: str) -> None:
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"Collection" SET "activeRules" = (SELECT count(*) '
        'FROM {schema_prefix}"CollectionRule" WHERE "collectionId" = $1 '
        'AND "enabled" AND "pausedReason" IS NULL) WHERE "id" = $1',
        collection_id,
        client=tx,
    )
