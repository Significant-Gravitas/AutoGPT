"""What the store needs to know about rules on every write: which rule's run is
writing, and how many rules on a collection are listening."""

from typing import Any

from prisma.models import (
    AgentGraphExecution,
    ChatMessage,
    CollectionRule,
    CollectionRuleFire,
)

from backend.data.db import execute_raw_with_schema

from .rule_model import NO_CAUSE, RuleCause

# ExecutionTrigger.COLLECTION, written here so the store needn't import the executor.
RULE_TRIGGER = "collection"
# ExecutionTrigger.SUBGRAPH: a sub-workflow's run, its parent run in triggerRef.
SUBGRAPH_TRIGGER = "subgraph"
# On an Otto turn's user message, the run that turn runs inside: an AutoPilot step
# sets it, so the step's collection writes are its run's, as a block's are.
TURN_RUN_KEY = "graph_run_id"
# On a turn another chat sent (a sub-session, a delegated task, a message), the
# sending chat, as expert_delegation.sent_from_metadata writes it.
SENT_FROM_KEY = "from_session_id"


async def cause_of_write(
    tx: Any, user_id: str, run: str | None, session: str | None
) -> RuleCause:
    """What made a write: *run*, if it is the user's, and the rule that started
    it, and *session*, the chat writing, which comes from the server's own session.
    A chat's write with no run is the run its latest turn runs inside, if any."""
    if not run and session:
        run = await _run_of_turn(tx, user_id, session)
    cause = await cause_of_run(tx, user_id, run)
    return cause.model_copy(update={"session_id": session}) if session else cause


async def cause_of_run(tx: Any, user_id: str, run: str | None) -> RuleCause:
    """*run*, if it is the user's, and the rule that started it, read from the
    run's own trigger, which is stored before the run starts and outlives a resume."""
    if not run:
        return NO_CAUSE
    execution = await _top_run(tx, user_id, run)
    if execution is None:
        return NO_CAUSE
    if execution.triggerSource != RULE_TRIGGER or not execution.triggerRef:
        return RuleCause(run_id=execution.id)
    fire = await CollectionRuleFire.prisma(tx).find_first(
        where={"id": execution.triggerRef, "userId": user_id}
    )
    if fire is None:
        return RuleCause(run_id=execution.id)
    return RuleCause(rule_id=fire.ruleId, depth=fire.depth, run_id=execution.id)


async def _top_run(tx: Any, user_id: str, run: str) -> AgentGraphExecution | None:
    # A sub-workflow resumed after a review is handed its own run as the root,
    # so its parent runs are followed up to the one that started the chain.
    execution = await AgentGraphExecution.prisma(tx).find_first(
        where={"id": run, "userId": user_id}
    )
    while (
        execution is not None
        and execution.triggerSource == SUBGRAPH_TRIGGER
        and execution.triggerRef
    ):
        parent = await AgentGraphExecution.prisma(tx).find_first(
            where={"id": execution.triggerRef, "userId": user_id}
        )
        if parent is None:
            break
        execution = parent
    return execution


async def _run_of_turn(tx: Any, user_id: str, session: str) -> str | None:
    # The turn's message is stored before its tools run, so it is the latest; a
    # turn another chat sent runs inside the run that chat's turn runs in.
    seen: set[str] = set()
    while session not in seen:
        seen.add(session)
        message = await ChatMessage.prisma(tx).find_first(
            where={
                "sessionId": session,
                "role": "user",
                "Session": {"is": {"userId": user_id}},
            },
            order={"sequence": "desc"},
        )
        metadata = message.metadata if message else None
        if not isinstance(metadata, dict):
            return None
        run, sender = metadata.get(TURN_RUN_KEY), metadata.get(SENT_FROM_KEY)
        if isinstance(run, str):
            return run
        if not isinstance(sender, str):
            return None
        session = sender
    return None


async def pause(tx: Any, rule: CollectionRule, reason: str) -> None:
    await CollectionRule.prisma(tx).update(
        where={"id": rule.id}, data={"pausedReason": reason}
    )
    await refresh_active(tx, rule.collectionId)


async def refresh_active(tx: Any, collection_id: str) -> None:
    # Locked first: a recount that waited on the lock would count rules as of
    # before the wait, missing a rule another transaction just switched on.
    await execute_raw_with_schema(
        'SELECT 1 FROM {schema_prefix}"Collection" WHERE "id" = $1 FOR UPDATE',
        collection_id,
        client=tx,
    )
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"Collection" SET "activeRules" = (SELECT count(*) '
        'FROM {schema_prefix}"CollectionRule" WHERE "collectionId" = $1 '
        'AND "enabled" AND "pausedReason" IS NULL '
        # A date rule waits for its morning pass, not for a row to change.
        'AND "event" <> \'date_reached\') WHERE "id" = $1',
        collection_id,
        client=tx,
    )
