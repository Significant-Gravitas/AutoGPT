"""What the store needs to know about rules on every write: which rule's run is
writing, and how many rules on a collection are listening."""

from typing import Any

from prisma.models import (
    AgentGraphExecution,
    ChatMessage,
    ChatSession,
    Collection,
    CollectionRule,
    CollectionRuleFire,
)

from backend.data.db import execute_raw_with_schema

from .fields import FieldSet, stored_fields
from .model import CollectionField
from .rule_model import NO_CAUSE, RuleCause

# ExecutionTrigger.COLLECTION, written here so the store needn't import the executor.
RULE_TRIGGER = "collection"
# ExecutionTrigger.SUBGRAPH: a sub-workflow's run, its parent run in triggerRef.
SUBGRAPH_TRIGGER = "subgraph"
# ExecutionTrigger.COPILOT: a workflow Otto started, its chat in triggerRef.
COPILOT_TRIGGER = "copilot"
# On an Otto turn's user message, the run that turn runs inside: an AutoPilot step
# sets it, so the step's collection writes are its run's, as a block's are.
TURN_RUN_KEY = "graph_run_id"
# On a turn another chat sent (a sub-session, a delegated task, a message), the
# sending chat, as expert_delegation.sent_from_metadata writes it.
SENT_FROM_KEY = "from_session_id"
# A background subtask's own turn, and its finished report on the chat that launched
# it, as background_task.task_metadata stamps them; both go on with the launching turn.
STAGE_KEY, CHILD, FOLLOW_UP = "background_task_stage", "child", "followup"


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
    starter = await _started_by(tx, user_id, execution)
    if starter.triggerSource != RULE_TRIGGER or not starter.triggerRef:
        return RuleCause(run_id=execution.id)
    fire = await CollectionRuleFire.prisma(tx).find_first(
        where={"id": starter.triggerRef, "userId": user_id}
    )
    if fire is None:
        return RuleCause(run_id=execution.id)
    return RuleCause(rule_id=fire.ruleId, depth=fire.depth, run_id=execution.id)


async def pause_on_removed_fields(
    tx: Any, collection: Collection, removed: list[str]
) -> None:
    """Pause each listening rule that watches a removed field or feeds a workflow
    input from one, here or through a link to here; *collection* is as it was
    before the change."""
    fields = FieldSet(stored_fields(collection.fields))
    gone = {f.name for name in removed if (f := fields.find(name)) is not None}
    if not gone:
        return
    listening = await CollectionRule.prisma(tx).find_many(
        where={"userId": collection.userId, "enabled": True, "pausedReason": None},
        include={"Collection": True},
    )
    for rule in listening:
        here = rule.collectionId == collection.id
        read = [_source(fields, name) for name in _named(rule)] if here else []
        hit = next((f.name for f in read if f is not None and f.name in gone), None)
        hit = hit or _through_link(rule, collection.id, fields, gone)
        if hit is not None:
            await pause(tx, rule, removed_reason(hit))


def missing_field(rule: CollectionRule, fields: FieldSet) -> str | None:
    """The first field *rule* watches or feeds an input from that *fields* lacks."""
    return next(
        (n.partition(".")[0] for n in _named(rule) if _source(fields, n) is None),
        None,
    )


async def missing_through_link(
    tx: Any, rule: CollectionRule, fields: FieldSet
) -> str | None:
    """The first `link.field` *rule* reads whose field the linked collection lacks."""
    for name in _named(rule):
        link, _, hop = name.partition(".")
        via = None if fields.find(name) else fields.find(link)
        if via is None or via.target is None:
            continue
        target = await Collection.prisma(tx).find_unique(where={"id": via.target})
        if target and FieldSet(stored_fields(target.fields)).find(hop) is None:
            return name
    return None


def removed_reason(field: str) -> str:
    return f"Its field '{field}' was removed"


def _named(rule: CollectionRule) -> list[str]:
    inputs = rule.inputs if isinstance(rule.inputs, dict) else {}
    return [n for n in [rule.field or "", *map(str, inputs.values())] if n]


def _source(fields: FieldSet, name: str) -> CollectionField | None:
    # A source is a field's whole name, or a link field and a field it reads.
    return fields.find(name) or fields.find(name.partition(".")[0])


def _through_link(
    rule: CollectionRule, target: str, fields: FieldSet, gone: set[str]
) -> str | None:
    # A path through a link to *target* whose field there is going; a whole name wins.
    own = FieldSet(stored_fields(rule.Collection and rule.Collection.fields))
    for name in _named(rule):
        link, _, hop = name.partition(".")
        via = None if own.find(name) else own.find(link)
        found = fields.find(hop) if via and via.target == target else None
        if found is not None and found.name in gone:
            return name
    return None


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


async def _started_by(
    tx: Any, user_id: str, execution: AgentGraphExecution
) -> AgentGraphExecution:
    # A workflow Otto starts names only its chat; the run that chat's turn runs
    # inside is the one whose rule, and depth, it answers to.
    seen = {execution.id}
    while execution.triggerSource == COPILOT_TRIGGER and execution.triggerRef:
        parent = await _run_of_turn(tx, user_id, execution.triggerRef)
        found = await _top_run(tx, user_id, parent) if parent else None
        if found is None or found.id in seen:
            break
        seen.add(found.id)
        execution = found
    return execution


async def _run_of_turn(tx: Any, user_id: str, session: str) -> str | None:
    # The turn's message is stored before its tools run, so it is the latest; a
    # turn another chat sent runs inside the run that chat's turn runs in.
    seen: set[str] = set()
    while session not in seen:
        seen.add(session)
        message = await _turn_message(tx, user_id, session)
        if message is None:
            return None
        metadata = message.metadata if isinstance(message.metadata, dict) else {}
        run, sender = metadata.get(TURN_RUN_KEY), metadata.get(SENT_FROM_KEY)
        if isinstance(run, str):
            return run
        if not isinstance(sender, str):
            # A background subtask's turn names no sender; its chat names its parent.
            child = metadata.get(STAGE_KEY) == CHILD
            sender = _delegated_by(message.Session) if child else None
        if sender is None:
            return None
        session = sender
    return None


async def _turn_message(tx: Any, user_id: str, session: str) -> ChatMessage | None:
    """The chat's latest user message, past any background follow-ups to the turn
    that launched their task."""
    before: dict[str, Any] = {}
    while True:
        message = await ChatMessage.prisma(tx).find_first(
            where={
                "sessionId": session,
                "role": "user",
                "Session": {"is": {"userId": user_id}},
                **before,
            },
            order={"sequence": "desc"},
            include={"Session": True},
        )
        if message is None:
            return None
        metadata = message.metadata
        if not isinstance(metadata, dict) or metadata.get(STAGE_KEY) != FOLLOW_UP:
            return message
        before = {"sequence": {"lt": message.sequence}}


def _delegated_by(chat: ChatSession | None) -> str | None:
    metadata = chat.metadata if chat and isinstance(chat.metadata, dict) else {}
    parent = metadata.get("delegated_by_session_id")
    return parent if isinstance(parent, str) else None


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
