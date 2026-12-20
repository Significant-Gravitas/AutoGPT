"""Starting again a rule's run whose start was lost.

A rule's run is claimed, then started by the scheduler. A scheduler that dies in
between, or a claim whose answer never reached it, leaves the fire claimed and the
run never started. The rule pass picks such a fire up once it is far older than any
start takes, and claims it again under one key, so it starts once however many
passes find it.
"""

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from prisma.models import (
    AgentGraphExecution,
    CollectionRow,
    CollectionRule,
    CollectionRuleFire,
    LibraryAgent,
)
from prisma.types import CollectionRuleFireWhereInput

from backend.data.db import query_raw_with_schema, transaction

from . import rule_dispatch, rules
from .rule_model import GIVE_UP_AFTER, RuleStart
from .rule_store import GONE_WORKFLOW
from .rules import RULE_TRIGGER

logger = logging.getLogger(__name__)

# A pass claims at most CLAIM_BATCH changes for up to MAX_RULES_PER_COLLECTION rules
# each and starts them one by one: a claim this old is no start still in flight.
LOST_AFTER = timedelta(hours=1)
SWEEP_BATCH = 50
# A fire claimed again; it is never claimed a third time.
RETRY_PREFIX = "retry:"
# A date rule's claim is keyed date:<row>:<day> (rule_dispatch._claim_dated).
DATE_PREFIX = "date:"
LOST_START = "Its start was lost, so it was started again"
OWNER_OFF = "Collections were off for you when it was retried"

_Taken = tuple[RuleStart, CollectionRow, CollectionRule]


async def restart_lost_rule_starts(
    now: datetime | None = None, dated: bool = False
) -> list[RuleStart]:
    """The runs claimed over LOST_AFTER ago that never started, each claimed again
    once to start; for one that did start, only its record is made. *dated* picks
    date rules' runs, which only the date pass sweeps, over change rules'."""
    now = now or datetime.now(UTC)
    kind: CollectionRuleFireWhereInput = (
        {"changeId": {"startswith": DATE_PREFIX}}
        if dated
        else {"NOT": [{"changeId": {"startswith": DATE_PREFIX}}]}
    )
    lost = await CollectionRuleFire.prisma().find_many(
        where={
            "status": "claimed",
            "runId": None,
            "at": {"lt": now - LOST_AFTER, "gte": now - GIVE_UP_AFTER},
            "AND": [{"NOT": [{"changeId": {"startswith": RETRY_PREFIX}}]}, kind],
        },
        order=[{"at": "asc"}, {"id": "asc"}],
        take=SWEEP_BATCH,
    )
    allowed = await rule_dispatch.collections_on(fire.userId for fire in lost)
    taken: list[_Taken] = []
    for fire in lost:
        # Each retake commits on its own: one that fails must not lose the others.
        try:
            found = await _retake(fire.id, now, allowed[fire.userId])
        except Exception:
            logger.exception(f"Couldn't retake rule fire {fire.id}")
            continue
        if found is not None:
            taken.append(found)
    # Read once committed, as the dispatcher reads a link's other row.
    return await rule_dispatch.with_inputs(await rule_dispatch._without_departed(taken))


async def _retake(fire_id: str, now: datetime, owner_on: bool | None) -> _Taken | None:
    async with transaction() as tx:
        fire = await CollectionRuleFire.prisma(tx).find_first(
            where={"id": fire_id, "status": "claimed"}
        )
        if fire is None:
            return None
        run = await _started_run(tx, fire)
        if run is None:
            return await _claim_again(tx, fire, now, owner_on)
        # The run started and only its record was lost: make it with the settle.
        if await _settle(tx, fire, "started", run=run):
            await rule_dispatch.record_start(tx, fire, run)
    return None


async def _started_run(tx: Any, fire: CollectionRuleFire) -> str | None:
    """The run the fire's own start made, when only the record of it was lost."""
    run = await AgentGraphExecution.prisma(tx).find_first(
        where={
            "userId": fire.userId,
            "triggerSource": RULE_TRIGGER,
            "triggerRef": fire.id,
        }
    )
    return run.id if run else None


async def _claim_again(
    tx: Any, fire: CollectionRuleFire, now: datetime, owner_on: bool | None
) -> _Taken | None:
    rule = await CollectionRule.prisma(tx).find_unique(
        where={"id": fire.ruleId}, include={"Collection": True}
    )
    if rule is None or not rule.enabled or rule.pausedReason:
        await _settle(tx, fire, "failed", error="The rule was off when it was retried")
        return None
    if owner_on is None:
        return None  # No answer from the flag: left claimed for the next sweep.
    if not owner_on:
        await _settle(tx, fire, "failed", error=OWNER_OFF)
        return None
    row = await CollectionRow.prisma(tx).find_first(
        where={"id": fire.rowId, "userId": fire.userId}
    )
    if row is None:
        await _settle(
            tx, fire, "failed", error="Its row was deleted before it was retried"
        )
        return None
    agent = await LibraryAgent.prisma(tx).find_first(
        where={"id": rule.libraryAgentId, "userId": rule.userId, "isDeleted": False}
    )
    if agent is None or rule.Collection is None:
        await _settle(tx, fire, "failed", error=GONE_WORKFLOW)
        return None
    if rule.expertId and not await rule_dispatch._installed(tx, rule, agent):
        await _settle(tx, fire, "failed", error=rule_dispatch.UNINSTALLED)
        await rules.pause(tx, rule, rule_dispatch.UNINSTALLED)
        return None
    # The dispatcher's own claim, keyed by the lost one: one sweep wins it.
    claimed = await query_raw_with_schema(
        'INSERT INTO {schema_prefix}"CollectionRuleFire" ("id", "at", "ruleId", '
        '"userId", "changeId", "rowId", "depth", "status") VALUES ($1, '
        "($2::timestamptz AT TIME ZONE 'UTC'), $3, $4, $5, $6, $7, 'claimed') "
        'ON CONFLICT ("changeId", "ruleId") DO NOTHING RETURNING "id"',
        str(uuid.uuid4()),
        now,
        fire.ruleId,
        fire.userId,
        RETRY_PREFIX + fire.changeId,
        fire.rowId,
        fire.depth,
        client=tx,
    )
    if not claimed:
        return None
    await _settle(tx, fire, "failed", error=LOST_START)
    start = RuleStart(
        fire_id=claimed[0]["id"],
        rule_id=rule.id,
        user_id=rule.userId,
        graph_id=agent.agentGraphId,
        graph_version=agent.agentGraphVersion,
        inputs={},
        credentials=rule_dispatch._as_dict(rule.credentials),
        expert_id=rule.expertId,
        organization_id=rule.Collection.organizationId,
        team_id=rule.Collection.teamId,
    )
    return start, row, rule


async def _settle(
    tx: Any,
    fire: CollectionRuleFire,
    status: str,
    *,
    run: str | None = None,
    error: str | None = None,
) -> bool:
    """End a claimed fire; False when another sweep ended it first."""
    ended = await CollectionRuleFire.prisma(tx).update_many(
        where={"id": fire.id, "status": "claimed"},
        data={"status": status, "runId": run, "error": error},
    )
    return ended > 0
