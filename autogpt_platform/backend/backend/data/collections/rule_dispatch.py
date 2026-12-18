"""The store side of the rule dispatcher.

Changes flagged for rules are claimed oldest first, owner by owner in turn, and
each is matched to its collection's rules once: a ``CollectionRuleFire`` per
(change, rule) is the
record that it fired, so a restart or a second pass starts nothing twice. A rule
over its caps pauses itself, and the changes it skips are not replayed. A rule
whose owner no longer has Collections starts nothing, and its changes are not
replayed either.
"""

import asyncio
import logging
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from prisma.models import (
    CollectionRow,
    CollectionRowChange,
    CollectionRule,
    CollectionRuleFire,
    ExpertWorkflow,
    LibraryAgent,
)

from backend.data.db import query_raw_with_schema, transaction
from backend.util.feature_flag import Flag, evaluate_feature_flag

from . import files, history, links, rules
from .fields import FieldSet, stored_fields
from .model import IMPORTED, Condition, FieldType, RowQuery, RuleRan, rule_writer
from .query import Params, where_clause
from .rule_model import (
    DATE_RULE_HOUR,
    GIVE_UP_AFTER,
    MAX_FAILED_STARTS,
    USER_HOURLY_RULE_RUNS,
    RuleCause,
    RuleStart,
)
from .rule_store import GONE_WORKFLOW

logger = logging.getLogger(__name__)

CLAIM_BATCH = 200
# All owners' flags are read at once, inside the claim's transaction.
FLAG_READ_TIMEOUT_SECONDS = 5.0
_COUNTED = ["claimed", "started"]
UNREADABLE_ROW = "Couldn't read the row's values for the workflow"
UNINSTALLED = "Its workflow was removed from the expert that runs it"


async def claim_rule_starts(
    limit: int = CLAIM_BATCH, now: datetime | None = None
) -> list[RuleStart]:
    """The runs the oldest flagged changes of each owner start, each claimed once."""
    now = now or datetime.now(UTC)
    async with transaction() as tx:
        # Each owner's oldest first, then each owner's next: one owner's backlog
        # never holds another's changes back. "ruleCheck" outside too: FOR UPDATE
        # re-tests a row another dispatcher just claimed against this WHERE only.
        found = await query_raw_with_schema(
            'SELECT "id" FROM {schema_prefix}"CollectionRowChange" '
            'WHERE "ruleCheck" AND "id" IN ('
            'SELECT "id" FROM (SELECT "id", "at", row_number() OVER ('
            'PARTITION BY "userId" ORDER BY "at", "id") AS turn '
            'FROM {schema_prefix}"CollectionRowChange" WHERE "ruleCheck") flagged '
            'ORDER BY turn, "at", "id" LIMIT $1) FOR UPDATE SKIP LOCKED',
            limit,
            client=tx,
        )
        ids = [r["id"] for r in found]
        if not ids:
            return []
        await CollectionRowChange.prisma(tx).update_many(
            where={"id": {"in": ids}}, data={"ruleCheck": False}
        )
        changes = await CollectionRowChange.prisma(tx).find_many(
            where={"id": {"in": ids}}, order=[{"at": "asc"}, {"id": "asc"}]
        )
        # Owners locked in order: a second dispatcher (a pod beside its replacement)
        # counts their fires only after this commits. execute_raw: the lock is void.
        for owner in sorted({c.userId for c in changes}):
            await tx.execute_raw(
                "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
                f"collection-rules:{owner}",
            )
        allowed = await collections_on(c.userId for c in changes)
        listening = await CollectionRule.prisma(tx).find_many(
            where={
                "collectionId": {"in": list({c.collectionId for c in changes})},
                "enabled": True,
                "pausedReason": None,
            },
            include={"Collection": True},
            order={"createdAt": "asc"},
        )
        by_collection: dict[str, list[CollectionRule]] = defaultdict(list)
        for rule in listening:
            by_collection[rule.collectionId].append(rule)
        paused: set[str] = set()
        claimed: list[tuple[RuleStart, CollectionRow, CollectionRule]] = []
        unanswered: list[CollectionRowChange] = []
        for change in changes:
            if allowed[change.userId] is None:
                unanswered.append(change)
            if not allowed[change.userId]:
                continue
            for rule in by_collection[change.collectionId]:
                if rule.id in paused or not matches(rule, change):
                    continue
                assert change.rowId is not None
                found = await _claim(
                    tx, rule, change.rowId, change.id, change.depth + 1, now, paused
                )
                if found is not None:
                    claimed.append((*found, rule))
        await _keep_back(tx, unanswered, now)
    # Read once committed: a link's other row is read outside the transaction.
    return await with_inputs(claimed)


async def _keep_back(
    tx: Any, unanswered: list[CollectionRowChange], now: datetime
) -> None:
    """A flag read with no answer is no "off": its changes wait for a later
    pass, but no longer than a lost start is retried."""
    cutoff = now - GIVE_UP_AFTER
    waiting = [c.id for c in unanswered if c.at >= cutoff]
    if waiting:
        await CollectionRowChange.prisma(tx).update_many(
            where={"id": {"in": waiting}}, data={"ruleCheck": True}
        )
    dropped = Counter(c.userId for c in unanswered if c.at < cutoff)
    for owner, count in sorted(dropped.items()):
        logger.error(
            "Rule changes waited past their window for a Collections flag answer",
            extra={
                "user_id": owner,
                "dropped_changes": count,
                "window_hours": GIVE_UP_AFTER.total_seconds() / 3600,
            },
        )


async def collections_on(owners: Iterable[str]) -> dict[str, bool | None]:
    """Whether each owner has Collections, None where the flag gave no answer; a
    rule starts nothing while its owner doesn't. One lookup an owner a pass."""
    named = sorted(set(owners))
    return dict(zip(named, await asyncio.gather(*map(_collections_flag, named))))


async def _collections_flag(owner: str) -> bool | None:
    try:
        async with asyncio.timeout(FLAG_READ_TIMEOUT_SECONDS):
            on, answered = await evaluate_feature_flag(Flag.COLLECTIONS, owner)
    except TimeoutError:
        logger.warning(f"Collections flag read for {owner} timed out")
        return None
    return on if answered else None


async def with_inputs(
    claimed: list[tuple[RuleStart, CollectionRow, CollectionRule]],
) -> list[RuleStart]:
    """Each claimed start with its row's values: a row that can't be read fails
    its own start, with the reason, and the others still start."""
    starts: list[RuleStart] = []
    for start, row, rule in claimed:
        try:
            inputs = await _inputs(rule, row)
        except Exception as e:
            logger.warning(f"Rule {rule.id} couldn't read its inputs: {e!r}")
            await rule_start_failed(start.fire_id, UNREADABLE_ROW)
            continue
        starts.append(start.model_copy(update={"inputs": inputs}))
    return starts


async def claim_date_rule_starts(now: datetime | None = None) -> list[RuleStart]:
    """The runs date rules start in their owners' mornings: one per row holding
    the rule's date, and never twice for the same row and date."""
    now = now or datetime.now(UTC)
    due = await CollectionRule.prisma().find_many(
        where={"event": "date_reached", "enabled": True, "pausedReason": None},
        include={"User": True},
        order={"createdAt": "asc"},
    )
    claimed: list[tuple[RuleStart, CollectionRow, CollectionRule]] = []
    for listed in due:
        today = _morning(listed, now)
        if today is None:
            continue
        # Each rule commits its own claims: one that fails rolls back alone, unchecked
        # so the next pass retries it, and the claims before it must still start.
        try:
            claimed += await _claim_dated(listed.id, today, now)
        except Exception:
            logger.exception(f"Date rule {listed.id} couldn't claim its runs")
    return [
        start.model_copy(update={"inputs": await _inputs(rule, row)})
        for start, row, rule in claimed
    ]


async def rule_started(fire_id: str, run_id: str) -> None:
    """Record the run on the fire and on the row's history; only the call that
    moves the fire from claimed records it, so a retried call records nothing."""
    async with transaction() as tx:
        moved = await CollectionRuleFire.prisma(tx).update_many(
            where={"id": fire_id, "status": "claimed"},
            data={"status": "started", "runId": run_id},
        )
        fire = await CollectionRuleFire.prisma(tx).find_unique(where={"id": fire_id})
        if moved and fire is not None:
            await record_start(tx, fire, run_id)


async def record_start(tx: Any, fire: CollectionRuleFire, run_id: str) -> None:
    """The started run on the row's history, and the rule's failed starts reset."""
    rule = await CollectionRule.prisma(tx).update(
        where={"id": fire.ruleId},
        data={"failedStarts": 0},
        include={"Collection": True},
    )
    row = await CollectionRow.prisma(tx).find_first(
        where={"id": fire.rowId, "userId": fire.userId}
    )
    if rule is None or rule.Collection is None or row is None:
        return
    workflow = await _workflow_name(tx, rule)
    await history.rule_ran(
        tx,
        row,
        rule.Collection,
        rule_writer(rule.id),
        RuleCause(rule_id=rule.id, depth=fire.depth),
        RuleRan(
            rule=rule.name,
            workflow=workflow,
            library_agent_id=rule.libraryAgentId,
            run_id=run_id,
        ),
    )


async def rule_start_failed(fire_id: str, reason: str, *, counted: bool = True) -> None:
    """Record why the run didn't start; the fifth *counted* failure in a row
    pauses the rule."""
    async with transaction() as tx:
        # Only from claimed: a call retried after its first try committed counts once.
        failed = await CollectionRuleFire.prisma(tx).update_many(
            where={"id": fire_id, "status": "claimed"},
            data={"status": "failed", "error": reason[:500]},
        )
        fire = await CollectionRuleFire.prisma(tx).find_unique(where={"id": fire_id})
        if failed and fire is not None and counted:
            await _count_failure(tx, fire.ruleId, reason)


def matches(rule: CollectionRule, change: CollectionRowChange) -> bool:
    """Whether *change* is the event *rule* waits for; a rule never fires on a
    change its own run made, nor on an import's. A change too deep to fire is
    never flagged."""
    if change.rowId is None or change.causeRuleId == rule.id:
        return False
    if change.writer == IMPORTED:
        return False
    if rule.event == "row_added":
        return change.kind == "created"
    if change.kind not in ("changed", "accepted") or rule.Collection is None:
        return False
    fields = FieldSet(stored_fields(rule.Collection.fields))
    field = fields.find(rule.field or "")
    if field is None:
        return False
    # A change queued before its field was renamed names the field as it was.
    changed = next(
        (
            value
            for name, value in _as_dict(change.changes).items()
            if (named := fields.find(name)) is not None and named.name == field.name
        ),
        None,
    )
    if not isinstance(changed, dict):
        return False
    return rule.event == "field_changed" or _now_has(changed, rule.value)


async def _claim_dated(
    rule_id: str, today: date, now: datetime
) -> list[tuple[RuleStart, CollectionRow, CollectionRule]]:
    async with transaction() as tx:
        # Locked, so a second pass waits and then sees this morning checked.
        await query_raw_with_schema(
            'SELECT "id" FROM {schema_prefix}"CollectionRule" WHERE "id" = $1 FOR UPDATE',
            rule_id,
            client=tx,
        )
        rule = await CollectionRule.prisma(tx).find_unique(
            where={"id": rule_id}, include={"Collection": True, "User": True}
        )
        # Re-read under the lock: set_rule may have replaced it with another event.
        if rule is None or rule.event != "date_reached":
            return []
        if rule.pausedReason or not rule.enabled:
            return []
        if _morning(rule, now) != today or rule.Collection is None:
            return []
        await CollectionRule.prisma(tx).update(
            where={"id": rule.id}, data={"datesCheckedAt": now}
        )
        fields = FieldSet(stored_fields(rule.Collection.fields))
        field = fields.find(rule.field or "")
        if field is None or field.type is not FieldType.DATE:
            await rules.pause(tx, rule, f"'{rule.field}' is no longer a date field")
            return []
        target = today - timedelta(days=rule.days or 0)
        claimed: list[tuple[RuleStart, CollectionRow, CollectionRule]] = []
        paused: set[str] = set()
        for row_id in await _rows_dated(tx, rule, fields, field.name, target):
            found = await _claim(
                tx, rule, row_id, f"date:{row_id}:{target}", 1, now, paused
            )
            if rule.id in paused:
                break
            if found is not None:
                claimed.append((*found, rule))
        return claimed


def _morning(rule: CollectionRule, now: datetime) -> date | None:
    """The owner's date, once their morning has come and if the rule wasn't
    already checked on it."""
    zone = _zone(rule.User.timezone if rule.User else "")
    local = now.astimezone(zone)
    if local.hour < DATE_RULE_HOUR:
        return None
    checked = rule.datesCheckedAt
    if checked is not None and checked.astimezone(zone).date() >= local.date():
        return None
    return local.date()


def _zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError):
        return ZoneInfo("UTC")


async def _rows_dated(
    tx: Any, rule: CollectionRule, fields: FieldSet, field: str, day: date
) -> list[str]:
    params = Params(rule.userId, rule.collectionId)
    query = RowQuery(
        conditions=[Condition(field=field, op="is", value=day.isoformat())]
    )
    found = await query_raw_with_schema(
        f'SELECT r."id" FROM {{schema_prefix}}"CollectionRow" r '
        f"WHERE {where_clause(fields, query, params)} "
        f'ORDER BY r."createdAt", r."id" LIMIT {params.add(CLAIM_BATCH)}',
        *params.values,
        client=tx,
    )
    return [r["id"] for r in found]


async def _claim(
    tx: Any,
    rule: CollectionRule,
    row_id: str,
    change_key: str,
    depth: int,
    now: datetime,
    paused: set[str],
) -> tuple[RuleStart, CollectionRow] | None:
    """Claim *rule*'s run for the row once per *change_key*: a change's id, or
    ``date:<row>:<day>`` for a date rule."""
    reason = await _over_cap(tx, rule, now)
    if reason is not None:
        await rules.pause(tx, rule, reason)
        paused.add(rule.id)
        return None
    row = await CollectionRow.prisma(tx).find_first(
        where={"id": row_id, "userId": rule.userId}
    )
    if row is None:
        return None
    claimed = await query_raw_with_schema(
        'INSERT INTO {schema_prefix}"CollectionRuleFire" ("id", "at", "ruleId", '
        '"userId", "changeId", "rowId", "depth", "status") VALUES ($1, '
        "($2::timestamptz AT TIME ZONE 'UTC'), $3, $4, $5, $6, $7, 'claimed') "
        'ON CONFLICT ("changeId", "ruleId") DO NOTHING RETURNING "id"',
        str(uuid.uuid4()),
        now,
        rule.id,
        rule.userId,
        change_key,
        row.id,
        depth,
        client=tx,
    )
    if not claimed:
        return None
    fire_id = claimed[0]["id"]
    agent = await LibraryAgent.prisma(tx).find_first(
        where={"id": rule.libraryAgentId, "userId": rule.userId, "isDeleted": False}
    )
    if agent is None:
        await CollectionRuleFire.prisma(tx).update(
            where={"id": fire_id}, data={"status": "failed", "error": GONE_WORKFLOW}
        )
        await _count_failure(tx, rule.id, GONE_WORKFLOW)
        return None
    if rule.expertId and not await _installed(tx, rule, agent):
        await CollectionRuleFire.prisma(tx).update(
            where={"id": fire_id}, data={"status": "failed", "error": UNINSTALLED}
        )
        await rules.pause(tx, rule, UNINSTALLED)
        paused.add(rule.id)
        return None
    start = RuleStart(
        fire_id=fire_id,
        rule_id=rule.id,
        user_id=rule.userId,
        graph_id=agent.agentGraphId,
        graph_version=agent.agentGraphVersion,
        inputs={},
        credentials=_as_dict(rule.credentials),
        expert_id=rule.expertId,
        organization_id=agent.organizationId,
        team_id=agent.teamId,
    )
    return start, row


async def _over_cap(tx: Any, rule: CollectionRule, now: datetime) -> str | None:
    hour, day = now - timedelta(hours=1), now - timedelta(days=1)
    fires = CollectionRuleFire.prisma(tx)
    counted: dict[str, Any] = {"status": {"in": _COUNTED}}
    this_hour = await fires.count(
        where={**counted, "ruleId": rule.id, "at": {"gte": hour}}
    )
    if this_hour >= rule.hourlyCap:
        return f"Ran {rule.hourlyCap} times in an hour, its limit"
    today = await fires.count(where={**counted, "ruleId": rule.id, "at": {"gte": day}})
    if today >= rule.dailyCap:
        return f"Ran {rule.dailyCap} times in a day, its limit"
    everyone = await fires.count(
        where={**counted, "userId": rule.userId, "at": {"gte": hour}}
    )
    if everyone >= USER_HOURLY_RULE_RUNS:
        return (
            f"Your rules ran {USER_HOURLY_RULE_RUNS} times in an hour, the limit "
            "across all of them"
        )
    return None


async def _installed(tx: Any, rule: CollectionRule, agent: LibraryAgent) -> bool:
    """Whether the expert still has the rule's workflow, by its library entry or
    its graph, as the expert's own runs are checked."""
    found = await ExpertWorkflow.prisma(tx).find_first(
        where={
            "expertId": rule.expertId,
            "Expert": {"is": {"ownerUserId": rule.userId}},
            "OR": [
                {"libraryAgentId": agent.id},
                {"LibraryAgent": {"is": {"agentGraphId": agent.agentGraphId}}},
            ],
        }
    )
    return found is not None


async def _inputs(rule: CollectionRule, row: CollectionRow) -> dict[str, Any]:
    assert rule.Collection is not None
    fields = FieldSet(stored_fields(rule.Collection.fields))
    mapping = {k: str(v) for k, v in _as_dict(rule.inputs).items()}
    # As the rule was checked: a field's whole name wins over a link path.
    paths = [s for s in mapping.values() if "." in s and fields.find(s) is None]
    hops = await links.hop_values(rule.userId, [row], fields, paths)
    data = _as_dict(row.data)
    values: dict[str, Any] = {}
    for name, source in mapping.items():
        if source in paths:
            value = hops.get(row.id, {}).get(source)
            # A hop carries no field type; only a file cell holds file references.
            values[name] = (
                files.first_reference(value) if files.holds_files(value) else value
            )
            continue
        field = fields.find(source)
        value = data.get(field.name) if field else None
        if field is not None and field.type is FieldType.FILE:
            value = files.first_reference(value)
        values[name] = value
    return values


async def _count_failure(tx: Any, rule_id: str, reason: str) -> None:
    rule = await CollectionRule.prisma(tx).update(
        where={"id": rule_id}, data={"failedStarts": {"increment": 1}}
    )
    if rule is not None and rule.failedStarts >= MAX_FAILED_STARTS:
        await rules.pause(
            tx, rule, f"Couldn't start {MAX_FAILED_STARTS} times in a row: {reason}"
        )


async def _workflow_name(tx: Any, rule: CollectionRule) -> str:
    agent = await LibraryAgent.prisma(tx).find_first(
        where={"id": rule.libraryAgentId, "userId": rule.userId},
        include={"AgentGraph": True},
    )
    graph = agent.AgentGraph if agent else None
    return (graph.name if graph else None) or GONE_WORKFLOW


def _now_has(changed: dict[str, Any], value: Any) -> bool:
    new, old = changed.get("new"), changed.get("old")
    if isinstance(new, list):
        was = old if isinstance(old, list) else []
        return any(_same(v, value) for v in new) and not any(
            _same(v, value) for v in was
        )
    return _same(new, value)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().casefold() == b.strip().casefold()
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return False


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}
