"""A collection's rules: set, listed, switched and deleted by their owner."""

from datetime import UTC, datetime, timedelta
from typing import Any

from prisma.models import Collection, CollectionRule, CollectionRuleFire, LibraryAgent

from backend.data.db import query_raw_with_schema, transaction
from backend.util.json import SafeJson

from . import rule_cost, rules
from .fields import FieldSet, coerce, name_key, stored_fields
from .model import (
    CollectionError,
    CollectionField,
    CollectionNotFoundError,
    FieldType,
)
from .rule_model import (
    MAX_RULE_VALUE_CHARS,
    MAX_RULES_PER_COLLECTION,
    CollectionRuleInfo,
    PausedRule,
    PausedRuleNotice,
    RuleSpec,
    RuleUpdate,
    RuleValue,
    RuleWorkflow,
)
from .zones import owner_zone

GONE_WORKFLOW = "A workflow no longer in your library"
# The paused rules Home lists, newest first.
PAUSED_NOTICES_SHOWN = 20


async def list_rules(
    user_id: str, collection: str, *, organization_id: str
) -> list[CollectionRuleInfo]:
    found = await _collection(user_id, collection, organization_id)
    stored = await CollectionRule.prisma().find_many(
        where={"collectionId": found.id, "userId": user_id},
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )
    return await _infos(user_id, stored)


async def set_rule(
    user_id: str,
    collection: str,
    spec: RuleSpec,
    workflow: RuleWorkflow,
    *,
    organization_id: str,
) -> CollectionRuleInfo:
    """Add the rule, or replace the one of the same name; either way it then
    runs as *user_id*."""
    zone = await owner_zone(user_id)
    async with transaction() as tx:
        locked = await _lock(tx, user_id, collection, organization_id)
        fields = FieldSet(stored_fields(locked.fields))
        field = _event_field(spec, fields)
        value = _event_value(spec, field, zone)
        days = _event_days(spec)
        inputs = await _inputs(tx, user_id, spec.inputs, fields, workflow)
        existing = await CollectionRule.prisma(tx).find_first(
            where={"collectionId": locked.id, "name": spec.name.strip()}
        )
        if existing is None:
            await _refuse_one_too_many(tx, locked)
        data: dict[str, Any] = {
            "event": spec.event,
            "field": field.name if field else None,
            "value": SafeJson(value),
            "days": days,
            "libraryAgentId": workflow.library_agent_id,
            "inputs": SafeJson(inputs),
            "credentials": SafeJson(workflow.credentials),
            "enabled": spec.enabled,
            "pausedReason": None,
            "hourlyCap": spec.hourly_cap,
            "dailyCap": spec.daily_cap,
            "monthlyCapCents": spec.monthly_cap_cents,
            "failedStarts": 0,
            "userId": user_id,
            "expertId": workflow.expert_id,
        }
        rule = (
            await CollectionRule.prisma(tx).update(where={"id": existing.id}, data=data)
            if existing
            else await CollectionRule.prisma(tx).create(
                data={
                    **data,
                    "collectionId": locked.id,
                    "name": spec.name.strip(),
                }
            )
        )
        assert rule is not None
        await rules.refresh_active(tx, locked.id)
    return (await _infos(user_id, [rule]))[0]


async def estimate_rule(
    user_id: str,
    collection: str,
    spec: RuleSpec,
    workflow: RuleWorkflow,
    runs_per_day: float | None = None,
    *,
    organization_id: str,
) -> rule_cost.RuleEstimate:
    """What the rule would cost a month, without setting it; *runs_per_day* is
    how often the user said it would run."""
    found = await _collection(user_id, collection, organization_id)
    fields = FieldSet(stored_fields(found.fields))
    field = _event_field(spec, fields)
    value = _event_value(spec, field, await owner_zone(user_id))
    _event_days(spec)
    return await rule_cost.estimate(
        user_id, found, spec, field, value, workflow, runs_per_day
    )


async def update_rule(
    user_id: str,
    collection: str,
    rule_id: str,
    update: RuleUpdate,
    *,
    organization_id: str,
) -> CollectionRuleInfo:
    """Switch a rule on or off, lower its run caps or change its monthly limit;
    switching it on unpauses it unless a field it names was removed."""
    async with transaction() as tx:
        locked = await _lock(tx, user_id, collection, organization_id)
        rule = await _rule(tx, user_id, locked.id, rule_id)
        data: dict[str, Any] = {}
        if update.enabled is not None:
            data["enabled"] = update.enabled
            if update.enabled:
                # Back on only once every field it names is back, here or through a link.
                fields = FieldSet(stored_fields(locked.fields))
                gone = rules.missing_field(rule, fields)
                gone = gone or await rules.missing_through_link(tx, rule, fields)
                reason = rules.removed_reason(gone) if gone else None
                data |= {"pausedReason": reason, "failedStarts": 0}
        if update.hourly_cap is not None:
            data["hourlyCap"] = update.hourly_cap
        if update.daily_cap is not None:
            data["dailyCap"] = update.daily_cap
        if "monthly_cap_cents" in update.model_fields_set:
            data["monthlyCapCents"] = update.monthly_cap_cents
        saved = await CollectionRule.prisma(tx).update(where={"id": rule.id}, data=data)
        assert saved is not None
        await rules.refresh_active(tx, locked.id)
    return (await _infos(user_id, [saved]))[0]


async def delete_rule(
    user_id: str,
    collection: str,
    *,
    rule_id: str | None = None,
    name: str | None = None,
    organization_id: str,
) -> bool:
    """Delete the rule with this id, or this name: one of the two, so a rule
    named like another's id is never taken along."""
    if (rule_id is None) == (name is None):
        raise CollectionError("Name the rule by its id or by its name")
    selector = (
        {"id": rule_id} if rule_id is not None else {"name": (name or "").strip()}
    )
    async with transaction() as tx:
        locked = await _lock(tx, user_id, collection, organization_id)
        deleted = await CollectionRule.prisma(tx).delete_many(
            where={"collectionId": locked.id, "userId": user_id, **selector}
        )
        await rules.refresh_active(tx, locked.id)
    return deleted > 0


async def paused_rules(user_id: str, collection_id: str) -> list[PausedRule]:
    paused = await CollectionRule.prisma().find_many(
        where={
            "collectionId": collection_id,
            "userId": user_id,
            "enabled": True,
            "pausedReason": {"not": None},
        },
        order={"name": "asc"},
    )
    return [PausedRule(name=r.name, reason=r.pausedReason or "") for r in paused]


async def paused_rule_notices(user_id: str) -> list[PausedRuleNotice]:
    """The user's rules that stopped themselves, newest first, for Home."""
    paused = await CollectionRule.prisma().find_many(
        where={"userId": user_id, "enabled": True, "pausedReason": {"not": None}},
        include={"Collection": True},
        order={"updatedAt": "desc"},
        take=PAUSED_NOTICES_SHOWN,
    )
    return [
        PausedRuleNotice(
            rule_id=r.id,
            rule_name=r.name,
            collection_id=r.collectionId,
            collection_name=r.Collection.name if r.Collection else "",
            reason=r.pausedReason or "",
            paused_at=r.updatedAt,
        )
        for r in paused
    ]


def _event_field(spec: RuleSpec, fields: FieldSet) -> CollectionField | None:
    if spec.event == "row_added":
        if spec.field is not None:
            raise CollectionError("A rule on rows added names no field")
        return None
    if not spec.field:
        raise CollectionError(f"A rule on {_EVENT_WORDS[spec.event]} names its field")
    field = fields.require(spec.field)
    if spec.event == "date_reached" and field.type is not FieldType.DATE:
        raise CollectionError(f"'{field.name}' isn't a date field")
    return field


def _event_days(spec: RuleSpec) -> int | None:
    if spec.event != "date_reached":
        if spec.days is not None:
            raise CollectionError("Only a rule on a date says how many days")
        return None
    if spec.days is None:
        raise CollectionError(
            "Say how many days before (negative) or after the date it runs, 0 for on it"
        )
    return spec.days


def _event_value(
    spec: RuleSpec, field: CollectionField | None, zone: str
) -> RuleValue | None:
    if spec.event != "field_set_to":
        if spec.value is not None:
            raise CollectionError("Only a rule on a field changed to a value has one")
        return None
    assert field is not None
    if field.type in (FieldType.LINK, FieldType.FILE):
        held = "links to rows" if field.type is FieldType.LINK else "holds files"
        raise CollectionError(
            f"'{field.name}' {held}; use a rule on the field changing instead"
        )
    if spec.value is None:
        raise CollectionError(f"Say which value of '{field.name}' runs the rule")
    try:
        # Read as a row's write reads the time, so the same text names the same moment.
        value = coerce(field, spec.value, zone=zone)
    except (TypeError, ValueError) as e:
        raise CollectionError(f"Field '{field.name}': {e}") from e
    value = value[0] if isinstance(value, list) and value else value
    if isinstance(value, str):
        same = [o for o in field.options if o.casefold() == value.strip().casefold()]
        value = same[0] if same else value
    if isinstance(value, str) and len(value) > MAX_RULE_VALUE_CHARS:
        raise CollectionError(
            f"A rule's value is at most {MAX_RULE_VALUE_CHARS} characters"
        )
    if not isinstance(value, (str, int, float, bool)):
        raise CollectionError(f"'{spec.value}' can't be compared to '{field.name}'")
    return value


async def _inputs(
    tx: Any,
    user_id: str,
    mapping: dict[str, str],
    fields: FieldSet,
    workflow: RuleWorkflow,
) -> dict[str, str]:
    """The mapping with each input checked against the workflow and each source
    against the collection, or one link away from it."""
    unknown = sorted(set(mapping) - set(workflow.input_names))
    if unknown:
        raise CollectionError(
            f"{workflow.name} has no input named {', '.join(unknown)}; its inputs "
            f"are {', '.join(workflow.input_names) or 'none'}"
        )
    unmapped = sorted(set(workflow.required_inputs) - set(mapping))
    if unmapped:
        raise CollectionError(
            f"{workflow.name} needs {', '.join(unmapped)}; map each to a field"
        )
    out: dict[str, str] = {}
    for name, source in mapping.items():
        # A field's whole name wins over a link path, so "Company.Name" is a field.
        whole = fields.find(source)
        link_name, _, hop = source.partition(".")
        if whole is not None or not hop:
            out[name] = (whole or fields.require(source)).name
            continue
        field = fields.require(link_name)
        if field.type is not FieldType.LINK or field.target is None:
            raise CollectionError(f"'{field.name}' is not a link field")
        target = await Collection.prisma(tx).find_first(
            where={"id": field.target, "userId": user_id}
        )
        if target is None:
            raise CollectionNotFoundError(f"'{field.name}' links to no collection")
        read = FieldSet(stored_fields(target.fields)).require(hop)
        out[name] = f"{field.name}.{read.name}"
    return out


async def _refuse_one_too_many(tx: Any, locked: Collection) -> None:
    count = await CollectionRule.prisma(tx).count(where={"collectionId": locked.id})
    if count >= MAX_RULES_PER_COLLECTION:
        raise CollectionError(
            f"'{locked.name}' has {MAX_RULES_PER_COLLECTION} rules, the most a "
            "collection takes; change or delete one"
        )


async def _infos(
    user_id: str, stored: list[CollectionRule]
) -> list[CollectionRuleInfo]:
    names = await _workflow_names(user_id, [r.libraryAgentId for r in stored])
    costs = await rule_cost.month_costs(user_id, [r.id for r in stored])
    since = datetime.now(UTC) - timedelta(hours=1)
    return [
        CollectionRuleInfo.model_validate(
            {
                "id": r.id,
                "collection_id": r.collectionId,
                "name": r.name,
                "event": r.event,
                "field": r.field,
                "value": r.value,
                "days": r.days,
                "library_agent_id": r.libraryAgentId,
                "workflow_name": names.get(r.libraryAgentId, GONE_WORKFLOW),
                "inputs": r.inputs if isinstance(r.inputs, dict) else {},
                "enabled": r.enabled,
                "paused_reason": r.pausedReason,
                "hourly_cap": r.hourlyCap,
                "daily_cap": r.dailyCap,
                "monthly_cap_cents": r.monthlyCapCents,
                "runs_last_hour": await CollectionRuleFire.prisma().count(
                    where={
                        "ruleId": r.id,
                        "status": {"in": ["claimed", "started"]},
                        "at": {"gte": since},
                    }
                ),
                "runs_last_30_days": costs.get(r.id, _NO_COST).runs,
                "cost_last_30_days_cents": costs.get(r.id, _NO_COST).cents,
                "updated_at": r.updatedAt,
            }
        )
        for r in stored
    ]


async def _workflow_names(user_id: str, ids: list[str]) -> dict[str, str]:
    if not ids:
        return {}
    agents = await LibraryAgent.prisma().find_many(
        where={"id": {"in": ids}, "userId": user_id, "isDeleted": False},
        include={"AgentGraph": True},
    )
    return {a.id: (a.AgentGraph.name if a.AgentGraph else None) or "" for a in agents}


async def _rule(
    tx: Any, user_id: str, collection_id: str, rule_id: str
) -> CollectionRule:
    rule = await CollectionRule.prisma(tx).find_first(
        where={"id": rule_id, "collectionId": collection_id, "userId": user_id}
    )
    if rule is None:
        raise CollectionNotFoundError("No such rule on this collection")
    return rule


async def _collection(user_id: str, ref: str, organization_id: str) -> Collection:
    # The id first, as _lock reads it: a collection may be named like another's id.
    found = await Collection.prisma().find_first(
        where={"id": ref, "userId": user_id, "organizationId": organization_id}
    ) or await Collection.prisma().find_first(
        where={
            "userId": user_id,
            "organizationId": organization_id,
            "nameKey": name_key(ref),
        }
    )
    if found is None:
        raise CollectionNotFoundError(f"No collection named '{ref}'")
    return found


async def _lock(tx: Any, user_id: str, ref: str, organization_id: str) -> Collection:
    found = await query_raw_with_schema(
        'SELECT "id" FROM {schema_prefix}"Collection" '
        'WHERE "userId" = $1 AND "organizationId" = $4 '
        'AND ("id" = $2 OR "nameKey" = $3) '
        'ORDER BY ("id" = $2) DESC LIMIT 1 FOR UPDATE',
        user_id,
        ref,
        name_key(ref),
        organization_id,
        client=tx,
    )
    if not found:
        raise CollectionNotFoundError(f"No collection named '{ref}'")
    row = await Collection.prisma(tx).find_unique(where={"id": found[0]["id"]})
    assert row is not None
    return row


_NO_COST = rule_cost.RuleMonthCost()

_EVENT_WORDS = {
    "field_changed": "a field changing",
    "field_set_to": "a field's value",
    "date_reached": "a date",
}
