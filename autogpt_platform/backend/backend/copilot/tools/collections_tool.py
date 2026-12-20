"""CollectionTool - Otto and experts read and write the user's collections."""

import json
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from backend.copilot.context import is_unattended_turn
from backend.copilot.gate.held import is_answer_row
from backend.copilot.gate.policy import Effect, is_irreversible
from backend.copilot.gate.subject import Subject, workflow_subject
from backend.copilot.model import ChatSession
from backend.data.collections.fields import FieldSet
from backend.data.collections.formula import ALLOWED as FORMULA_ALLOWED
from backend.data.collections.model import (
    KEY_TYPES,
    MAX_COLLECTIONS_PER_USER,
    MAX_CONDITIONS,
    MAX_FIELDS,
    MAX_FILES_PER_CELL,
    MAX_FORMULA_CHARS,
    MAX_FORMULAS,
    MAX_GROUPS,
    MAX_ROW_BYTES,
    MAX_ROWS,
    MAX_ROWS_PER_USER,
    OTTO,
    OWNER,
    Aggregate,
    AggregateOp,
    Bucket,
    CollectionError,
    CollectionInfo,
    CollectionRowRecord,
    Condition,
    FieldSpec,
    FieldType,
    GroupValue,
    OwnedRowsError,
    RowDetail,
    RowNote,
    RowQuery,
    Sort,
    expert_of,
    expert_writer,
)
from backend.data.collections.rule_cost import RuleEstimate
from backend.data.collections.rule_model import (
    DATE_RULE_HOUR,
    MAX_RULE_DEPTH,
    MAX_RULES_PER_COLLECTION,
    RULE_DAILY_CAP,
    RULE_HOURLY_CAP,
    CollectionRuleInfo,
    RuleSpec,
)
from backend.data.collections.schema import SchemaChange
from backend.data.collections.tenancy import Tenancy, acting_tenancy
from backend.data.collections.titles import UNTITLED, title_text
from backend.data.db_accessors import collection_rules_db, collections_db
from backend.util.exceptions import NotFoundError
from backend.util.feature_flag import Flag, is_feature_enabled

from .base import GATE_APPROVED, BaseTool
from .collection_rule_prep import (
    AccountsMissing,
    accounts_card,
    rule_graph,
    rule_workflow,
)
from .models import ErrorResponse, ResponseType, ToolResponseBase

COLLECTION_TOOL = "collection"
MAX_ROWS_PER_CALL = 50
_READS = frozenset(
    {
        None,
        "list",
        "describe",
        "find",
        "summarize",
        "describe_row",
        "rules",
        "estimate_rule",
    }
)
_ROW_WRITES = frozenset({"create", "add", "update", "add_note"})
# The newest notes and changes describe_row returns with the row.
ROW_NOTES_SHOWN = 20
ROW_CHANGES_SHOWN = 10
# Deletes, shape changes and rule deletes go through the approval gate as
# platform edits; setting a rule asks as scheduling its workflow does.
_OWNER_CHANGES = frozenset(
    {"delete_rows", "change_schema", "delete_collection", "set_rule", "delete_rule"}
)
ACTIONS = sorted(a for a in _READS | _ROW_WRITES | _OWNER_CHANGES if a is not None)
# Set on a set_rule call before the gate, so its card shows what the rule would
# cost and the approval binds that figure.
COST_ARG = "cost"
MAX_RUNS_PER_DAY = 10_000
# What each owner change's "always allow" names: a rule on a rename must not
# also delete the collection or drop a field from every row.
_OWNER_RULES = {
    "delete_rows": "Delete rows from a collection",
    "delete_rows_with_children": (
        "Delete rows from a collection, with the rows that belong to them"
    ),
    "change_schema": "Change a collection's name, fields or key",
    "remove_fields": "Remove a collection's fields",
    "delete_collection": "Delete a collection",
    "delete_rule": "Delete a collection's rule",
}


class CollectionsResponse(ToolResponseBase):
    """A collection's shape, rows from it, or the catalogue of actions."""

    type: ResponseType = ResponseType.COLLECTIONS
    collections: list[CollectionInfo] | None = None
    collection: CollectionInfo | None = None
    rows: list[CollectionRowRecord] | None = None
    total: int | None = None
    catalogue: dict[str, Any] | None = None
    row: RowDetail | None = None
    note: RowNote | None = None
    rules: list[CollectionRuleInfo] | None = None
    estimate: RuleEstimate | None = None
    # summarize: one value over the matching rows, or one per group.
    value: float | None = None
    groups: list[GroupValue] | None = None


class _Find(BaseModel):
    conditions: list[Condition] = Field(default_factory=list, max_length=MAX_CONDITIONS)
    sort: Sort | None = None
    limit: int = Field(default=20, ge=1, le=MAX_ROWS_PER_CALL)


class CollectionTool(BaseTool):
    has_gate_subject = True

    @property
    def name(self) -> str:
        return COLLECTION_TOOL

    @property
    def description(self) -> str:
        return (
            "Read and write the user's collections: tables of their own that "
            "workflows and pages share. Keep a list here when the user tells you "
            "something to track (follow-ups, candidates, ideas). Call with no "
            "arguments for the actions and field types."
        )

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ACTIONS,
                    "description": "Omit for the catalogue.",
                },
                "collection": {
                    "type": "string",
                    "description": "A collection's name or id.",
                    "entity": None,
                },
                "rows": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "add: up to 50 rows, field name to value.",
                },
                "match_on_key": {
                    "type": "boolean",
                    "description": "add: update the row with the same key.",
                },
                "create_missing_links": {
                    "type": "boolean",
                    "description": "add: a link key no row has adds that row.",
                },
                "key": {"type": "string", "description": "update: the row's key."},
                "row_id": {
                    "type": "string",
                    "description": "update, describe_row, add_note: or its id.",
                    "entity": None,
                },
                "values": {
                    "type": "object",
                    "description": "update: field name to new value.",
                },
                "body": {"type": "string", "description": "add_note: the note."},
                "find": {
                    "type": "object",
                    "description": "find: conditions, sort, limit (see catalogue).",
                },
                "fields": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "create: name and type of each field.",
                },
                "key_field": {
                    "type": "string",
                    "description": "create: the field whose value identifies a row.",
                },
                "change": {
                    "type": "object",
                    "description": "change_schema: rename, add_fields, "
                    "remove_fields, key_field.",
                },
                "row_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "delete_rows: the rows' ids.",
                    "entity": None,
                },
                "with_children": {
                    "type": "boolean",
                    "description": "delete_rows: also the rows that belong to them.",
                },
                "rule": {
                    "type": "object",
                    "description": "set_rule, delete_rule: see catalogue.",
                },
                "times_per_day": {
                    "type": "number",
                    "description": "estimate_rule, set_rule: as the user expects.",
                },
            },
        }

    async def gate_subject(
        self, user_id: str, session: ChatSession, args: dict[str, Any]
    ) -> Subject | None:
        """A read asks nothing and a row write is a workspace write; deletes,
        schema changes and rule deletes are platform edits, each with a rule of
        its own. A rule starts runs nobody watches, so it asks as a schedule of
        its workflow does."""
        action = args.get("action")
        name = str(args.get("collection") or "collections")
        if action in _READS:
            return Subject(key=COLLECTION_TOOL, name=name, effect=Effect.READ)
        if action in _ROW_WRITES:
            return Subject(key=COLLECTION_TOOL, name=name, effect=Effect.WORKSPACE)
        if action == "set_rule":
            return await _rule_subject(user_id, args)
        if action in _OWNER_CHANGES:
            rule = _owner_rule(action, args)
            return Subject(
                key=f"{COLLECTION_TOOL}:{rule}",
                name=_OWNER_RULES[rule],
                effect=Effect.PLATFORM,
                irreversible=is_irreversible(COLLECTION_TOOL, args),
                tool_card=True,
            )
        return None

    async def bind_args(
        self, user_id: str | None, session: ChatSession, args: dict[str, Any]
    ) -> dict[str, Any]:
        """A rule's cost, worked out here and never taken from the model."""
        if args.get("action") != "set_rule" or not user_id:
            return args
        bound = {k: v for k, v in args.items() if k != COST_ARG}
        if not await is_feature_enabled(Flag.COLLECTIONS, user_id):
            return bound
        try:
            tenancy = await acting_tenancy(
                user_id, session.organization_id, session.team_id
            )
            estimate = await _estimate(
                user_id, args, session.expert_id, session.session_id, tenancy
            )
        except (CollectionError, NotFoundError, ValidationError):
            # set_rule refuses with its own message.
            return bound
        return {**bound, COST_ARG: estimate.describe()}

    async def _execute(
        self, user_id: str | None, session: ChatSession, **kwargs: Any
    ) -> ToolResponseBase:
        session_id = session.session_id
        if not user_id or not await is_feature_enabled(Flag.COLLECTIONS, user_id):
            return _error("Collections are not available.", "unavailable", session_id)
        action = kwargs.get("action")
        if action is None:
            return CollectionsResponse(
                message="The actions and field types. Call again with an action.",
                session_id=session_id,
                catalogue=catalogue(),
            ).from_outside()
        run = _ACTIONS.get(action)
        if run is None:
            return _error(f"No action '{action}'.", "invalid_action", session_id)
        # A turn nobody watches is refused by _set_rule, not sent to ask a user.
        if action == "set_rule" and not (
            is_unattended_turn()
            or kwargs.get(GATE_APPROVED)
            or _cost_answered(session, kwargs)
        ):
            return _error(_QUOTE_FIRST, "cost_not_shown", session_id)
        writer = expert_writer(session.expert_id) if session.expert_id else OTTO
        try:
            tenancy = await acting_tenancy(
                user_id, session.organization_id, session.team_id
            )
            return await run(user_id, kwargs, writer, session_id, tenancy)
        except (CollectionError, NotFoundError) as e:
            return _error(str(e), "refused", session_id)
        except ValidationError as e:
            return _error(_describe(e), "invalid_arguments", session_id)


async def _list(
    user_id: str, _a: dict, _w: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    found = await collections_db().list_collections(
        user_id, organization_id=tenancy.organization_id
    )
    return CollectionsResponse(
        message=f"{len(found)} collections.", session_id=session_id, collections=found
    ).from_outside(*_outside_names(*found))


async def _describe_one(
    user_id: str, args: dict, _w: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    collection = await _collection(user_id, args, tenancy)
    page = await collections_db().query_rows(
        user_id,
        collection.id,
        RowQuery(limit=5),
        organization_id=tenancy.organization_id,
    )
    return _rows_response(
        f"'{collection.name}': {collection.row_count} rows; the newest five below.",
        session_id,
        collection,
        page.rows,
        page.total,
    )


async def _create(
    user_id: str, args: dict, writer: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    specs = [FieldSpec.model_validate(f) for f in _list_arg(args, "fields")]
    created = await collections_db().create_collection(
        user_id,
        _required(args, "collection"),
        specs,
        args.get("key_field") or None,
        writer=writer,
        organization_id=tenancy.organization_id,
        team_id=tenancy.team_id,
    )
    return CollectionsResponse(
        message=f"Made '{created.name}'.", session_id=session_id, collection=created
    ).from_outside()


async def _add(
    user_id: str, args: dict, writer: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    rows = _list_arg(args, "rows")
    if not rows or len(rows) > MAX_ROWS_PER_CALL:
        raise CollectionError(f"Add 1 to {MAX_ROWS_PER_CALL} rows at a time")
    result = await collections_db().write_rows(
        user_id,
        _required(args, "collection"),
        rows,
        writer=writer,
        match_on_key=args.get("match_on_key") is True,
        create_missing_links=args.get("create_missing_links") is True,
        session=session_id,
        organization_id=tenancy.organization_id,
        team_id=tenancy.team_id,
    )
    kept = (
        f" A person's edit was kept over your value in: {', '.join(sorted(result.held))}."
        if result.held
        else ""
    )
    return _rows_response(
        f"Added {result.added}, updated {result.updated} in "
        f"'{result.collection.name}'.{kept}",
        session_id,
        result.collection,
        result.rows,
        result.collection.row_count,
        sent=rows,
    )


async def _update(
    user_id: str, args: dict, writer: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    values = args.get("values") or {}
    row = await collections_db().update_row(
        user_id,
        _required(args, "collection"),
        values,
        writer=writer,
        key=args.get("key") or None,
        row_id=args.get("row_id") or None,
        session=session_id,
        organization_id=tenancy.organization_id,
    )
    held = (
        f" Kept the person's value in: {', '.join(row.pending)}." if row.pending else ""
    )
    # The row names more fields than Otto sent: declare the collection's names.
    collection = await collections_db().get_collection(
        user_id, args["collection"], organization_id=tenancy.organization_id
    )
    return _rows_response(
        f"Updated the row.{held}", session_id, collection, [row], None, sent=[values]
    )


async def _describe_row(
    user_id: str, args: dict, _w: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    detail = await collections_db().row_detail(
        user_id,
        _required(args, "collection"),
        key=args.get("key") or None,
        row_id=args.get("row_id") or None,
        notes_shown=ROW_NOTES_SHOWN,
        changes_shown=ROW_CHANGES_SHOWN,
        organization_id=tenancy.organization_id,
    )
    if detail is None:
        raise NotFoundError("No such row")
    collection = await _collection(user_id, args, tenancy)
    wanted = {r.collection_id for r in detail.related}
    # One read: the list holds every collection the user has (the cap is 50).
    linking = (
        [
            c
            for c in await collections_db().list_collections(
                user_id, organization_id=tenancy.organization_id
            )
            if c.id in wanted
        ]
        if wanted
        else []
    )
    return CollectionsResponse(
        message=f"The row, {len(detail.notes)} notes and its newest changes.",
        session_id=session_id,
        row=detail,
    ).from_outside(*_detail_outside(detail, collection, linking))


async def _add_note(
    user_id: str, args: dict, writer: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    note = await collections_db().add_note(
        user_id,
        _required(args, "collection"),
        str(_required(args, "body")),
        author=writer,
        key=args.get("key") or None,
        row_id=args.get("row_id") or None,
        organization_id=tenancy.organization_id,
    )
    return CollectionsResponse(
        message="Added the note.", session_id=session_id, note=note
    ).from_outside()


async def _rules(
    user_id: str, args: dict, _w: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    found = await collection_rules_db().list_rules(
        user_id,
        _required(args, "collection"),
        organization_id=tenancy.organization_id,
    )
    return await _rules_response(
        f"{len(found)} rules.", user_id, session_id, found, tenancy
    )


async def _rule_subject(user_id: str, args: dict[str, Any]) -> Subject | None:
    """The rule's workflow, asked about as scheduling it is; None where it can't
    be read, so the tool's own effect asks."""
    rule = args.get("rule")
    workflow = rule.get("workflow") if isinstance(rule, dict) else None
    graph = await rule_graph(user_id, workflow) if isinstance(workflow, str) else None
    return workflow_subject(graph, schedules=True) if graph else None


async def _estimate_rule(
    user_id: str, args: dict, writer: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    expert_id = expert_of(writer)
    try:
        estimate = await _estimate(user_id, args, expert_id, session_id, tenancy)
    except AccountsMissing as e:
        return await accounts_card(
            user_id, expert_id, e, session_id, then="estimate the rule again"
        )
    ask = (
        " Ask the user how many times a day they expect it to run, then estimate "
        "again with times_per_day."
        if estimate.month_cents is None
        else ""
    )
    return CollectionsResponse(
        message=f"{estimate.describe()}{ask}",
        session_id=session_id,
        estimate=estimate,
    ).from_outside()


async def _set_rule(
    user_id: str, args: dict, writer: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    # Standing paid work is set where the user can refuse it, as schedules are.
    if is_unattended_turn():
        raise CollectionError(_UNATTENDED_RULE)
    spec = RuleSpec.model_validate(args.get("rule") or {})
    expert_id = expert_of(writer)
    try:
        workflow = await rule_workflow(
            user_id,
            spec.workflow,
            expert_id,
            session_id,
            organization_id=tenancy.organization_id,
        )
    except AccountsMissing as e:
        return await accounts_card(user_id, expert_id, e, session_id)
    rule = await collection_rules_db().set_rule(
        user_id,
        _required(args, "collection"),
        spec,
        workflow,
        organization_id=tenancy.organization_id,
    )
    cost = args.get(COST_ARG)
    return await _rules_response(
        f"Set the rule '{rule.name}' to run {rule.workflow_name}."
        + (f" {cost}" if isinstance(cost, str) else ""),
        user_id,
        session_id,
        [rule],
        tenancy,
    )


async def _estimate(
    user_id: str,
    args: dict,
    expert_id: str | None,
    session_id: str,
    tenancy: Tenancy,
) -> RuleEstimate:
    """The rule's workflow as set_rule would take it: the expert's, with the
    accounts this chat picked."""
    spec = RuleSpec.model_validate(args.get("rule") or {})
    workflow = await rule_workflow(
        user_id,
        spec.workflow,
        expert_id,
        session_id,
        organization_id=tenancy.organization_id,
    )
    return await collection_rules_db().estimate_rule(
        user_id,
        _required(args, "collection"),
        spec,
        workflow,
        _runs_per_day(args),
        organization_id=tenancy.organization_id,
    )


_QUOTE_FIRST = (
    "Nothing was set. Tell the user what this rule would cost a month "
    "(estimate_rule), and set it once they have answered."
)


def _cost_answered(session: ChatSession, args: dict) -> bool:
    """Whether an earlier turn estimated this rule at this rate, got a figure,
    and the user answered after it; an approved card showed them the cost instead."""
    priced = {
        message.tool_call_id
        for message in session.messages
        if message.role == "tool" and _priced(message.content)
    }
    answered = False
    for message in reversed(session.messages):
        # A row the gate or a finished subtask wrote is not the user answering.
        if message.role == "user" and not is_answer_row(message):
            answered = True
        elif answered and message.role == "assistant":
            if any(
                call.get("id") in priced and _estimated(call, args)
                for call in message.tool_calls or []
            ):
                return True
    return False


def _priced(content: str | None) -> bool:
    """Whether a stored tool result is an estimate, not a refusal or a card."""
    try:
        result = json.loads(content or "")
    except json.JSONDecodeError:
        return False
    return isinstance(result, dict) and bool(result.get("estimate"))


def _estimated(call: dict, args: dict) -> bool:
    function = call.get("function")
    function = function if isinstance(function, dict) else call
    if function.get("name") != COLLECTION_TOOL:
        return False
    raw = function.get("arguments")
    try:
        called = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return False
    if not isinstance(called, dict) or called.get("action") != "estimate_rule":
        return False
    rule, estimated = args.get("rule"), called.get("rule")
    return (
        str(called.get("collection") or "").strip().casefold()
        == str(args.get("collection") or "").strip().casefold()
        and isinstance(rule, dict)
        and isinstance(estimated, dict)
        and estimated.get("workflow") == rule.get("workflow")
        and estimated.get("monthly_cap_cents") == rule.get("monthly_cap_cents")
        and called.get("times_per_day") == args.get("times_per_day")
    )


def _runs_per_day(args: dict) -> float | None:
    value = args.get("times_per_day")
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value <= MAX_RUNS_PER_DAY
    ):
        raise CollectionError(
            f"times_per_day is a number of runs a day, above 0 and at most "
            f"{MAX_RUNS_PER_DAY:,}"
        )
    return float(value)


async def _delete_rule(
    user_id: str, args: dict, _w: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    rule = args.get("rule") or {}
    name = rule.get("name") if isinstance(rule, dict) else None
    if not isinstance(name, str) or not name.strip():
        raise CollectionError("Pass rule {name}")
    if not await collection_rules_db().delete_rule(
        user_id,
        _required(args, "collection"),
        name=name,
        organization_id=tenancy.organization_id,
    ):
        raise NotFoundError(f"No rule named '{name}'")
    return CollectionsResponse(
        message=f"Deleted the rule '{name}'.", session_id=session_id
    ).from_outside()


async def _find(
    user_id: str, args: dict, _w: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    find = _Find.model_validate(args.get("find") or {})
    collection = await _collection(user_id, args, tenancy)
    page = await collections_db().query_rows(
        user_id,
        collection.id,
        RowQuery(conditions=find.conditions, sort=find.sort, limit=find.limit),
        organization_id=tenancy.organization_id,
    )
    return _rows_response(
        f"{page.total} rows match; {len(page.rows)} shown.",
        session_id,
        collection,
        page.rows,
        page.total,
    )


async def _summarize(
    user_id: str, args: dict, _w: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    """A count, sum, average, minimum or maximum over the matching rows, so a
    large collection is answered without paging through it."""
    summary = _Summarize.model_validate(args.get("find") or {})
    collection = await _collection(user_id, args, tenancy)
    aggregate = Aggregate(op=summary.op, field=summary.field)
    if summary.group_by:
        groups = await collections_db().group_rows(
            user_id,
            collection.id,
            summary.group_by,
            aggregate,
            bucket=summary.bucket,
            conditions=summary.conditions,
            organization_id=tenancy.organization_id,
        )
        cut = (
            f" A summary returns at most {MAX_GROUPS} groups: the first in label "
            "order, or for a date the newest, so others may be missing; narrow the "
            "conditions or use a wider bucket."
            if len(groups) >= MAX_GROUPS
            else ""
        )
        return CollectionsResponse(
            message=f"{summary.op} by {summary.group_by}, {len(groups)} groups.{cut}",
            session_id=session_id,
            collection=collection,
            groups=groups,
        ).from_outside(
            *_outside_names(collection), [g.label for g in groups if g.label]
        )
    (value,) = await collections_db().aggregate_rows(
        user_id,
        collection.id,
        [aggregate],
        summary.conditions,
        organization_id=tenancy.organization_id,
    )
    return CollectionsResponse(
        message=f"{summary.op}: {value}.",
        session_id=session_id,
        collection=collection,
        value=value,
    ).from_outside(*_outside_names(collection))


class _Summarize(BaseModel):
    conditions: list[Condition] = Field(default_factory=list, max_length=MAX_CONDITIONS)
    op: AggregateOp = "count"
    field: str | None = None
    group_by: str | None = None
    bucket: Bucket | None = None


async def _delete_rows(
    user_id: str, args: dict, writer: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    ids = [str(i) for i in _list_arg(args, "row_ids")][:MAX_ROWS_PER_CALL]
    try:
        deleted = await collections_db().delete_rows(
            user_id,
            _required(args, "collection"),
            row_ids=ids,
            with_children=args.get("with_children") is True,
            writer=writer,
            session=session_id,
            organization_id=tenancy.organization_id,
        )
    except OwnedRowsError as e:
        raise CollectionError(
            f"{e}. Tell the user how many, and call again with with_children "
            "true only if they want those deleted too."
        ) from e
    return CollectionsResponse(
        message=f"Deleted {deleted} rows.", session_id=session_id
    ).from_outside()


async def _change_schema(
    user_id: str, args: dict, writer: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    change = SchemaChange.model_validate(args.get("change") or {})
    changed = await collections_db().change_schema(
        user_id,
        _required(args, "collection"),
        change,
        writer=writer,
        organization_id=tenancy.organization_id,
    )
    return CollectionsResponse(
        message=f"Changed '{changed.name}'.", session_id=session_id, collection=changed
    ).from_outside(*_outside_names(changed))


async def _delete_collection(
    user_id: str, args: dict, _w: str, session_id: str, tenancy: Tenancy
) -> ToolResponseBase:
    name = _required(args, "collection")
    if not await collections_db().delete_collection(
        user_id, name, organization_id=tenancy.organization_id
    ):
        raise NotFoundError(f"No collection named '{name}'")
    return CollectionsResponse(
        message=f"Deleted '{name}' and its rows.", session_id=session_id
    ).from_outside()


_UNATTENDED_RULE = (
    "A rule can't be set from a run nobody is watching, so nothing was set. Say "
    "it can be set from a chat with the user."
)

_ACTIONS = {
    "list": _list,
    "describe": _describe_one,
    "create": _create,
    "add": _add,
    "update": _update,
    "find": _find,
    "summarize": _summarize,
    "describe_row": _describe_row,
    "add_note": _add_note,
    "delete_rows": _delete_rows,
    "change_schema": _change_schema,
    "delete_collection": _delete_collection,
    "rules": _rules,
    "estimate_rule": _estimate_rule,
    "set_rule": _set_rule,
    "delete_rule": _delete_rule,
}


def catalogue() -> dict[str, Any]:
    return {
        "actions": {
            "list": "Your collections, their fields and row counts.",
            "describe": "One collection's fields and its newest rows.",
            "create": "collection, fields [{name, type, options?, unit?, target?, "
            "many?, owns?, formula?}], key_field?",
            "add": "collection, rows, match_on_key?, create_missing_links?; makes "
            "the collection and any new field on first use",
            "update": "collection, key or row_id, values",
            "describe_row": "collection, key or row_id; the row, what links to it, "
            "its notes and newest changes",
            "add_note": "collection, key or row_id, body; a note on the row",
            "summarize": "collection, find {op: count | sum | average | min | max, "
            "field?, group_by? (a select or date field), bucket? (day | week | "
            "month), conditions?}; one value, or one per group; for a large "
            "collection, summarize rather than page through find",
            "find": "collection, find {conditions [{field, op, value}], sort "
            "{field, direction}, limit}",
            "delete_rows": "collection, row_ids, with_children?; asks the user "
            "first; a row others belong to is refused unless with_children",
            "change_schema": "collection, change {rename?, add_fields?, "
            "remove_fields?, rename_fields [{field, to}]?, change_types "
            "[{field, type}]?, change_formulas [{field, formula}]?, key_field?, "
            "clear_key?, title_field?}; asks the user first",
            "delete_collection": "collection; asks the user first",
            "rules": "collection; its rules, why any is paused, and what each "
            "one's runs cost over the last 30 days",
            "estimate_rule": "collection, rule (as set_rule), times_per_day?; what "
            "the rule would cost a month, and at most under its caps or its "
            "monthly limit, without setting it",
            "set_rule": "collection, rule {name, event: row_added | field_changed "
            "| field_set_to | date_reached, field?, value?, days? (date_reached: "
            "days after the date, negative before), workflow (library agent id), "
            "inputs {workflow input: field or link_field.field}, hourly_cap?, "
            "daily_cap?, monthly_cap_cents? (pauses it once its runs cost that "
            "over 30 days; only when the user brings up limiting what it spends, "
            "and never offer one otherwise)}; "
            "runs the workflow when a row changes, or each morning for "
            "rows on the date; replaces the rule of the same name; asks the user "
            "first, so not from a routine or a workflow's AutoPilot step. Before "
            "it, estimate_rule and tell the user what it would cost a month, and set "
            "it only after they answer; pass times_per_day when they said how often, "
            "and when estimate_rule can't tell how often, ask them",
            "delete_rule": "collection, rule {name}; asks the user first",
        },
        "field_types": [t.value for t in FieldType],
        "key_field_types": [t.value for t in FieldType if t in KEY_TYPES],
        "ops": [
            "is",
            "is_not",
            "contains",
            "gt",
            "lt",
            "gte",
            "lte",
            "empty",
            "not_empty",
            "today",
            "before_today",
            "last_days",
            "next_days",
            "this_month",
        ],
        "limits": {
            "collections": MAX_COLLECTIONS_PER_USER,
            "rows": MAX_ROWS,
            "rows_per_user": MAX_ROWS_PER_USER,
            "fields": MAX_FIELDS,
            "row_bytes": MAX_ROW_BYTES,
            "rows_per_call": MAX_ROWS_PER_CALL,
            "formulas": MAX_FORMULAS,
            "formula_chars": MAX_FORMULA_CHARS,
            "files_per_cell": MAX_FILES_PER_CELL,
        },
        "notes": [
            "Dates are 2026-11-22 or 2026-11-22T14:00:00Z; last_days and "
            "next_days take a number of days as value.",
            "A person's edit to a cell stands over a different value you write; "
            "the page offers them yours.",
            "A file field holds files from the user's files: write each as "
            "workspace://<file id>, as tools and workflows return them; a row reads "
            "back with each file's file_id, name and removed. Clearing one leaves "
            "the file in their files.",
            "A field with a formula is worked out and stored when its row, a row it "
            "reads or its formula changes, so it "
            "filters, sorts and sums like its type; nothing writes it, and its "
            "value doesn't count toward row_bytes. " + FORMULA_ALLOWED,
            "A link field points at rows of another collection (target, by name): "
            "write the other row's key or id, a list when many; a row reads back "
            "with links {field: [{id, title}]}. With owns, its rows belong to the "
            "row they link to and go with it when it is deleted with_children. "
            "Filter a link with is and "
            "the other row's key or title.",
            f"A rule runs its workflow as the user within 15 seconds of the change, "
            f"or a date_reached one once a morning, from {DATE_RULE_HOUR}:00 the "
            f"user's time; never on a change its own run made; a chain of rules stops "
            f"{MAX_RULE_DEPTH} runs deep. {MAX_RULES_PER_COLLECTION} rules a "
            f"collection, each at most {RULE_HOURLY_CAP} runs an hour and "
            f"{RULE_DAILY_CAP} a day; past that it pauses until the user switches "
            "it on.",
        ],
    }


async def collection_disabled_tools(session: ChatSession) -> frozenset[str]:
    hidden = frozenset({COLLECTION_TOOL})
    if not session.user_id:
        return hidden
    enabled = await is_feature_enabled(Flag.COLLECTIONS, session.user_id)
    return frozenset() if enabled else hidden


async def _collection(user_id: str, args: dict, tenancy: Tenancy) -> CollectionInfo:
    name = _required(args, "collection")
    found = await collections_db().get_collection(
        user_id, name, organization_id=tenancy.organization_id
    )
    if found is None:
        raise NotFoundError(f"No collection named '{name}'")
    return found


def _rows_response(
    message: str,
    session_id: str,
    collection: CollectionInfo | None,
    rows: list[CollectionRowRecord],
    total: int | None,
    sent: list[Any] | None = None,
) -> ToolResponseBase:
    """*sent*: the rows this call wrote, in order, as Otto passed them."""
    return CollectionsResponse(
        message=message,
        session_id=session_id,
        collection=collection,
        rows=rows,
        total=total,
    ).from_outside(*_outside(rows, sent or []), *_outside_names(collection))


def _detail_outside(
    detail: RowDetail, collection: CollectionInfo, linking: list[CollectionInfo]
) -> list[Any]:
    """The row as a read declares it, the notes others wrote, its history but
    what only the owner wrote, and the names the owner didn't give."""
    parts: list[Any] = [*_outside([detail.row], [])]
    parts += [note.body for note in detail.notes if note.author != OWNER]
    history = _history_outside(detail, collection)
    return parts + history + _detail_names(detail, collection, linking)


def _history_outside(detail: RowDetail, collection: CollectionInfo) -> list[Any]:
    """A row's history but for fields only the owner ever wrote, under any name
    they had, and the titles those gave it. Typed alone can't tell: a field removed
    and added again keeps the old one's records, and a link's are other rows' titles."""
    typed = set(detail.row.typed_fields)
    names_of = {f.name: {f.name, *f.aliases} for f in collection.fields}
    mine = {
        name
        for names in (names_of.get(field, {field}) for field in typed)
        if all(
            change.writer == OWNER
            and change.kind in ("created", "changed")
            and change.changes[old].stored is None
            for change in detail.history
            for old in names & change.changes.keys()
        )
        for name in names
    }
    owner_text = {UNTITLED} | _texts(
        v for f, v in detail.row.values.items() if f in typed
    )
    owner_text |= _texts(
        v
        for change in detail.history
        for name, c in change.changes.items()
        if name in mine
        for v in (c.old, c.new)
    )
    parts: list[Any] = []
    for change in detail.history:
        if change.row_title not in owner_text:
            parts.append(change.row_title)
        parts += [
            v
            for name, c in change.changes.items()
            if name not in mine
            for v in (c.old, c.new)
        ]
    return parts


def _texts(values: Iterable[Any]) -> set[str]:
    """Each value as text and as the title a history record stores for it."""
    return {
        text
        for v in values
        if v is not None
        for text in (str(v), title_text(v))
        if text
    }


def _detail_names(
    detail: RowDetail, collection: CollectionInfo, linking: list[CollectionInfo]
) -> list[Any]:
    """The field and collection names in a row's detail the owner didn't give;
    one no field of theirs has now, as a removed field's, counts."""
    row = detail.row
    shown = [
        *row.values,
        *row.pending,
        *row.pending_from,
        *row.links,
        *row.manual_fields,
        *row.typed_fields,
        *(name for change in detail.history for name in change.changes),
    ]
    owners = _owner_names(collection)
    named = {name for name in shown if name not in owners}
    by_id = {c.id: c for c in linking}
    for related in detail.related:
        other = by_id.get(related.collection_id)
        if other is None or other.named_from_outside:
            named.add(related.collection_name)
        owners = _owner_names(other)
        named |= {
            name
            for name in (related.field, related.title_field)
            if name and name not in owners
        }
    return [sorted(named)] if named else []


def _owner_names(collection: CollectionInfo | None) -> set[str]:
    """The names, earlier ones included, of the fields the owner named."""
    if collection is None:
        return set()
    return {
        name
        for f in collection.fields
        if not f.named_from_outside
        for name in (f.name, *f.aliases)
    }


def _outside(rows: list[CollectionRowRecord], sent: list[Any]) -> list[Any]:
    """What of *rows* is outside content: every value but those the owner typed
    in the app, and those this call sent, which Otto already holds; and what
    they show of other rows, which is those rows' values."""
    parts: list[Any] = []
    for i, row in enumerate(rows):
        own = _by_name(sent[i]) if i < len(sent) else {}
        values = {k: v for k, v in row.outside_values().items() if not _sent(own, k, v)}
        pending = {k: v for k, v in row.pending.items() if not _sent(own, k, v)}
        parts += [part for part in (values, pending) if part] + row.linked_values()
    return parts


def _by_name(values: Any) -> dict[str, Any]:
    if not isinstance(values, dict):
        return {}
    return {str(k).strip().casefold(): v for k, v in values.items()}


def _sent(own: dict[str, Any], name: str, value: Any) -> bool:
    key = name.strip().casefold()
    return key in own and own[key] == value


def _outside_names(*collections: CollectionInfo | None) -> list[Any]:
    """The names someone other than the owner gave a collection and its fields,
    the formulas they wrote, and each field's select options, which a workflow's
    values add to as it writes; nothing for a collection the owner named and shaped."""
    parts: list[Any] = []
    for c in (c for c in collections if c):
        named = [
            name
            for f in c.fields
            if f.named_from_outside
            for name in (f.name, *f.aliases)
        ]
        if c.named_from_outside:
            named.insert(0, c.name)
        parts += [named] if named else []
        parts += [f.options for f in c.fields if f.options]
        parts += [f.formula for f in c.fields if f.formula and f.named_from_outside]
    return parts


async def _rules_response(
    message: str,
    user_id: str,
    session_id: str,
    found: list[CollectionRuleInfo],
    tenancy: Tenancy,
) -> ToolResponseBase:
    # One read: the list holds every collection the user has (the cap is 50).
    collections = (
        await collections_db().list_collections(
            user_id, organization_id=tenancy.organization_id
        )
        if found
        else []
    )
    return CollectionsResponse(
        message=message, session_id=session_id, rules=found
    ).from_outside(*_rules_outside(found, collections))


def _rules_outside(
    found: list[CollectionRuleInfo], collections: list[CollectionInfo]
) -> list[Any]:
    """What a rule shows that the owner didn't give: a field named from outside,
    here or across a link, a value on such a field or among a select's options,
    and why the rule paused, which can quote a field or the workflow's refusal."""
    by_id = {c.id: c for c in collections}
    parts: list[Any] = []
    for rule in found:
        own = by_id.get(rule.collection_id)
        named = [
            source
            for source in (rule.field, *rule.inputs.values())
            if source and not _named_by_owner(source, own, by_id)
        ]
        parts += [named] if named else []
        if isinstance(rule.value, str) and _value_outside(rule, own):
            parts.append(rule.value)
        if rule.paused_reason:
            parts.append(rule.paused_reason)
    return parts


def _named_by_owner(
    source: str, own: CollectionInfo | None, by_id: dict[str, CollectionInfo]
) -> bool:
    """A field the owner named, or a link of theirs to a field they named; a
    field's whole name wins over a link path, as the rule reads it."""
    whole = _fields(own).find(source)
    if whole is not None or "." not in source:
        return whole is not None and not whole.named_from_outside
    link_name, _, hop = source.partition(".")
    link = _fields(own).find(link_name)
    if link is None or link.named_from_outside or link.target is None:
        return False
    read = _fields(by_id.get(link.target)).find(hop)
    return read is not None and not read.named_from_outside


def _value_outside(rule: CollectionRuleInfo, own: CollectionInfo | None) -> bool:
    field = _fields(own).find(rule.field or "")
    return field is None or field.named_from_outside or rule.value in field.options


def _fields(collection: CollectionInfo | None) -> FieldSet:
    return FieldSet(collection.fields if collection else [])


def _owner_rule(action: str, args: dict[str, Any]) -> str:
    change = args.get("change")
    if action == "change_schema" and isinstance(change, dict):
        if change.get("remove_fields"):
            return "remove_fields"
    if action == "delete_rows" and args.get("with_children") is True:
        return "delete_rows_with_children"
    return action


def _required(args: dict, name: str) -> str:
    value = args.get(name)
    if not isinstance(value, str) or not value.strip():
        raise CollectionError(f"Pass {name}")
    return value


def _list_arg(args: dict, name: str) -> list[Any]:
    value = args.get(name) or []
    if not isinstance(value, list):
        raise CollectionError(f"{name} is a list")
    return value


def _error(message: str, error: str, session_id: str) -> ErrorResponse:
    return ErrorResponse(
        message=message, error=error, session_id=session_id
    ).from_outside()


def _describe(error: ValidationError) -> str:
    problems = [
        f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
        for item in error.errors(include_input=False, include_url=False)
    ]
    return f"Invalid arguments. {'; '.join(problems[:5])}"
