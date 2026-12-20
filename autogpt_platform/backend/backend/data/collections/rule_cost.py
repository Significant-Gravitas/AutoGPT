"""What a collection rule costs: an estimate before it is set, from its
workflow's own runs and how often the collection changes, and what the runs it
started in the last 30 days cost."""

from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from prisma.models import Collection, CollectionRowChange, CollectionRule, LibraryAgent
from pydantic import BaseModel

from backend.data.db import query_raw_with_schema

from .fields import FieldSet, stored_fields
from .model import IMPORTED, CollectionField, Condition, RowQuery
from .query import Params, where_clause
from .rule_match import event_matches
from .rule_model import MAX_RULE_DEPTH, RuleSpec, RuleWorkflow

# A workflow's own runs stand in for its list prices once it has this many.
MIN_RUNS_AVERAGED = 3
RUNS_AVERAGED = 20
# How far back the collection's changes, and ahead its dates, are counted.
VOLUME_DAYS = 30
# A younger collection's changes are mostly its setup, not a rate.
MIN_HISTORY = timedelta(days=7)
CHANGES_READ = 2000
MONTH_DAYS = 30

RunBasis = Literal["runs", "minimum"]
VolumeBasis = Literal["stated", "changes", "dates"]


class RuleEstimate(BaseModel):
    """What a rule would cost a month, in cents: at the rate it would run,
    when that is known, and at the most its caps allow."""

    run_cents: float
    # "minimum": the workflow has run too few times to average, so its steps'
    # list prices stand in, which a run costs at least.
    run_basis: RunBasis
    runs_averaged: int = 0
    runs_per_day: float | None = None
    volume_basis: VolumeBasis | None = None
    month_cents: int | None = None
    cap_runs_per_day: int
    cap_month_cents: int
    monthly_cap_cents: int | None = None

    def describe(self) -> str:
        """The line Otto quotes and the approval card shows."""
        least = self.run_basis == "minimum"
        run = (
            f"{dollars(self.run_cents)} or more a run (its steps' prices; it has "
            f"run fewer than {MIN_RUNS_AVERAGED} times)"
            if least
            else f"{dollars(self.run_cents)} a run (the average of its last "
            f"{self.runs_averaged} runs)"
        )
        capped = dollars(self.cap_month_cents)
        cap = self._dollar_limit() or (
            f"At its cap of {self.cap_runs_per_day:,} runs a day, "
            + (f"{capped} a month or more." if least else f"up to {capped} a month.")
        )
        if self.month_cents is None or self.runs_per_day is None:
            return f"How often it would run isn't known. {run}. {cap}"
        rate = f"{_count(self.runs_per_day)} runs a day{_SOURCES[self.volume_basis]}"
        over_cap = self.runs_per_day > self.cap_runs_per_day
        month = f"{'At least' if least else 'About'} {dollars(self.month_cents)}"
        limit = self.monthly_cap_cents
        if limit is not None and self.month_cents >= limit:
            # Leading with the uncapped figure reads as what the rule may spend.
            stop = (
                f"its cap of {self.cap_runs_per_day:,} runs a day"
                if over_cap
                else "the limit"
            )
            return (
                f"{cap} Without the limit, {rate} at {run} would cost "
                f"{month.lower()} a month, so it would reach {stop} and pause."
            )
        over = " At that rate it would reach its cap and pause." if over_cap else ""
        return f"{month} a month: {rate} at {run}. {cap}{over}"

    def _dollar_limit(self) -> str:
        if self.monthly_cap_cents is None:
            return ""
        limit = dollars(self.monthly_cap_cents)
        return (
            f"A limit of {limit} over 30 days: it pauses once its runs cost that, "
            "and runs already going still finish."
        )


class RuleMonthCost(BaseModel):
    runs: int = 0
    cents: int = 0


async def estimate(
    user_id: str,
    collection: Collection,
    spec: RuleSpec,
    field: CollectionField | None,
    value: Any,
    workflow: RuleWorkflow,
    runs_per_day: float | None,
    now: datetime | None = None,
) -> RuleEstimate:
    """*runs_per_day* is what the user said; without it, how often the
    collection changed lately, or how many of its rows have the date coming up."""
    now = now or datetime.now(UTC)
    averaged, average = await _recent_runs(
        user_id, workflow.graph_id, workflow.graph_version
    )
    least = averaged < MIN_RUNS_AVERAGED
    run_cents = float(workflow.preflight_cents) if least else average
    basis: VolumeBasis | None = "stated" if runs_per_day is not None else None
    if runs_per_day is None:
        basis = "dates" if spec.event == "date_reached" else "changes"
        runs_per_day = await _rate(user_id, collection, spec, field, value, now)
        basis = basis if runs_per_day is not None else None
    cap = min(spec.daily_cap, spec.hourly_cap * 24)
    month = (
        round(run_cents * min(runs_per_day, cap) * MONTH_DAYS)
        if runs_per_day is not None
        else None
    )
    return RuleEstimate(
        run_cents=run_cents,
        run_basis="minimum" if least else "runs",
        runs_averaged=averaged,
        runs_per_day=runs_per_day,
        volume_basis=basis,
        month_cents=month,
        cap_runs_per_day=cap,
        cap_month_cents=round(run_cents * cap * MONTH_DAYS),
        monthly_cap_cents=spec.monthly_cap_cents,
    )


async def month_costs(
    user_id: str, rule_ids: list[str], now: datetime | None = None
) -> dict[str, RuleMonthCost]:
    """What the runs each rule started in the last 30 days cost, by rule id."""
    if not rule_ids:
        return {}
    since = (now or datetime.now(UTC)) - timedelta(days=VOLUME_DAYS)
    rows = await query_raw_with_schema(
        'SELECT f."ruleId" AS rule_id, count(*)::int AS runs, '
        "COALESCE(SUM((e.\"stats\"->>'cost')::numeric), 0)::bigint AS cents "
        'FROM {schema_prefix}"CollectionRuleFire" f '
        'JOIN {schema_prefix}"AgentGraphExecution" e '
        'ON e."id" = f."runId" AND e."userId" = f."userId" '
        'WHERE f."ruleId" = ANY($1::text[]) AND f."userId" = $2 '
        "AND f.\"at\" >= ($3::timestamptz AT TIME ZONE 'UTC') "
        'GROUP BY f."ruleId"',
        rule_ids,
        user_id,
        since,
    )
    return {
        r["rule_id"]: RuleMonthCost(runs=int(r["runs"]), cents=int(r["cents"]))
        for r in rows
    }


async def spent(tx: Any, rule: CollectionRule, now: datetime) -> float:
    """What the rule's runs over the last 30 days cost, in cents. A run still going
    counts at what its finished runs cost, or at what it has cost so far if more,
    so a burst of changes stops at the limit before any run has finished."""
    rows = await query_raw_with_schema(
        "SELECT count(*) FILTER (WHERE done)::int AS finished, "
        "COALESCE(SUM(cost) FILTER (WHERE done), 0)::float AS finished_cents, "
        "COALESCE(array_agg(cost::float) FILTER (WHERE going), ARRAY[]::float8[]) "
        "AS going "
        "FROM (SELECT COALESCE((e.\"stats\"->>'cost')::numeric, 0) AS cost, "
        f'e."executionStatus" IN {_FINISHED} AS done, '
        f'(f."status" = \'claimed\' OR e."executionStatus" NOT IN {_FINISHED}) '
        "AS going "
        'FROM {schema_prefix}"CollectionRuleFire" f '
        'LEFT JOIN {schema_prefix}"AgentGraphExecution" e '
        'ON e."id" = f."runId" AND e."userId" = f."userId" '
        'WHERE f."ruleId" = $1 AND f."userId" = $2 '
        "AND f.\"status\" IN ('claimed', 'started') "
        "AND f.\"at\" >= ($3::timestamptz AT TIME ZONE 'UTC')) runs",
        rule.id,
        rule.userId,
        now - timedelta(days=VOLUME_DAYS),
        client=tx,
    )
    found = rows[0] if rows else {}
    finished = int(found.get("finished") or 0)
    cents = float(found.get("finished_cents") or 0)
    going = [float(cost) for cost in found.get("going") or []]
    if not going:
        return cents
    if finished:
        average = cents / finished
    else:
        agent = await LibraryAgent.prisma(tx).find_first(
            where={"id": rule.libraryAgentId, "userId": rule.userId}
        )
        graph_id = agent.agentGraphId if agent else ""
        version = agent.agentGraphVersion if agent else 0
        _, average = await _recent_runs(rule.userId, graph_id, version, client=tx)
    return cents + sum(max(cost, average) for cost in going)


async def _recent_runs(
    user_id: str, graph_id: str, graph_version: int, client: Any = None
) -> tuple[int, float]:
    """How many of this version's last runs finished, and their average cost."""
    if not graph_id:
        return 0, 0.0
    rows = await query_raw_with_schema(
        "SELECT count(*)::int AS runs, COALESCE(AVG(cost), 0)::float AS average "
        "FROM (SELECT COALESCE((\"stats\"->>'cost')::numeric, 0) AS cost "
        'FROM {schema_prefix}"AgentGraphExecution" '
        'WHERE "userId" = $1 AND "agentGraphId" = $2 AND "agentGraphVersion" = $3 '
        "AND \"executionStatus\" IN ('COMPLETED', 'FAILED', 'TERMINATED') "
        "AND COALESCE((\"stats\"->>'is_dry_run')::boolean, false) = false "
        'ORDER BY "createdAt" DESC LIMIT $4) recent',
        user_id,
        graph_id,
        graph_version,
        RUNS_AVERAGED,
        client=client,
    )
    found = rows[0] if rows else {}
    return int(found.get("runs") or 0), float(found.get("average") or 0)


async def _rate(
    user_id: str,
    collection: Collection,
    spec: RuleSpec,
    field: CollectionField | None,
    value: Any,
    now: datetime,
) -> float | None:
    """Runs a day at the collection's recent pace; None where there is none to go on."""
    if spec.event == "date_reached":
        assert field is not None
        return await _dates_ahead(user_id, collection, field, spec.days or 0, now)
    if now - collection.createdAt < MIN_HISTORY:
        return None
    since = max(now - timedelta(days=VOLUME_DAYS), collection.createdAt)
    where: dict[str, Any] = {
        "collectionId": collection.id,
        "userId": user_id,
        "at": {"gte": since},
        "rowId": {"not": None},
        # A change this deep fires nothing.
        "depth": {"lt": MAX_RULE_DEPTH},
    }
    if spec.event == "row_added":
        hits = await CollectionRowChange.prisma().count(
            where={**where, "kind": "created", "writer": {"not": IMPORTED}}
        )
    else:
        changes = await CollectionRowChange.prisma().find_many(
            where={**where, "kind": {"in": ["changed", "accepted"]}},
            order=[{"at": "desc"}, {"id": "desc"}],
            take=CHANGES_READ,
        )
        name = field.name if field else None
        fields = FieldSet(stored_fields(collection.fields))
        hits = sum(event_matches(spec.event, name, value, c, fields) for c in changes)
        if len(changes) == CHANGES_READ:
            since = changes[-1].at
    if not hits:
        return None
    return hits / max((now - since).total_seconds() / 86400, 1.0)


async def _dates_ahead(
    user_id: str,
    collection: Collection,
    field: CollectionField,
    days: int,
    now: datetime,
) -> float | None:
    """A date rule runs for a row on its date plus *days*: the rows whose run
    falls in the next 30 days, a day."""
    start = now.date() - timedelta(days=days)
    end = start + timedelta(days=VOLUME_DAYS)
    params = Params(user_id, collection.id)
    query = RowQuery(
        conditions=[
            Condition(field=field.name, op="gte", value=start.isoformat()),
            Condition(field=field.name, op="lt", value=end.isoformat()),
        ]
    )
    fields = FieldSet(stored_fields(collection.fields))
    found = await query_raw_with_schema(
        'SELECT count(*)::int AS n FROM {schema_prefix}"CollectionRow" r '
        f"WHERE {where_clause(fields, query, params)}",
        *params.values,
    )
    count = int(found[0]["n"]) if found else 0
    return count / VOLUME_DAYS if count else None


_FINISHED = "('COMPLETED', 'FAILED', 'TERMINATED')"

_SOURCES: dict[VolumeBasis | None, str] = {
    "stated": "",
    "changes": " (its changes over the last 30 days)",
    "dates": " (its rows dated in the next 30 days)",
    None: "",
}


def dollars(cents: float) -> str:
    if 0 < cents < 1:
        return "under $0.01"
    return f"${cents / 100:,.2f}"


def _count(per_day: float) -> str:
    return f"{per_day:,.0f}" if per_day >= 10 else f"{per_day:.2g}"
