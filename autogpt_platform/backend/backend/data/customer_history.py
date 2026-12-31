"""What was done for one customer, for AutoGPT's staff: the history of a team
organization's plan, and of a setup that waits for its buyer, from the ``AuditLog``
rows those changes write (``org_plan_admin``, ``org_customer_setup``,
``org_access``, ``organization_access``).

Those rows name staff and accounts by id and hold no address. A buyer is never named
here; staff are. What staff wrote about an account or a payment is left out.
"""

import asyncio
from datetime import datetime
from typing import Any, Literal, TypeVar

from prisma.models import AuditLog, User
from pydantic import BaseModel, Field, ValidationError

from backend.data.db import query_raw_with_schema
from backend.data.org_access import AUDIT_ENTITY as ACCOUNT_ACCESS
from backend.data.org_customer_setup import ACCESS_NOTE
from backend.data.org_customer_setup import AUDIT_ENTITY as SETUP
from backend.util.exceptions import NotFoundError

T = TypeVar("T", bound=BaseModel)

# The newest rows a history is made of. A customer has a few a year.
MOST_ROWS = 500

HistoryStep = Literal[
    "set_up",
    "setup_changed",
    "setup_moved",
    "setup_canceled",
    # The buyer's own: they signed in and have the setup; their organization has
    # what it gives.
    "buyer_signed_in",
    "started",
    "plan_changed",
    "credits_added",
    # For the buyer's account, with the team organizations they own.
    "turned_on_for_buyer",
    "turned_off_for_buyer",
    "turned_on",
    "turned_off",
]
_SETUP_STEPS: dict[str, HistoryStep] = {
    "org_customer_setup.create": "set_up",
    "org_customer_setup.change": "setup_changed",
    "org_customer_setup.move": "setup_moved",
    "org_customer_setup.cancel": "setup_canceled",
    "org_customer_setup.claim": "buyer_signed_in",
    "org_customer_setup.apply": "started",
}
_ACCOUNT_STEPS: dict[str, HistoryStep] = {
    "org_access.grant": "turned_on_for_buyer",
    "org_access.revoke": "turned_off_for_buyer",
}
_ORGANIZATION_STEPS: dict[str, HistoryStep] = {
    "org_plan.set": "plan_changed",
    "org_credits.grant": "credits_added",
    "organization_access.grant": "turned_on",
    "organization_access.revoke": "turned_off",
}
_STEPS = _SETUP_STEPS | _ACCOUNT_STEPS | _ORGANIZATION_STEPS
# Rows of one transaction can have one time. Then this is the order they are written in.
_WRITTEN_BEFORE = ("org_customer_setup.create", "org_plan.set", "org_credits.grant")
_WRITTEN_LAST = ("org_customer_setup.apply", "org_customer_setup.cancel")
_THE_BUYERS: tuple[HistoryStep, ...] = ("buyer_signed_in", "started")


class HistoryPlan(BaseModel):
    # As it was recorded: a newer server may have saved one this one doesn't know.
    tier: str
    seats: int
    ends_at: datetime | None = None
    status: str = "active"
    note: str | None = None


class HistorySetup(BaseModel):
    """What was sold, as a setup was saved with it."""

    tier: str
    seats: int
    ends_at: datetime | None = None
    credits: int | None = None


class HistoryCredits(BaseModel):
    amount: int
    reference: str


class HistoryEntry(BaseModel):
    id: str
    at: datetime
    step: HistoryStep
    by_user_id: str | None = Field(
        description="The member of staff. Null for what the buyer did."
    )
    by_name: str | None = Field(
        description="Their name, or their address without one. Null once their "
        "account is gone."
    )
    setup_id: str | None = Field(default=None, description="The setup it is about.")
    setup: HistorySetup | None = Field(
        default=None, description="What the setup gives, when it is saved or changed."
    )
    plan_before: HistoryPlan | None = None
    plan_after: HistoryPlan | None = Field(
        default=None, description="Also what the organization started with."
    )
    credits: HistoryCredits | None = Field(
        default=None, description="Also what the organization started with."
    )
    created: bool | None = Field(
        default=None,
        description="Whether the organization was made by the setup it started with.",
    )
    buyer_signs_in_with: list[str] = Field(
        default=[],
        description="How the buyer who signed in can sign in now; `credential` is a "
        "password.",
    )


class CustomerHistory(BaseModel):
    entries: list[HistoryEntry] = Field(description="Newest first.")
    is_whole: bool = Field(description="Whether older entries were left out.")


async def history_of_organization(org_id: str) -> CustomerHistory:
    """What was done to the plan, credits and access of *org_id*, and to the setups it
    was given.

    Raises:
        NotFoundError: there is no such team organization.
    """
    if not await query_raw_with_schema(_IS_A_TEAM_ORGANIZATION, org_id):
        raise NotFoundError(f"Organization #{org_id} not found")
    given = await AuditLog.prisma().find_many(
        where={"organizationId": org_id, "action": "org_customer_setup.apply"}
    )
    own, setups = await asyncio.gather(
        _newest(
            {"organizationId": org_id, "action": {"in": list(_ORGANIZATION_STEPS)}}
        ),
        _rows_of_setups([row.entityId for row in given if row.entityId]),
    )
    return await _told([*own, *setups])


async def history_of_setup(setup_id: str) -> CustomerHistory:
    """What was done to a setup, whether it still waits or not.

    Raises:
        NotFoundError: there never was one.
    """
    rows = await _rows_of_setups([setup_id])
    if not rows:
        raise NotFoundError(f"Setup #{setup_id} not found")
    return await _told(rows)


async def _rows_of_setups(setup_ids: list[str]) -> list[AuditLog]:
    """The rows of *setup_ids*, and those that turned organizations on or off for the
    accounts that claimed them, while they waited."""
    if not setup_ids:
        return []
    rows = await _newest({"entityType": SETUP, "entityId": {"in": setup_ids}})
    found = list(rows)
    for setup_id in setup_ids:
        own = [row for row in rows if row.entityId == setup_id]
        accounts = {
            user_id for row in own if (user_id := _json(row.afterJson).get("user_id"))
        }
        if not accounts:
            continue
        ended = [
            row.createdAt
            for row in own
            if _STEPS.get(row.action) in ("started", "setup_canceled")
        ]
        since = min(row.createdAt for row in own)
        while_it_waited = {"gte": since, **({"lte": max(ended)} if ended else {})}
        found += await _newest(
            {
                "entityType": ACCOUNT_ACCESS,
                "entityId": {"in": sorted(accounts)},
                "createdAt": while_it_waited,
            }
        )
    return found


async def _newest(where: Any) -> list[AuditLog]:
    return await AuditLog.prisma().find_many(
        where=where, order=[{"createdAt": "desc"}, {"id": "desc"}], take=MOST_ROWS + 1
    )


async def _told(rows: list[AuditLog]) -> CustomerHistory:
    unique = {row.id: row for row in rows if row.action in _STEPS}
    newest = sorted(unique.values(), key=_written, reverse=True)
    shown, starts = _without_what_came_with_a_start(newest[:MOST_ROWS])
    names, methods = await asyncio.gather(
        _staff_names({row.actorUserId for row in shown}),
        _sign_in_methods(
            {
                user_id
                for row in shown
                if _STEPS[row.action] == "buyer_signed_in"
                and (user_id := _json(row.afterJson).get("user_id"))
            }
        ),
    )
    return CustomerHistory(
        entries=[_entry(row, starts.get(row.id, []), names, methods) for row in shown],
        is_whole=len(newest) <= MOST_ROWS,
    )


def _written(row: AuditLog) -> tuple[datetime, int, str]:
    if row.action in _WRITTEN_BEFORE:
        return row.createdAt, _WRITTEN_BEFORE.index(row.action), row.id
    return row.createdAt, 4 if row.action in _WRITTEN_LAST else 3, row.id


def _without_what_came_with_a_start(
    newest: list[AuditLog],
) -> tuple[list[AuditLog], dict[str, list[AuditLog]]]:
    """*newest* without the rows that belong to another: applying a setup writes the
    plan, the credits and the access it gives just before its own row, in one
    transaction and by the same member of staff, and claiming one turns organizations
    on. By the id of the start, its plan and credits."""
    starts: dict[str, list[AuditLog]] = {}
    hidden: set[str] = set()
    for index, row in enumerate(newest):
        came_with_a_setup = _json(row.afterJson).get("note") == ACCESS_NOTE
        if came_with_a_setup and _STEPS[row.action] in (
            "turned_on",
            "turned_on_for_buyer",
        ):
            hidden.add(row.id)
        if _STEPS[row.action] != "started":
            continue
        gave: list[AuditLog] = []
        for before in newest[index + 1 :]:
            if (before.organizationId, before.actorUserId) != (
                row.organizationId,
                row.actorUserId,
            ):
                continue
            if before.action in ("org_credits.grant", "org_plan.set"):
                gave.append(before)
            if before.action == "org_plan.set":
                break
        starts[row.id] = gave
        hidden |= {each.id for each in gave}
    return [row for row in newest if row.id not in hidden], starts


def _entry(
    row: AuditLog,
    gave: list[AuditLog],
    names: dict[str, str],
    methods: dict[str, list[str]],
) -> HistoryEntry:
    step = _STEPS[row.action]
    after = _json(row.afterJson)
    by = None if step in _THE_BUYERS else row.actorUserId
    entry = HistoryEntry(
        id=row.id,
        at=row.createdAt,
        step=step,
        by_user_id=by,
        by_name=names.get(by) if by else None,
        setup_id=row.entityId if row.action in _SETUP_STEPS else None,
        created=after.get("created") if step == "started" else None,
        buyer_signs_in_with=(
            methods.get(after.get("user_id", ""), [])
            if step == "buyer_signed_in"
            else []
        ),
    )
    if step in ("set_up", "setup_changed"):
        entry.setup = _read(HistorySetup, after)
    for each in [row, *gave]:
        if each.action == "org_plan.set":
            entry.plan_before = _read(HistoryPlan, _json(each.beforeJson))
            entry.plan_after = _read(HistoryPlan, _json(each.afterJson))
        if each.action == "org_credits.grant":
            entry.credits = _read(HistoryCredits, _json(each.afterJson))
    return entry


def _json(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _read(model: type[T], recorded: dict[str, Any]) -> T | None:
    """None for a row that recorded none, or another shape than today's."""
    try:
        return model.model_validate(recorded) if recorded else None
    except ValidationError:
        return None


async def _staff_names(user_ids: set[str]) -> dict[str, str]:
    users = await User.prisma().find_many(where={"id": {"in": sorted(user_ids)}})
    return {user.id: user.name or user.email for user in users}


async def _sign_in_methods(user_ids: set[str]) -> dict[str, list[str]]:
    if not user_ids:
        return {}
    rows = await query_raw_with_schema(_SIGN_IN_METHODS, sorted(user_ids))
    return {row["user_id"]: row["methods"] for row in rows}


_IS_A_TEAM_ORGANIZATION = """
    SELECT 1 FROM {schema_prefix}"Organization"
    WHERE "id" = $1 AND NOT "isPersonal" AND "deletedAt" IS NULL
"""
_SIGN_IN_METHODS = """
    SELECT "userId" AS user_id,
        array_agg(DISTINCT "providerId" ORDER BY "providerId") AS methods
    FROM {schema_prefix}"UserAuthAccount"
    WHERE "userId" = ANY($1::text[])
    GROUP BY "userId"
"""
