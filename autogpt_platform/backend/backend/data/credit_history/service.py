from datetime import datetime, timezone
from typing import Literal

from prisma.enums import CreditTransactionType
from pydantic import Json, TypeAdapter, field_validator

from backend.data.credit_history.charge_filter import EVERY_CHARGE, ChargeFilter
from backend.data.credit_history.cursor import (
    CreditHistoryCursor,
    as_utc,
    cursor_scope,
    cursor_version,
    decode_cursor,
    encode_cursor,
)
from backend.data.credit_history.enrichment import enrich_credit_history
from backend.data.credit_history.queries import history_query
from backend.data.db import query_raw_with_schema
from backend.data.model import (
    CreditHistoryCharge,
    CreditTransactionItem,
    TransactionHistory,
)
from backend.data.org_people import name_people_and_teams
from backend.data.spend_view import SpendView


async def get_credit_history(
    user_id: str,
    transaction_count_limit: int | None = 100,
    transaction_time_ceiling: datetime | None = None,
    transaction_type: str | None = None,
    cursor: str | None = None,
    organization_id: str | None = None,
    viewer_organization_id: str | None = None,
    spend_view: SpendView | None = None,
    charges: ChargeFilter = EVERY_CHARGE,
) -> TransactionHistory:
    """Read wallet history with separately scoped viewer enrichment.

    organization_id selects the authorized org wallet; None selects user_id's
    personal wallet. viewer_organization_id scopes execution/chat visibility
    for a personal wallet; it never changes the wallet being read.

    An org wallet is read through its reader's ``spend_view``: the charges
    their role shows them, each with what it was for only where the view
    gives them that (`backend.data.spend_view`), in the view's organization.
    A personal wallet is its owner's alone.

    *charges* leaves some of those out. A personal wallet's are all one
    person's, in no team, so it takes no team or person.
    """
    limit = transaction_count_limit if transaction_count_limit is not None else 100
    if not 1 <= limit <= 1000:
        raise ValueError("Transaction count limit must be between 1 and 1000")
    if transaction_type is not None:
        CreditTransactionType(transaction_type)
    view = _view_of(organization_id, viewer_organization_id, spend_view)
    if view is None and charges.by_team_or_person:
        raise ValueError("Only an organization's charges have a team and a person")
    scope = cursor_scope(user_id, organization_id, transaction_type, charges.key)
    version = cursor_version(organization_id)
    position = decode_cursor(cursor, scope, version) if cursor is not None else None
    snapshot = position.snapshot_at if position else datetime.now(timezone.utc)
    ceiling = as_utc(transaction_time_ceiling) if transaction_time_ceiling else None
    query, arguments = history_query(
        view,
        owner=view.organization_id if view is not None else user_id,
        snapshot=snapshot,
        limit=limit + 1,
        transaction_type=transaction_type,
        after=(position.transaction_time, position.group_id) if position else None,
        before=ceiling,
        charges=charges,
    )
    rows = await query_raw_with_schema(query, *arguments, model=_HistoryRow)
    page = rows[:limit]
    transactions = await _detailed(
        page,
        user_id,
        view.organization_id if view is not None else viewer_organization_id,
        names_everywhere=view is not None and view.details_everywhere,
    )
    if view is not None:
        transactions = await name_people_and_teams(
            transactions, view.user_id, view.organization_id
        )
    has_more = len(rows) > limit
    last = rows[limit - 1] if has_more else None
    return TransactionHistory(
        transactions=transactions,
        snapshot_at=as_utc(snapshot),
        next_transaction_time=as_utc(last.transaction_time) if last else None,
        next_cursor=(
            encode_cursor(
                CreditHistoryCursor(
                    version=version,
                    snapshot_at=snapshot,
                    transaction_time=as_utc(last.transaction_time),
                    group_id=last.page_key,
                    scope=scope,
                )
            )
            if last is not None
            else None
        ),
        view=view.kind if view is not None else None,
    )


def _view_of(
    organization_id: str | None,
    viewer_organization_id: str | None,
    spend_view: SpendView | None,
) -> SpendView | None:
    """The view an organization's wallet is read through, whose organization
    the history then reads and shows each charge in; None for a personal
    wallet, its owner's alone. Every organization named must be the view's."""
    if organization_id is None:
        return None
    if (
        spend_view is None
        or spend_view.organization_id != organization_id
        or viewer_organization_id not in (None, organization_id)
    ):
        raise ValueError("An organization's history is read through its reader's view")
    return spend_view


async def _detailed(
    rows: list["_HistoryRow"],
    user_id: str,
    organization_id: str | None,
    names_everywhere: bool,
) -> list[CreditTransactionItem]:
    """Each row as an item, enriched with what it was for where its reader
    sees that, and without it where they don't."""
    items = [_to_item(row, user_id) for row in rows]
    shown = await enrich_credit_history(
        [item for item, row in zip(items, rows) if row.has_details],
        user_id=user_id,
        organization_id=organization_id,
        names_everywhere=names_everywhere,
    )
    # Each enriched item back to its own row, by id: enrichment answers for the
    # charges it was given, in whatever order.
    enriched = {item.id: item for item in shown}
    result: list[CreditTransactionItem] = []
    for item, row in zip(items, rows):
        if not row.has_details:
            result.append(_without_details(item, row.page_key))
            continue
        item = enriched.get(item.id, item)
        if item.activity_type == "agent_run":
            item.description = item.agent_name or "Workflow unavailable"
        result.append(item)
    return result


def _without_details(
    item: CreditTransactionItem, page_key: str
) -> CreditTransactionItem:
    """The money of a charge whose reader doesn't see what it was for: no
    workflow, steps, run or chat, and only what identifies none of them
    (`backend.data.spend_view`). A usage group's own id names its run or
    chat, so the item takes the key its page is ordered by instead."""
    key = f"charge:{page_key}"
    return item.model_copy(
        update={
            "id": key,
            "transaction_key": key,
            "usage_graph_id": None,
            "usage_execution_id": None,
            "usage_chat_session_id": None,
            "charges": [
                charge.model_copy(
                    update={"block_name": None, "node_execution_id": None}
                )
                for charge in item.charges
            ],
            "details_hidden": True,
        }
    )


class _HistoryRow(CreditTransactionItem):
    user_id: str = ""
    usage_has_block: bool = False
    usage_is_daily_reset: bool = False
    page_key: str = ""
    # Withheld unless the query says the reader sees what it was for.
    has_details: bool = False

    @field_validator("charges", mode="before")
    @classmethod
    def parse_charges(cls, value: object) -> list[CreditHistoryCharge]:
        # Prisma's typed raw-query decoder serializes JSON columns to strings.
        return _HISTORY_CHARGES.validate_python(value)


def _to_item(row: _HistoryRow, user_id: str) -> CreditTransactionItem:
    activity_type: Literal["agent_run", "copilot_tools", "block_usage", "other"] = (
        "other"
    )
    description = _TRANSACTION_DESCRIPTIONS[row.transaction_type]
    if row.transaction_type == CreditTransactionType.USAGE:
        if row.usage_chat_session_id:
            activity_type, description = "copilot_tools", "Expert tool use"
        elif row.usage_execution_id:
            activity_type, description = "agent_run", "Workflow run"
        elif row.usage_has_block:
            activity_type, description = "block_usage", "Block usage"
        else:
            description = (
                "Daily limit reset" if row.usage_is_daily_reset else "Credit usage"
            )
    return CreditTransactionItem(
        **row.model_dump(
            exclude={
                "user_id",
                "activity_type",
                "description",
                "charges_truncated",
                "transaction_time",
                "usage_start_time",
                "charges",
                "usage_has_block",
                "usage_is_daily_reset",
                "page_key",
                "has_details",
            }
        ),
        user_id=user_id,
        activity_type=activity_type,
        description=description,
        transaction_time=as_utc(row.transaction_time),
        usage_start_time=as_utc(row.usage_start_time),
        charges=[
            charge.model_copy(update={"posted_at": as_utc(charge.posted_at)})
            for charge in row.charges
        ],
        charges_truncated=row.charges_total_count > len(row.charges),
    )


_TRANSACTION_DESCRIPTIONS = {
    CreditTransactionType.TOP_UP: "Credits added",
    CreditTransactionType.USAGE: "Usage",
    CreditTransactionType.GRANT: "Credits granted",
    CreditTransactionType.REFUND: "Top-up refunded",
    CreditTransactionType.CARD_CHECK: "Card verification",
    CreditTransactionType.SUBSCRIPTION: "Subscription payment",
}

_HISTORY_CHARGES = TypeAdapter(
    list[CreditHistoryCharge] | Json[list[CreditHistoryCharge]]
)
