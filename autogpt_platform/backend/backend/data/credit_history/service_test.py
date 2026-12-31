import json
import re
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from prisma._raw_query import deserialize_raw_results
from prisma.enums import CreditTransactionType
from pydantic import ValidationError

from backend.data.credit_history.cursor import (
    ORGANIZATION_CURSOR,
    cursor_scope,
    decode_cursor,
    encode_cursor,
)
from backend.data.credit_history.service import (
    _HistoryRow,
    _to_item,
    get_credit_history,
)
from backend.data.model import CreditHistoryCharge, CreditTransactionItem
from backend.data.org_people import NamedPerson, NamedTeam
from backend.data.spend_view import SpendView


def history_row(
    key: str, execution_id: str | None = "run-1", session_id: str | None = None
) -> _HistoryRow:
    return _HistoryRow(
        id=key,
        transaction_key=key,
        page_key=key,
        has_details=True,
        amount=-50,
        transaction_time=datetime(2026, 9, 4, tzinfo=timezone.utc),
        usage_start_time=datetime(2026, 9, 3, tzinfo=timezone.utc),
        usage_execution_id=execution_id,
        usage_chat_session_id=session_id,
        usage_graph_id="graph-1",
        usage_has_block=True,
        usage_charge_amount=-100,
        usage_adjustment_amount=50,
        charges_total_count=2,
        charges=[
            CreditHistoryCharge(
                id="charge",
                amount=-100,
                charge_type="usage",
                posted_at=datetime(2026, 9, 3, tzinfo=timezone.utc),
            ),
            CreditHistoryCharge(
                id="adjustment",
                amount=50,
                charge_type="adjustment",
                posted_at=datetime(2026, 9, 4, tzinfo=timezone.utc),
            ),
        ],
    )


# The places of a page's position in the query (`queries.history_query`).
AFTER = (
    r"\(transaction_time, page_key\)\s+< \(\(\$(\d+)::timestamptz "
    r"AT TIME ZONE 'UTC'\), \$(\d+)::text\)"
)


def _bound(call, pattern: str) -> list[object]:
    """What the query a mocked read ran binds where *pattern*'s places stand."""
    sql, *arguments = call.args
    places = [int(n) for found in re.finditer(pattern, sql) for n in found.groups()]
    assert places, f"no place matches {pattern!r}"
    return [arguments[place - 1] for place in places]


# Alpha's admin and Beta's billing manager: their own charges and Alpha's in
# detail, Beta's money only.
TEAM_ADMIN = SpendView(
    user_id="viewer",
    organization_id="org-1",
    kind="teams",
    team_ids=["team-a", "team-b"],
    detail_team_ids=["team-a"],
)


@pytest.mark.asyncio
async def test_page_cursor_preserves_snapshot_and_exact_position(monkeypatch):
    query = AsyncMock(
        return_value=[history_row("execution:run-2"), history_row("execution:run-1")]
    )
    enrichment = AsyncMock(side_effect=lambda items, **kwargs: items)
    monkeypatch.setattr(
        "backend.data.credit_history.service.query_raw_with_schema", query
    )
    monkeypatch.setattr(
        "backend.data.credit_history.service.enrich_credit_history", enrichment
    )
    first = await get_credit_history("user", transaction_count_limit=1)
    assert len(first.transactions) == 1
    assert first.next_cursor
    position = decode_cursor(first.next_cursor, cursor_scope("user", None, None))
    assert position.group_id == "execution:run-2"
    assert first.snapshot_at == position.snapshot_at
    query.return_value = [history_row("execution:run-1")]
    second = await get_credit_history(
        "user", transaction_count_limit=1, cursor=first.next_cursor
    )
    call = query.call_args
    assert _bound(call, r'"userId" = \$(\d+)::text') == ["user"]
    assert _bound(call, r'"createdAt" <= \(\$(\d+)::timestamptz') == [
        position.snapshot_at
    ]
    assert _bound(call, AFTER) == [position.transaction_time, position.group_id]
    assert _bound(call, r"LIMIT \$(\d+)::int") == [2]
    assert second.next_cursor is None
    assert second.snapshot_at == first.snapshot_at
    assert enrichment.call_args.kwargs == {
        "user_id": "user",
        "organization_id": None,
        "names_everywhere": False,
    }


@pytest.mark.asyncio
async def test_org_uses_same_query_contract_and_scope(monkeypatch):
    query = AsyncMock(return_value=[history_row("execution:run-1")])
    enrichment = AsyncMock(side_effect=lambda items, **kwargs: items)
    monkeypatch.setattr(
        "backend.data.credit_history.service.query_raw_with_schema", query
    )
    monkeypatch.setattr(
        "backend.data.credit_history.service.enrich_credit_history", enrichment
    )
    ceiling = datetime(2026, 9, 5, 12, tzinfo=timezone(timedelta(hours=2)))
    result = await get_credit_history(
        "viewer",
        organization_id="org-1",
        transaction_type="USAGE",
        transaction_time_ceiling=ceiling,
        spend_view=TEAM_ADMIN,
    )
    call = query.call_args
    assert '"OrgCreditTransaction"' in call.args[0]
    assert _bound(call, r'"orgId" = \$(\d+)::text') == ["org-1"]
    assert _bound(call, r"type::text = \$(\d+)::text") == ["USAGE"]
    assert _bound(call, r"transaction_time < \(\$(\d+)::timestamptz") == [
        datetime(2026, 9, 5, 10, tzinfo=timezone.utc)
    ]
    # The reader's view picks the rows (their own and their teams') and which
    # of them they see in detail (`queries_test` pins every place).
    assert _bound(
        call, r'AND \("initiatedByUserId" = \$(\d+)::text OR "teamId" = ANY\(\$(\d+)'
    ) == ["viewer", ["team-a", "team-b"]]
    assert _bound(call, r"ANY\(\$(\d+)::text\[\]\), FALSE\) AS detailed") == [
        ["team-a"]
    ]
    assert result.transactions[0].user_id == "viewer"
    assert result.view == "teams"
    # What each charge was for, as the reader sees it in the view's organization.
    assert enrichment.call_args.kwargs["organization_id"] == "org-1"


@pytest.mark.asyncio
async def test_an_orgs_history_is_refused_without_its_readers_view(monkeypatch):
    query = AsyncMock(return_value=[])
    monkeypatch.setattr(
        "backend.data.credit_history.service.query_raw_with_schema", query
    )
    other_org = TEAM_ADMIN.model_copy(update={"organization_id": "org-2"})
    for view in (None, other_org):
        with pytest.raises(ValueError, match="reader's view"):
            await get_credit_history("viewer", organization_id="org-1", spend_view=view)
    # Nor shown as seen from another organization than the view's.
    with pytest.raises(ValueError, match="reader's view"):
        await get_credit_history(
            "viewer",
            organization_id="org-1",
            viewer_organization_id="org-2",
            spend_view=TEAM_ADMIN,
        )
    query.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_charge_without_details_keeps_its_money_and_nothing_it_was_for(
    monkeypatch,
):
    hidden = history_row("execution:run-secret", "run-secret").model_copy(
        update={
            "page_key": "5f3a",
            "has_details": False,
            "initiated_by_user_id": "colleague",
            "team_id": "team-a",
        }
    )
    hidden.charges[0].block_name = "AITextGeneratorBlock"
    hidden.charges[0].node_execution_id = "node-secret"
    shown = history_row("execution:run-mine", "run-mine").model_copy(
        update={"initiated_by_user_id": "viewer", "team_id": "team-a"}
    )
    monkeypatch.setattr(
        "backend.data.credit_history.service.query_raw_with_schema",
        AsyncMock(return_value=[hidden, shown]),
    )
    enrichment = AsyncMock(
        side_effect=lambda items, **kwargs: [
            item.model_copy(update={"agent_name": "Weekly notes"}) for item in items
        ]
    )
    monkeypatch.setattr(
        "backend.data.credit_history.service.enrich_credit_history", enrichment
    )
    monkeypatch.setattr(
        "backend.data.org_people.named_people",
        AsyncMock(
            return_value={
                "colleague": NamedPerson(name="Alex", is_member=True),
                "viewer": NamedPerson(name="Sam", is_member=True),
            }
        ),
    )
    monkeypatch.setattr(
        "backend.data.org_people.named_teams",
        AsyncMock(return_value={"team-a": NamedTeam(name="Alpha", is_private=True)}),
    )

    page = await get_credit_history(
        "viewer", organization_id="org-1", spend_view=TEAM_ADMIN
    )

    withheld, mine = page.transactions
    # Only the charge they see in detail is enriched with what it was for.
    (enriched,) = enrichment.await_args.args[0]
    assert enriched.usage_execution_id == "run-mine"
    assert mine.description == "Weekly notes" and not mine.details_hidden
    assert (mine.initiated_by_name, mine.initiated_by_you) == ("Sam", True)
    assert withheld.details_hidden
    assert (withheld.initiated_by_name, withheld.team_name) == ("Alex", "Alpha")
    assert withheld.team_is_private
    assert not withheld.initiated_by_you
    assert (withheld.amount, withheld.usage_charge_amount) == (-50, -100)
    assert withheld.description == "Workflow run"
    assert withheld.id == withheld.transaction_key == "charge:5f3a"
    dumped = withheld.model_dump_json()
    for secret in ("run-secret", "graph-1", "AITextGeneratorBlock", "node-secret"):
        assert secret not in dumped


@pytest.mark.asyncio
async def test_a_row_that_doesnt_say_its_reader_sees_details_is_withheld(
    monkeypatch,
):
    """Withheld unless the query says otherwise: one that left the column out
    would show nothing it was for."""
    # An organization's page key is a hash of the group's id.
    unsaid = _HistoryRow.model_validate(
        history_row("execution:run-unsaid", "run-unsaid").model_dump(
            exclude={"has_details"}
        )
        | {"page_key": "5f3a"}
    )
    enrichment = AsyncMock(side_effect=lambda items, **kwargs: items)
    monkeypatch.setattr(
        "backend.data.credit_history.service.query_raw_with_schema",
        AsyncMock(return_value=[unsaid]),
    )
    monkeypatch.setattr(
        "backend.data.credit_history.service.enrich_credit_history", enrichment
    )
    monkeypatch.setattr(
        "backend.data.credit_history.service.name_people_and_teams",
        AsyncMock(side_effect=lambda items, *args: items),
    )

    page = await get_credit_history(
        "viewer", organization_id="org-1", spend_view=TEAM_ADMIN
    )

    (item,) = page.transactions
    assert item.details_hidden
    assert "run-unsaid" not in item.model_dump_json()
    assert enrichment.await_args.args[0] == []


@pytest.mark.asyncio
async def test_each_enriched_charge_goes_back_to_its_own_row(monkeypatch):
    """Whatever order enrichment answers in."""
    first, second = history_row("execution:run-1", "run-1"), history_row(
        "execution:run-2", "run-2"
    )
    monkeypatch.setattr(
        "backend.data.credit_history.service.query_raw_with_schema",
        AsyncMock(return_value=[first, second]),
    )

    async def enrich_in_reverse(items, **kwargs):
        return [
            item.model_copy(update={"agent_name": f"Workflow of {item.id}"})
            for item in reversed(items)
        ]

    monkeypatch.setattr(
        "backend.data.credit_history.service.enrich_credit_history",
        enrich_in_reverse,
    )

    page = await get_credit_history("user")

    assert [(item.id, item.agent_name) for item in page.transactions] == [
        ("execution:run-1", "Workflow of execution:run-1"),
        ("execution:run-2", "Workflow of execution:run-2"),
    ]


@pytest.mark.asyncio
async def test_viewer_context_does_not_switch_the_wallet(monkeypatch):
    query = AsyncMock(
        return_value=[history_row("execution:run-2"), history_row("execution:run-1")]
    )
    enrichment = AsyncMock(side_effect=lambda items, **kwargs: items)
    monkeypatch.setattr(
        "backend.data.credit_history.service.query_raw_with_schema", query
    )
    monkeypatch.setattr(
        "backend.data.credit_history.service.enrich_credit_history", enrichment
    )
    page = await get_credit_history(
        "user", transaction_count_limit=1, viewer_organization_id="current-context"
    )
    call = query.call_args
    assert '"CreditTransaction"' in call.args[0]
    assert _bound(call, r'"userId" = \$(\d+)::text') == ["user"]
    enrichment.assert_awaited_once_with(
        page.transactions,
        user_id="user",
        organization_id="current-context",
        names_everywhere=False,
    )
    assert page.next_cursor
    decode_cursor(page.next_cursor, cursor_scope("user", None, None))


@pytest.mark.asyncio
async def test_a_personal_wallet_binds_no_readers_view(monkeypatch):
    """Its owner's alone: a view passed along with it picks nothing, and its
    query has no place for one."""
    query = AsyncMock(return_value=[history_row("execution:run-1")])
    monkeypatch.setattr(
        "backend.data.credit_history.service.query_raw_with_schema", query
    )
    monkeypatch.setattr(
        "backend.data.credit_history.service.enrich_credit_history",
        AsyncMock(side_effect=lambda items, **kwargs: items),
    )

    page = await get_credit_history("viewer", spend_view=TEAM_ADMIN)

    sql, *arguments = query.call_args.args
    assert '"CreditTransaction"' in sql
    # Its owner, the snapshot and the page size: nothing of a reader's.
    assert len(arguments) == 3
    assert "$4" not in sql
    assert page.view is None


@pytest.mark.asyncio
async def test_an_org_cursor_from_before_its_pages_were_hashed_is_refused(
    monkeypatch,
):
    """It holds a group's own id where the page keys are now hashes of them,
    so it would skip or repeat the charges sharing its time."""
    query = AsyncMock(
        return_value=[history_row("execution:run-2"), history_row("execution:run-1")]
    )
    monkeypatch.setattr(
        "backend.data.credit_history.service.query_raw_with_schema", query
    )
    monkeypatch.setattr(
        "backend.data.credit_history.service.enrich_credit_history",
        AsyncMock(side_effect=lambda items, **kwargs: items),
    )
    monkeypatch.setattr(
        "backend.data.credit_history.service.name_people_and_teams",
        AsyncMock(side_effect=lambda items, *args: items),
    )

    async def read(**params):
        return await get_credit_history(
            "viewer", organization_id="org-1", spend_view=TEAM_ADMIN, **params
        )

    page = await read(transaction_count_limit=1)
    assert page.next_cursor
    position = decode_cursor(
        page.next_cursor, cursor_scope("viewer", "org-1", None), ORGANIZATION_CURSOR
    )
    old = encode_cursor(
        position.model_copy(update={"version": 1, "group_id": "execution:run-2"})
    )
    with pytest.raises(ValueError, match="Invalid credit history cursor"):
        await read(cursor=old)
    query.assert_awaited_once()
    # Its pages go on from the cursor it gave.
    await read(cursor=page.next_cursor)
    assert _bound(query.call_args, AFTER)[1] == position.group_id


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, -1, 1001])
async def test_invalid_page_limit_is_rejected_before_query(limit):
    with pytest.raises(ValueError, match="Transaction count limit"):
        await get_credit_history("user", transaction_count_limit=limit)


@pytest.mark.parametrize(
    "execution_id,session_id,activity,description",
    [
        ("run-1", None, "agent_run", "Workflow run"),
        (None, "chat", "copilot_tools", "Expert tool use"),
        (None, None, "block_usage", "Block usage"),
    ],
)
def test_usage_types_are_not_mislabelled(
    execution_id, session_id, activity, description
):
    item = _to_item(history_row("id", execution_id, session_id), "user")
    assert item.activity_type == activity
    assert item.description == description
    assert (
        item.amount
        == item.usage_charge_amount
        + item.usage_fee_amount
        + item.usage_adjustment_amount
    )
    assert not item.charges_truncated


def test_top_up_refund_is_negative_wallet_movement():
    row = history_row("payment-id", None).model_copy(
        update={"transaction_type": CreditTransactionType.REFUND}
    )
    item = _to_item(row, "user")
    assert item.activity_type == "other"
    assert item.description == "Top-up refunded"
    assert item.transaction_key == "payment-id"
    assert item.amount == -50


def test_added_model_fields_preserve_legacy_construction():
    item = CreditTransactionItem(
        user_id="user", transaction_key="payment-id", amount=100
    )
    assert item.charges == []
    assert item.related_executions == []
    assert item.library_agent_id is None
    assert not item.execution_available


@pytest.mark.parametrize(
    "is_reset,expected",
    [(True, "Daily limit reset"), (False, "Credit usage")],
)
def test_reason_only_usage_does_not_invent_a_block(is_reset, expected):
    row = history_row("transaction:key", None).model_copy(
        update={"usage_has_block": False, "usage_is_daily_reset": is_reset}
    )
    item = _to_item(row, "user")
    assert item.activity_type == "other"
    assert item.description == expected
    assert "usage_has_block" not in item.model_dump()
    assert "usage_is_daily_reset" not in item.model_dump()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,expected",
    [("Research digest", "Research digest"), (None, "Workflow unavailable")],
)
async def test_legacy_description_uses_safe_enriched_name(monkeypatch, name, expected):
    monkeypatch.setattr(
        "backend.data.credit_history.service.query_raw_with_schema",
        AsyncMock(return_value=[history_row("execution:run")]),
    )

    async def enrich(items, **kwargs):
        return [item.model_copy(update={"agent_name": name}) for item in items]

    monkeypatch.setattr(
        "backend.data.credit_history.service.enrich_credit_history", enrich
    )
    result = await get_credit_history("user")
    assert result.transactions[0].description == expected


def test_raw_query_dates_are_unambiguously_utc():
    row = history_row("execution:run").model_copy(
        update={"transaction_time": datetime(2026, 9, 5, 10)}
    )
    row.charges[0].posted_at = datetime(2026, 9, 5, 9)
    item = _to_item(row, "user")
    assert item.transaction_time == datetime(2026, 9, 5, 10, tzinfo=timezone.utc)
    assert item.charges[0].posted_at == datetime(2026, 9, 5, 9, tzinfo=timezone.utc)


@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("populated", [False, True])
def test_prisma_raw_json_charges_are_parsed_at_the_history_boundary(
    serialized, populated
):
    charges = (
        [charge.model_dump(mode="json") for charge in history_row("run").charges]
        if populated
        else []
    )
    rows = deserialize_raw_results(
        {
            "columns": ["id", "amount", "charges_total_count", "charges"],
            "types": ["string", "bigint", "int", "json"],
            "rows": [
                [
                    "execution:run",
                    "-50" if populated else "0",
                    len(charges),
                    json.dumps(charges) if serialized else charges,
                ]
            ],
        },
        model=_HistoryRow,
    )
    item = _to_item(rows[0], "user")
    assert item.charges == (history_row("run").charges if populated else [])
    assert item.amount == sum(charge.amount for charge in item.charges)
    assert item.charges_total_count == len(item.charges)
    assert not item.charges_truncated
    assert json.loads(item.model_dump_json())["charges"] == charges


@pytest.mark.parametrize("charges", ["invalid-json", "{}", '[{"id":"missing-fields"}]'])
def test_malformed_database_charges_are_not_silently_discarded(charges):
    with pytest.raises(ValidationError):
        _HistoryRow.model_validate({"charges": charges})
