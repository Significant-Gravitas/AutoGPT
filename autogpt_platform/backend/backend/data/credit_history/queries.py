import re
from datetime import datetime

from backend.data.spend_view import SpendView

_HISTORY_QUERY = """
WITH wallet AS (
    SELECT "transactionKey", "createdAt", amount, type::text AS transaction_type,
           metadata, __PEOPLE__
    FROM {schema_prefix}__LEDGER__
    WHERE __OWNER__ = :owner::text AND "isActive" = TRUE
      AND "createdAt" <= (:snapshot::timestamptz AT TIME ZONE 'UTC')__TYPE____READER__
), scoped AS (
    -- Chat usage names its session; rows written before that carried it as a
    -- "copilot-session-<id>" graph execution id.
    SELECT *,
        CASE WHEN metadata->>'graph_exec_id' LIKE 'copilot-session-%' THEN NULL
             ELSE NULLIF(metadata->>'graph_exec_id', '') END AS execution_id,
        COALESCE(
            NULLIF(metadata->>'chat_session_id', ''),
            CASE WHEN metadata->>'graph_exec_id' LIKE 'copilot-session-%'
                 THEN substr(metadata->>'graph_exec_id', length('copilot-session-') + 1)
            END) AS chat_session_id
    FROM wallet
), classified AS MATERIALIZED (
    SELECT *,
        CASE WHEN transaction_type = 'USAGE' AND execution_id IS NOT NULL
             THEN 'execution:' || execution_id
             WHEN transaction_type = 'USAGE' AND chat_session_id IS NOT NULL
             THEN 'chat:' || chat_session_id
             ELSE 'transaction:' || "transactionKey" END AS group_id,
        CASE WHEN transaction_type != 'USAGE' THEN 'transaction'
             WHEN metadata->'input' ? 'reconciled_delta' THEN 'adjustment'
             WHEN metadata->'input'->>'charge' = 'Execution Cost' THEN 'execution_fee'
             ELSE 'usage' END AS charge_type
    FROM scoped
), heads AS (
    SELECT group_id AS id, __PAGE_KEY__ AS page_key,
        MAX("createdAt") AS transaction_time
    FROM classified
    GROUP BY group_id
), page AS (
    SELECT * FROM heads
    WHERE TRUE__AFTER____BEFORE__
    ORDER BY transaction_time DESC, page_key DESC
    LIMIT :limit::int
), selected AS MATERIALIZED (
    SELECT classified.*
    FROM classified INNER JOIN page ON page.id = classified.group_id
), grouped AS (
    SELECT group_id AS id,
        CASE WHEN group_id LIKE 'transaction:%' THEN MAX("transactionKey")
             ELSE group_id END AS transaction_key,
        MAX("createdAt") AS transaction_time,
        MIN("createdAt") AS usage_start_time,
        MAX(transaction_type) AS transaction_type,
        SUM(amount)::bigint AS amount,
        MAX(CASE WHEN transaction_type = 'USAGE' AND chat_session_id IS NULL
                 THEN NULLIF(metadata->>'graph_id', '') END) AS usage_graph_id,
        MAX(CASE WHEN transaction_type = 'USAGE'
                 THEN execution_id END) AS usage_execution_id,
        MAX(CASE WHEN transaction_type = 'USAGE'
                 THEN chat_session_id END) AS usage_chat_session_id,
        COUNT(DISTINCT CASE WHEN transaction_type = 'USAGE'
                           THEN NULLIF(metadata->>'node_exec_id', '') END)::int
            AS usage_node_count,
        BOOL_OR(NULLIF(metadata->>'block_id', '') IS NOT NULL
                OR NULLIF(metadata->>'block', '') IS NOT NULL) AS usage_has_block,
        BOOL_OR(COALESCE(metadata->>'reason', '') = 'CoPilot daily rate limit reset')
            AS usage_is_daily_reset,
        COALESCE(SUM(amount) FILTER (WHERE charge_type = 'usage'), 0)::bigint
            AS usage_charge_amount,
        COALESCE(SUM(amount) FILTER (WHERE charge_type = 'execution_fee'), 0)::bigint
            AS usage_fee_amount,
        COALESCE(SUM(amount) FILTER (WHERE charge_type = 'adjustment'), 0)::bigint
            AS usage_adjustment_amount,
        COUNT(*)::int AS charges_total_count,
        MAX(initiated_by) AS initiated_by_user_id,
        MAX(team_id) AS team_id,
        BOOL_AND(detailed) AS has_details
    FROM selected
    GROUP BY group_id
), selected_entries AS (
    SELECT selected.*, ROW_NUMBER() OVER (
        PARTITION BY group_id ORDER BY "createdAt", "transactionKey"
    ) AS entry_number
    FROM selected
), details AS (
    SELECT group_id, jsonb_agg(jsonb_build_object(
        'id', "transactionKey",
        'posted_at', "createdAt",
        'amount', amount,
        'charge_type', charge_type,
        'block_name', LEFT(metadata->>'block', 200),
        'node_execution_id', metadata->>'node_exec_id'
    ) ORDER BY "createdAt", "transactionKey") AS charges
    FROM selected_entries WHERE entry_number <= 100
    GROUP BY group_id
)
SELECT grouped.*, page.page_key, COALESCE(details.charges, '[]'::jsonb) AS charges
FROM grouped
INNER JOIN page ON page.id = grouped.id
LEFT JOIN details ON details.group_id = grouped.id
ORDER BY grouped.transaction_time DESC, page.page_key DESC
"""

# A personal wallet's rows are all its owner's, in no team.
_PERSONAL = {
    "__LEDGER__": '"CreditTransaction"',
    "__OWNER__": '"userId"',
    "__PEOPLE__": "NULL::text AS initiated_by, NULL::text AS team_id, TRUE AS detailed",
    "__READER__": "",
    "__PAGE_KEY__": "group_id",
}

# An organization's wallet holds every member's charges, so its reader's view
# (`backend.data.spend_view.SpendView`) picks the rows they see, and which of
# those they see in detail: their own always. Its arguments are named, as all
# the query's are (`:reader` and the rest), and bound by `history_query`.
# Rows that aren't charges hold nothing to withhold.
# Pages are keyed by a hash of each group's id, since a usage group's id names
# its run or chat, which a reader without its details doesn't get.
_ORGANIZATION = {
    "__LEDGER__": '"OrgCreditTransaction"',
    "__OWNER__": '"orgId"',
    "__PEOPLE__": """"initiatedByUserId" AS initiated_by, "teamId" AS team_id,
           COALESCE(type::text <> 'USAGE' OR :details_everywhere::boolean
                    OR "initiatedByUserId" = :reader::text
                    OR "teamId" = ANY(:detail_teams::text[]), FALSE) AS detailed""",
    "__PAGE_KEY__": "md5(group_id)",
}

# Which of the organization's rows the reader sees: every one, with no filter;
# or their own charges and their teams', found by the ledger's indexes on
# those columns within the organization. The two are separate queries rather
# than one filter that also asks "or every charge?", which a plan made for any
# reader would have to answer by reading the whole ledger.
_EVERY_CHARGE = ""
_THEIR_CHARGES = """
      AND type::text = 'USAGE'
      AND ("initiatedByUserId" = :reader::text OR "teamId" = ANY(:teams::text[]))"""

# The filters a read asks for, each only when it asks for it: a filter left
# in to be switched off by an argument ("is it null, or ...?") would have a
# plan made for any read guess wrong how many rows it keeps, and join them as
# if there were next to none.
_TYPE = """
      AND type::text = :transaction_type::text"""
_AFTER = """
      AND (transaction_time, page_key)
          < ((:after_time::timestamptz AT TIME ZONE 'UTC'), :after_key::text)"""
_BEFORE = """
      AND transaction_time < (:before::timestamptz AT TIME ZONE 'UTC')"""

# A name in the query (`:reader`), never the second colon of a cast (`::text`).
_NAME = re.compile(r"(?<!:):([a-z_]+)\b")


def history_query(
    view: SpendView | None,
    *,
    owner: str,
    snapshot: datetime,
    limit: int,
    transaction_type: str | None = None,
    after: tuple[datetime, str] | None = None,
    before: datetime | None = None,
) -> tuple[str, list[object]]:
    """The history query of *owner*'s wallet, a personal one (no *view*) or an
    organization's read through *view*, as of *snapshot*: *limit* groups of
    *transaction_type* only if given, after the page position *after* and
    before the time *before* if given. With the arguments it binds, each in
    the place its name holds, in the order the names first appear, and only
    those it names."""
    values: dict[str, object] = {
        "owner": owner,
        "snapshot": snapshot,
        "limit": limit,
        "transaction_type": transaction_type,
        "after_time": after[0] if after else None,
        "after_key": after[1] if after else None,
        "before": before,
    }
    parts = dict(_PERSONAL)
    if view is not None:
        values |= {
            "reader": view.user_id,
            "teams": view.team_ids,
            "details_everywhere": view.details_everywhere,
            "detail_teams": view.detail_team_ids,
        }
        parts = _ORGANIZATION | {
            "__READER__": _EVERY_CHARGE if view.every_charge else _THEIR_CHARGES
        }
    parts |= {
        "__TYPE__": _TYPE if transaction_type is not None else "",
        "__AFTER__": _AFTER if after else "",
        "__BEFORE__": _BEFORE if before is not None else "",
    }
    places: dict[str, str] = {}

    def place(name: re.Match[str]) -> str:
        return places.setdefault(name.group(1), f"${1 + len(places)}")

    query = _NAME.sub(place, _with(parts))
    return query, [values[name] for name in places]


def _with(parts: dict[str, str]) -> str:
    query = _HISTORY_QUERY
    for placeholder, text in parts.items():
        query = query.replace(placeholder, text)
    return query
