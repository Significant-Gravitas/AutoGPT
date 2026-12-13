import re

from backend.data.spend_view import SpendView

_HISTORY_QUERY = """
WITH wallet AS (
    SELECT "transactionKey", "createdAt", amount, type::text AS transaction_type,
           metadata, __PEOPLE__
    FROM {schema_prefix}__LEDGER__
    WHERE __OWNER__ = $1 AND "isActive" = TRUE
      AND "createdAt" <= ($2::timestamptz AT TIME ZONE 'UTC')
      AND ($3::text IS NULL OR type::text = $3::text)__READER__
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
    WHERE ($4::timestamptz IS NULL
           OR (transaction_time, page_key) < (($4::timestamptz AT TIME ZONE 'UTC'), $5::text))
      AND ($6::timestamptz IS NULL
           OR transaction_time < ($6::timestamptz AT TIME ZONE 'UTC'))
    ORDER BY transaction_time DESC, page_key DESC
    LIMIT $7::int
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
# those they see in detail: their own always. Its arguments are named here
# (`:reader` and the rest) and bound after the seven every wallet's query
# takes (`history_query`). Rows that aren't charges hold nothing to withhold.
# Pages are keyed by a hash of each group's id, since a usage group's id names
# its run or chat, which a reader without its details doesn't get.
_ORGANIZATION = {
    "__LEDGER__": '"OrgCreditTransaction"',
    "__OWNER__": '"orgId"',
    "__PEOPLE__": """"initiatedByUserId" AS initiated_by, "teamId" AS team_id,
           COALESCE(type::text <> 'USAGE' OR :details_everywhere::boolean
                    OR "initiatedByUserId" = :reader::text
                    OR "teamId" = ANY(:detail_teams::text[]), FALSE) AS detailed""",
    "__READER__": """
      AND (:every_charge::boolean
           OR (type::text = 'USAGE'
               AND ("initiatedByUserId" = :reader::text
                    OR "teamId" = ANY(:teams::text[]))))""",
    "__PAGE_KEY__": "md5(group_id)",
}

# A name in the query (`:reader`), never the second colon of a cast (`::text`).
_NAME = re.compile(r"(?<!:):([a-z_]+)\b")


def history_query(view: SpendView | None) -> tuple[str, list[object]]:
    """The history query of a personal wallet (no *view*) or of an
    organization's, read through *view*, and the arguments it binds after the
    seven every wallet's query takes: each in the place its name holds."""
    if view is None:
        return _with(_PERSONAL), []
    arguments: dict[str, object] = {
        "every_charge": view.every_charge,
        "reader": view.user_id,
        "teams": view.team_ids,
        "details_everywhere": view.details_everywhere,
        "detail_teams": view.detail_team_ids,
    }
    places = {name: f"${number}" for number, name in enumerate(arguments, start=8)}
    query = _NAME.sub(lambda name: places[name.group(1)], _with(_ORGANIZATION))
    return query, list(arguments.values())


def _with(parts: dict[str, str]) -> str:
    query = _HISTORY_QUERY
    for placeholder, text in parts.items():
        query = query.replace(placeholder, text)
    return query
