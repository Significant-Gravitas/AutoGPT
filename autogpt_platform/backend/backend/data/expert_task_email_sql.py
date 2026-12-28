"""The SQL Otto's task email reads tasks with (``expert_task_emails``).

A task that needs the person holds a set of items, each with a key and the
time it first appeared:

- ``card:<review id>@<parked at>``, one per approval card linked to the task
  that still waits, as Home reads it: a link waits, and its review is
  WAITING for the same call. A card is its review row: review ids repeat
  across parks, a new park writes a new row, and a card that names no call
  (an MCP tool's) is held by a link for each time the same call was
  proposed while it waited (``expert_task_cards.card_links``), so it is one
  item however many links hold it. It appeared when it was first linked
  after it was parked.
- the item its latest ``needs_you`` entry names, when that entry is a
  question or an ask in words (a sign-in, a pause, a result it cannot
  confirm). Level 1 names it (``expert_task_asks``): a question by its words,
  normalised, and the person's last own message in the chat before it was
  asked (``QUESTION_ITEM``, ``PERSON_WROTE``); an ask in words by its words
  and the person's last own message before it was logged. The same item
  asked again before they wrote is the same item, so it appeared at the
  first entry that named it. A question counts only while the chat still
  has it open: the record has caught up with the question the chat asks.

A task that finished with a result the person has not seen on Home since
holds one item, ``done:<entry id>``: the entry into DONE. A task the keeper
marked seen as it closed (nothing to show) holds none: its ``seenAt`` is its
``finishedAt``, read off the keeper's clock just before the database stamps
the entry.

A task is read only while the person can still open its chat: an active
member of its organization, which is neither deleted nor archived, and of
its team, when the chat is in one.

Each ``email_sent`` event records the keys it told. An item is untold when
no ``email_sent`` of the task recorded it and it appeared after the task's
latest Home skip (a skip counts as told for what was there); within the
lookback, it makes the task a candidate, as of when its newest untold item
appeared.
"""

from backend.copilot.expert_kickoff import EXPERT_KICKOFF_KIND
from backend.copilot.hidden_rows import HIDDEN_FROM_MODEL_KEY

EMAIL_SENT = "email_sent"

_S = "{schema_prefix}"
_AT = "::timestamptz AT TIME ZONE 'UTC'"

# A chat row the person wrote: typed by them (not an answer, a follow-up, a
# hidden row or a kickoff the platform wrote for them) and not sent by
# another session. ``signals.is_typed_by_customer`` is the keeper's rule;
# expert_task_email_items_db_test holds the two together.
PERSON_WROTE = f"""(m.role = 'user' AND coalesce(m.content, '') ~ '[^[:space:]]'
  AND m.metadata->'held_call' IS NULL
  AND m.metadata->'held_calls_answered' IS NULL
  AND (m.metadata->>'background_task_stage') IS DISTINCT FROM 'followup'
  AND (m.metadata->'{HIDDEN_FROM_MODEL_KEY}') IS DISTINCT FROM 'true'::jsonb
  AND (m.metadata->>'kind') IS DISTINCT FROM '{EXPERT_KICKOFF_KIND}'
  AND coalesce(m.metadata->>'from_session_id', '') = '')"""

_ASKED_AT = "s.metadata->'pending_question'->>'asked_at'"
# The open question of the chat ``s`` as an item key; NULL with none.
QUESTION_ITEM = f"""(SELECT 'question:' || md5(q.words || '|' || coalesce((
    SELECT max(m."createdAt")::text FROM {_S}"ChatMessage" m
    WHERE m."sessionId" = s.id AND m."createdAt" < q.at AND {PERSON_WROTE}
  ), ''))
  FROM (SELECT lower(btrim(regexp_replace(
      s.metadata->'pending_question'->>'text', '[[:space:]]+', ' ', 'g'))) AS words,
    coalesce(CASE WHEN {_ASKED_AT} ~ '^[0-9]+-[0-9]+-[0-9]+[T ][0-9]+:[0-9]+'
      THEN ({_ASKED_AT}){_AT} END, s."updatedAt") AS at) q
  WHERE q.words <> '')"""

# $1 task, $2 user, $3 the highest sequence the keeper read: what level 1
# names the item of a question or an ask in words by.
ASKS = f"""SELECT {QUESTION_ITEM} AS question,
  (SELECT max(m."createdAt")::text FROM {_S}"ChatMessage" m
    WHERE m."sessionId" = s.id AND m.sequence <= $3 AND {PERSON_WROTE}) AS wrote_at,
  (SELECT e.data->>'item' FROM {_S}"ExpertTaskEvent" e
    WHERE e."taskId" = t.id AND e.kind = 'needs_you'
    ORDER BY e.seq DESC LIMIT 1) AS logged
FROM {_S}"ExpertTask" t JOIN {_S}"ChatSession" s ON s.id = t."sessionId"
WHERE t.id = $1 AND t."userId" = $2"""

_ITEMS = f"""
SELECT 'card:' || r."nodeExecId" || '@' || r."createdAt"::text AS key,
  'card' AS kind,
  coalesce(min(l."createdAt") FILTER (WHERE l."createdAt" >= r."createdAt"),
    min(l."createdAt")) AS at,
  coalesce(nullif(min(l.data->>'headline'), ''),
    max(r.payload->'headline'->>'ask') || coalesce(' “'
      || nullif(max(r.payload->'headline'->>'object'), '') || '”', '')) AS headline
FROM {_S}"ExpertTaskLink" l
JOIN {_S}"PendingHumanReview" r
  ON r."nodeExecId" = l."refId" AND r."userId" = t."userId"
WHERE t.status = 'NEEDS_YOU' AND l."taskId" = t.id AND l.kind = 'approval'
  AND coalesce(l.state, 'waiting') = 'waiting' AND r.status = 'WAITING'
  AND (l."toolCallId" = ''
    OR coalesce(r.payload->>'tool_call_id', '') IN ('', l."toolCallId"))
GROUP BY r."nodeExecId", r."createdAt"
UNION ALL
SELECT asked.item, asked.ask, (
    SELECT min(e."createdAt") FROM {_S}"ExpertTaskEvent" e
    WHERE e."taskId" = t.id AND e.kind = 'needs_you'
      AND e.data->>'item' = asked.item), NULL
WHERE asked.item IS NOT NULL
  AND (asked.ask IS DISTINCT FROM 'question' OR asked.item = {QUESTION_ITEM})
UNION ALL
SELECT 'done:' || coalesce(entered.id, t.id), 'done',
  coalesce(entered.at, t."createdAt"), NULL
WHERE t.status = 'DONE' AND jsonb_typeof(t.result) = 'object'
  AND (t."seenAt" IS NULL OR (t."seenAt" < coalesce(entered.at, t."createdAt")
    AND t."seenAt" IS DISTINCT FROM t."finishedAt"))"""


def _latest(name: str, kind: str, status: str) -> str:
    """The task's latest event of *kind* while it is in *status*, as *name*:
    the entry of its ask, or of its finish."""
    return f"""LEFT JOIN LATERAL (
  SELECT e.id, e."createdAt" AS at, e.data->>'ask' AS ask, e.data->>'item' AS item
  FROM {_S}"ExpertTaskEvent" e
  WHERE t.status = '{status}' AND e."taskId" = t.id AND e.kind = '{kind}'
  ORDER BY e.seq DESC LIMIT 1
) {name} ON true"""


_TOLD = f"""EXISTS (
  SELECT 1 FROM {_S}"ExpertTaskEvent" sent
  WHERE sent."taskId" = t.id AND sent.kind = '{EMAIL_SENT}'
    AND sent.data->'items' @> jsonb_build_array(item.key))"""
_NOT_SKIPPED = """(t."skippedAt" IS NULL OR item.at > t."skippedAt")"""

# The person can still open the task's chat, as dev's chat access reads it
# (``tenancy._get_live_context``): an active member of its organization, and
# for a chat in a team, an active member of that team, which is not deleted.
# Work in an organization they left or were suspended from, or a team they
# were taken out of, is told no more. Nor is work in an organization that is
# deleted (``delete_org`` marks it and leaves its members as they were) or
# archived, where nothing new can start (``entitlement``'s "org_archived").
_STILL_A_MEMBER = f"""(EXISTS (
  SELECT 1 FROM {_S}"OrgMember" om
  JOIN {_S}"Organization" o ON o.id = om."orgId"
  WHERE om."orgId" = s."organizationId" AND om."userId" = t."userId"
    AND om.status = 'ACTIVE' AND o."deletedAt" IS NULL AND o."archivedAt" IS NULL)
  AND (s."teamId" IS NULL OR EXISTS (
    SELECT 1 FROM {_S}"TeamMember" tm
    JOIN {_S}"Team" team ON team.id = tm."teamId"
    WHERE tm."teamId" = s."teamId" AND tm."userId" = t."userId"
      AND tm.status = 'ACTIVE' AND team."orgId" = s."organizationId"
      AND team."archivedAt" IS NULL)))"""

# $1 appeared_after: the lookback. The updatedAt bound only narrows the read
# through the (status, updatedAt) index: linking a card marks its task changed
# (``link_task``), the keeper writes the task after the turn that asked a
# question, and entering a state is a write, so no item appeared after it.
_CANDIDATES = f"""
SELECT t.id AS task_id, t."userId" AS user_id, t."sessionId" AS session_id,
  s."organizationId" AS organization_id, s."teamId" AS team_id,
  t.title, t.status::text AS status, x.name AS expert_name,
  t."expertId" AS expert_id, t.origin::text AS origin,
  t."waitingOn" AS waiting_on, asked.ask, held.cards, held.new_cards,
  CASE WHEN held.cards = 1 THEN held.card_headline END AS card_headline,
  EXISTS (SELECT 1 FROM {_S}"ExpertTaskEvent" sent WHERE sent."taskId" = t.id
    AND sent.kind = '{EMAIL_SENT}') AS emailed_before,
  CASE WHEN jsonb_typeof(t.result) = 'object' THEN t.result::text END AS result,
  CASE WHEN t."nextStep"->>'state' = 'offered'
    THEN nullif(t."nextStep"->>'title', '') END AS next_step,
  held.untold_at, held.keys::text AS items,
  md5(t.status::text || ':' || coalesce(t."waitingOn", '') || ':'
    || coalesce(t.result->>'summary', '') || ':' || held.keys::text) AS state_key
FROM {_S}"ExpertTask" t
JOIN {_S}"ChatSession" s ON s.id = t."sessionId"
LEFT JOIN {_S}"Expert" x ON x.id = t."expertId"
{_latest("asked", "needs_you", "NEEDS_YOU")}
{_latest("entered", "status_changed", "DONE")}
CROSS JOIN LATERAL (
  SELECT coalesce(jsonb_agg(i.key ORDER BY i.key), '[]'::jsonb) AS keys,
    count(*) FILTER (WHERE i.kind = 'card') AS cards,
    count(*) FILTER (WHERE i.kind = 'card' AND i.untold) AS new_cards,
    max(i.headline) FILTER (WHERE i.kind = 'card') AS card_headline,
    max(i.at) FILTER (WHERE i.untold AND i.at > ($1{_AT})) AS untold_at
  FROM (
    SELECT item.*, NOT {_TOLD} AND {_NOT_SKIPPED} AS untold
    FROM ({_ITEMS}) item
  ) i
) held
WHERE t.status IN ('NEEDS_YOU', 'DONE')
  AND t."updatedAt" > ($1{_AT})
  AND s."archivedAt" IS NULL
  AND {_STILL_A_MEMBER}
  AND held.untold_at IS NOT NULL"""

# $2 quiet_before, $3 waited_before, over one account's candidates.
_ACCOUNT_DUE = f"max(untold_at) <= ($2{_AT}) OR min(untold_at) <= ($3{_AT})"

USERS = f"""WITH candidates AS ({_CANDIDATES} AND t."userId" > $4)
SELECT user_id FROM candidates GROUP BY user_id HAVING {_ACCOUNT_DUE}
ORDER BY user_id LIMIT $5"""

DUE = f"""WITH candidates AS ({_CANDIDATES} AND t."userId" = $4
  AND ($5::jsonb IS NULL OR t.id IN (SELECT jsonb_array_elements_text($5::jsonb))))
SELECT * FROM candidates
WHERE EXISTS (SELECT 1 FROM candidates GROUP BY user_id HAVING {_ACCOUNT_DUE})
ORDER BY untold_at, task_id"""

LOCK = """SELECT id FROM {schema_prefix}"ExpertTask"
WHERE id IN (SELECT jsonb_array_elements_text($1::jsonb)) AND "userId" = $2
ORDER BY id FOR UPDATE"""

# $1 user, $2 the email's own id, $3 a task it told about (null: any task).
# Through the user's tasks, then each task's events by its index.
SENT = f"""SELECT EXISTS (
  SELECT 1 FROM {_S}"ExpertTask" t
  JOIN {_S}"ExpertTaskEvent" e ON e."taskId" = t.id
  WHERE t."userId" = $1 AND ($3::text IS NULL OR t.id = $3)
    AND e.kind = '{EMAIL_SENT}' AND e.data->>'email_id' = $2
) AS sent"""
