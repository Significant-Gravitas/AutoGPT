"""The SQL Otto's task email reads tasks with (``expert_task_emails``).

A task that needs the person holds a set of items, each with a key and the
time it appeared:

- ``card:<link id>``, one per approval card linked to the task that still
  waits, as Home reads it: the link waits, and its review is WAITING for the
  same call (review ids repeat across parks; link ids do not). It appeared
  when it was linked.
- ``question:<hash>``, the chat's open question, whether or not a card comes
  before it: its words, normalised, and the time of the person's last own
  message in the chat before it was asked (``PERSON_WROTE``). The same
  question asked again before they wrote is the same item. It appeared when
  it was last asked.
- ``wait:<entry id>:<hash>``, a sign-in, a pause or a result it cannot
  confirm (``WORDS_ASKS``): its words and the ``needs_you`` entry level 1
  logged them in, which it does only when the words change. It appeared at
  that entry.

A task that finished with a result the person has not seen on Home since
holds one item, ``done:<entry id>``: the entry into DONE.

Each ``email_sent`` event records the keys it told. An item is untold when
no ``email_sent`` of the task recorded it, it appeared after the task's
latest Home skip (a skip counts as told for what it saw), and within the
lookback. A task with an untold item is a candidate, as of when its newest
untold item appeared.
"""

from backend.copilot.expert_kickoff import EXPERT_KICKOFF_KIND
from backend.copilot.hidden_rows import HIDDEN_FROM_MODEL_KEY
from backend.data.expert_task_models import WORDS_ASKS

EMAIL_SENT = "email_sent"

_S = "{schema_prefix}"
_AT = "::timestamptz AT TIME ZONE 'UTC'"
_IN_WORDS_ASKS = ", ".join(f"'{ask}'" for ask in WORDS_ASKS)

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
_QUESTION = f"""SELECT lower(btrim(regexp_replace(
      s.metadata->'pending_question'->>'text', '[[:space:]]+', ' ', 'g'))) AS words,
    coalesce(CASE WHEN {_ASKED_AT} ~ '^[0-9]+-[0-9]+-[0-9]+[T ][0-9]+:[0-9]+'
      THEN ({_ASKED_AT}){_AT} END, t."updatedAt") AS at"""

_ITEMS = f"""
SELECT 'card:' || l.id AS key, 'card' AS kind, l."createdAt" AS at
FROM {_S}"ExpertTaskLink" l
JOIN {_S}"PendingHumanReview" r
  ON r."nodeExecId" = l."refId" AND r."userId" = t."userId"
WHERE t.status = 'NEEDS_YOU' AND l."taskId" = t.id AND l.kind = 'approval'
  AND coalesce(l.state, 'waiting') = 'waiting' AND r.status = 'WAITING'
  AND (l."toolCallId" = ''
    OR coalesce(r.payload->>'tool_call_id', '') IN ('', l."toolCallId"))
UNION ALL
SELECT 'question:' || md5(q.words || '|' || coalesce((
    SELECT max(m."createdAt")::text FROM {_S}"ChatMessage" m
    WHERE m."sessionId" = s.id AND m."createdAt" < q.at AND {PERSON_WROTE}
  ), '')), 'question', q.at
FROM ({_QUESTION}) q
WHERE t.status = 'NEEDS_YOU' AND q.words <> ''
UNION ALL
SELECT 'wait:' || asked.id || ':' || md5(coalesce(t."waitingOn", '')), 'wait',
  asked.at
WHERE asked.ask IN ({_IN_WORDS_ASKS})
UNION ALL
SELECT 'done:' || coalesce(entered.id, t.id), 'done',
  coalesce(entered.at, t."createdAt")
WHERE t.status = 'DONE' AND jsonb_typeof(t.result) = 'object'
  AND (t."seenAt" IS NULL OR t."seenAt" < coalesce(entered.at, t."createdAt"))"""


def _latest(name: str, kind: str, status: str) -> str:
    """The task's latest event of *kind* while it is in *status*, as *name*:
    the entry of its words ask, or of its finish."""
    return f"""LEFT JOIN LATERAL (
  SELECT e.id, e."createdAt" AS at, e.data->>'ask' AS ask
  FROM {_S}"ExpertTaskEvent" e
  WHERE t.status = '{status}' AND e."taskId" = t.id AND e.kind = '{kind}'
  ORDER BY e.seq DESC LIMIT 1
) {name} ON true"""


# $1 appeared_after: the lookback. The updatedAt bound only narrows the read
# through the (status, updatedAt) index: the keeper writes the task after the
# turn that parked a card or asked a question, and entering a state is a
# write, so no item appeared after it.
_CANDIDATES = f"""
SELECT t.id AS task_id, t."userId" AS user_id, t."sessionId" AS session_id,
  t.title, t.status::text AS status, x.name AS expert_name,
  t."waitingOn" AS waiting_on, asked.ask, held.cards,
  CASE WHEN jsonb_typeof(t.result) = 'object' THEN t.result::text END AS result,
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
    max(i.at) FILTER (WHERE NOT i.told AND i.at > ($1{_AT})
      AND (t."skippedAt" IS NULL OR i.at > t."skippedAt")) AS untold_at
  FROM (
    SELECT item.*, EXISTS (
      SELECT 1 FROM {_S}"ExpertTaskEvent" sent
      WHERE sent."taskId" = t.id AND sent.kind = '{EMAIL_SENT}'
        AND sent.data->'items' @> jsonb_build_array(item.key)
    ) AS told
    FROM ({_ITEMS}) item
  ) i
) held
WHERE t.status IN ('NEEDS_YOU', 'DONE')
  AND t."updatedAt" > ($1{_AT})
  AND s."archivedAt" IS NULL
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
