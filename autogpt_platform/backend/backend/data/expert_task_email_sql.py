"""The SQL Otto's task email reads task states with (``expert_task_emails``).

A state is entered at the task's latest ``status_changed`` or ``needs_you``
event, or its creation. An entry no ``email_sent`` followed is a candidate,
unless it holds nothing an email did not tell (``_TOLD_BEFORE``). Its state
key is a fingerprint of the status plus what the task waits on and when its
open question was asked, or plus the result's summary.
"""

EMAIL_SENT = "email_sent"
# The events a task enters a state with: a new status, or a new ask while it
# needs the person (level 1 logs ``needs_you`` with each).
_ENTERED = "('status_changed', 'needs_you')"

_AT = "::timestamptz AT TIME ZONE 'UTC'"
# The chat's open question, by when it was asked: asking again, or anew, moves
# it; cards waiting behind it do not.
_QUESTION_AT = "s.metadata->'pending_question'->>'asked_at'"
_STATE_KEY = f"""md5(t.status::text || ':' || CASE WHEN t.status = 'NEEDS_YOU'
    THEN coalesce(t."waitingOn", '') || ':' || coalesce({_QUESTION_AT}, '')
    ELSE coalesce(t.result->>'summary', '') END)"""

# The review ids an ask event was saved with: every card it showed.
_CARDS = """CASE WHEN jsonb_typeof({e}.data->'review_ids') = 'array'
  THEN {e}.data->'review_ids' ELSE '[]'::jsonb END"""

# A card an email told: one went while the task's latest ask showed it.
_TOLD_CARD = f"""EXISTS (
  SELECT 1 FROM {{schema_prefix}}"ExpertTaskEvent" mail
  CROSS JOIN LATERAL (
    SELECT shown.data FROM {{schema_prefix}}"ExpertTaskEvent" shown
    WHERE shown."taskId" = t.id AND shown.kind IN {_ENTERED}
      AND shown.seq < mail.seq
    ORDER BY shown.seq DESC LIMIT 1) asked
  WHERE mail."taskId" = t.id AND mail.kind = '{EMAIL_SENT}'
    AND {_CARDS.format(e="asked")} @> jsonb_build_array(card.review_id))"""

# Nothing new since the task's latest email: every card an ask since then
# showed that still waits was told, and the latest ask was about cards, or the
# task waits on the very question that email told.
_TOLD_BEFORE = f"""coalesce((
  SELECT NOT EXISTS (
      SELECT 1 FROM {{schema_prefix}}"ExpertTaskEvent" ask
      CROSS JOIN LATERAL jsonb_array_elements_text({_CARDS.format(e="ask")})
        AS card(review_id)
      JOIN {{schema_prefix}}"PendingHumanReview" r
        ON r."nodeExecId" = card.review_id
      WHERE ask."taskId" = t.id AND ask.kind = 'needs_you' AND ask.seq > sent.seq
        AND r."userId" = t."userId" AND r.status = 'WAITING' AND NOT {_TOLD_CARD})
    AND ({_CARDS.format(e="latest")} <> '[]'::jsonb
      OR (t.status = 'NEEDS_YOU' AND {_QUESTION_AT} IS NOT NULL
        AND {_STATE_KEY} = sent.data->>'state_key'))
  FROM {{schema_prefix}}"ExpertTaskEvent" sent
  JOIN {{schema_prefix}}"ExpertTaskEvent" latest
    ON latest."taskId" = t.id AND latest.seq = entry.seq
  WHERE sent."taskId" = t.id AND sent.kind = '{EMAIL_SENT}'
  ORDER BY sent.seq DESC LIMIT 1
), false)"""

# $1 entered_after. The updatedAt bound only narrows the read through the
# (status, updatedAt) index: entering a state is a write, so it is never later.
_CANDIDATES = f"""
SELECT t.id AS task_id, t."userId" AS user_id, t."sessionId" AS session_id,
  t.title, t.status::text AS status, x.name AS expert_name,
  t."waitingOn" AS waiting_on,
  CASE WHEN jsonb_typeof(t.result) = 'object' THEN t.result::text END AS result,
  entry.at AS entered_at, {_STATE_KEY} AS state_key
FROM {{schema_prefix}}"ExpertTask" t
JOIN {{schema_prefix}}"ChatSession" s ON s.id = t."sessionId"
LEFT JOIN {{schema_prefix}}"Expert" x ON x.id = t."expertId"
CROSS JOIN LATERAL (
  SELECT coalesce(max(c."createdAt"), t."createdAt") AS at,
    coalesce(max(c.seq), 0) AS seq
  FROM {{schema_prefix}}"ExpertTaskEvent" c
  WHERE c."taskId" = t.id AND c.kind IN {_ENTERED}
) entry
WHERE t.status IN ('NEEDS_YOU', 'DONE')
  AND t."updatedAt" > ($1{_AT}) AND entry.at > ($1{_AT})
  AND s."archivedAt" IS NULL
  AND (t.status = 'NEEDS_YOU' OR (jsonb_typeof(t.result) = 'object'
    AND (t."seenAt" IS NULL OR t."seenAt" < entry.at)))
  AND (t."skippedAt" IS NULL OR t."skippedAt" < entry.at)
  AND NOT EXISTS (
    SELECT 1 FROM {{schema_prefix}}"ExpertTaskEvent" e
    WHERE e."taskId" = t.id AND e.kind = '{EMAIL_SENT}' AND e.seq > entry.seq
  )
  AND NOT {_TOLD_BEFORE}"""

# $2 quiet_before, $3 waited_before, over one account's candidates.
_ACCOUNT_DUE = f"max(entered_at) <= ($2{_AT}) OR min(entered_at) <= ($3{_AT})"

USERS = f"""WITH candidates AS ({_CANDIDATES} AND t."userId" > $4)
SELECT user_id FROM candidates GROUP BY user_id HAVING {_ACCOUNT_DUE}
ORDER BY user_id LIMIT $5"""

DUE = f"""WITH candidates AS ({_CANDIDATES} AND t."userId" = $4
  AND ($5::jsonb IS NULL OR t.id IN (SELECT jsonb_array_elements_text($5::jsonb))))
SELECT * FROM candidates
WHERE EXISTS (SELECT 1 FROM candidates GROUP BY user_id HAVING {_ACCOUNT_DUE})
ORDER BY entered_at, task_id"""

LOCK = """SELECT id FROM {schema_prefix}"ExpertTask"
WHERE id IN (SELECT jsonb_array_elements_text($1::jsonb)) AND "userId" = $2
ORDER BY id FOR UPDATE"""
