-- The experts teams have already hired get their template's routines as a new hire
-- does: switched off, without connections, each run in a chat of its own. A
-- millisecond apart, so they are listed in the template's order.

-- Fail rather than wait behind a long transaction that holds one of them.
SET LOCAL lock_timeout = '10s';

INSERT INTO "ExpertRoutine" (
    "id", "createdAt", "expertId", "key", "title", "prompt", "crons", "asks",
    "sessionMode", "source"
)
SELECT
    gen_random_uuid()::text,
    CURRENT_TIMESTAMP + INTERVAL '1 millisecond' * ROW_NUMBER() OVER (
        PARTITION BY hired."id" ORDER BY offered."createdAt", offered."id"
    ),
    hired."id", offered."key", offered."title", offered."prompt", offered."crons",
    offered."asks", 'FRESH', 'TEMPLATE'
FROM "Expert" hired
JOIN "ExpertRoutine" offered ON offered."expertId" = hired."sourceTemplateId"
WHERE hired."ownerType" = 'TEAM'
ON CONFLICT ("expertId", "key") DO NOTHING;
