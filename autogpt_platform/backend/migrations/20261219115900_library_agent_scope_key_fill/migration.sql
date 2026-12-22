-- LibraryAgent.scopeKey came in nullable with the additive schema: fill it
-- before the base's keys and views (20261219120000), which keys entries on it.
-- An UPDATE and nothing else, so no lock here blocks a read or a write of
-- another row; an entry written after it is filled there.

-- Fail rather than queue every query on the table behind a long transaction.
SET LOCAL lock_timeout = '5s';
-- The fill of a large table can outlast the role's statement timeout.
SET LOCAL statement_timeout = '30min';

UPDATE "LibraryAgent"
SET "scopeKey" = COALESCE("organizationId", '__personal__')
    || ':' || COALESCE("teamId", '__org__')
WHERE "scopeKey" IS NULL;
