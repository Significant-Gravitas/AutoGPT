-- Data step 4 (release D): a library entry's scope key becomes required.
-- sync_library_agent_scope (20261219120000_base_keys_and_views) sets it on
-- every write, and 20261222120000_fill_rows_the_rollout_left filled any entry
-- still without one; the fill is here again, in this transaction, so no entry
-- written in between is left.
--
-- In a file of its own: SET NOT NULL reads the whole table under an
-- ACCESS EXCLUSIVE lock, held until the commit, so nothing else here holds
-- it longer (about 13,000 rows on production).

-- Fail rather than queue every query on the table behind a long transaction.
SET LOCAL lock_timeout = '5s';

UPDATE "LibraryAgent"
SET "scopeKey" = COALESCE("organizationId", '__personal__')
    || ':' || COALESCE("teamId", '__org__')
WHERE "scopeKey" IS NULL;

-- From 20260826120000_org_single_owner, lines 71 and 73.

ALTER TABLE "LibraryAgent"
ALTER COLUMN "scopeKey" SET NOT NULL;
