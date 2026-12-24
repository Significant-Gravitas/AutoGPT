-- A team keeps a library entry for each marketplace workflow its experts have.
-- They were made hidden, as members could neither open nor run them. Now they
-- can, so the entries show in the team's library.
--
-- Entries of workflows the team made itself ("isCreatedByUser") keep what their
-- managers chose. The rows changed are few: one for each such workflow.

-- Fail rather than wait behind a long transaction that holds one of them.
SET LOCAL lock_timeout = '10s';

UPDATE "LibraryAgent"
SET "isHidden" = false
WHERE "ownerType" = 'TEAM'
  AND "userId" IS NULL
  AND NOT "isCreatedByUser"
  AND "isHidden";
