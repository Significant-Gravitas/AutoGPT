-- Validates the constraints 20261223130100_team_owned_experts added NOT VALID,
-- in a transaction of their own: each scan holds a SHARE UPDATE EXCLUSIVE lock
-- on "Expert" (and, for the key, a ROW SHARE lock on "User"), so reads and
-- writes of both go on. A row that fails stops the migration. This counts them
-- beforehand:
--
--   SELECT count(*) FROM "Expert" WHERE "ownerUserId" IS NULL AND NOT "isTemplate";

-- A scan can outlast the role's statement timeout.
SET LOCAL statement_timeout = '30min';
SET LOCAL lock_timeout = '10s';

ALTER TABLE "Expert" VALIDATE CONSTRAINT "Expert_owner_matches_placement";
ALTER TABLE "Expert" VALIDATE CONSTRAINT "Expert_createdByUserId_fkey";
