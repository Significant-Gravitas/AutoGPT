-- A workflow's library entry's (LibraryAgent) owner agrees with its place.
-- A person's row names its person; a team's row lives in that team and names
-- no person; the organization's lives in the org's home.
-- A team's or the organization's entry sits in no folder: folders are a
-- person's, and such an entry would block the folder's delete with its
-- person's account (LibraryAgent_folderId_fkey is RESTRICT). The code
-- (the graph and library modules) already writes rows so; the database now
-- refuses one that isn't.
--
-- Added NOT VALID here and validated in 20261222120300_tenancy_keys_validate:
-- adding a check takes an ACCESS EXCLUSIVE lock on "LibraryAgent", held only
-- until this commit, so this reads nothing and is in a file of its own.

-- Each try waits at most half a second for a lock, well under Postgres's 1 s
-- deadlock check, so that when the file and a write of the app's wait on each
-- other, the file gives way and the write goes on. A lock not granted in time
-- rolls the try back, which frees what it locked, and the file tries again half
-- a second later. After 40 tries, about 40 s, it stops with nothing changed:
-- end the transaction that holds the table, mark this migration rolled back
-- (prisma migrate resolve --rolled-back) and deploy again.
DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN
SET LOCAL lock_timeout = '500ms';

-- From 20261207120000_team_owned_workflows, lines 40-66.

ALTER TABLE "LibraryAgent"
    ADD CONSTRAINT "LibraryAgent_owner_matches_placement" CHECK (
        ("ownerType" = 'USER' AND "userId" IS NOT NULL)
        OR ("ownerType" = 'TEAM' AND "userId" IS NULL
            AND "organizationId" IS NOT NULL AND "teamId" IS NOT NULL)
        OR ("ownerType" = 'ORG' AND "userId" IS NULL
            AND "organizationId" IS NOT NULL AND "teamId" IS NULL)
    ) NOT VALID,
    ADD CONSTRAINT "LibraryAgent_shared_entry_has_no_folder" CHECK (
        "ownerType" = 'USER' OR "folderId" IS NULL
    ) NOT VALID;

RETURN;
EXCEPTION WHEN lock_not_available OR deadlock_detected THEN
  IF attempt = 40 THEN RAISE; END IF;
END;
PERFORM pg_sleep(0.5);
END LOOP; END $retry$;
