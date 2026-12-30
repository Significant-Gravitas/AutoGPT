-- A team can own an expert. Its row names the team and no person, so nobody's
-- leaving takes it away; createdByUserId says who hired it.
--
-- Every existing row is a person's or a roster template, which the defaults
-- say, and a server older than this code goes on writing those two only.
--
-- Both columns only change the catalog (a constant default, and null), and the
-- constraints are added NOT VALID and validated in
-- 20261223130400_team_owned_experts_validate, so nothing here reads a row. It
-- takes an ACCESS EXCLUSIVE lock on "Expert" and a SHARE ROW EXCLUSIVE lock on
-- "User" until this commit.

-- Each try waits at most half a second for a lock, well under Postgres's 1 s
-- deadlock check, so that when the file and a write of the app's wait on each
-- other, the file gives way and the write goes on. A lock not granted in time
-- rolls the try back, which frees what it locked and takes back what it did, and
-- the file tries again half a second later. After 40 tries, about 40 s, it stops
-- with nothing changed: end the transaction that holds the table, mark this
-- migration rolled back (prisma migrate resolve --rolled-back) and deploy again.
DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN
SET LOCAL lock_timeout = '500ms';

-- AlterTable
ALTER TABLE "Expert"
    ADD COLUMN "ownerType" "OwnerType" NOT NULL DEFAULT 'USER',
    ADD COLUMN "createdByUserId" TEXT;

-- A team's expert lives in that team, is visible to it and names no owner. A
-- person's names its person. Only a roster template names nobody.
ALTER TABLE "Expert"
    ADD CONSTRAINT "Expert_owner_matches_placement" CHECK (
        ("ownerType" = 'USER' AND ("isTemplate" OR "ownerUserId" IS NOT NULL))
        OR ("ownerType" = 'TEAM' AND NOT "isTemplate" AND "ownerUserId" IS NULL
            AND "organizationId" IS NOT NULL AND "teamId" IS NOT NULL
            AND "visibility" = 'TEAM')
    ) NOT VALID;

-- AddForeignKey
ALTER TABLE "Expert"
    ADD CONSTRAINT "Expert_createdByUserId_fkey" FOREIGN KEY ("createdByUserId")
    REFERENCES "User"("id") ON DELETE SET NULL ON UPDATE CASCADE NOT VALID;

RETURN;
EXCEPTION WHEN lock_not_available OR deadlock_detected THEN
  IF attempt = 40 THEN RAISE; END IF;
END;
PERFORM pg_sleep(0.5);
END LOOP; END $retry$;
