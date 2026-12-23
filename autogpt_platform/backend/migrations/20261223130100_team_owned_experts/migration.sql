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

-- Fail rather than queue every query on the tables behind a long transaction.
SET LOCAL lock_timeout = '2s';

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
