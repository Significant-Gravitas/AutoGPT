-- A company's default team is called General (`api/features/orgs/general_team.py`):
-- new companies make it so, and so does converting a personal organization.
-- Rename an existing company's live default team from "Default". A default team
-- an admin already renamed keeps its name. So does one whose company already
-- has a team called General, since team names are unique in an organization;
-- each of those is listed in a notice. Personal organizations keep "Default".
DO $$
DECLARE
    kept RECORD;
BEGIN
    UPDATE "Team" t
    SET "name" = 'General', "updatedAt" = now() AT TIME ZONE 'UTC'
    FROM "Organization" o
    WHERE o."id" = t."orgId"
      AND o."isPersonal" = false
      AND t."isDefault" = true
      AND t."archivedAt" IS NULL
      AND t."name" = 'Default'
      AND NOT EXISTS (
          SELECT 1 FROM "Team" g WHERE g."orgId" = t."orgId" AND g."name" = 'General'
      );

    FOR kept IN
        SELECT t."orgId"
        FROM "Team" t
        JOIN "Organization" o ON o."id" = t."orgId"
        WHERE o."isPersonal" = false
          AND t."isDefault" = true
          AND t."archivedAt" IS NULL
          AND t."name" = 'Default'
    LOOP
        RAISE NOTICE 'organization % keeps its default team named Default: it already has a team called General', kept."orgId";
    END LOOP;
END $$;
