-- A company's default team is General (`api/features/orgs/general_team.py`):
-- everyone in the organization is in it, with their organization role.
--
-- 1. The name. New companies call it General, and so does converting a personal
--    organization. Rename an existing company's live default team from
--    "Default". A default team an admin already renamed keeps its name. So does
--    one whose company already has a team called General, since team names are
--    unique in an organization; each of those is listed in a notice. Personal
--    organizations keep "Default".
-- 2. The roles. Each member of a live default team holds their organization
--    role there: the organization's owner and admins are its admins, and its
--    billing managers its billing managers. The writes keep them so from now on.
-- 3. The members. Everyone active in a company is in its live default team, with
--    their organization role.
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

    UPDATE "TeamMember" m
    SET "isAdmin" = (om."isOwner" OR om."isAdmin"),
        "isBillingManager" = om."isBillingManager",
        "updatedAt" = now() AT TIME ZONE 'UTC'
    FROM "Team" t, "OrgMember" om
    WHERE m."teamId" = t."id"
      AND t."isDefault" = true
      AND t."archivedAt" IS NULL
      AND om."orgId" = t."orgId"
      AND om."userId" = m."userId"
      AND (
          m."isAdmin" <> (om."isOwner" OR om."isAdmin")
          OR m."isBillingManager" <> om."isBillingManager"
      );

    INSERT INTO "TeamMember"
        ("id", "teamId", "userId", "isAdmin", "isBillingManager", "status", "updatedAt")
    SELECT
        gen_random_uuid()::text,
        t."id",
        om."userId",
        om."isOwner" OR om."isAdmin",
        om."isBillingManager",
        'ACTIVE'::"OrgMemberStatus",
        now() AT TIME ZONE 'UTC'
    FROM "OrgMember" om
    JOIN "Organization" o ON o."id" = om."orgId"
    JOIN "Team" t ON t."orgId" = om."orgId"
    WHERE om."status" = 'ACTIVE'
      AND o."isPersonal" = false
      AND o."deletedAt" IS NULL
      AND t."isDefault" = true
      AND t."archivedAt" IS NULL
      AND NOT EXISTS (
          SELECT 1 FROM "TeamMember" m
          WHERE m."teamId" = t."id" AND m."userId" = om."userId"
      );
END $$;
