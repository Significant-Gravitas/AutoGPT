-- A company's default team is General (`api/features/orgs/general_team.py`):
-- everyone in the company is in it, with their organization role. Personal
-- organizations are left alone.
--
-- 1. The name. New companies call it General, and so does converting a personal
--    organization. Rename an existing company's live default team from
--    "Default". A default team an admin already renamed keeps its name. So does
--    one whose company already has a team called General in any case or
--    spacing, so no company has two teams whose names differ only so; each of
--    those is listed in a notice. Every team counts, an archived one too:
--    archiving renames a team with a "[deleted ...]" suffix, so one never
--    matches, and an archived team keeps its name under the unique constraint.
-- 2. The roles. Each member of a company's live default team holds their
--    organization role there: the organization's owner and admins are its
--    admins, and its billing managers its billing managers. The writes keep them
--    so from now on.
-- 3. The members. Everyone active in a company is in its live default team, with
--    their organization role.
DO $$
DECLARE
    kept RECORD;
    renamed integer;
    changed integer;
    added integer;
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
          SELECT 1 FROM "Team" g
          WHERE g."orgId" = t."orgId" AND lower(btrim(g."name")) = 'general'
      );
    GET DIAGNOSTICS renamed = ROW_COUNT;
    RAISE NOTICE 'general_team_name: % default teams renamed General', renamed;

    FOR kept IN
        SELECT t."orgId"
        FROM "Team" t
        JOIN "Organization" o ON o."id" = t."orgId"
        WHERE o."isPersonal" = false
          AND t."isDefault" = true
          AND t."archivedAt" IS NULL
          AND t."name" = 'Default'
          AND EXISTS (
              SELECT 1 FROM "Team" g
              WHERE g."orgId" = t."orgId" AND lower(btrim(g."name")) = 'general'
          )
    LOOP
        RAISE NOTICE 'organization % keeps its default team named Default: another of its teams is called General', kept."orgId";
    END LOOP;

    UPDATE "TeamMember" m
    SET "isAdmin" = (om."isOwner" OR om."isAdmin"),
        "isBillingManager" = om."isBillingManager",
        "updatedAt" = now() AT TIME ZONE 'UTC'
    FROM "Team" t, "Organization" o, "OrgMember" om
    WHERE m."teamId" = t."id"
      AND t."isDefault" = true
      AND t."archivedAt" IS NULL
      AND o."id" = t."orgId"
      AND o."isPersonal" = false
      AND o."deletedAt" IS NULL
      AND om."orgId" = t."orgId"
      AND om."userId" = m."userId"
      AND (
          m."isAdmin" <> (om."isOwner" OR om."isAdmin")
          OR m."isBillingManager" <> om."isBillingManager"
      );
    GET DIAGNOSTICS changed = ROW_COUNT;
    RAISE NOTICE 'general_team_name: % default-team memberships given their organization role', changed;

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
    GET DIAGNOSTICS added = ROW_COUNT;
    RAISE NOTICE 'general_team_name: % company members put back in their default team', added;
END $$;
