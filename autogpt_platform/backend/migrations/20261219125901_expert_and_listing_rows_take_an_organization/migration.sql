-- An expert, an expert pod or a skill marketplace listing written without an
-- organization takes the one data step 1 gives the rows already there: its
-- owner's personal organization (the oldest owned, non-deleted one) and, for
-- an expert, that organization's default team. An older server, still
-- running while this release rolls out, writes these rows with no
-- organization, and this release finds them by organization, so without this
-- their owner would not see them until data step 1 ran again. Installed
-- before data step 1, so no row lands between the fill and this trigger.
--
-- Only fills a missing organization (and an expert's team with it), as data
-- step 1 does, and changes nothing else; an older server neither writes nor
-- reads these columns. A row with no owner (a roster template, a platform
-- listing) keeps none, as does one whose owner has no personal organization,
-- or an expert whose owner's personal organization has no default team.
-- Each trigger sorts first on its table ("a00_" before data step 2's
-- "a0_normalize_personal_team"), so later triggers see the filled row. Data
-- step 4 drops them, once no server writes such a row.

-- Fail rather than queue every query on a table behind a long transaction.
SET LOCAL lock_timeout = '5s';

CREATE OR REPLACE FUNCTION fill_owner_organization()
RETURNS TRIGGER AS $$
DECLARE
    owner_user_id TEXT;
    personal_org_id TEXT;
    default_team_id TEXT;
BEGIN
    IF NEW."organizationId" IS NOT NULL THEN
        RETURN NEW;
    END IF;
    IF TG_TABLE_NAME = 'Expert' THEN
        IF NEW."isTemplate" THEN
            RETURN NEW;
        END IF;
        owner_user_id := NEW."ownerUserId";
    ELSIF TG_TABLE_NAME = 'ExpertPod' THEN
        owner_user_id := NEW."userId";
    ELSE
        owner_user_id := NEW."owningUserId";
    END IF;
    IF owner_user_id IS NULL THEN
        RETURN NEW;
    END IF;
    SELECT m."orgId" INTO personal_org_id
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."userId" = owner_user_id AND m."isOwner"
      AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."createdAt", m."id"
    LIMIT 1;
    IF personal_org_id IS NULL THEN
        RETURN NEW;
    END IF;
    IF TG_TABLE_NAME = 'Expert' THEN
        SELECT t."id" INTO default_team_id
        FROM "Team" t
        WHERE t."orgId" = personal_org_id
          AND t."isDefault" AND t."archivedAt" IS NULL
        ORDER BY t."createdAt", t."id"
        LIMIT 1;
        IF default_team_id IS NULL THEN
            RETURN NEW;
        END IF;
        NEW."teamId" := default_team_id;
    END IF;
    NEW."organizationId" := personal_org_id;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

DO $search_path$
DECLARE
    app_schema TEXT := current_schema();
BEGIN
    EXECUTE format(
        'ALTER FUNCTION %I.fill_owner_organization() '
        'SET search_path = pg_catalog, %I, pg_temp',
        app_schema,
        app_schema
    );
END
$search_path$;

DROP TRIGGER IF EXISTS a00_fill_owner_organization ON "Expert";
CREATE TRIGGER a00_fill_owner_organization
BEFORE INSERT ON "Expert"
FOR EACH ROW EXECUTE FUNCTION fill_owner_organization();

DROP TRIGGER IF EXISTS a00_fill_owner_organization ON "ExpertPod";
CREATE TRIGGER a00_fill_owner_organization
BEFORE INSERT ON "ExpertPod"
FOR EACH ROW EXECUTE FUNCTION fill_owner_organization();

DROP TRIGGER IF EXISTS a00_fill_owner_organization ON "SkillListing";
CREATE TRIGGER a00_fill_owner_organization
BEFORE INSERT ON "SkillListing"
FOR EACH ROW EXECUTE FUNCTION fill_owner_organization();
