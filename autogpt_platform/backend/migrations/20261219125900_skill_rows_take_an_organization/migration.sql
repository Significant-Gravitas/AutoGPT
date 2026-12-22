-- A learned-skill row written without an organization takes the one data
-- step 1 gives the rows already there: a chat's learning source (and its
-- reviews) the chat's organization, every other row its user's personal
-- organization. An older server, still running while this release rolls out,
-- writes these rows with the owner key alone and no organization; with one
-- filled in, this release reads them under the full key the rewrite in
-- data_steps/20261219150000_data_step_3_owner_keys will give them
-- (backend/data/skill_owner_keys.py). Installed before data step 1, so no row
-- lands between the fill and this trigger.
--
-- Only fills a missing organization and changes nothing else, so an older
-- server's writes and reads go on as before.

-- Fail rather than queue every query on a table behind a long transaction.
SET LOCAL lock_timeout = '5s';

CREATE OR REPLACE FUNCTION fill_skill_row_organization()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW."organizationId" IS NOT NULL THEN
        RETURN NEW;
    END IF;
    IF TG_TABLE_NAME = 'SkillLearningSource' THEN
        IF NEW."sourceKind" = 'chat_session' THEN
            SELECT c."organizationId" INTO NEW."organizationId"
            FROM "ChatSession" c
            WHERE c."id" = NEW."sourceId" AND c."userId" = NEW."userId";
        END IF;
    ELSIF TG_TABLE_NAME = 'SkillLearningReview' THEN
        SELECT s."organizationId" INTO NEW."organizationId"
        FROM "SkillLearningSource" s
        WHERE s."id" = NEW."sourceId";
    END IF;
    IF NEW."organizationId" IS NULL THEN
        -- The personal-memory anchor: the oldest owned, non-deleted personal
        -- organization, as data step 1 picks it.
        SELECT m."orgId" INTO NEW."organizationId"
        FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
        WHERE m."userId" = NEW."userId" AND m."isOwner"
          AND o."isPersonal" AND o."deletedAt" IS NULL
        ORDER BY m."createdAt", m."id"
        LIMIT 1;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

DO $search_path$
DECLARE
    app_schema TEXT := current_schema();
BEGIN
    EXECUTE format(
        'ALTER FUNCTION %I.fill_skill_row_organization() '
        'SET search_path = pg_catalog, %I, pg_temp',
        app_schema,
        app_schema
    );
END
$search_path$;

DROP TRIGGER IF EXISTS fill_skill_row_organization ON "SkillLearningSource";
CREATE TRIGGER fill_skill_row_organization
BEFORE INSERT ON "SkillLearningSource"
FOR EACH ROW EXECUTE FUNCTION fill_skill_row_organization();

DROP TRIGGER IF EXISTS fill_skill_row_organization ON "SkillLearningReview";
CREATE TRIGGER fill_skill_row_organization
BEFORE INSERT ON "SkillLearningReview"
FOR EACH ROW EXECUTE FUNCTION fill_skill_row_organization();

DROP TRIGGER IF EXISTS fill_skill_row_organization ON "SkillHead";
CREATE TRIGGER fill_skill_row_organization
BEFORE INSERT ON "SkillHead"
FOR EACH ROW EXECUTE FUNCTION fill_skill_row_organization();

DROP TRIGGER IF EXISTS fill_skill_row_organization ON "SkillVersion";
CREATE TRIGGER fill_skill_row_organization
BEFORE INSERT ON "SkillVersion"
FOR EACH ROW EXECUTE FUNCTION fill_skill_row_organization();

DROP TRIGGER IF EXISTS fill_skill_row_organization ON "SkillSuppression";
CREATE TRIGGER fill_skill_row_organization
BEFORE INSERT ON "SkillSuppression"
FOR EACH ROW EXECUTE FUNCTION fill_skill_row_organization();

DROP TRIGGER IF EXISTS fill_skill_row_organization ON "SkillUseEvent";
CREATE TRIGGER fill_skill_row_organization
BEFORE INSERT ON "SkillUseEvent"
FOR EACH ROW EXECUTE FUNCTION fill_skill_row_organization();
