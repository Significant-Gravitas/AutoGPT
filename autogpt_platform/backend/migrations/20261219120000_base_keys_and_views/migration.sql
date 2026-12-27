-- The base's keys and views: the first later step of the organizations
-- landing, before the data steps.
--
-- Moved here from the branch's own migrations when it took the landed
-- additive schema (20261218120000 to 20261218120313). Each part names the
-- branch migration it came from; the statements are that migration's own,
-- except where a comment says what changed.
--
-- Cut so that no step holds up the app's writes: each unique key is built
-- CONCURRENTLY in a file of its own (20261219120001 to 20261219120011), each
-- foreign key is added here NOT VALID and validated in 20261219120100, and
-- LibraryAgent's scope key is filled in 20261219115900. What stays takes short
-- locks, the busiest tables last, so each is held for the least time before
-- the commit.

-- Fail rather than queue every query on a table behind a long transaction.
-- Mark it rolled back and deploy again.
SET LOCAL lock_timeout = '5s';

-- From 20260826120000_org_single_owner, lines 1-61, each update reporting
-- what it changed (the unique keys they make room for are built CONCURRENTLY,
-- each in a file of its own, 20261219120001 to 20261219120003). With no
-- duplicates, as on an install that never used team organizations, each
-- changes nothing.

DO $owners$
DECLARE
    changed TEXT;
BEGIN
    WITH ranked_owners AS (
        SELECT
            id,
            ROW_NUMBER() OVER (
                PARTITION BY "orgId"
                ORDER BY "updatedAt" DESC, "createdAt" DESC, id DESC
            ) AS row_number
        FROM "OrgMember"
        WHERE "isOwner" = true
    ),
    demoted AS (
        UPDATE "OrgMember"
        SET "isOwner" = false,
            "updatedAt" = NOW()
        WHERE id IN (SELECT id FROM ranked_owners WHERE row_number > 1)
        RETURNING "orgId", "userId"
    )
    SELECT string_agg(format('organization %s, user %s', "orgId", "userId"), '; ')
      INTO changed FROM demoted;
    IF changed IS NOT NULL THEN
        RAISE NOTICE 'One owner kept per organization (the most recently updated); no longer owners: %', changed;
    END IF;
END $owners$;

DO $invitations$
DECLARE
    changed TEXT;
BEGIN
    WITH ranked_pending AS (
        SELECT
            id,
            ROW_NUMBER() OVER (
                PARTITION BY "orgId", LOWER(email)
                ORDER BY "createdAt" DESC, id DESC
            ) AS row_number
        FROM "OrgInvitation"
        WHERE "acceptedAt" IS NULL AND "revokedAt" IS NULL
    ),
    revoked AS (
        UPDATE "OrgInvitation"
        SET "revokedAt" = NOW()
        WHERE id IN (SELECT id FROM ranked_pending WHERE row_number > 1)
        RETURNING id
    )
    SELECT string_agg(id, ', ') INTO changed FROM revoked;
    IF changed IS NOT NULL THEN
        RAISE NOTICE 'One pending invitation kept per organization and email (the newest); revoked: %', changed;
    END IF;
END $invitations$;

DO $transfers$
DECLARE
    changed TEXT;
BEGIN
    WITH ranked_transfers AS (
        SELECT
            id,
            ROW_NUMBER() OVER (
                PARTITION BY "resourceType", "resourceId"
                ORDER BY "updatedAt" DESC, "createdAt" DESC, id DESC
            ) AS row_number
        FROM "TransferRequest"
        WHERE status IN ('PENDING', 'SOURCE_APPROVED', 'TARGET_APPROVED')
    ),
    rejected AS (
        UPDATE "TransferRequest"
        SET status = 'REJECTED',
            "updatedAt" = NOW()
        WHERE id IN (SELECT id FROM ranked_transfers WHERE row_number > 1)
        RETURNING id
    )
    SELECT string_agg(id, ', ') INTO changed FROM rejected;
    IF changed IS NOT NULL THEN
        RAISE NOTICE 'One open transfer kept per resource (the most recently updated); rejected: %', changed;
    END IF;
END $transfers$;

-- From 20260826180000_scope_workspace_artifacts, lines 1-14 and 72-78.
-- The additive schema added the other columns; these are required, so they
-- come with their defaults. Data step 1 fills them.

ALTER TABLE "UserWorkspaceFile"
ADD COLUMN "scopeKey" TEXT NOT NULL DEFAULT '__legacy_quarantine__',
ADD COLUMN "scopeResolved" BOOLEAN NOT NULL DEFAULT false,
ADD COLUMN "isUserGlobalConfig" BOOLEAN NOT NULL DEFAULT false;

ALTER TABLE "UserWorkspaceFolder"
ADD COLUMN "scopeKey" TEXT NOT NULL DEFAULT '__legacy_quarantine__',
ADD COLUMN "scopeResolved" BOOLEAN NOT NULL DEFAULT false;

ALTER TABLE "UserWorkspaceFile"
ALTER COLUMN "scopeKey" SET DEFAULT '__scope__',
ALTER COLUMN "scopeResolved" SET DEFAULT true;

ALTER TABLE "UserWorkspaceFolder"
ALTER COLUMN "scopeKey" SET DEFAULT '__scope__',
ALTER COLUMN "scopeResolved" SET DEFAULT true;

-- Formerly 20261219130100_resolve_unscoped_workspace_rows, here so it stands
-- from the moment the defaults above switch, in their transaction: workspace
-- files and folders an older server writes while this release rolls out keep
-- the column default "__scope__" for scopeKey, which this release's code never
-- writes (it sets the key, as data step 4's checks will). Each such row is
-- placed by the rule data steps 1 and 2 apply to the rows already there, as it
-- is inserted, so none written during the rollout is left unplaced:
-- - a file under /skills/ goes to its owner's personal organization's default
--   team (step 1 makes it the user's own config, step 2 moves that there);
-- - a file under /sessions/<chat>/ takes that chat's organization and team (a
--   chat in a personal organization with no team counts as its default
--   team's);
-- - any other file, and every folder, goes to its owner's personal
--   organization and its default team;
-- - a file put in a folder of another scope goes to the top level of its own.
-- Only a workspace whose owner has no personal organization is left unplaced.
-- A row that names its organization (an older server never does) keeps it,
-- and only its key is filled. Data step 4 drops these triggers once no older
-- server writes.

CREATE OR REPLACE FUNCTION personal_default_scope_of_workspace(workspace_id TEXT)
RETURNS TABLE (organization_id TEXT, team_id TEXT) AS $$
    SELECT member."orgId", team.id
      FROM "UserWorkspace" workspace
      JOIN "OrgMember" member
        ON member."userId" = workspace."userId" AND member."isOwner"
      JOIN "Organization" org
        ON org.id = member."orgId" AND org."isPersonal" AND org."deletedAt" IS NULL
      JOIN "Team" team
        ON team."orgId" = org.id AND team."isDefault" AND team."archivedAt" IS NULL
     WHERE workspace.id = workspace_id
     ORDER BY member."createdAt", member.id, team."createdAt", team.id
     LIMIT 1;
$$ LANGUAGE sql STABLE;

CREATE OR REPLACE FUNCTION resolve_unscoped_workspace_file()
RETURNS TRIGGER AS $$
DECLARE
    found_session_id TEXT;
    found_organization_id TEXT;
    found_team_id TEXT;
    personal_organization_id TEXT;
    personal_team_id TEXT;
BEGIN
    IF NEW."scopeKey" <> '__scope__' THEN
        RETURN NEW;
    END IF;
    SELECT scope.organization_id, scope.team_id
      INTO personal_organization_id, personal_team_id
      FROM personal_default_scope_of_workspace(NEW."workspaceId") scope;
    IF NEW."isUserGlobalConfig" THEN
        NEW."scopeResolved" := true;
        NEW."scopeKey" := '__user_global__';
    ELSIF NEW."organizationId" IS NOT NULL THEN
        NEW."scopeResolved" := true;
        NEW."scopeKey" := NEW."organizationId" || ':' || COALESCE(NEW."teamId", '__org__');
    ELSIF NEW."path" LIKE '/skills/%' THEN
        NEW."scopeResolved" := true;
        IF personal_organization_id IS NULL THEN
            NEW."isUserGlobalConfig" := true;
            NEW."scopeKey" := '__user_global__';
        ELSE
            NEW."organizationId" := personal_organization_id;
            NEW."teamId" := personal_team_id;
            NEW."isUserGlobalConfig" := false;
            NEW."scopeKey" := personal_organization_id || ':' || personal_team_id;
        END IF;
    ELSE
        IF NEW."path" ~ '^/sessions/[^/]+/' THEN
            SELECT session.id, session."organizationId", session."teamId"
              INTO found_session_id, found_organization_id, found_team_id
              FROM "UserWorkspace" workspace
              JOIN "ChatSession" session
                ON session.id = substring(NEW."path" FROM '^/sessions/([^/]+)/')
               AND session."userId" = workspace."userId"
             WHERE workspace.id = NEW."workspaceId";
        END IF;
        IF found_session_id IS NOT NULL THEN
            IF found_team_id IS NULL THEN
                SELECT team.id INTO found_team_id
                  FROM "Organization" org
                  JOIN "Team" team
                    ON team."orgId" = org.id
                   AND team."isDefault"
                   AND team."archivedAt" IS NULL
                 WHERE org.id = found_organization_id
                   AND org."isPersonal"
                   AND org."deletedAt" IS NULL
                 ORDER BY team."createdAt", team.id
                 LIMIT 1;
            END IF;
            NEW."organizationId" := found_organization_id;
            NEW."teamId" := found_team_id;
            NEW."sessionId" := found_session_id;
            NEW."scopeResolved" := true;
            NEW."scopeKey" := COALESCE(found_organization_id, '__personal__')
                || ':' || COALESCE(found_team_id, '__org__');
        ELSIF personal_organization_id IS NOT NULL THEN
            NEW."organizationId" := personal_organization_id;
            NEW."teamId" := personal_team_id;
            NEW."sessionId" := NULL;
            NEW."scopeResolved" := true;
            NEW."scopeKey" := personal_organization_id || ':' || personal_team_id;
        ELSE
            NEW."scopeResolved" := false;
            NEW."scopeKey" := '__legacy_quarantine__';
        END IF;
    END IF;
    IF NEW."folderId" IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM "UserWorkspaceFolder" folder
         WHERE folder.id = NEW."folderId" AND folder."scopeKey" = NEW."scopeKey"
    ) THEN
        NEW."folderId" := NULL;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION resolve_unscoped_workspace_folder()
RETURNS TRIGGER AS $$
DECLARE
    personal_organization_id TEXT;
    personal_team_id TEXT;
BEGIN
    IF NEW."scopeKey" <> '__scope__' THEN
        RETURN NEW;
    END IF;
    IF NEW."organizationId" IS NOT NULL THEN
        NEW."scopeResolved" := true;
        NEW."scopeKey" := NEW."organizationId" || ':' || COALESCE(NEW."teamId", '__org__');
        RETURN NEW;
    END IF;
    SELECT scope.organization_id, scope.team_id
      INTO personal_organization_id, personal_team_id
      FROM personal_default_scope_of_workspace(NEW."workspaceId") scope;
    IF personal_organization_id IS NULL THEN
        NEW."scopeResolved" := false;
        NEW."scopeKey" := '__legacy_quarantine__';
    ELSE
        NEW."organizationId" := personal_organization_id;
        NEW."teamId" := personal_team_id;
        NEW."scopeResolved" := true;
        NEW."scopeKey" := personal_organization_id || ':' || personal_team_id;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DO $search_path$
DECLARE
    app_schema TEXT := current_schema();
BEGIN
    EXECUTE format(
        'ALTER FUNCTION %I.resolve_unscoped_workspace_file() '
        'SET search_path = pg_catalog, %I, pg_temp',
        app_schema,
        app_schema
    );
    EXECUTE format(
        'ALTER FUNCTION %I.resolve_unscoped_workspace_folder() '
        'SET search_path = pg_catalog, %I, pg_temp',
        app_schema,
        app_schema
    );
    EXECUTE format(
        'ALTER FUNCTION %I.personal_default_scope_of_workspace(TEXT) '
        'SET search_path = pg_catalog, %I, pg_temp',
        app_schema,
        app_schema
    );
END
$search_path$;

DROP TRIGGER IF EXISTS b_resolve_unscoped_workspace_file ON "UserWorkspaceFile";
CREATE TRIGGER b_resolve_unscoped_workspace_file
BEFORE INSERT ON "UserWorkspaceFile"
FOR EACH ROW EXECUTE FUNCTION resolve_unscoped_workspace_file();

DROP TRIGGER IF EXISTS b_resolve_unscoped_workspace_folder ON "UserWorkspaceFolder";
CREATE TRIGGER b_resolve_unscoped_workspace_folder
BEFORE INSERT ON "UserWorkspaceFolder"
FOR EACH ROW EXECUTE FUNCTION resolve_unscoped_workspace_folder();

-- From 20261016173500_skill_submission_org, line 1.

ALTER TABLE "SkillListing" ADD COLUMN "organizationId" TEXT;

-- From 20261016220000_personal_routine_organization, lines 2-3, added NOT
-- VALID, then validated.

ALTER TABLE "ExpertRoutine" ADD CONSTRAINT "ExpertRoutine_organizationId_fkey"
  FOREIGN KEY ("organizationId") REFERENCES "Organization"("id") ON DELETE CASCADE ON UPDATE CASCADE NOT VALID;

-- From 20261016220000_personal_routine_organization, lines 10-28.

-- Old writers may omit scope during a rolling deploy. Only the durable original
-- personal organization can supply it; navigation state is never consulted.
CREATE FUNCTION personal_routine_organization() RETURNS trigger AS $$
BEGIN
  IF NEW."expertId" IS NULL AND NEW."organizationId" IS NULL THEN
    SELECT "organizationId" INTO NEW."organizationId"
    FROM "PersonalMemoryOrganization" WHERE "userId" = NEW."userId";
  END IF;
  IF TG_OP = 'UPDATE' AND OLD."organizationId" IS NOT NULL
     AND (NEW."organizationId" IS DISTINCT FROM OLD."organizationId"
          OR NEW."userId" IS DISTINCT FROM OLD."userId"
          OR NEW."expertId" IS DISTINCT FROM OLD."expertId") THEN
    RAISE EXCEPTION 'Routine ownership is immutable';
  END IF;
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER personal_routine_organization BEFORE INSERT OR UPDATE ON "ExpertRoutine"
FOR EACH ROW EXECUTE FUNCTION personal_routine_organization();

-- From 20261101120000_restore_org_store_view_scope, lines 9-54.
-- StoreSubmission with each version's exact organization and team.

CREATE OR REPLACE VIEW "StoreSubmission" AS
WITH review_stats AS (
    SELECT
        "storeListingVersionId" AS version_id,
        avg(score)              AS avg_rating,
        count(*)                AS review_count
    FROM "StoreListingReview"
    GROUP BY "storeListingVersionId"
)
SELECT
    sl.id              AS listing_id,
    sl."owningUserId"  AS user_id,
    sl.slug            AS slug,

    slv.id                   AS listing_version_id,
    slv.version              AS listing_version,
    slv."agentGraphId"       AS graph_id,
    slv."agentGraphVersion"  AS graph_version,
    slv.name                 AS name,
    slv."subHeading"         AS sub_heading,
    slv.description          AS description,
    slv.instructions         AS instructions,
    slv.categories           AS categories,
    slv."imageUrls"          AS image_urls,
    slv."videoUrl"           AS video_url,
    slv."agentOutputDemoUrl" AS agent_output_demo_url,
    slv."submittedAt"        AS submitted_at,
    slv."changesSummary"     AS changes_summary,
    slv."submissionStatus"   AS status,
    slv."reviewedAt"         AS reviewed_at,
    slv."reviewerId"         AS reviewer_id,
    slv."reviewComments"     AS review_comments,
    slv."internalComments"   AS internal_comments,
    slv."isDeleted"          AS is_deleted,

    COALESCE(run_stats.run_count, 0::bigint) AS run_count,
    COALESCE(review_stats.review_count, 0::bigint) AS review_count,
    COALESCE(review_stats.avg_rating, 0.0)::double precision AS review_avg_rating,

    slv."organizationId"     AS organization_id,
    slv."teamId"             AS team_id
FROM      "StoreListing"        sl
JOIN      "StoreListingVersion" slv     ON slv."storeListingId" = sl.id
LEFT JOIN review_stats                  ON review_stats.version_id = slv.id
LEFT JOIN mv_agent_run_counts run_stats ON run_stats.graph_id = slv."agentGraphId"
WHERE     sl."isDeleted" = false;

-- From 20261104150000_store_creator_live_visible_listings, lines 12-82.
-- StoreCreator: dev's visible-listing rule and the branch's live-version
-- rule (a listing whose active version was deleted is not counted).

CREATE OR REPLACE VIEW "StoreCreator" AS
WITH creator_listings AS (
    SELECT
        sl.id                    AS listing_id,
        sl."owningUserId",
        active_slv.id            AS active_version_id,
        active_slv."agentGraphId"
    FROM "StoreListing" sl
    JOIN "StoreListingVersion" active_slv
      ON active_slv."storeListingId" = sl.id
     AND active_slv.id = sl."activeVersionId"
     AND active_slv."submissionStatus" = 'APPROVED'
     AND active_slv."isAvailable" = true
     AND active_slv."isDeleted" = false
    JOIN "AgentGraph" ag
      ON ag.id = active_slv."agentGraphId"
     AND ag.version = active_slv."agentGraphVersion"
    WHERE sl."isDeleted" = false
      AND sl."hasApprovedVersion" = true
),
creator_runs AS (
    SELECT
        cl."owningUserId",
        COUNT(*)                        AS num_agents,
        SUM(COALESCE(ar.run_count, 0))  AS agent_runs
    FROM creator_listings cl
    LEFT JOIN "mv_agent_run_counts" ar
           ON ar.graph_id = cl."agentGraphId"
    GROUP BY cl."owningUserId"
),
creator_ratings AS (
    SELECT
        cl."owningUserId",
        AVG(sr.score::numeric) AS agent_rating
    FROM creator_listings cl
    JOIN "StoreListingVersion" slv
      ON slv."storeListingId" = cl.listing_id
     AND slv."submissionStatus" = 'APPROVED'
    JOIN "StoreListingReview" sr
      ON sr."storeListingVersionId" = slv.id
    GROUP BY cl."owningUserId"
),
creator_categories AS (
    SELECT
        cl."owningUserId",
        array_agg(DISTINCT cat ORDER BY cat)
          FILTER (WHERE cat IS NOT NULL AND cat != '') AS all_categories
    FROM creator_listings cl
    JOIN "StoreListingVersion" slv
      ON slv.id = cl.active_version_id
    LEFT JOIN LATERAL unnest(COALESCE(slv.categories, ARRAY[]::text[])) AS cat ON true
    GROUP BY cl."owningUserId"
)
SELECT
    p.username,
    p.name,
    p."avatarUrl"                                AS avatar_url,
    p.description,
    COALESCE(cc.all_categories, ARRAY[]::text[]) AS top_categories,
    p.links,
    p."isFeatured"                               AS is_featured,
    COALESCE(cr.num_agents, 0::bigint)           AS num_agents,
    COALESCE(crt.agent_rating, 0.0)              AS agent_rating,
    COALESCE(cr.agent_runs, 0::numeric)          AS agent_runs,
    o.name                                       AS org_name
FROM "Profile" p
LEFT JOIN creator_runs cr        ON cr."owningUserId" = p."userId"
LEFT JOIN creator_ratings crt    ON crt."owningUserId" = p."userId"
LEFT JOIN creator_categories cc  ON cc."owningUserId" = p."userId"
LEFT JOIN "OrgMember" om ON om."userId" = p."userId" AND om."isOwner" = true
LEFT JOIN "Organization" o ON o.id = om."orgId" AND o."isPersonal" = true;

-- From 20261207120000_team_owned_workflows, lines 1-17.
-- AgentGraph.createdByUserId and its index came with the additive schema.

-- A team, or its organization, can own a workflow and its library entry
-- (OwnerType). A row it owns has no userId, so it never goes with a person's
-- account; AgentGraph.createdByUserId keeps who saved each version. Every
-- existing row stays person-owned.

-- CreateEnum
CREATE TYPE "OwnerType" AS ENUM ('USER', 'TEAM', 'ORG');

-- AlterTable
ALTER TABLE "AgentGraph"
    ADD COLUMN "ownerType" "OwnerType" NOT NULL DEFAULT 'USER',
    ALTER COLUMN "userId" DROP NOT NULL;

ALTER TABLE "LibraryAgent"
    ADD COLUMN "ownerType" "OwnerType" NOT NULL DEFAULT 'USER',
    ALTER COLUMN "userId" DROP NOT NULL;

-- From 20260826120000_org_single_owner, lines 66-72.
-- LibraryAgent.scopeKey came in nullable with the additive schema.
-- 20261219115900 fills it, without holding a lock that blocks writes; its
-- default comes here, and data step 4 makes it required.


ALTER TABLE "LibraryAgent"
ALTER COLUMN "scopeKey" SET DEFAULT '__scope__';

-- From 20260826120000_org_single_owner, lines 79-92, with its search path set
-- as 20260827130000_schema_safe_trigger_search_paths sets it.

CREATE OR REPLACE FUNCTION sync_library_agent_scope_key()
RETURNS TRIGGER AS $$
BEGIN
    NEW."scopeKey" := COALESCE(NEW."organizationId", '__personal__')
        || ':' || COALESCE(NEW."teamId", '__org__');
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

DROP TRIGGER IF EXISTS sync_library_agent_scope ON "LibraryAgent";
CREATE TRIGGER sync_library_agent_scope
BEFORE INSERT OR UPDATE OF "organizationId", "teamId"
ON "LibraryAgent" FOR EACH ROW EXECUTE FUNCTION sync_library_agent_scope_key();

-- Entries written since 20261219115900 filled the column, before the trigger
-- above stood.
UPDATE "LibraryAgent"
SET "scopeKey" = COALESCE("organizationId", '__personal__')
    || ':' || COALESCE("teamId", '__org__')
WHERE "scopeKey" IS NULL;

DO $$
DECLARE
    app_schema TEXT := current_schema();
    function_name TEXT;
BEGIN
    FOREACH function_name IN ARRAY ARRAY[
        'sync_library_agent_scope_key',
        'personal_routine_organization'
    ]
    LOOP
        EXECUTE format(
            'ALTER FUNCTION %I.%I() SET search_path = pg_catalog, %I, pg_temp',
            app_schema,
            function_name,
            app_schema
        );
    END LOOP;
END $$;

-- From 20261207120000_team_owned_workflows, lines 24-38, and
-- 20261207120001_validate_team_owned_workflows line 5.

-- A team's or organization's library entry is one per workflow version and
-- place; a person's entries are already unique per person
-- (LibraryAgent_userId_agentGraphId_agentGraphVersion_scopeKey_key), which
-- counts no two null userIds as equal.

-- AddForeignKey
-- NOT VALID keeps the ACCESS EXCLUSIVE window on AgentGraph to a catalog
-- update; 20261207120001 validates it in its own transaction. Every existing
-- row has a null createdByUserId.
ALTER TABLE "AgentGraph"
    ADD CONSTRAINT "AgentGraph_createdByUserId_fkey" FOREIGN KEY ("createdByUserId")
    REFERENCES "User"("id") ON DELETE SET NULL ON UPDATE CASCADE NOT VALID;

-- From 20260826210000_scope_execution_notifications, lines 68-71, added NOT
-- VALID, then validated.

ALTER TABLE "AlertCondition"
ADD CONSTRAINT "AlertCondition_sourceGraphExecutionId_fkey"
FOREIGN KEY ("sourceGraphExecutionId") REFERENCES "AgentGraphExecution"("id")
ON DELETE CASCADE ON UPDATE CASCADE NOT VALID;

-- From 20261203120000_chat_session_participants, lines 10-13, added NOT VALID,
-- then validated.

ALTER TABLE "ChatMessage"
    ADD CONSTRAINT "ChatMessage_authorUserId_fkey"
    FOREIGN KEY ("authorUserId") REFERENCES "User"("id")
    ON DELETE SET NULL ON UPDATE CASCADE NOT VALID;

-- From 20261203120000_chat_session_participants, line 6.

ALTER TABLE "ChatSession" ADD COLUMN "isMultiplayer" BOOLEAN NOT NULL DEFAULT false;

