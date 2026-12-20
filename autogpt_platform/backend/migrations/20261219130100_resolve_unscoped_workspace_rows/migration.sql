-- Workspace files and folders an older server writes while this release rolls
-- out. That server doesn't know the scope columns, so its row keeps the
-- column default "__scope__" for scopeKey, which this release's code never
-- writes (it sets the key, as data step 4's checks will). Each such row is
-- placed by the rule data steps 1 and 2 apply to the rows already there, as it
-- is inserted, so none written during the rollout is left unplaced:
-- - a file under /skills/ goes to its owner's personal organization's default
--   team (step 1 makes it the user's own config, step 2 moves that there);
-- - a file under /sessions/<chat>/ takes that chat's organization and team;
-- - any other file, and every folder (step 1 places a folder by its files,
--   and a new one has none), waits unplaced, as step 1 leaves what it can't
--   place, and a file put in an unplaced folder goes to the root.
-- Data step 4 drops these triggers once no older server writes.

CREATE OR REPLACE FUNCTION resolve_unscoped_workspace_file()
RETURNS TRIGGER AS $$
DECLARE
    found_session_id TEXT;
    found_organization_id TEXT;
    found_team_id TEXT;
BEGIN
    IF NEW."scopeKey" <> '__scope__' THEN
        RETURN NEW;
    END IF;
    IF NEW."path" LIKE '/skills/%' THEN
        SELECT member."orgId", team.id
          INTO found_organization_id, found_team_id
          FROM "UserWorkspace" workspace
          JOIN "OrgMember" member
            ON member."userId" = workspace."userId" AND member."isOwner"
          JOIN "Organization" org
            ON org.id = member."orgId" AND org."isPersonal" AND org."deletedAt" IS NULL
          JOIN "Team" team
            ON team."orgId" = org.id AND team."isDefault" AND team."archivedAt" IS NULL
         WHERE workspace.id = NEW."workspaceId"
         ORDER BY member."createdAt", member.id, team."createdAt", team.id
         LIMIT 1;
        NEW."scopeResolved" := true;
        IF found_organization_id IS NULL THEN
            NEW."isUserGlobalConfig" := true;
            NEW."scopeKey" := '__user_global__';
        ELSE
            NEW."organizationId" := found_organization_id;
            NEW."teamId" := found_team_id;
            NEW."isUserGlobalConfig" := false;
            NEW."scopeKey" := found_organization_id || ':' || found_team_id;
        END IF;
        RETURN NEW;
    END IF;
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
        NEW."organizationId" := found_organization_id;
        NEW."teamId" := found_team_id;
        NEW."sessionId" := found_session_id;
        NEW."scopeResolved" := true;
        NEW."scopeKey" := COALESCE(found_organization_id, '__personal__')
            || ':' || COALESCE(found_team_id, '__org__');
    ELSE
        NEW."scopeResolved" := false;
        NEW."scopeKey" := '__legacy_quarantine__';
    END IF;
    IF NEW."folderId" IS NOT NULL AND EXISTS (
        SELECT 1 FROM "UserWorkspaceFolder" folder
         WHERE folder.id = NEW."folderId" AND NOT folder."scopeResolved"
    ) THEN
        NEW."folderId" := NULL;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION resolve_unscoped_workspace_folder()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW."scopeKey" <> '__scope__' THEN
        RETURN NEW;
    END IF;
    NEW."scopeResolved" := false;
    NEW."scopeKey" := '__legacy_quarantine__';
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
