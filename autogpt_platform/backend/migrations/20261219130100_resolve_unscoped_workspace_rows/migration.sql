-- Workspace files and folders an older server writes while this release rolls
-- out. That server doesn't know the scope columns, so its row keeps the
-- column default "__scope__" for scopeKey, which this release's code never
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
-- A row that names its organization (an older server never does) keeps it, and
-- only its key is filled.
-- Data step 4 drops these triggers once no older server writes.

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
