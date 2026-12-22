-- A change to someone's membership of an organization or team takes the
-- exclusive side of that scope's locks, which this release's writes hold the
-- shared side of while they act in it: so removing a member waits for the
-- writes they have in flight there, and no write of theirs lands after.
-- Moved here from data step 4: these triggers only take locks and refuse
-- nothing, so an older server's membership changes go on as before.
--
-- From 20260826120000_org_single_owner, lines 197-265 and 428-446.

-- Fail rather than queue every query on a table behind a long transaction.
SET LOCAL lock_timeout = '5s';

CREATE OR REPLACE FUNCTION lock_org_member_tenancy_change()
RETURNS TRIGGER AS $$
DECLARE
    member_org_id TEXT;
    member_user_id TEXT;
BEGIN
    IF TG_OP = 'DELETE' THEN
        member_org_id := OLD."orgId";
        member_user_id := OLD."userId";
    ELSE
        member_org_id := NEW."orgId";
        member_user_id := NEW."userId";
    END IF;
    PERFORM pg_advisory_xact_lock(
        hashtextextended(
            'tenancy:org-user:' || member_org_id || ':' || member_user_id,
            0
        )
    );
    PERFORM pg_advisory_xact_lock(
        hashtextextended('tenancy:org:' || member_org_id, 0)
    );
    PERFORM 1 FROM "User" WHERE id = member_user_id FOR UPDATE;
    PERFORM 1 FROM "Organization" WHERE id = member_org_id FOR UPDATE;
    IF TG_OP = 'DELETE' THEN
        RETURN OLD;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

CREATE OR REPLACE FUNCTION lock_team_member_tenancy_change()
RETURNS TRIGGER AS $$
DECLARE
    member_org_id TEXT;
    member_team_id TEXT;
    member_user_id TEXT;
BEGIN
    IF TG_OP = 'DELETE' THEN
        member_team_id := OLD."teamId";
        member_user_id := OLD."userId";
    ELSE
        member_team_id := NEW."teamId";
        member_user_id := NEW."userId";
    END IF;
    SELECT "orgId" INTO member_org_id FROM "Team" WHERE id = member_team_id;
    PERFORM pg_advisory_xact_lock(
        hashtextextended(
            'tenancy:org-user:' || member_org_id || ':' || member_user_id,
            0
        )
    );
    PERFORM pg_advisory_xact_lock(
        hashtextextended('tenancy:org:' || member_org_id, 0)
    );
    PERFORM pg_advisory_xact_lock(
        hashtextextended('tenancy:team:' || member_team_id, 0)
    );
    PERFORM 1 FROM "User" WHERE id = member_user_id FOR UPDATE;
    PERFORM 1 FROM "Organization" WHERE id = member_org_id FOR UPDATE;
    PERFORM 1 FROM "Team" WHERE id = member_team_id FOR UPDATE;
    IF TG_OP = 'DELETE' THEN
        RETURN OLD;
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
        'ALTER FUNCTION %I.lock_org_member_tenancy_change() '
        'SET search_path = pg_catalog, %I, pg_temp',
        app_schema,
        app_schema
    );
    EXECUTE format(
        'ALTER FUNCTION %I.lock_team_member_tenancy_change() '
        'SET search_path = pg_catalog, %I, pg_temp',
        app_schema,
        app_schema
    );
END
$search_path$;

DROP TRIGGER IF EXISTS a_lock_live_tenancy_change ON "OrgMember";
CREATE TRIGGER a_lock_live_tenancy_change
BEFORE INSERT OR UPDATE OR DELETE
ON "OrgMember" FOR EACH ROW EXECUTE FUNCTION lock_org_member_tenancy_change();

DROP TRIGGER IF EXISTS a_lock_live_tenancy_change ON "TeamMember";
CREATE TRIGGER a_lock_live_tenancy_change
BEFORE INSERT OR UPDATE OR DELETE
ON "TeamMember" FOR EACH ROW EXECUTE FUNCTION lock_team_member_tenancy_change();
