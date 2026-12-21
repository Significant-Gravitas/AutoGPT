-- Data step 4 (release D): each company's default team is General, with
-- everyone in the company in it, holding their organization role
-- (`api/features/orgs/general_team.py`). This release's code keeps that so
-- for every change it makes; this brings the companies already there in
-- line. A personal organization is left alone.
--
-- Self-hosted installs see it too: a team organization's default team named
-- "Default" becomes "General" (unless one of its teams already has that
-- name, which a notice lists), and each active member is put back in it with
-- their organization role. The name is compared in NFKC, which needs a UTF8
-- database (the default).
--
-- In a file of its own, before the guards (20261222120202_tenancy_guards):
-- its locks are taken up front in the app's order and held until it commits,
-- and nothing else here holds them longer.

-- Fail rather than queue every query on a table behind a long transaction;
-- the block below waits at most 10 s for each lock, as the app's checked
-- calls outside a request do.
SET LOCAL lock_timeout = '10s';

-- From 20261214130000_general_team_name, lines 1-215, with its role sync
-- limited to members active in the company.

-- A company's default team is General (`api/features/orgs/general_team.py`):
-- everyone in the company is in it, with their organization role. Personal
-- organizations are left alone.
--
-- 1. The name. New companies call it General, and so does converting a personal
--    organization. Rename the live default team of an existing company that
--    isn't deleted from "Default". A default team an admin already renamed
--    keeps its name. So does one whose company already has a team called
--    General, compared as `general_team.is_reserved_name` compares (in NFKC,
--    without invisible characters or the spaces around it, lowercased, with
--    the pattern and the spaces `general_team` holds), so no company has two
--    teams whose names differ only so; each of those is listed in a notice.
--    Every team counts, an archived one too: archiving renames a team with a
--    "[deleted ...]" suffix, so one never matches, and an archived team keeps
--    its name under the unique constraint.
-- 2. The roles. Each member of a company's live default team who is active in
--    the company holds their organization role there: the organization's owner
--    and admins are its admins, and its billing managers its billing managers.
--    Someone suspended, or whose removal didn't finish, keeps the team role
--    they have. The writes keep them so from now on.
-- 3. The members. Everyone active in a company is in its live default team, with
--    their organization role.
--
-- Locks. Every write to "TeamMember" fires a_lock_live_tenancy_change, which
-- takes the exclusive side of the row's org-user, org and team locks. Row by
-- row, a bulk write would take them out of the order the app takes them in
-- (every org-user lock, then the org's, then the team's), and a live check
-- holding one of those org-user locks while it waits for the org's could
-- deadlock with it. So the rows each write touches are fixed first, and their
-- locks taken up front in the app's order: every org-user lock, then every
-- org's, then every team's, each in key order (`backend.data.tenancy`). The
-- writes then find them held. How many of each it takes is noted before it
-- takes any, so a deploy shows its size first: each is held until the
-- migration commits. The trigger stays on, unlike the bulk moves of
-- 20261104140000_one_personal_team_slot: these writes change who is in a team
-- and with which role, which is what its locks keep live checks in step with.
-- A lock is waited for at most 10 s, as the app's checked calls outside a
-- request wait; past that the migration fails rather than holding the app up,
-- and the deploy can retry it.
DO $$
DECLARE
    name_invisible_characters CONSTANT text :=
        '[\U00000000-\U0000001F\U0000007F-\U0000009F\U000000AD-\U000000AD'
        '\U0000034F-\U0000034F\U00000600-\U00000605\U0000061C-\U0000061C'
        '\U000006DD-\U000006DD\U0000070F-\U0000070F\U00000890-\U00000891'
        '\U000008E2-\U000008E2\U0000115F-\U00001160\U000017B4-\U000017B5'
        '\U0000180B-\U0000180F\U0000200B-\U0000200F\U0000202A-\U0000202E'
        '\U00002060-\U0000206F\U00002800-\U00002800\U00003164-\U00003164'
        '\U0000FE00-\U0000FE0F\U0000FEFF-\U0000FEFF\U0000FFA0-\U0000FFA0'
        '\U0000FFF0-\U0000FFFB\U000110BD-\U000110BD\U000110CD-\U000110CD'
        '\U00013430-\U0001343F\U0001BCA0-\U0001BCA3\U0001D173-\U0001D17A'
        '\U000E0000-\U000E0FFF]';
    name_spaces CONSTANT text :=
        chr(32) || chr(5760) || chr(8232) || chr(8233);
    kept RECORD;
    lock_name text;
    org_user_locks bigint;
    org_locks bigint;
    team_locks bigint;
    renamed integer;
    changed integer;
    added integer;
BEGIN
    PERFORM set_config('lock_timeout', '10s', true);

    -- What each write touches, fixed before any lock is taken.
    -- The name is compared with General the same way in all three statements
    -- of this file that do it, and in `general_team._NAME_GENERAL`.
    CREATE TEMP TABLE general_team_renamed ON COMMIT DROP AS
    SELECT t."id" AS team_id, t."orgId" AS org_id
    FROM "Team" t
    JOIN "Organization" o ON o."id" = t."orgId"
    WHERE o."isPersonal" = false
      AND o."deletedAt" IS NULL
      AND t."isDefault" = true
      AND t."archivedAt" IS NULL
      AND t."name" = 'Default'
      AND NOT EXISTS (
          SELECT 1 FROM "Team" named
          WHERE named."orgId" = t."orgId"
            AND lower(btrim(regexp_replace(normalize(named."name", NFKC), name_invisible_characters, '', 'g'), name_spaces)) = 'general'
      );

    CREATE TEMP TABLE general_team_roles ON COMMIT DROP AS
    SELECT m."id" AS member_id, t."orgId" AS org_id, t."id" AS team_id, m."userId" AS user_id
    FROM "TeamMember" m
    JOIN "Team" t ON t."id" = m."teamId"
    JOIN "Organization" o ON o."id" = t."orgId"
    JOIN "OrgMember" om ON om."orgId" = t."orgId" AND om."userId" = m."userId"
    WHERE t."isDefault" = true
      AND t."archivedAt" IS NULL
      AND o."isPersonal" = false
      AND o."deletedAt" IS NULL
      AND om."status" = 'ACTIVE'
      AND (
          m."isAdmin" <> (om."isOwner" OR om."isAdmin")
          OR m."isBillingManager" <> om."isBillingManager"
      );

    CREATE TEMP TABLE general_team_missing ON COMMIT DROP AS
    SELECT t."orgId" AS org_id, t."id" AS team_id, om."userId" AS user_id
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

    -- Their locks, in the app's order: every org-user lock (step 1), then every
    -- org's (step 2), then every team's (step 3), each step in key order.
    CREATE TEMP TABLE general_team_locks ON COMMIT DROP AS
    SELECT 1 AS step, ('tenancy:org-user:' || people.org_id || ':' || people.user_id) COLLATE "C" AS k
    FROM (
        SELECT org_id, user_id FROM general_team_roles
        UNION SELECT org_id, user_id FROM general_team_missing
    ) people
    UNION
    SELECT 2, ('tenancy:org:' || orgs.org_id) COLLATE "C"
    FROM (
        SELECT org_id FROM general_team_renamed
        UNION SELECT org_id FROM general_team_roles
        UNION SELECT org_id FROM general_team_missing
    ) orgs
    UNION
    SELECT 3, ('tenancy:team:' || teams.team_id) COLLATE "C"
    FROM (
        SELECT team_id FROM general_team_renamed
        UNION SELECT team_id FROM general_team_roles
        UNION SELECT team_id FROM general_team_missing
    ) teams;

    SELECT count(*) FILTER (WHERE step = 1),
           count(*) FILTER (WHERE step = 2),
           count(*) FILTER (WHERE step = 3)
    INTO org_user_locks, org_locks, team_locks
    FROM general_team_locks;
    RAISE NOTICE 'general_team_name: % org-user, % org and % team locks to take', org_user_locks, org_locks, team_locks;

    FOR lock_name IN SELECT k FROM general_team_locks ORDER BY step, k LOOP
        PERFORM pg_advisory_xact_lock(hashtextextended(lock_name, 0));
    END LOOP;

    -- The writes, each checked again under the locks. The name comparison
    -- is general_team_renamed's.
    UPDATE "Team" t
    SET "name" = 'General', "updatedAt" = now() AT TIME ZONE 'UTC'
    FROM general_team_renamed r
    WHERE t."id" = r.team_id
      AND t."name" = 'Default'
      AND NOT EXISTS (
          SELECT 1 FROM "Team" taken
          WHERE taken."orgId" = t."orgId"
            AND lower(btrim(regexp_replace(normalize(taken."name", NFKC), name_invisible_characters, '', 'g'), name_spaces)) = 'general'
      );
    GET DIAGNOSTICS renamed = ROW_COUNT;
    RAISE NOTICE 'general_team_name: % default teams renamed General', renamed;

    -- The name comparison is general_team_renamed's.
    FOR kept IN
        SELECT t."orgId"
        FROM "Team" t
        JOIN "Organization" o ON o."id" = t."orgId"
        WHERE o."isPersonal" = false
          AND o."deletedAt" IS NULL
          AND t."isDefault" = true
          AND t."archivedAt" IS NULL
          AND t."name" = 'Default'
          AND EXISTS (
              SELECT 1 FROM "Team" other
              WHERE other."orgId" = t."orgId"
                AND lower(btrim(regexp_replace(normalize(other."name", NFKC), name_invisible_characters, '', 'g'), name_spaces)) = 'general'
          )
    LOOP
        RAISE NOTICE 'organization % keeps its default team named Default: another of its teams is called General', kept."orgId";
    END LOOP;

    UPDATE "TeamMember" m
    SET "isAdmin" = (om."isOwner" OR om."isAdmin"),
        "isBillingManager" = om."isBillingManager",
        "updatedAt" = now() AT TIME ZONE 'UTC'
    FROM general_team_roles r, "OrgMember" om
    WHERE m."id" = r.member_id
      AND om."orgId" = r.org_id
      AND om."userId" = r.user_id
      AND om."status" = 'ACTIVE'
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
        x.team_id,
        x.user_id,
        om."isOwner" OR om."isAdmin",
        om."isBillingManager",
        'ACTIVE'::"OrgMemberStatus",
        now() AT TIME ZONE 'UTC'
    FROM general_team_missing x
    JOIN "OrgMember" om ON om."orgId" = x.org_id AND om."userId" = x.user_id
    WHERE om."status" = 'ACTIVE'
      AND NOT EXISTS (
          SELECT 1 FROM "TeamMember" m
          WHERE m."teamId" = x.team_id AND m."userId" = x.user_id
      );
    GET DIAGNOSTICS added = ROW_COUNT;
    RAISE NOTICE 'general_team_name: % company members put back in their default team', added;
END $$;
