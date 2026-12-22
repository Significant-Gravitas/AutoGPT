-- Rows a personal organization holds at its home (no team) move into its
-- default team, where the base reads a personal organization's rows: the
-- release before this one wrote a personal row with the organization the
-- request named and no team. Data step 2's triggers send every later such
-- write to the default team, so nothing lands at the home after this.
--
-- From 20261104140000_one_personal_team_slot, lines 139-409, the move that
-- data step 2 left "not written yet", as the base needs it:
-- - without the guard triggers' switching off and on, as data step 4 adds
--   those guards;
-- - without the workspace files and folders, which data step 1 places in the
--   default team itself;
-- - without the collision checks: until data step 3 drops them, the keys one
--   per person (library entries, root folders) keep two such rows from
--   meeting in the default team;
-- - chats and runs, the two large tables, move in batches in the next two
--   files.
-- Each statement moves only rows still at the home, so the step can run again.

-- Fail rather than queue every query on a table behind a long transaction.
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30min';

-- Who may hold rows in each slot, checked once here instead of per row: an
-- active member of both the personal organization and its default team. Rows
-- of anyone else stay where they are.
CREATE TEMP TABLE personal_slot_member ON COMMIT DROP AS
SELECT DISTINCT ON (org.id, team_member."userId")
    org.id AS org_id,
    team.id AS team_id,
    team_member."userId" AS user_id
FROM "Organization" AS org
JOIN "Team" AS team
  ON team."orgId" = org.id
 AND team."isDefault"
 AND team."archivedAt" IS NULL
JOIN "TeamMember" AS team_member
  ON team_member."teamId" = team.id
 AND team_member.status = 'ACTIVE'
JOIN "OrgMember" AS org_member
  ON org_member."orgId" = org.id
 AND org_member."userId" = team_member."userId"
 AND org_member.status = 'ACTIVE'
WHERE org."isPersonal"
  AND org."deletedAt" IS NULL
ORDER BY org.id, team_member."userId", team."createdAt", team.id;
CREATE UNIQUE INDEX ON personal_slot_member (org_id, user_id);
ANALYZE personal_slot_member;

UPDATE "AgentGraph" AS resource
SET "teamId" = member.team_id
FROM personal_slot_member AS member
WHERE resource."organizationId" = member.org_id
  AND resource."userId" = member.user_id
  AND resource."teamId" IS NULL;

UPDATE "StoreListingVersion" AS version
SET "teamId" = graph."teamId"
FROM "AgentGraph" AS graph, personal_slot_member AS member
WHERE graph.id = version."agentGraphId"
  AND graph.version = version."agentGraphVersion"
  AND graph."organizationId" = member.org_id
  AND graph."userId" = member.user_id
  AND graph."teamId" = member.team_id
  AND version."organizationId" = member.org_id
  AND version."teamId" IS NULL;

UPDATE "LibraryFolder" AS resource
SET "teamId" = member.team_id
FROM personal_slot_member AS member
WHERE resource."organizationId" = member.org_id
  AND resource."userId" = member.user_id
  AND resource."teamId" IS NULL;

UPDATE "LibraryAgent" AS resource
SET "teamId" = member.team_id
FROM personal_slot_member AS member
WHERE resource."organizationId" = member.org_id
  AND resource."userId" = member.user_id
  AND resource."teamId" IS NULL;

UPDATE "AgentPreset" AS resource
SET "teamId" = member.team_id
FROM personal_slot_member AS member
WHERE resource."organizationId" = member.org_id
  AND resource."userId" = member.user_id
  AND resource."teamId" IS NULL;

UPDATE "IntegrationWebhook" AS resource
SET "teamId" = member.team_id
FROM personal_slot_member AS member
WHERE resource."organizationId" = member.org_id
  AND resource."userId" = member.user_id
  AND resource."teamId" IS NULL;

UPDATE "Expert" AS resource
SET "teamId" = member.team_id
FROM personal_slot_member AS member
WHERE resource."organizationId" = member.org_id
  AND resource."ownerUserId" = member.user_id
  AND resource."teamId" IS NULL;

UPDATE "AlertCondition" AS resource
SET "teamId" = member.team_id
FROM personal_slot_member AS member
WHERE resource."organizationId" = member.org_id
  AND resource."userId" = member.user_id
  AND resource."teamId" IS NULL;

UPDATE "BuilderSearchHistory" AS resource
SET "teamId" = member.team_id
FROM personal_slot_member AS member
WHERE resource."organizationId" = member.org_id
  AND resource."userId" = member.user_id
  AND resource."teamId" IS NULL;

UPDATE "PendingHumanReview" AS resource
SET "teamId" = member.team_id
FROM personal_slot_member AS member
WHERE resource."organizationId" = member.org_id
  AND resource."userId" = member.user_id
  AND resource."teamId" IS NULL;

UPDATE "UserNotificationBatch" AS resource
SET "teamId" = member.team_id
FROM personal_slot_member AS member
WHERE resource."organizationId" = member.org_id
  AND resource."userId" = member.user_id
  AND resource."teamId" IS NULL;

-- A personal key acts in its restriction: fill it, and keep its team the same.
UPDATE "APIKey" AS key
SET "teamIdRestriction" = member.team_id,
    "teamId" = member.team_id
FROM personal_slot_member AS member
WHERE key."organizationId" = member.org_id
  AND key."userId" = member.user_id
  AND COALESCE(key."teamIdRestriction", key."teamId", member.team_id)
      = member.team_id
  AND (
      key."teamIdRestriction" IS NULL
      OR key."teamId" IS DISTINCT FROM key."teamIdRestriction"
  );
