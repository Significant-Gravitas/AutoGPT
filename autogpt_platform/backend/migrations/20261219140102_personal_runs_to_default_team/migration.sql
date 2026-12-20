-- A personal organization's runs at its home (no team) move into its
-- default team, as 20261219140100 moves the smaller tables. This table is
-- large, so the move goes in batches, each committed on its own: no row is
-- held locked for longer than one batch, and a write to a row waits at most
-- that long. Which rows move is listed once, numbered, then taken in turn.
-- Data step 2's triggers already send every new such write to the default
-- team. Only rows still at the home move, so this can run again.
--
-- One DO block is the only statement in the file, so that it can commit
-- between batches: Prisma sends a migration's statements together, and a
-- second one would put the whole file in one transaction.
--
-- So no statement can set its timeout: PostgreSQL arms a statement's timer
-- when it starts, and a setting made inside the block neither re-arms it nor
-- outlives the block's first COMMIT. The move runs as one statement under
-- the migration connection's own statement_timeout; run it with none. If it
-- stops partway, the batches already committed stay moved: mark the
-- migration rolled back (`prisma migrate resolve --rolled-back <this
-- folder's name>`) and deploy again, and it moves the rest.
DO $move$
DECLARE
    batch_size CONSTANT INTEGER := 5000;
    last_row BIGINT := 0;
    total_rows BIGINT;
    moved BIGINT := 0;
    batch_moved INTEGER;
BEGIN
    PERFORM set_config('lock_timeout', '5s', true);
    DROP TABLE IF EXISTS personal_runs_to_move;
    CREATE TEMP TABLE personal_runs_to_move AS
    SELECT
        ROW_NUMBER() OVER (ORDER BY resource.id) AS row_number,
        resource.id,
        member.team_id
    FROM "AgentGraphExecution" AS resource
    JOIN (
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
    ORDER BY org.id, team_member."userId", team."createdAt", team.id
    ) AS member
      ON resource."organizationId" = member.org_id
     AND resource."userId" = member.user_id
    WHERE resource."teamId" IS NULL;
    CREATE UNIQUE INDEX ON personal_runs_to_move (row_number);
    SELECT COUNT(*) INTO total_rows FROM personal_runs_to_move;
    COMMIT;
    WHILE last_row < total_rows LOOP
        PERFORM set_config('lock_timeout', '10s', true);
        UPDATE "AgentGraphExecution" AS resource
        SET "teamId" = batch.team_id
        FROM personal_runs_to_move AS batch
        WHERE batch.row_number > last_row
          AND batch.row_number <= last_row + batch_size
          AND resource.id = batch.id
          AND resource."teamId" IS NULL;
        GET DIAGNOSTICS batch_moved = ROW_COUNT;
        moved := moved + batch_moved;
        last_row := last_row + batch_size;
        COMMIT;
    END LOOP;
    DROP TABLE personal_runs_to_move;
    RAISE NOTICE '% of % runs at a personal organization''s home moved into its default team', moved, total_rows;
END
$move$;
