-- Skill owner keys, part 2: the short key on each learned-skill source, review,
-- version and use event takes the organization its row carries, as part 1
-- (20261222120100_skill_owner_keys_merge) did for heads and suppressions.
-- None of these four tables has a unique key that
-- holds the owner key, so no row needs a merge, and the code reads both forms
-- until every row is in the full one.
--
-- These tables can be large, so each goes in batches, each committed on its
-- own: no row is held locked for longer than one batch, and a write to a row
-- waits at most that long. Which rows change is listed once per table,
-- numbered, then taken in turn. The current code writes the full form, so
-- no new short-form row appears while this runs. Only short keys with an
-- organization change, so this can run again.
--
-- One DO block is the only statement in the file, so that it can commit
-- between batches: Prisma sends a migration's statements together, and a
-- second one would put the whole file in one transaction.
--
-- So no statement can set its timeout: PostgreSQL arms a statement's timer
-- when it starts, and a setting made inside the block neither re-arms it nor
-- outlives the block's first COMMIT. The rewrite runs as one statement under
-- the migration connection's own statement_timeout; run it with none. If it
-- stops partway, the batches already committed stay rewritten: mark the
-- migration rolled back (`prisma migrate resolve --rolled-back <this
-- folder's name>`) and deploy again, and it rewrites the rest.
--
-- From 20261016173000_private_experts_skills_org: its statements that give
-- a short owner key on SkillLearningSource, SkillLearningReview, SkillVersion
-- and SkillUseEvent its organization's form ('org:' || "organizationId" ||
-- ':' || "ownerKey", for a row with an organization), here in batches.
DO $rewrite$
DECLARE
    batch_size CONSTANT INTEGER := 5000;
    skill_table TEXT;
    last_row BIGINT;
    total_rows BIGINT;
    rewritten BIGINT;
    batch_rewritten INTEGER;
BEGIN
    FOREACH skill_table IN ARRAY ARRAY[
        'SkillLearningSource',
        'SkillLearningReview',
        'SkillVersion',
        'SkillUseEvent'
    ] LOOP
        PERFORM set_config('lock_timeout', '5s', true);
        DROP TABLE IF EXISTS pg_temp.short_owner_keys_to_rewrite;
        EXECUTE format(
            'CREATE TEMP TABLE short_owner_keys_to_rewrite AS '
            'SELECT ROW_NUMBER() OVER (ORDER BY "id") AS row_number, "id" '
            'FROM %I '
            'WHERE "organizationId" IS NOT NULL AND "ownerKey" NOT LIKE %L',
            skill_table,
            'org:%'
        );
        CREATE UNIQUE INDEX ON short_owner_keys_to_rewrite (row_number);
        -- Autovacuum never analyzes a temporary table: without statistics,
        -- the batch update could scan the list whole for each batch.
        ANALYZE short_owner_keys_to_rewrite;
        SELECT COUNT(*) INTO total_rows FROM short_owner_keys_to_rewrite;
        COMMIT;
        last_row := 0;
        rewritten := 0;
        WHILE last_row < total_rows LOOP
            PERFORM set_config('lock_timeout', '10s', true);
            EXECUTE format(
                'UPDATE %I AS target '
                'SET "ownerKey" = %L || target."organizationId" || %L || target."ownerKey" '
                'FROM short_owner_keys_to_rewrite AS batch '
                'WHERE batch.row_number > $1 AND batch.row_number <= $2 '
                'AND target."id" = batch."id" '
                'AND target."organizationId" IS NOT NULL '
                'AND target."ownerKey" NOT LIKE %L',
                skill_table,
                'org:',
                ':',
                'org:%'
            ) USING last_row, last_row + batch_size;
            GET DIAGNOSTICS batch_rewritten = ROW_COUNT;
            rewritten := rewritten + batch_rewritten;
            last_row := last_row + batch_size;
            COMMIT;
        END LOOP;
        DROP TABLE short_owner_keys_to_rewrite;
        RAISE NOTICE 'skill_owner_keys_rewrite: % of % % rows took their organization''s key',
            rewritten, total_rows, skill_table;
    END LOOP;
END
$rewrite$;
