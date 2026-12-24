-- Data step 3's skill owner keys: each short key takes the organization its
-- row carries, as the code reads keys (backend/data/skill_owner_keys.py). Not
-- applied by `prisma migrate deploy`: it runs in a release after the code
-- that reads both forms is in production, as an older server finds its rows
-- by the short key alone.
--
-- The release that applies it re-runs data step 1's fills first, for any row
-- still without an organization; a row that has none keeps its short key.
-- fill_skill_row_organization (20261219125900) stays: it gives every row
-- written without an organization the one the fills would.
--
-- It can run again: only short keys change, and a later run finds none to
-- merge or rewrite. Before the rewrite it merges what an older server wrote
-- in the short form while the full form already stood, which it could not
-- see:
-- - a skill head in both forms keeps the full-form row. The short one's
--   versions join it, numbered with its own by when each was made (first as
--   negatives, so no number is taken twice on the way); the head then names
--   the current version of whichever of the two last changed, unless that one
--   never named a version; pausing either pauses it; then the short head goes;
-- - a suppression in both forms keeps the full-form row, with the short one's
--   evidence added, and the short one goes.
-- Sources, reviews and use events need no merge: their unique keys don't
-- hold the owner key, and a use event names its version by id.

-- Fail rather than queue every query on a table behind a long transaction.
SET LOCAL lock_timeout = '5s';

-- From 20261016173000_private_experts_skills_org, lines 53-54, 67-68, 79-80,
-- 91-92, 103-104, 115-116, after the merge of what is in both forms.

WITH twins AS (
    SELECT short_form."id" AS short_id, full_form."id" AS full_id
    FROM "SkillHead" short_form
    JOIN "SkillHead" full_form
      ON full_form."userId" = short_form."userId"
     AND full_form."skillName" = short_form."skillName"
     AND full_form."ownerKey"
         = 'org:' || short_form."organizationId" || ':' || short_form."ownerKey"
    WHERE short_form."organizationId" IS NOT NULL
      AND short_form."ownerKey" NOT LIKE 'org:%'
),
numbered AS (
    SELECT v."id", twins.full_id, ROW_NUMBER() OVER (
        PARTITION BY twins.full_id
        ORDER BY v."createdAt", v."version", v."id"
    ) AS n
    FROM twins
    JOIN "SkillVersion" v
      ON v."headId" IN (twins.short_id, twins.full_id)
)
UPDATE "SkillVersion" v
SET "headId" = numbered.full_id, "version" = -numbered.n
FROM numbered
WHERE v."id" = numbered."id";

UPDATE "SkillVersion" SET "version" = -"version" WHERE "version" < 0;

WITH twins AS (
    SELECT short_form."id" AS short_id, full_form."id" AS full_id,
           short_form."autoImprove" AS short_auto_improve,
           short_form."learningPausedAt" AS short_learning_paused_at,
           short_form."usePausedAt" AS short_use_paused_at
    FROM "SkillHead" short_form
    JOIN "SkillHead" full_form
      ON full_form."userId" = short_form."userId"
     AND full_form."skillName" = short_form."skillName"
     AND full_form."ownerKey"
         = 'org:' || short_form."organizationId" || ':' || short_form."ownerKey"
    WHERE short_form."organizationId" IS NOT NULL
      AND short_form."ownerKey" NOT LIKE 'org:%'
),
chosen AS (
    SELECT DISTINCT ON (twins.full_id)
        twins.*, head."currentVersionId", head."currentVersion", head."contentHash"
    FROM twins
    JOIN "SkillHead" head ON head."id" IN (twins.short_id, twins.full_id)
    ORDER BY twins.full_id, head."currentVersion" = 0, head."updatedAt" DESC, head."id"
)
UPDATE "SkillHead" head
SET "currentVersionId" = chosen."currentVersionId",
    "currentVersion" = CASE
        WHEN chosen."currentVersionId" IS NOT NULL THEN (
            SELECT v."version" FROM "SkillVersion" v
            WHERE v."id" = chosen."currentVersionId"
        )
        WHEN chosen."currentVersion" > 0 THEN (
            SELECT MAX(v."version") FROM "SkillVersion" v
            WHERE v."headId" = head."id"
        )
        ELSE 0
    END,
    "contentHash" = chosen."contentHash",
    "autoImprove" = head."autoImprove" AND chosen.short_auto_improve,
    "learningPausedAt" = COALESCE(head."learningPausedAt", chosen.short_learning_paused_at),
    "usePausedAt" = COALESCE(head."usePausedAt", chosen.short_use_paused_at)
FROM chosen
WHERE head."id" = chosen.full_id;

DELETE FROM "SkillHead" short_form
USING "SkillHead" full_form
WHERE short_form."organizationId" IS NOT NULL
  AND short_form."ownerKey" NOT LIKE 'org:%'
  AND full_form."userId" = short_form."userId"
  AND full_form."skillName" = short_form."skillName"
  AND full_form."ownerKey"
      = 'org:' || short_form."organizationId" || ':' || short_form."ownerKey";

UPDATE "SkillSuppression" full_form
SET "evidenceFingerprints" = ARRAY(
    SELECT DISTINCT fingerprint
    FROM unnest(full_form."evidenceFingerprints" || short_form."evidenceFingerprints")
        AS fingerprint
)
FROM "SkillSuppression" short_form
WHERE short_form."organizationId" IS NOT NULL
  AND short_form."ownerKey" NOT LIKE 'org:%'
  AND full_form."userId" = short_form."userId"
  AND full_form."skillName" = short_form."skillName"
  AND full_form."behaviorFingerprint" = short_form."behaviorFingerprint"
  AND full_form."ownerKey"
      = 'org:' || short_form."organizationId" || ':' || short_form."ownerKey";

DELETE FROM "SkillSuppression" short_form
USING "SkillSuppression" full_form
WHERE short_form."organizationId" IS NOT NULL
  AND short_form."ownerKey" NOT LIKE 'org:%'
  AND full_form."userId" = short_form."userId"
  AND full_form."skillName" = short_form."skillName"
  AND full_form."behaviorFingerprint" = short_form."behaviorFingerprint"
  AND full_form."ownerKey"
      = 'org:' || short_form."organizationId" || ':' || short_form."ownerKey";

UPDATE "SkillLearningSource" SET "ownerKey" = 'org:' || "organizationId" || ':' || "ownerKey"
WHERE "organizationId" IS NOT NULL AND "ownerKey" NOT LIKE 'org:%';

UPDATE "SkillLearningReview" SET "ownerKey" = 'org:' || "organizationId" || ':' || "ownerKey"
WHERE "organizationId" IS NOT NULL AND "ownerKey" NOT LIKE 'org:%';

UPDATE "SkillHead" SET "ownerKey" = 'org:' || "organizationId" || ':' || "ownerKey"
WHERE "organizationId" IS NOT NULL AND "ownerKey" NOT LIKE 'org:%';

UPDATE "SkillVersion" SET "ownerKey" = 'org:' || "organizationId" || ':' || "ownerKey"
WHERE "organizationId" IS NOT NULL AND "ownerKey" NOT LIKE 'org:%';

UPDATE "SkillSuppression" SET "ownerKey" = 'org:' || "organizationId" || ':' || "ownerKey"
WHERE "organizationId" IS NOT NULL AND "ownerKey" NOT LIKE 'org:%';

UPDATE "SkillUseEvent" SET "ownerKey" = 'org:' || "organizationId" || ':' || "ownerKey"
WHERE "organizationId" IS NOT NULL AND "ownerKey" NOT LIKE 'org:%';
