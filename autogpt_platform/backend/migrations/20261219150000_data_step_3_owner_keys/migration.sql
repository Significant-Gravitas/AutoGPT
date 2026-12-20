-- Data step 3's skill owner keys: each takes its organization, which data step 1
-- filled, as the code reads them. A key already prefixed is left alone, so this
-- can run again. The old unique keys stay until data step 3's rest (data_steps/),
-- as an older server's writes need them.

-- From 20261016173000_private_experts_skills_org, lines 53-54, 67-68, 79-80,
-- 91-92, 103-104, 115-116.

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
