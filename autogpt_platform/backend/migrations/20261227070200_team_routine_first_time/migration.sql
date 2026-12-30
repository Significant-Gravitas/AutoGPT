-- A routine of a team's expert that was switched on before the row said when it runs
-- next. What starts the runs looks at that time alone, so each gets one: its own if it
-- runs a single time. For one that repeats it is a day ago, which is too late to run:
-- the first check moves it on to its next time and starts nothing.
--
-- A person's own routine has none: it has jobs in the scheduler instead.
UPDATE "ExpertRoutine" AS r
SET "nextRunAt" = COALESCE(r."runAt", (NOW() AT TIME ZONE 'UTC') - INTERVAL '1 day')
FROM "Expert" AS e
WHERE e."id" = r."expertId"
  AND e."ownerType" = 'TEAM'
  AND r."enabledAt" IS NOT NULL
  AND r."firedAt" IS NULL
  AND r."nextRunAt" IS NULL;
