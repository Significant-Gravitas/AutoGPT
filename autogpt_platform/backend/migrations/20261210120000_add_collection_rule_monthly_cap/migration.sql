-- A rule can stop itself once its runs over the last 30 days cost this much.
ALTER TABLE "CollectionRule" ADD COLUMN "monthlyCapCents" INTEGER;
