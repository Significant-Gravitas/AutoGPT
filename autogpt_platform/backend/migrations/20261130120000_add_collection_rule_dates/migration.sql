-- A rule can run on a date: N days before or after a row's date field.
ALTER TABLE "CollectionRule" ADD COLUMN "days" INTEGER,
ADD COLUMN "datesCheckedAt" TIMESTAMP(3);
