-- A team organization's plan as an admin sets it: how many seats it pays for,
-- when it ends, and the admin's note. Nothing reads or writes these columns
-- yet.
--
-- "seats" is the one column here with a value: it is required, with a
-- default of 1. The default is a constant, so Postgres keeps it in the catalog
-- and rewrites no rows; every existing plan reads 1, and a plan the running
-- code writes, which never names the column, gets 1. The lock is held as
-- briefly as 20261218120200 explains.
SET LOCAL lock_timeout = '2s';

-- AlterTable
ALTER TABLE "OrganizationSubscription"
ADD COLUMN "seats" INTEGER NOT NULL DEFAULT 1,
ADD COLUMN "endsAt" TIMESTAMP(3),
ADD COLUMN "note" TEXT;
