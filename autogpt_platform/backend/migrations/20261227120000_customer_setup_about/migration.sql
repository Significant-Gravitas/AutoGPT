-- What AutoGPT's staff write about a customer's company when they set the
-- customer up. It becomes the organization's description when the organization
-- is created (backend/data/org_customer_setup.py).
--
-- Nullable with no default, so it rewrites no row and servers from before it,
-- which never read or write the column, work beside newer ones. It takes an
-- ACCESS EXCLUSIVE lock on "OrgCustomerSetup" until this commits.
--
-- Each try waits at most half a second for the lock, well under Postgres's 1 s
-- deadlock check. A lock not granted in time rolls the try back, and the file
-- tries again half a second later. After 40 tries it stops with nothing changed:
-- end the transaction that holds the table, mark this migration rolled back
-- (prisma migrate resolve --rolled-back) and deploy again.
DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN
SET LOCAL lock_timeout = '500ms';

-- AlterTable
ALTER TABLE "OrgCustomerSetup" ADD COLUMN "about" TEXT;

RETURN;
EXCEPTION WHEN lock_not_available OR deadlock_detected THEN
  IF attempt = 40 THEN RAISE; END IF;
END;
PERFORM pg_sleep(0.5);
END LOOP; END $retry$;
