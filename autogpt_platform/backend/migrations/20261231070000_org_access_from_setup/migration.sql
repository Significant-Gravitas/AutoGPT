-- Whether a customer's setup gave an account its organizations, rather than an
-- admin by hand (backend/data/org_access.py). Taking a setup back asks it.
--
-- A constant default, so it rewrites no row. Servers from before it leave it out
-- when they write a grant, which then counts as an admin's: that one is kept
-- where one of a setup's would be taken back. The rows that setups wrote until now
-- carry their note. Whether an admin also turned one of those on by hand was never
-- recorded.
--
-- It takes an ACCESS EXCLUSIVE lock on "OrgAccessGrant" until this commits. Each
-- try waits at most half a second for the lock, well under Postgres's 1 s
-- deadlock check. A lock not granted in time rolls the try back, and the file
-- tries again half a second later. After 40 tries it stops with nothing changed:
-- end the transaction that holds the table, mark this migration rolled back
-- (prisma migrate resolve --rolled-back) and deploy again.
DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN
SET LOCAL lock_timeout = '500ms';

-- AlterTable
ALTER TABLE "OrgAccessGrant" ADD COLUMN "fromSetup" BOOLEAN NOT NULL DEFAULT false;

UPDATE "OrgAccessGrant" SET "fromSetup" = true WHERE "note" = 'Set up as a customer';

RETURN;
EXCEPTION WHEN lock_not_available OR deadlock_detected THEN
  IF attempt = 40 THEN RAISE; END IF;
END;
PERFORM pg_sleep(0.5);
END LOOP; END $retry$;
