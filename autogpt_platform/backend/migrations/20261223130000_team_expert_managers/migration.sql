-- Who may manage the experts a team owns: its admins, or every member.
--
-- The column has a constant default, so adding it only changes the catalog: no
-- row is read or written. It takes an ACCESS EXCLUSIVE lock on "Team" until
-- this commit, so it is in a file of its own.

-- Each try waits at most half a second for a lock, well under Postgres's 1 s
-- deadlock check, so that when the file and a write of the app's wait on each
-- other, the file gives way and the write goes on. A lock not granted in time
-- rolls the try back, which frees what it locked and takes back what it did, and
-- the file tries again half a second later. After 40 tries, about 40 s, it stops
-- with nothing changed: end the transaction that holds the table, mark this
-- migration rolled back (prisma migrate resolve --rolled-back) and deploy again.
DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN
SET LOCAL lock_timeout = '500ms';

-- CreateEnum
CREATE TYPE "TeamExpertManagers" AS ENUM ('ADMINS', 'MEMBERS');

-- AlterTable
ALTER TABLE "Team" ADD COLUMN "expertManagers" "TeamExpertManagers" NOT NULL DEFAULT 'ADMINS';

RETURN;
EXCEPTION WHEN lock_not_available OR deadlock_detected THEN
  IF attempt = 40 THEN RAISE; END IF;
END;
PERFORM pg_sleep(0.5);
END LOOP; END $retry$;
