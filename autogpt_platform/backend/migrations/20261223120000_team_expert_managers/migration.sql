-- Who may manage the experts a team owns: its admins, or every member.
--
-- The column has a constant default, so adding it only changes the catalog: no
-- row is read or written. It takes an ACCESS EXCLUSIVE lock on "Team" until
-- this commit, so it is in a file of its own.

-- CreateEnum
CREATE TYPE "TeamExpertManagers" AS ENUM ('ADMINS', 'MEMBERS');

-- Fail rather than queue every query on the table behind a long transaction.
SET LOCAL lock_timeout = '2s';

-- AlterTable
ALTER TABLE "Team" ADD COLUMN "expertManagers" "TeamExpertManagers" NOT NULL DEFAULT 'ADMINS';
