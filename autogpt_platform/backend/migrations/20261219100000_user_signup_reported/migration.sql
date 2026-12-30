-- Whether the account's sign-up has been reported (signup_completed, the
-- account properties, the lifecycle sync). NULL on every row so far, which
-- keeps the running rule. Nothing writes false until a later migration gives
-- the column that default, once every running pod reads the column.
--
-- Nullable with no default: a catalog-only change, no table rewrite. The
-- lock is held as briefly as 20261218120200 explains.
SET LOCAL lock_timeout = '2s';

-- AlterTable
ALTER TABLE "User" ADD COLUMN "signupReported" BOOLEAN;
