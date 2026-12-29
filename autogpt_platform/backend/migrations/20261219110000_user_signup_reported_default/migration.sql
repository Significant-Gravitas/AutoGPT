-- New accounts owe a sign-up report, which POST /api/auth/user claims.
-- Existing rows keep NULL. A default change is catalog-only.
SET LOCAL lock_timeout = '2s';

-- AlterTable
ALTER TABLE "User" ALTER COLUMN "signupReported" SET DEFAULT false;
