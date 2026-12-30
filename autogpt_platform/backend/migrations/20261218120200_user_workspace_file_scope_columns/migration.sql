-- A workspace file's scope: the organization and team it belongs to, and the
-- chat or run that made it. Nothing reads or writes these columns yet: the
-- running code never names them, and every existing row reads NULL.
--
-- A nullable column with no default is recorded in the catalog, and no row is
-- rewritten, so the ACCESS EXCLUSIVE lock ALTER TABLE takes is held only for
-- that moment. Each table that gains a column has a migration of its own, so
-- no table stays locked while another one's lock is waited for. A lock the
-- table can't give within 2 s fails the migration rather than queueing every
-- query on it behind a long transaction. The migration is one transaction, so
-- nothing of it stays: mark it rolled back (prisma migrate resolve
-- --rolled-back <the migration's name>) and deploy again.
SET LOCAL lock_timeout = '2s';

-- AlterTable
ALTER TABLE "UserWorkspaceFile"
ADD COLUMN "organizationId" TEXT,
ADD COLUMN "teamId" TEXT,
ADD COLUMN "sessionId" TEXT,
ADD COLUMN "executionId" TEXT;
