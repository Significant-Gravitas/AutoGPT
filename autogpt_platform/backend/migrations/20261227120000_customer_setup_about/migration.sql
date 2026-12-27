-- What AutoGPT's staff write about a customer's company when they set the
-- customer up. It becomes the organization's description when the organization
-- is created (backend/data/org_customer_setup.py).
--
-- Nullable with no default, so it rewrites no row and servers from before it,
-- which never read or write the column, work beside newer ones.

-- Fail rather than queue every query on the table behind a long transaction.
SET LOCAL lock_timeout = '5s';

-- AlterTable
ALTER TABLE "OrgCustomerSetup" ADD COLUMN "about" TEXT;
