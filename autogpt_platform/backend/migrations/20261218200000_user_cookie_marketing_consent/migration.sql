-- The visitor's Cookiebot answer for marketing cookies, as the account's
-- browsers last reported it, and when they gave it. The PostHog person
-- carries it as `marketing_consent` for the Meta Ads destination.

-- Nullable with no default: a catalog-only change, no table rewrite.
-- AlterTable
ALTER TABLE "User" ADD COLUMN     "cookieMarketingConsent" BOOLEAN,
ADD COLUMN     "cookieMarketingConsentAt" TIMESTAMP(3);
