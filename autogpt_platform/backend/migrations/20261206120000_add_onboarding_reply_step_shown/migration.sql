-- Which reply step the onboarding wizard showed each user first: the
-- interview or the brain dump.

-- AlterTable
ALTER TABLE "UserOnboarding" ADD COLUMN "replyStepShown" TEXT,
ADD COLUMN "replyStepShownAt" TIMESTAMP(3);
