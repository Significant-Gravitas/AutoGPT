-- Steps whose onboarding reward is owed but unpaid, because the address was
-- not proven when the step was completed. An existing row owes nothing: a hold
-- can only be recorded from now on, so the list starts empty for everyone.

-- AlterTable
ALTER TABLE "UserOnboarding" ADD COLUMN     "heldRewards" TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[];
