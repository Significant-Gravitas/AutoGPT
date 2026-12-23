SET LOCAL lock_timeout = '5s';

-- AlterTable
ALTER TABLE "ExpertIdleInstruction" ADD COLUMN     "activeDays" INTEGER[] DEFAULT ARRAY[]::INTEGER[],
ADD COLUMN     "activeEndMinute" INTEGER,
ADD COLUMN     "activeStartMinute" INTEGER,
ADD COLUMN     "activeTimezone" TEXT,
ADD COLUMN     "countAutomationActivity" BOOLEAN NOT NULL DEFAULT false;
