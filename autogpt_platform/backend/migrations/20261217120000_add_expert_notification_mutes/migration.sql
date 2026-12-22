-- The per-expert notification switch: one row for each expert a person has
-- turned notifications off for (backend/data/expert_notifications.py). The
-- table is new and starts empty, so every expert keeps notifying until
-- someone turns one off.

-- CreateEnum
CREATE TYPE "ExpertNotificationScope" AS ENUM ('ALL');

-- CreateTable
CREATE TABLE "ExpertNotificationMute" (
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "userId" TEXT NOT NULL,
    "expertId" TEXT NOT NULL,
    "scope" "ExpertNotificationScope" NOT NULL DEFAULT 'ALL',

    CONSTRAINT "ExpertNotificationMute_pkey" PRIMARY KEY ("userId","expertId","scope")
);

-- CreateIndex
CREATE INDEX "ExpertNotificationMute_expertId_idx" ON "ExpertNotificationMute"("expertId");

-- AddForeignKey
ALTER TABLE "ExpertNotificationMute" ADD CONSTRAINT "ExpertNotificationMute_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExpertNotificationMute" ADD CONSTRAINT "ExpertNotificationMute_expertId_fkey" FOREIGN KEY ("expertId") REFERENCES "Expert"("id") ON DELETE CASCADE ON UPDATE CASCADE;
