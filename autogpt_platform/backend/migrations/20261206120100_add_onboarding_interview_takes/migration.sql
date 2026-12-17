-- One row per take of the onboarding interview (a typed interview or a voice
-- call that went live), holding counts and outcomes only.

-- CreateTable
CREATE TABLE "OnboardingInterviewTake" (
    "id" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,
    "userId" TEXT NOT NULL,
    "takeId" TEXT NOT NULL,
    "mode" TEXT NOT NULL,
    "startedAt" TIMESTAMP(3) NOT NULL,
    "endedAt" TIMESTAMP(3),
    "endReason" TEXT,
    "answers" INTEGER NOT NULL DEFAULT 0,
    "words" INTEGER NOT NULL DEFAULT 0,
    "answerWords" INTEGER[] NOT NULL DEFAULT ARRAY[]::INTEGER[],
    "firstTaskAgreed" BOOLEAN,
    "profile" TEXT,
    "profileConfirmedAt" TIMESTAMP(3),

    CONSTRAINT "OnboardingInterviewTake_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "OnboardingInterviewTake_takeId_key" ON "OnboardingInterviewTake"("takeId");

-- CreateIndex
CREATE INDEX "OnboardingInterviewTake_userId_idx" ON "OnboardingInterviewTake"("userId");

-- AddForeignKey
ALTER TABLE "OnboardingInterviewTake" ADD CONSTRAINT "OnboardingInterviewTake_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;
