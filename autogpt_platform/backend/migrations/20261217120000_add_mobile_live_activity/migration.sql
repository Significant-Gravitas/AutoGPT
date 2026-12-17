-- One row per iPhone Live Activity following a chat, tied to the auth session
-- that started it so that signing out stops pushes to it.

-- CreateTable
CREATE TABLE "MobileLiveActivity" (
    "id" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,
    "userId" TEXT NOT NULL,
    "authSessionId" TEXT NOT NULL,
    "chatSessionId" TEXT NOT NULL,
    "activityId" TEXT NOT NULL,
    "pushToken" TEXT NOT NULL,
    "showPreviews" BOOLEAN NOT NULL DEFAULT true,

    CONSTRAINT "MobileLiveActivity_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "MobileLiveActivity_activityId_key" ON "MobileLiveActivity"("activityId");

-- CreateIndex
CREATE INDEX "MobileLiveActivity_chatSessionId_userId_idx" ON "MobileLiveActivity"("chatSessionId", "userId");

-- CreateIndex
CREATE INDEX "MobileLiveActivity_userId_idx" ON "MobileLiveActivity"("userId");

-- CreateIndex
CREATE INDEX "MobileLiveActivity_authSessionId_idx" ON "MobileLiveActivity"("authSessionId");

-- AddForeignKey
ALTER TABLE "MobileLiveActivity" ADD CONSTRAINT "MobileLiveActivity_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "MobileLiveActivity" ADD CONSTRAINT "MobileLiveActivity_authSessionId_fkey" FOREIGN KEY ("authSessionId") REFERENCES "UserAuthSession"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "MobileLiveActivity" ADD CONSTRAINT "MobileLiveActivity_chatSessionId_fkey" FOREIGN KEY ("chatSessionId") REFERENCES "ChatSession"("id") ON DELETE CASCADE ON UPDATE CASCADE;
