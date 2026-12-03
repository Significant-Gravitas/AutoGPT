-- One row per phone registered for mobile push, tied to the auth session
-- that registered it so that ending the session stops pushes to it.

-- CreateTable
CREATE TABLE "MobilePushDevice" (
    "id" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,
    "userId" TEXT NOT NULL,
    "authSessionId" TEXT NOT NULL,
    "expoPushToken" TEXT NOT NULL,
    "installIdHash" TEXT NOT NULL,
    "platform" TEXT NOT NULL,
    "appVersion" TEXT,
    "showPreviews" BOOLEAN NOT NULL DEFAULT true,
    "failCount" INTEGER NOT NULL DEFAULT 0,
    "lastFailedAt" TIMESTAMP(3),

    CONSTRAINT "MobilePushDevice_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "MobilePushDevice_expoPushToken_key" ON "MobilePushDevice"("expoPushToken");

-- CreateIndex
CREATE INDEX "MobilePushDevice_userId_idx" ON "MobilePushDevice"("userId");

-- CreateIndex
CREATE INDEX "MobilePushDevice_authSessionId_idx" ON "MobilePushDevice"("authSessionId");

-- AddForeignKey
ALTER TABLE "MobilePushDevice" ADD CONSTRAINT "MobilePushDevice_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "MobilePushDevice" ADD CONSTRAINT "MobilePushDevice_authSessionId_fkey" FOREIGN KEY ("authSessionId") REFERENCES "UserAuthSession"("id") ON DELETE CASCADE ON UPDATE CASCADE;
