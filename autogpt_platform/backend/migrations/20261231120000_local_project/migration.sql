-- A saved setup for chats on the user's own computer: the folders the expert
-- may use there and where the project's tools live. Folders are kept by path
-- only; a grant is made on the computer each time a chat starts from one.

-- CreateTable
CREATE TABLE "LocalProject" (
    "id" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "userId" TEXT NOT NULL,
    "name" TEXT NOT NULL,
    "machineId" TEXT NOT NULL,
    "folders" JSONB NOT NULL DEFAULT '[]',
    "environments" JSONB NOT NULL DEFAULT '[]',

    CONSTRAINT "LocalProject_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE INDEX "LocalProject_userId_idx" ON "LocalProject"("userId");

-- Fail rather than queue every query on a table behind a long transaction.
SET LOCAL lock_timeout = '5s';

-- AddForeignKey
ALTER TABLE "LocalProject" ADD CONSTRAINT "LocalProject_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;
