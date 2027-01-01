-- A saved setup for chats on the user's own computer: the folders the expert
-- may use there and where the project's tools live. Folders are kept by path
-- only; a grant is made on the computer each time a chat starts from one.
--
-- The table is new and empty, but its foreign key takes a SHARE ROW EXCLUSIVE
-- lock on "User" until this commits. Each try waits at most half a second for
-- the lock, well under Postgres's 1 s deadlock check. A lock not granted in
-- time rolls the try back, and the file tries again half a second later. After
-- 40 tries it stops with nothing changed: end the transaction that holds the
-- table, mark this migration rolled back (prisma migrate resolve
-- --rolled-back) and deploy again.
DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN
SET LOCAL lock_timeout = '500ms';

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

-- AddForeignKey
ALTER TABLE "LocalProject" ADD CONSTRAINT "LocalProject_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

RETURN;
EXCEPTION WHEN lock_not_available OR deadlock_detected THEN
  IF attempt = 40 THEN RAISE; END IF;
END;
PERFORM pg_sleep(0.5);
END LOOP; END $retry$;
