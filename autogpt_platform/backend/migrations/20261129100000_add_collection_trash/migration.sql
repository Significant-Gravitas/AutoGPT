-- Deleted collection rows kept 30 days for a restore, and a row's history and
-- notes kept with it (flag collections). Additive but for two dropped foreign keys.

-- CreateTable
CREATE TABLE "CollectionDeletedRow" (
    "id" TEXT NOT NULL,
    "deletedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "collectionId" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "topId" TEXT NOT NULL,
    "top" BOOLEAN NOT NULL,
    "deletedBy" TEXT NOT NULL,
    "runId" TEXT,
    "rowTitle" TEXT NOT NULL,
    "key" TEXT,
    "writeId" TEXT,
    "data" JSONB NOT NULL DEFAULT '{}',
    "sourceData" JSONB NOT NULL DEFAULT '{}',
    "pending" JSONB NOT NULL DEFAULT '{}',
    "pendingFrom" JSONB NOT NULL DEFAULT '{}',
    "manualFields" TEXT[] DEFAULT ARRAY[]::TEXT[],
    "writtenBy" TEXT NOT NULL,
    "revision" INTEGER NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL,
    "updatedAt" TIMESTAMP(3) NOT NULL,
    "incoming" JSONB NOT NULL DEFAULT '[]',

    CONSTRAINT "CollectionDeletedRow_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE INDEX "CollectionDeletedRow_collectionId_top_deletedAt_idx" ON "CollectionDeletedRow"("collectionId", "top", "deletedAt");

-- CreateIndex
CREATE INDEX "CollectionDeletedRow_topId_idx" ON "CollectionDeletedRow"("topId");

-- CreateIndex
CREATE INDEX "CollectionDeletedRow_deletedAt_idx" ON "CollectionDeletedRow"("deletedAt");

-- AddForeignKey
ALTER TABLE "CollectionDeletedRow" ADD CONSTRAINT "CollectionDeletedRow_collectionId_fkey" FOREIGN KEY ("collectionId") REFERENCES "Collection"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "CollectionDeletedRow" ADD CONSTRAINT "CollectionDeletedRow_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- A row's history and notes outlive it in the trash; they go with their collection.
ALTER TABLE "CollectionRowChange" DROP CONSTRAINT "CollectionRowChange_rowId_fkey";
ALTER TABLE "CollectionRowNote" DROP CONSTRAINT "CollectionRowNote_rowId_fkey";
ALTER TABLE "CollectionRowNote" ADD CONSTRAINT "CollectionRowNote_collectionId_fkey" FOREIGN KEY ("collectionId") REFERENCES "Collection"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- The kept rows per collection, by triggers like "rowCount", so the limit counts them.
ALTER TABLE "Collection" ADD COLUMN "trashCount" INTEGER NOT NULL DEFAULT 0;

CREATE OR REPLACE FUNCTION collection_trash_added() RETURNS TRIGGER AS $$
BEGIN
  UPDATE "Collection" c
  SET "trashCount" = c."trashCount" + changed.n
  FROM (SELECT "collectionId", count(*)::int AS n FROM added GROUP BY "collectionId") changed
  WHERE c."id" = changed."collectionId";
  RETURN NULL;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION collection_trash_removed() RETURNS TRIGGER AS $$
BEGIN
  UPDATE "Collection" c
  SET "trashCount" = greatest(c."trashCount" - changed.n, 0)
  FROM (SELECT "collectionId", count(*)::int AS n FROM removed GROUP BY "collectionId") changed
  WHERE c."id" = changed."collectionId";
  RETURN NULL;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER "collection_trash_added"
AFTER INSERT ON "CollectionDeletedRow"
REFERENCING NEW TABLE AS added
FOR EACH STATEMENT EXECUTE FUNCTION collection_trash_added();

CREATE TRIGGER "collection_trash_removed"
AFTER DELETE ON "CollectionDeletedRow"
REFERENCING OLD TABLE AS removed
FOR EACH STATEMENT EXECUTE FUNCTION collection_trash_removed();

-- Write order for history records, which "at" can't give two records written in
-- one millisecond; undo reads a run's changes in this order.
ALTER TABLE "CollectionRowChange" ADD COLUMN "seq" BIGSERIAL NOT NULL;
