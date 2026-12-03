-- Notes on collection rows and each row's change history (flag collections). Additive.

-- CreateTable
CREATE TABLE "CollectionRowNote" (
    "id" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "rowId" TEXT NOT NULL,
    "collectionId" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "author" TEXT NOT NULL,
    "body" TEXT NOT NULL,

    CONSTRAINT "CollectionRowNote_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "CollectionRowChange" (
    "id" TEXT NOT NULL,
    "at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "rowId" TEXT,
    "collectionId" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "writer" TEXT NOT NULL,
    "kind" TEXT NOT NULL,
    "changes" JSONB NOT NULL DEFAULT '{}',
    "rowTitle" TEXT NOT NULL,

    CONSTRAINT "CollectionRowChange_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE INDEX "CollectionRowNote_rowId_createdAt_idx" ON "CollectionRowNote"("rowId", "createdAt");

-- CreateIndex
CREATE INDEX "CollectionRowChange_rowId_at_idx" ON "CollectionRowChange"("rowId", "at");

-- CreateIndex
CREATE INDEX "CollectionRowChange_collectionId_at_idx" ON "CollectionRowChange"("collectionId", "at");

-- AddForeignKey
ALTER TABLE "CollectionRowNote" ADD CONSTRAINT "CollectionRowNote_rowId_fkey" FOREIGN KEY ("rowId") REFERENCES "CollectionRow"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "CollectionRowNote" ADD CONSTRAINT "CollectionRowNote_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "CollectionRowChange" ADD CONSTRAINT "CollectionRowChange_rowId_fkey" FOREIGN KEY ("rowId") REFERENCES "CollectionRow"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "CollectionRowChange" ADD CONSTRAINT "CollectionRowChange_collectionId_fkey" FOREIGN KEY ("collectionId") REFERENCES "Collection"("id") ON DELETE CASCADE ON UPDATE CASCADE;
