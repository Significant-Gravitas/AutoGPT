-- Links between collections (flag collections): a title field per collection, and one row per link. Additive.

-- AlterTable
ALTER TABLE "Collection" ADD COLUMN "titleField" TEXT;

-- CreateTable
CREATE TABLE "CollectionRowLink" (
    "id" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "fromRowId" TEXT NOT NULL,
    "fromCollectionId" TEXT NOT NULL,
    "field" TEXT NOT NULL,
    "toRowId" TEXT NOT NULL,
    "toCollectionId" TEXT NOT NULL,
    "owns" BOOLEAN NOT NULL DEFAULT false,

    CONSTRAINT "CollectionRowLink_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE INDEX "CollectionRowLink_toRowId_idx" ON "CollectionRowLink"("toRowId");

-- CreateIndex
CREATE INDEX "CollectionRowLink_fromCollectionId_field_idx" ON "CollectionRowLink"("fromCollectionId", "field");

-- CreateIndex
CREATE UNIQUE INDEX "CollectionRowLink_fromRowId_field_toRowId_key" ON "CollectionRowLink"("fromRowId", "field", "toRowId");

-- AddForeignKey
ALTER TABLE "CollectionRowLink" ADD CONSTRAINT "CollectionRowLink_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "CollectionRowLink" ADD CONSTRAINT "CollectionRowLink_fromRowId_fkey" FOREIGN KEY ("fromRowId") REFERENCES "CollectionRow"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "CollectionRowLink" ADD CONSTRAINT "CollectionRowLink_toRowId_fkey" FOREIGN KEY ("toRowId") REFERENCES "CollectionRow"("id") ON DELETE CASCADE ON UPDATE CASCADE;
