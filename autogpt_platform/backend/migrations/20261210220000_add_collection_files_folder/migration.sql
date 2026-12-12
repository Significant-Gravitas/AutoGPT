-- The folder in the owner's files a collection's uploads go in, linked by id so a
-- renamed collection keeps it. Deleting the folder for good clears the link; deleting
-- the collection leaves the folder and its files. Additive.

-- AlterTable
ALTER TABLE "Collection" ADD COLUMN "filesFolderId" TEXT;

-- CreateIndex
CREATE UNIQUE INDEX "Collection_filesFolderId_key" ON "Collection"("filesFolderId");

-- AddForeignKey
ALTER TABLE "Collection" ADD CONSTRAINT "Collection_filesFolderId_fkey" FOREIGN KEY ("filesFolderId") REFERENCES "UserWorkspaceFolder"("id") ON DELETE SET NULL ON UPDATE CASCADE;
