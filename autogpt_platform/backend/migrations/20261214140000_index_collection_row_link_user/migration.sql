-- Links between collections (flag collections): index the link table's userId, which deleting an account cascades on. Additive.

-- CreateIndex
CREATE INDEX "CollectionRowLink_userId_idx" ON "CollectionRowLink"("userId");
