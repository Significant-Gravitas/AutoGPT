-- A collection rule an expert set runs as that expert (flag collections). Additive.

-- AlterTable
ALTER TABLE "CollectionRule" ADD COLUMN     "expertId" TEXT;

-- CreateIndex
CREATE INDEX "CollectionRule_expertId_idx" ON "CollectionRule"("expertId");

-- AddForeignKey
ALTER TABLE "CollectionRule" ADD CONSTRAINT "CollectionRule_expertId_fkey" FOREIGN KEY ("expertId") REFERENCES "Expert"("id") ON DELETE SET NULL ON UPDATE CASCADE;
