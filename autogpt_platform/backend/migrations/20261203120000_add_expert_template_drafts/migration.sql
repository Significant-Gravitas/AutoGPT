-- AlterTable
ALTER TABLE "Expert" ADD COLUMN     "accessFlag" TEXT,
ADD COLUMN     "isDraft" BOOLEAN NOT NULL DEFAULT false;
