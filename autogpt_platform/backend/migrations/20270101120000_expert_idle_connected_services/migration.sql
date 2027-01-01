SET LOCAL lock_timeout = '5s';

-- AlterTable
ALTER TABLE "ExpertIdleInstruction" ADD COLUMN     "useConnectedServices" BOOLEAN NOT NULL DEFAULT false;
