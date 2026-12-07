ALTER TABLE "UsageReset"
    DROP CONSTRAINT "UsageReset_userId_fkey",
    ALTER COLUMN "userId" DROP NOT NULL,
    ADD COLUMN "cardDisputeStatus" TEXT,
    ADD CONSTRAINT "UsageReset_userId_fkey"
        FOREIGN KEY ("userId") REFERENCES "User"("id")
        ON DELETE SET NULL ON UPDATE CASCADE,
    ADD CONSTRAINT "UsageReset_paidWith_check"
        CHECK ("paidWith" IN ('credits', 'card')),
    ADD CONSTRAINT "UsageReset_status_check"
        CHECK ("status" IN ('pending', 'granted', 'refund_due', 'reversed', 'reversed_cleared')),
    ADD CONSTRAINT "UsageReset_cardDisputeStatus_check"
        CHECK ("cardDisputeStatus" IN ('open', 'closed'));
