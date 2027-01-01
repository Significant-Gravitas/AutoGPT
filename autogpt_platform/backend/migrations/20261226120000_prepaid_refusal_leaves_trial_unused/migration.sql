-- A prepaid card refused before its trial began leaves the trial unused, so the
-- person can start it with another card: "consumedAt" stays empty. This empties
-- it on the trials refused that way while the refusal still used the trial up.
--
-- A trial that began claimed its offer first, so one without a claim never did.
-- A prepaid card swapped in during a trial ends one that has a claim, and that
-- trial stays used.
--
-- It touches a handful of rows, and running it again changes nothing.
UPDATE "SubscriptionTrial" AS trial
SET "consumedAt" = NULL
WHERE trial."rejectionReason" = 'prepaid_card'
  AND trial."status" = 'canceled'
  AND NOT EXISTS (
    SELECT 1
    FROM "SubscriptionTrialClaim" AS claim
    WHERE claim."trialId" = trial."id"
  );
