-- Every change a run makes names the run, so the rows a run wrote are one
-- lookup (flag collections). Additive.
CREATE INDEX "CollectionRowChange_runId_idx" ON "CollectionRowChange"("runId");
