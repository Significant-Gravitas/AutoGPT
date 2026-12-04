-- Otto's email when a task needs the customer or has a result (SECRT-3922).
ALTER TYPE "NotificationType" ADD VALUE 'TASK_UPDATE';

-- The task email pass reads tasks by state and last change across accounts.
CREATE INDEX "ExpertTask_status_updatedAt_idx" ON "ExpertTask"("status", "updatedAt");
