-- Validates the foreign keys 20261219120000_base_keys_and_views added NOT
-- VALID, in this transaction of its own: each scan holds a SHARE UPDATE
-- EXCLUSIVE lock on its table and a ROW SHARE lock on the one it references,
-- so reads and writes of both go on.

-- A scan of a large table can outlast the role's statement timeout.
SET LOCAL statement_timeout = '30min';
SET LOCAL lock_timeout = '10s';

ALTER TABLE "AlertCondition" VALIDATE CONSTRAINT "AlertCondition_sourceGraphExecutionId_fkey";
ALTER TABLE "ExpertRoutine" VALIDATE CONSTRAINT "ExpertRoutine_organizationId_fkey";
ALTER TABLE "ChatMessage" VALIDATE CONSTRAINT "ChatMessage_authorUserId_fkey";
ALTER TABLE "AgentGraph" VALIDATE CONSTRAINT "AgentGraph_createdByUserId_fkey";
