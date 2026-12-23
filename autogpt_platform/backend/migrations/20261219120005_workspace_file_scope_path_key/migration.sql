-- A key of the base's (20261219120000_base_keys_and_views), built
-- CONCURRENTLY, so reads and writes go on during the build, which is why this
-- is the only statement in the file: Prisma sends a migration's statements
-- together, and a second one would put both in a transaction.
--
-- An interrupted build leaves an INVALID index of this name, which IF NOT
-- EXISTS then skips. To recover: DROP INDEX CONCURRENTLY "UserWorkspaceFile_workspace_scope_path_live_key", mark this
-- migration rolled back (prisma migrate resolve --rolled-back 20261219120005_workspace_file_scope_path_key) and
-- deploy again.
--
-- From 20261016120000_scope_live_workspace_names, lines 9-19.
CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS "UserWorkspaceFile_workspace_scope_path_live_key"
ON "UserWorkspaceFile" ("workspaceId", "scopeKey", "path")
WHERE "isDeleted" = false;
