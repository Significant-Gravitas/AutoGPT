-- A key of the base's (20261219120000_base_keys_and_views), built
-- CONCURRENTLY, so reads and writes go on during the build, which is why this
-- is the only statement in the file: Prisma sends a migration's statements
-- together, and a second one would put both in a transaction.
--
-- An interrupted build leaves an INVALID index of this name, which IF NOT
-- EXISTS then skips. To recover: DROP INDEX CONCURRENTLY "LibraryFolder_userId_scope_name_root_live_key", mark this
-- migration rolled back (prisma migrate resolve --rolled-back 20261219120010_library_folder_scope_root_name_key) and
-- deploy again.
--
-- From 20261101130000_library_folder_root_name_per_scope, lines 1-6 and 10-17.
-- 20261008180000_library_folder_name_unique_partial made a live root folder
-- name unique per user. Folders belong to one organization and team, and each
-- workspace lists only its own, so that index refused a root folder in one
-- workspace because the same user has one with the same name in another,
-- where it cannot be seen. Make the root rule per workspace. Nested names are
-- already per workspace: a folder's parent is in the folder's own workspace.
CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS "LibraryFolder_userId_scope_name_root_live_key"
  ON "LibraryFolder"(
    "userId",
    COALESCE("organizationId", ''),
    COALESCE("teamId", ''),
    "name"
  )
  WHERE "parentId" IS NULL AND "isDeleted" = false;
