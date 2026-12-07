-- Validate what 20261207120000_team_owned_workflows added NOT VALID. Runs in
-- its own transaction, so each scan holds only a SHARE UPDATE EXCLUSIVE lock
-- (writes proceed). Every existing row is person-owned with a userId, no
-- createdByUserId and, being person-owned, any folder.
ALTER TABLE "AgentGraph" VALIDATE CONSTRAINT "AgentGraph_createdByUserId_fkey";
ALTER TABLE "AgentGraph" VALIDATE CONSTRAINT "AgentGraph_owner_matches_placement";
ALTER TABLE "LibraryAgent" VALIDATE CONSTRAINT "LibraryAgent_owner_matches_placement";
ALTER TABLE "LibraryAgent" VALIDATE CONSTRAINT "LibraryAgent_shared_entry_has_no_folder";
