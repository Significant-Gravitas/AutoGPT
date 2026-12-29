-- When the bot first found this member not in the server, or not yet past the
-- rules screen. NULL once a role apply goes through. While it is set the member
-- is recounted only when a PR arrives.
ALTER TABLE links ADD COLUMN waiting_since INTEGER;
-- The daily recount reads only members the bot isn't waiting for, so it doesn't
-- step over everyone who left on every run.
CREATE INDEX links_recount ON links (synced_at) WHERE waiting_since IS NULL;
