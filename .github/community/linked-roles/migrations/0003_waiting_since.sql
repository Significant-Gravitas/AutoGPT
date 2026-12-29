-- When the bot first found this member not in the server, or not yet past the
-- rules screen. NULL once a role apply goes through. While it is set the member
-- is recounted only when a PR arrives.
ALTER TABLE links ADD COLUMN waiting_since INTEGER;
