-- One row per linked member: one Discord account to one GitHub account.
-- Times are milliseconds since the Unix epoch.
CREATE TABLE links (
  discord_id TEXT PRIMARY KEY,
  github_id INTEGER NOT NULL UNIQUE,
  github_login TEXT NOT NULL,
  opened_prs INTEGER NOT NULL DEFAULT 0,
  merged_prs INTEGER NOT NULL DEFAULT 0,
  -- The tier role the bot last gave this member, so the role is removed if
  -- its tier row is deleted.
  applied_role_id TEXT,
  -- Set by the webhook when this member opens or merges a PR; cleared once a
  -- recount sees the new PR or after an hour.
  dirty_since INTEGER,
  -- When the bot should next try to set this member's tier role. NULL when
  -- the role is up to date.
  apply_due_at INTEGER,
  linked_at INTEGER NOT NULL,
  synced_at INTEGER NOT NULL
);

CREATE INDEX links_dirty ON links (synced_at) WHERE dirty_since IS NOT NULL;
CREATE INDEX links_apply_due ON links (apply_due_at) WHERE apply_due_at IS NOT NULL;
CREATE INDEX links_synced ON links (synced_at);

-- Tiers are rows, not code. A member qualifies for a tier when they have
-- opened at least min_opened and merged at least min_merged PRs; their tier
-- is the qualifying row with the highest min_merged, then min_opened.
CREATE TABLE tiers (
  role_id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  min_opened INTEGER NOT NULL CHECK (min_opened >= 0),
  min_merged INTEGER NOT NULL CHECK (min_merged >= 0),
  UNIQUE (min_opened, min_merged)
);

-- Any change to the tiers makes every member's role due for a recheck, which
-- the cron does from the stored counts.
CREATE TRIGGER tiers_inserted AFTER INSERT ON tiers BEGIN
  UPDATE links SET apply_due_at = 0;
END;
CREATE TRIGGER tiers_updated AFTER UPDATE ON tiers BEGIN
  UPDATE links SET apply_due_at = 0;
END;
CREATE TRIGGER tiers_deleted AFTER DELETE ON tiers BEGIN
  UPDATE links SET apply_due_at = 0;
END;

-- The cached GitHub App installation token, AES-256-GCM encrypted.
CREATE TABLE app_tokens (
  name TEXT PRIMARY KEY,
  value_enc TEXT NOT NULL,
  expires_at INTEGER NOT NULL
);

-- One row per completed link, with no account ids, so the KPIs can count
-- joins from GitHub after members unlink.
CREATE TABLE join_events (
  at INTEGER NOT NULL,
  entry TEXT NOT NULL CHECK (entry IN ('link', 'linked_role')),
  outcome TEXT NOT NULL CHECK (outcome IN ('joined', 'already_member', 'banned', 'guild_limit', 'error', 'not_attempted'))
);

CREATE INDEX join_events_at ON join_events (at);
