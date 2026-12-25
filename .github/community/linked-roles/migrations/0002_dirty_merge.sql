-- 1 when a merged PR set dirty_since. Such a mark clears only once the merged
-- count rises, or after the hour every mark has, so an opened PR that search
-- shows first can't clear it before the merge is counted.
ALTER TABLE links ADD COLUMN dirty_merge INTEGER NOT NULL DEFAULT 0;
