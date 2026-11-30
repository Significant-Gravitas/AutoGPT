-- Saved views of a collection, carried by schema changes.
ALTER TABLE "Collection" ADD COLUMN "views" JSONB NOT NULL DEFAULT '[]';
