-- A collection's row count, kept by the triggers below so that every insert and
-- delete counts, a cascade or a link's added row included.
ALTER TABLE "Collection" ADD COLUMN "rowCount" INTEGER NOT NULL DEFAULT 0;

UPDATE "Collection" c
SET "rowCount" = counted.n
FROM (
  SELECT "collectionId", count(*)::int AS n FROM "CollectionRow" GROUP BY "collectionId"
) counted
WHERE counted."collectionId" = c."id";

CREATE OR REPLACE FUNCTION collection_rows_added() RETURNS TRIGGER AS $$
BEGIN
  UPDATE "Collection" c
  SET "rowCount" = c."rowCount" + changed.n
  FROM (SELECT "collectionId", count(*)::int AS n FROM added GROUP BY "collectionId") changed
  WHERE c."id" = changed."collectionId";
  RETURN NULL;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION collection_rows_removed() RETURNS TRIGGER AS $$
BEGIN
  UPDATE "Collection" c
  SET "rowCount" = greatest(c."rowCount" - changed.n, 0)
  FROM (SELECT "collectionId", count(*)::int AS n FROM removed GROUP BY "collectionId") changed
  WHERE c."id" = changed."collectionId";
  RETURN NULL;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER "collection_rows_added"
AFTER INSERT ON "CollectionRow"
REFERENCING NEW TABLE AS added
FOR EACH STATEMENT EXECUTE FUNCTION collection_rows_added();

CREATE TRIGGER "collection_rows_removed"
AFTER DELETE ON "CollectionRow"
REFERENCING OLD TABLE AS removed
FOR EACH STATEMENT EXECUTE FUNCTION collection_rows_removed();

-- The default order (newest first) and paging by position in it.
CREATE INDEX "CollectionRow_collectionId_createdAt_id_idx" ON "CollectionRow"("collectionId", "createdAt" DESC, "id");

-- The rows holding a newer value, so a page's count of them reads only those.
CREATE INDEX "CollectionRow_collectionId_held_idx" ON "CollectionRow"("collectionId") WHERE "pending" <> '{}'::jsonb;

-- Equality filters written as containment (data @> {field: value}).
CREATE INDEX "CollectionRow_data_idx" ON "CollectionRow" USING GIN ("data" jsonb_path_ops);
