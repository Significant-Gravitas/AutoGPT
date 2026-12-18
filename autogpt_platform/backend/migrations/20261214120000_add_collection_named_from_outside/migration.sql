-- Collections: whether a collection's name came from a workflow, Otto, an expert or an import (flag collections). Additive.

-- AlterTable
ALTER TABLE "Collection" ADD COLUMN "namedFromOutside" BOOLEAN NOT NULL DEFAULT false;
