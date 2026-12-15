-- AlterTable
-- The save that made each graph version, so a save its caller sends again
-- after the answer was lost finds the version it made instead of adding
-- another (`library/db.py`, `update_graph_in_library`). Nullable with no
-- default: Postgres records the column without rewriting the table, so the
-- table lock this takes is held only for that moment.
ALTER TABLE "AgentGraph" ADD COLUMN "saveKey" TEXT;
