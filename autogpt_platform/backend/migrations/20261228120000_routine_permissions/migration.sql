-- The tool filter a routine's jobs fire under, kept on the row so switching it
-- off and on again does not drop it. Rows switched off before this have none.
ALTER TABLE "ExpertRoutine" ADD COLUMN "permissions" JSONB;
