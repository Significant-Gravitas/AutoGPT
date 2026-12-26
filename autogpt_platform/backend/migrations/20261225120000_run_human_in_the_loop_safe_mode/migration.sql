-- Whether a run was queued with the human-in-the-loop safe mode on.
--
-- The column may be empty and has no default, so adding it only changes the
-- catalog: no row is read or written, and runs from before it have none. It takes
-- an ACCESS EXCLUSIVE lock on "AgentGraphExecution" until this commits, so it is
-- in a file of its own, and is tried as 20261223130000 explains, which also says
-- what to do when it stops.
DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN
SET LOCAL lock_timeout = '500ms';

-- AlterTable
ALTER TABLE "AgentGraphExecution" ADD COLUMN "humanInTheLoopSafeMode" BOOLEAN;

RETURN;
EXCEPTION WHEN lock_not_available OR deadlock_detected THEN
  IF attempt = 40 THEN RAISE; END IF;
END;
PERFORM pg_sleep(0.5);
END LOOP; END $retry$;
