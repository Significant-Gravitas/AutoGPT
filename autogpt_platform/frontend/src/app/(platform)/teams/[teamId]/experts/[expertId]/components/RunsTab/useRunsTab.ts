import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { useReader } from "../../useReader";
import { useTeamExpertTab } from "../../useTeamExpertTab";
import { useTeamRoutines } from "../../useTeamRoutines";
import { useRuns } from "../../useTeamRuns";

/** The list of runs, and the one that is open. */
export function useRunsTab(expert: TeamExpert) {
  const {
    routine: routineID,
    run: runID,
    openTab,
    openRun,
  } = useTeamExpertTab();
  const list = useRuns(expert, routineID);
  const { routines } = useTeamRoutines(expert);
  const { timeZone, nameOf } = useReader(expert.organization_id);
  // Beside the list there is room for one, so the newest is open already.
  const isBeside = isLargeScreen(useBreakpoint());
  const chosen = list.runs?.find(({ id }) => id === runID);
  const newest = list.runs?.find(({ session_id }) => session_id !== null);
  const open = chosen?.session_id ? chosen : isBeside ? newest : undefined;

  return {
    ...list,
    timeZone,
    isBeside,
    open: open ?? null,
    openRun,
    usageOf: (run: { responsible_user_id: string }) =>
      nameOf(run.responsible_user_id),
    /** Only the runs of one routine show. */
    routineTitle: routines?.find(({ id }) => id === routineID)?.title ?? null,
    isOneRoutine: routineID !== null,
    showAll: () => openTab("runs"),
  };
}
