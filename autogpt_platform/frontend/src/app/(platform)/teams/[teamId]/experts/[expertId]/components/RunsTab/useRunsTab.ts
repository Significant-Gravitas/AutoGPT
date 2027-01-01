import { useEffect } from "react";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { useReader } from "../../useReader";
import { useTeamExpertTab } from "../../useTeamExpertTab";
import { useTeamRoutines } from "../../useTeamRoutines";
import { type Run, useRuns } from "../../useTeamRuns";

/** As far back as a run is looked for that the address names. The server gives
 *  runs as a list only, newest first. */
const MOST_SEARCHED = 200;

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
  const sought = runID ? seek(chosen, list) : null;
  const open = runID ? (sought ? null : chosen) : isBeside ? newest : null;

  const { isLoadingOlder, showOlder } = list;
  const isLoadingOn =
    sought === "looking" && list.runs !== null && !isLoadingOlder;
  useEffect(() => {
    if (isLoadingOn) showOlder();
  });

  return {
    ...list,
    timeZone,
    isBeside,
    open: open ?? null,
    /** Why the run that the address names isn't open: null when it is, or when
     *  none is named. A run itself when there is nothing in it to open. */
    sought,
    openRun,
    usageOf: (run: { responsible_user_id: string }) =>
      nameOf(run.responsible_user_id),
    /** Only the runs of one routine show. */
    routineTitle: routines?.find(({ id }) => id === routineID)?.title ?? null,
    isOneRoutine: routineID !== null,
    showAll: () => openTab("runs"),
  };
}

export type RunsTabState = ReturnType<typeof useRunsTab>;

function seek(
  run: Run | undefined,
  { runs, hasOlder, isError }: ReturnType<typeof useRuns>,
) {
  if (run) return run.session_id === null ? run : null;
  if (isError) return "failed";
  if (runs === null) return "looking";
  if (!hasOlder) return "gone";
  return runs.length < MOST_SEARCHED ? "looking" : "further";
}
