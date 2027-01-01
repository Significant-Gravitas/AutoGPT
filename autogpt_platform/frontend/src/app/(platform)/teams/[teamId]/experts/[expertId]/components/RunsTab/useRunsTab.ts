import { useEffect } from "react";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { useReader } from "../../useReader";
import { useTeamExpertTab } from "../../useTeamExpertTab";
import { useTeamRoutines } from "../../useTeamRoutines";
import { type Run, useRun, useRuns } from "../../useTeamRuns";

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
  const listed = list.runs?.find(({ id }) => id === runID) ?? null;
  // An older run than the ones that are loaded is asked for by itself.
  const isAskedFor =
    runID !== null && !listed && (list.runs !== null || list.isError);
  const one = useRun(expert, runID ?? "", isAskedFor);
  const chosen = listed ?? one.run;
  const newest = list.runs?.find(({ session_id }) => session_id !== null);
  const sought = runID ? seek(chosen, isAskedFor, one) : null;
  const open = runID ? (sought ? null : chosen) : isBeside ? newest : null;

  const { isLoadingOlder, showOlder } = list;
  // The server leaves out what it can't read, which may be a whole page.
  const isEmptySoFar = !list.runs?.length && list.hasOlder;
  const isLoadingOn =
    isEmptySoFar && !list.isError && list.runs !== null && !isLoadingOlder;
  useEffect(() => {
    if (isLoadingOn) showOlder();
  });

  return {
    ...list,
    /** Null until there is one to show, or it's known that there is none. */
    runs: isEmptySoFar ? null : list.runs,
    timeZone,
    isBeside,
    open: open ?? null,
    /** Why the run that the address names isn't open: null when it is, or when
     *  none is named. A run itself when there is nothing in it to open. */
    sought,
    retryRun: one.retry,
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
  run: Run | null,
  isAskedFor: boolean,
  { isGone, isError }: ReturnType<typeof useRun>,
) {
  if (run) return run.session_id === null ? run : null;
  if (!isAskedFor) return "looking";
  if (isGone) return "gone";
  return isError ? "failed" : "looking";
}
