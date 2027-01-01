import { useEffect, useState } from "react";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { useReader } from "../../useReader";
import { useTeamExpertTab } from "../../useTeamExpertTab";
import { useTeamRoutines } from "../../useTeamRoutines";
import { type Run, useRuns } from "../../useTeamRuns";

/** So many more runs are looked through at once for the one that the address
 *  names. The server gives runs as a list only, newest first. */
const SEARCH_STEP = 200;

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
  const [search, setSearch] = useState({ runID, most: SEARCH_STEP });
  if (search.runID !== runID) setSearch({ runID, most: SEARCH_STEP });
  const sought = runID ? seek(chosen, list, search.most) : null;
  const open = runID ? (sought ? null : chosen) : isBeside ? newest : null;

  const { isLoadingOlder, showOlder } = list;
  // The server leaves out what it can't read, which may be a whole page.
  const isEmptySoFar = !list.runs?.length && list.hasOlder;
  const isLoadingOn =
    (sought === "looking" || (isEmptySoFar && !list.isError)) &&
    list.runs !== null &&
    !isLoadingOlder;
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
    lookFurther: () =>
      setSearch({ runID, most: (list.runs?.length ?? 0) + SEARCH_STEP }),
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
  most: number,
) {
  if (run) return run.session_id === null ? run : null;
  if (isError) return "failed";
  if (runs === null) return "looking";
  if (!hasOlder) return "gone";
  return runs.length < most ? "looking" : "further";
}
