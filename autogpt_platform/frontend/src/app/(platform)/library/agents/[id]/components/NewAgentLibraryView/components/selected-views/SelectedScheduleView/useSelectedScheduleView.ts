"use client";

import { useMemo } from "react";
import { useGetV1ListExecutionSchedulesForAGraph } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { okData } from "@/app/api/helpers";
import { useSchedulerOutage } from "@/services/schedules/useSchedulerOutage";
import { useSchedulerRetryOptions } from "@/services/schedules/useSchedulerQueryOptions";

export function useSelectedScheduleView(graphId: string, scheduleId: string) {
  const schedulerRetryOptions = useSchedulerRetryOptions();
  const schedulesQuery = useGetV1ListExecutionSchedulesForAGraph(graphId, {
    query: {
      enabled: !!graphId,
      select: okData,
      ...schedulerRetryOptions,
    },
  });
  const unavailable = useSchedulerOutage(schedulesQuery);

  const schedule = useMemo(
    () => schedulesQuery.data?.find((s) => s.id === scheduleId),
    [schedulesQuery.data, scheduleId],
  );

  // A schedule the list doesn't hold is no error: the page drops it from the
  // selection (useNewAgentLibraryView).
  return {
    schedule,
    unavailable,
    error: schedulesQuery.error,
  } as const;
}
