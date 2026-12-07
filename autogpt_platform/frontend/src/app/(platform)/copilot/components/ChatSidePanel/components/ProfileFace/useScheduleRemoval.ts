"use client";

import { getGetExpertQueryKey } from "@/app/api/__generated__/endpoints/experts/experts";
import { useDeleteV1DeleteExecutionSchedule } from "@/app/api/__generated__/endpoints/schedules/schedules";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { invalidateAllScheduleQueries } from "@/services/schedules/invalidate-schedules";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

/** Deleting one of the expert's schedules from the profile, behind a
 *  confirmation. */
export function useScheduleRemoval(expertId: string | null) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [pending, setPending] = useState<GraphExecutionJobInfo | null>(null);

  const { mutate, isPending: isDeleting } = useDeleteV1DeleteExecutionSchedule({
    mutation: {
      onSuccess: (_data, variables) => {
        toast({ title: "Schedule deleted" });
        if (pending)
          invalidateAllScheduleQueries(queryClient, pending.graph_id);
        if (expertId) {
          queryClient.invalidateQueries({
            queryKey: getGetExpertQueryKey(expertId),
          });
        }
        if (pending?.id === variables.scheduleId) setPending(null);
      },
      onError: (error) =>
        toast({
          title: "Failed to delete schedule",
          description:
            error instanceof Error
              ? error.message
              : "An unexpected error occurred.",
          variant: "destructive",
        }),
    },
  });

  return {
    pending,
    isDeleting,
    request: setPending,
    cancel: () => setPending(null),
    confirm: () => pending && mutate({ scheduleId: pending.id }),
  };
}
