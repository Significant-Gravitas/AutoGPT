import {
  getGetExpertQueryKey,
  useResumeExpertWorkflowSchedule,
} from "@/app/api/__generated__/endpoints/experts/experts";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { invalidateAllScheduleQueries } from "@/services/schedules/invalidate-schedules";
import { useQueryClient } from "@tanstack/react-query";
import { resumeErrorMessage } from "./helpers";

export function useResumeSchedule(
  expertID: string,
  workflowID: string,
  schedule: GraphExecutionJobInfo,
  name: string,
) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const { mutate, isPending } = useResumeExpertWorkflowSchedule({
    mutation: {
      onSuccess: () => {
        toast({ title: `Resumed ${name}`, variant: "success" });
      },
      onError: (error) => {
        toast({
          title: `Could not resume ${name}`,
          description: resumeErrorMessage(error),
          variant: "destructive",
        });
      },
      onSettled: () =>
        Promise.all([
          invalidateAllScheduleQueries(queryClient, schedule.graph_id),
          queryClient.invalidateQueries({
            queryKey: getGetExpertQueryKey(expertID),
          }),
        ]),
    },
  });

  function resume() {
    if (!schedule.fingerprint) return;
    mutate({
      expertId: expertID,
      scheduleId: schedule.id,
      data: { workflow_id: workflowID, fingerprint: schedule.fingerprint },
    });
  }

  return { resume, isPending };
}
