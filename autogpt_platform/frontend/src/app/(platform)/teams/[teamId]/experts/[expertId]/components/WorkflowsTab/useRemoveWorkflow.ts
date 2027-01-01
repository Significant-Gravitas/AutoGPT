import { useRemoveTeamExpertWorkflow } from "@/app/api/__generated__/endpoints/experts/experts";
import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { invalidateTeamExpert } from "@/services/experts/invalidate-team-experts";
import { useQueryClient } from "@tanstack/react-query";

import { getWorkflowName } from "./helpers";

interface Args {
  expert: TeamExpert;
  workflow: ExpertWorkflowRef;
  onClose: () => void;
}

export function useRemoveWorkflow({ expert, workflow, onClose }: Args) {
  const queryClient = useQueryClient();
  const name = getWorkflowName(workflow);
  const { mutate, isPending } = useRemoveTeamExpertWorkflow({
    request: getTenantRequestInit(expert.organization_id, null),
    mutation: {
      // Here, not where it is called: these run even once the dialog has gone.
      onSuccess: () => {
        toast({ title: `“${name}” was removed`, variant: "success" });
        onClose();
      },
      onError: (error: unknown) => {
        // Somebody else was faster: it is gone, as asked.
        if (error instanceof ApiError && error.status === 404) {
          onClose();
          return;
        }
        toast({
          title: `Couldn't remove “${name}”`,
          description:
            error instanceof Error ? error.message : "Please try again.",
          variant: "destructive",
        });
      },
      // Also after a failure, which may have come from a list that is out of date.
      onSettled: () => invalidateTeamExpert(queryClient, expert),
    },
  });

  return {
    isRemoving: isPending,
    remove: () =>
      mutate({
        orgId: expert.organization_id,
        wsId: expert.team_id,
        expertId: expert.id,
        workflowId: workflow.id,
      }),
  };
}
