import { useQueryClient } from "@tanstack/react-query";

import { useResetTeamExpertBudgetWindow } from "@/app/api/__generated__/endpoints/experts/experts";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { SpendWindow } from "@/app/(platform)/experts/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { invalidateTeamExpert } from "@/services/experts/invalidate-team-experts";

/** Counts one of a team's expert's limits from zero again. The weekly one also
 *  ends the pause it caused. */
export function useResetLimit(expert: TeamExpert) {
  const queryClient = useQueryClient();
  const { mutate, isPending } = useResetTeamExpertBudgetWindow({
    request: getTenantRequestInit(expert.organization_id, null),
    mutation: {
      onError: (error: unknown) => {
        toast({
          title: "That didn't work",
          description:
            error instanceof Error ? error.message : "Please try again.",
          variant: "destructive",
        });
      },
      // Also after a failure: the answer may be all that got lost.
      onSettled: () => void invalidateTeamExpert(queryClient, expert),
    },
  });

  function reset(window: SpendWindow, name: string) {
    if (isPending) return;
    mutate(
      {
        orgId: expert.organization_id,
        wsId: expert.team_id,
        expertId: expert.id,
        data: { window },
      },
      { onSuccess: () => toast({ title: `${name} counts from zero again` }) },
    );
  }

  return { reset, isPending };
}
