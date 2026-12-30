import { useQueryClient } from "@tanstack/react-query";

import { getGetV2GetPersonalOrganizationContextQueryKey } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { useToast } from "@/components/molecules/Toast/use-toast";

import { creationError } from "./helpers";

/**
 * Where the plan is on the page itself: read again, the page shows what became
 * of it, so what is left to say is that nothing was created.
 */
export function useTeamPlanRefusal() {
  const queryClient = useQueryClient();
  const { toast } = useToast();

  async function handlePlanRefused(_name: string, error: unknown) {
    toast({
      title: "Failed to create organization",
      description: creationError(error),
      variant: "destructive",
    });
    await queryClient.invalidateQueries({
      queryKey: getGetV2GetPersonalOrganizationContextQueryKey(),
    });
  }

  return { handlePlanRefused };
}
