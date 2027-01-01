import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV2GetPersonalOrganizationContextQueryKey,
  type getV2GetPersonalOrganizationContextResponse,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";

import { PLAN_WITHDRAWN, toWaitingPlan } from "./helpers";

// The only trace left of what they tried.
const READING_TIME_MS = 15_000;

/**
 * Where the plan is on the page itself: read again, the page shows what became
 * of it. With the plan its form goes too, so a message says why.
 */
export function useTeamPlanRefusal() {
  const queryClient = useQueryClient();
  const { toast } = useToast();

  async function readPlanAgain() {
    const queryKey = getGetV2GetPersonalOrganizationContextQueryKey();
    await queryClient.invalidateQueries({ queryKey });
    const context = okData(
      queryClient.getQueryData<getV2GetPersonalOrganizationContextResponse>(
        queryKey,
      ),
    );
    if (typeof context?.team_plan_waiting !== "boolean") return undefined;
    if (context.team_plan_waiting) return toWaitingPlan(context);
    toast({
      title: PLAN_WITHDRAWN,
      variant: "destructive",
      duration: READING_TIME_MS,
    });
    return null;
  }

  return { readPlanAgain };
}
