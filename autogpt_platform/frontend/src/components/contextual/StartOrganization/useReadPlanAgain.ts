import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV2GetPersonalOrganizationContextQueryKey,
  type getV2GetPersonalOrganizationContextResponse,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";

import { toWaitingPlan, type WaitingPlan } from "./helpers";

export interface PlanAnswer {
  /** Null when none waits any more. */
  plan: WaitingPlan | null;
  /** The organization whose plan covers the person by now. */
  coveringOrgID: string | null;
  /** Nobody's did while theirs waited, so it is the plan that started. */
  isCoverNew: boolean;
}

/** Asks the server what became of the plan, as `field` says it for the place
 * that shows it. Undefined when that can't be read. */
export function useReadPlanAgain(
  field: "team_plan_ready" | "team_plan_waiting",
) {
  const queryClient = useQueryClient();

  async function readPlanAgain(): Promise<PlanAnswer | undefined> {
    const queryKey = getGetV2GetPersonalOrganizationContextQueryKey();
    await queryClient.invalidateQueries({ queryKey });
    const state =
      queryClient.getQueryState<getV2GetPersonalOrganizationContextResponse>(
        queryKey,
      );
    // It stays so when the look failed, and the data is that of the one before.
    if (!state || state.isInvalidated) return undefined;
    const context = okData(state.data);
    if (typeof context?.[field] !== "boolean") return undefined;
    return {
      plan: context[field] ? toWaitingPlan(context) : null,
      coveringOrgID: context.covering_org_id ?? null,
      isCoverNew: field === "team_plan_waiting",
    };
  }

  return { readPlanAgain };
}
