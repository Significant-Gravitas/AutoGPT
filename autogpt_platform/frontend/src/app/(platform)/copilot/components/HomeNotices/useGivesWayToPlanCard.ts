import { hasStopped } from "@/services/org-team/plan-status";
import { useOrgPlan } from "@/services/org-team/useOrgPlan";

import { usePlanCardStore } from "../EmptySession/components/HomePlan/planCardStore";

/** Home shows a card about the plan, or may once it knows more. */
export function useGivesWayToPlanCard() {
  const isCardShown = usePlanCardStore((state) => state.isShown);
  const { plan, isLoading } = useOrgPlan();
  if (isCardShown !== null) return isCardShown;
  return isLoading || (!!plan && hasStopped(plan));
}
