import { planLineSentence } from "@/app/(platform)/components/PlanLine/plan-line-words";
import { formatPlanDay } from "@/services/org-team/plan-status";
import { useOrgWork } from "@/services/org-team/useOrgWork";

/** Why nothing new can be connected for the organization or its teams, nor
 *  turned on for an expert: its plan ended, was canceled or is missing. Null
 *  while it can. */
export function useStoppedConnecting(orgID: string) {
  const { stoppedPlan: plan, orgName } = useOrgWork(orgID);
  if (!plan) return { stopped: null, stoppedSwitching: null };

  const stopped = planLineSentence(plan, orgName, "connect");
  const day = plan.ends_at ? ` on ${formatPlanDay(plan.ends_at)}` : "";
  return {
    stopped,
    stoppedSwitching:
      plan.state === "ended"
        ? `${orgName}'s plan ended${day}, so nothing new can be turned on until it's renewed. Turning one off still works.`
        : `${stopped} Turning one off still works.`,
  };
}
