import { nothingNew } from "@/app/(platform)/components/PlanLine/plan-line-words";
import { useOrgWork } from "@/services/org-team/useOrgWork";

/** Why nothing new can be connected for the organization or its teams, nor
 *  turned on for an expert: its plan ended, was canceled or is missing. Null
 *  while it can. */
export function useStoppedConnecting(orgID: string) {
  const { stoppedPlan: plan, orgName } = useOrgWork(orgID);
  if (!plan) return { stopped: null, stoppedSwitching: null };
  return {
    stopped: `${nothingNew(plan, orgName, "connected")} Removing still works.`,
    stoppedSwitching: `${nothingNew(plan, orgName, "turned on")} Turning one off still works.`,
  };
}
