import { hasStopped, offReason } from "./plan-status";
import { useOrgPlan } from "./useOrgPlan";

// Whether work can start in an organization: the active one, or
// `organizationOverride`. It can't exactly where the server refuses it, once the
// plan has ended, was canceled or is missing. While the plan isn't known, or
// can't be read, nothing is off.
export function useOrgWork(organizationOverride?: string | null) {
  const { plan, orgName, isLoading } = useOrgPlan(organizationOverride);
  const stoppedPlan = plan && hasStopped(plan) ? plan : null;
  return {
    stoppedPlan,
    orgName,
    isLoading,
    offReason: stoppedPlan ? offReason(stoppedPlan, orgName) : null,
  };
}
