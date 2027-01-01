import { startsWhen } from "@/app/(platform)/components/PlanLine/plan-line-words";
import { useOrgWork } from "@/services/org-team/useOrgWork";

// Why no account can be connected, or null. Goes by the open organization, as
// connecting does, whatever chat it starts in.
export function useConnectOffReason() {
  const { stoppedPlan, orgName } = useOrgWork();
  return (
    stoppedPlan && startsWhen("Services can be connected", stoppedPlan, orgName)
  );
}
