import { useBuilderTenantScope } from "@/app/(platform)/build/hooks/useBuilderTenantScope";
import { startsWhen } from "@/app/(platform)/components/PlanLine/plan-line-words";
import { useOrgWork } from "@/services/org-team/useOrgWork";

// The server refuses the block menu's search once the plan has stopped. The
// lists of blocks beside it still open.
export function useBlockSearchPlan() {
  const { organizationId } = useBuilderTenantScope();
  const { stoppedPlan, orgName, offReason } = useOrgWork(organizationId);
  return {
    isOff: stoppedPlan !== null,
    offReason,
    hint: stoppedPlan
      ? startsWhen("Search starts", stoppedPlan, orgName)
      : null,
  };
}
