import { useBuilderTenantScope } from "@/app/(platform)/build/hooks/useBuilderTenantScope";
import { useOrgWork } from "@/services/org-team/useOrgWork";

// The server refuses the block menu's search once the plan has stopped. The
// lists of blocks beside it still open.
export function useBlockSearchPlan() {
  const { organizationId } = useBuilderTenantScope();
  const { stoppedPlan, orgName, offReason } = useOrgWork(organizationId);
  return {
    isOff: stoppedPlan !== null,
    offReason,
    hint: !stoppedPlan
      ? null
      : stoppedPlan.state === "ended"
        ? "Search starts again when the plan is renewed"
        : `Search starts again when ${orgName} has a plan`,
  };
}
