import { useBuilderTenantScope } from "@/app/(platform)/build/hooks/useBuilderTenantScope";
import { useOrgWork } from "@/services/org-team/useOrgWork";

// The server refuses the block menu's search once the plan has stopped. The
// lists of blocks beside it still open.
export function useBlockSearchOffReason() {
  const { organizationId } = useBuilderTenantScope();
  return useOrgWork(organizationId).offReason;
}
