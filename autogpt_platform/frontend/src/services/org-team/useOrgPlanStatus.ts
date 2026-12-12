import { useGetV2GetOrganizationPlanStatus } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { readOnlyReason } from "./plan-status";
import { useActiveOrgWallet } from "./useActiveOrgWallet";

// Where the active team organization's plan stands against its end date. A
// personal organization, or an install with payments off, has no plan to end
// and never asks.
export function useOrgPlanStatus() {
  const { organizationID, isTeamOrg } = useActiveOrgWallet();
  const { isPaymentEnabled } = usePlatformPayment();
  const isAsked = Boolean(organizationID) && isTeamOrg && isPaymentEnabled;
  const { data } = useGetV2GetOrganizationPlanStatus(organizationID ?? "", {
    query: {
      enabled: isAsked,
      select: (response) => (response.status === 200 ? response.data : null),
      staleTime: 60_000,
    },
  });
  const status = isAsked && data ? data : null;
  const isReadOnly = status?.state === "ended";
  return {
    status,
    isReadOnly,
    readOnlyReason: status && isReadOnly ? readOnlyReason(status) : null,
  };
}
