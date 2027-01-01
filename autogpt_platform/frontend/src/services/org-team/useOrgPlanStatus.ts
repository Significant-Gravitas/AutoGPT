import { useGetV2GetOrganizationPlanStatus } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { msUntilPlanStatusChanges, readOnlyReason } from "./plan-status";
import { useOrgTeamStore } from "./store";

// Where a team organization's plan stands against its end date: the active
// organization's, or `organizationOverride`'s, such as the organization a
// chat or a workflow belongs to. A personal organization, or an install with
// payments off, has no plan to end and never asks. Asked again at the plan's
// next boundary, and every few minutes for a change staff make. `isLoading`
// is true until the hook knows whether there is a status to show.
export function useOrgPlanStatus(organizationOverride?: string | null) {
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const organizationID =
    organizationOverride === undefined ? activeOrgID : organizationOverride;
  const isTeamOrg = useOrgTeamStore((state) =>
    state.orgs.some((org) => org.id === organizationID && !org.isPersonal),
  );
  const { isPaymentEnabled, isResolved: isPaymentResolved } =
    usePlatformPayment();
  const isAsked = Boolean(organizationID) && isTeamOrg && isPaymentEnabled;
  const {
    data,
    isLoading: isStatusLoading,
    refetch,
  } = useGetV2GetOrganizationPlanStatus(organizationID ?? "", {
    request: getTenantRequestInit(organizationID, null),
    query: {
      enabled: isAsked,
      select: (response) => (response.status === 200 ? response.data : null),
      staleTime: 60_000,
      refetchInterval: (query) => {
        const response = query.state.data;
        return msUntilPlanStatusChanges(
          response?.status === 200 ? response.data : null,
        );
      },
    },
  });
  const status = isAsked && data ? data : null;
  const isReadOnly = status?.state === "ended";
  return {
    status,
    isReadOnly,
    readOnlyReason: status && isReadOnly ? readOnlyReason(status) : null,
    // A status on its way, or a team organization's that may yet be asked
    // for, while the install's payment setting is still unknown.
    isLoading:
      isStatusLoading ||
      (Boolean(organizationID) && isTeamOrg && !isPaymentResolved),
    refetch,
  };
}
