import { useGetV2GetOrganizationPlan } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

import { msUntilPlanStatusChanges } from "./plan-status";
import { useOrgTeamStore } from "./store";

// A team organization's plan, not the person's own: the active one's, or
// `organizationOverride`'s, such as the one a workflow belongs to. A personal
// organization has none and never asks. Asked again at the plan's next boundary,
// and every few minutes for a change staff make, as useOrgPlanStatus asks for the
// banner.
export function useOrgPlan(organizationOverride?: string | null) {
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const organizationID =
    organizationOverride === undefined ? activeOrgID : organizationOverride;
  const organization = useOrgTeamStore((state) =>
    state.orgs.find((org) => org.id === organizationID),
  );
  const orgName = organization?.name ?? "Your organization";
  // Until the list of organizations is in, an organization isn't known, which
  // is no answer about its plan.
  const isListLoading = useOrgTeamStore((state) => !state.isLoaded);
  const isUnknown =
    isListLoading &&
    organization === undefined &&
    organizationOverride !== null;
  const { data, isLoading, refetch, dataUpdatedAt } =
    useGetV2GetOrganizationPlan(organizationID ?? "", {
      request: getTenantRequestInit(organizationID, null),
      query: {
        enabled: organization !== undefined && !organization.isPersonal,
        select: (response) =>
          response.status === 200 ? response.data : undefined,
        refetchInterval: (query) => {
          const response = query.state.data;
          return msUntilPlanStatusChanges(
            response?.status === 200 ? response.data : null,
          );
        },
      },
    });

  return {
    plan: data,
    orgName,
    updatedAt: dataUpdatedAt,
    isLoading: isLoading || isUnknown,
    retry: refetch,
  };
}
