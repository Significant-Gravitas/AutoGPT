import { useGetV2GetOrganizationPlan } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { msUntilPlanStatusChanges } from "@/services/org-team/plan-status";
import { useOrgTeamStore } from "@/services/org-team/store";

// The plan of the active team organization, or of `organizationOverride`; never
// the person's own. Asked again at the plan's next boundary, and every few
// minutes for a change staff make, as useOrgPlanStatus asks for the banner.
export function useOrgPlan(organizationOverride?: string) {
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const organizationID = organizationOverride ?? activeOrgID;
  const orgName = useOrgTeamStore(
    (state) =>
      state.orgs.find((org) => org.id === organizationID)?.name ??
      "Your organization",
  );
  const { data, isLoading, refetch, dataUpdatedAt } =
    useGetV2GetOrganizationPlan(organizationID ?? "", {
      request: getTenantRequestInit(organizationID, null),
      query: {
        enabled: Boolean(organizationID),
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
    isLoading,
    retry: refetch,
  };
}
