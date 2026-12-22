import { useGetV2GetOrganizationPlan } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";

// The active team organization's plan, not the person's own.
export function useTeamPlan() {
  const organizationID = useOrgTeamStore((state) => state.activeOrgID);
  const orgName = useOrgTeamStore(
    (state) =>
      state.orgs.find((org) => org.id === state.activeOrgID)?.name ??
      "Your organization",
  );
  const { data, isLoading, isError, refetch } = useGetV2GetOrganizationPlan(
    organizationID ?? "",
    {
      request: getTenantRequestInit(organizationID, null),
      query: {
        enabled: Boolean(organizationID),
        select: (response) =>
          response.status === 200 ? response.data : undefined,
      },
    },
  );

  return { plan: data, orgName, isLoading, isError, retry: refetch };
}
