import { useGetV2GetOrganizationDetails } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";

export function useOrgDetails({ enabled = true } = {}) {
  const organizationID = useOrgTeamStore((state) => state.activeOrgID);
  const { data } = useGetV2GetOrganizationDetails(organizationID ?? "", {
    request: getTenantRequestInit(organizationID, null),
    query: {
      enabled: enabled && Boolean(organizationID),
      select: (response) =>
        response.status === 200 ? response.data : undefined,
    },
  });
  return {
    organization: data,
    madeAt: data ? new Date(data.created_at) : null,
  };
}
