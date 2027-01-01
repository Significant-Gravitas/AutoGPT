import { useGetV2GetOrganizationDetails } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";

interface Args {
  // The active organization unless given.
  organizationID?: string;
  enabled?: boolean;
}

export function useOrgDetails({
  organizationID: givenID,
  enabled = true,
}: Args = {}) {
  const activeID = useOrgTeamStore((state) => state.activeOrgID);
  const organizationID = givenID ?? activeID;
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
