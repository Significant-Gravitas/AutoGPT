import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";

import { useOrgTeamStore } from "./store";

// The members of the active organization, or of `organizationOverride`, and
// which of them is looking.
export function useOrgPeople(organizationOverride?: string | null) {
  const viewerID = useAuthStore((state) => state.user?.id);
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const organizationID =
    organizationOverride === undefined ? activeOrgID : organizationOverride;
  const { data, isLoading, isError, failureCount, refetch } =
    useGetV2ListOrganizationMembers(organizationID ?? "", {
      request: getTenantRequestInit(organizationID, null),
      query: {
        enabled: Boolean(organizationID),
        select: (response) =>
          response.status === 200 ? response.data : undefined,
      },
    });
  const members = data ?? [];
  const viewer = members.find((member) => member.user_id === viewerID) ?? null;

  return {
    members,
    viewer,
    // The server shows the balance to the owner and billing managers alone.
    canSeeBalance: Boolean(viewer?.is_owner || viewer?.is_billing_manager),
    isLoading,
    // Still asking, after a first try that failed.
    isRetrying: isLoading && failureCount > 0,
    isError,
    refetch,
  };
}
