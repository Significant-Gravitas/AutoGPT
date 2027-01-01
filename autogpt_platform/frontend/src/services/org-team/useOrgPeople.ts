import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

import { useOrgTeamStore } from "./store";

// The members of the active organization, or of `organizationOverride`, and
// which of them is looking, by the server's word: while staff act as somebody,
// the one signed in to the page is another person.
export function useOrgPeople(organizationOverride?: string | null) {
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const organizationID =
    organizationOverride === undefined ? activeOrgID : organizationOverride;
  const { data, isLoading, isFetched, isError, failureCount, refetch } =
    useGetV2ListOrganizationMembers(organizationID ?? "", {
      request: getTenantRequestInit(organizationID, null),
      query: {
        enabled: Boolean(organizationID),
        select: (response) =>
          response.status === 200 ? response.data : undefined,
      },
    });
  const members = data ?? [];
  const viewer = members.find((member) => member.is_you) ?? null;

  return {
    members,
    viewer,
    // The server shows the balance to the owner and billing managers alone.
    canSeeBalance: Boolean(viewer?.is_owner || viewer?.is_billing_manager),
    isLoading,
    // True after the first answer, a failed try included, and through later
    // reads: what mounts next asks for a failed list again.
    isAnswered: isFetched || failureCount > 0,
    isError,
    refetch,
  };
}
