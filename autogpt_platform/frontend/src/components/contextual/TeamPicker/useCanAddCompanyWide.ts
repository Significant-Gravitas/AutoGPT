import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";
import { getTenantRequestInit } from "./helpers";

// Whether to offer the organization's own place: only to its owner and admins.
// It is no right of theirs, as the server takes such work from every member.
export function useCanAddCompanyWide(enabled = true) {
  const viewerId = useAuthStore((state) => state.user?.id);
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const isTeamOrg = useOrgTeamStore(isTeamOrgActive);
  const {
    data: members,
    isError,
    refetch,
  } = useGetV2ListOrganizationMembers(activeOrgID ?? "", {
    request: getTenantRequestInit(activeOrgID, null),
    query: {
      enabled: enabled && isTeamOrg && Boolean(viewerId),
      select: okData,
      staleTime: 60_000,
    },
  });
  const isAsked = enabled && isTeamOrg;
  const viewer = members?.find((member) => member.user_id === viewerId);
  return {
    canAddCompanyWide: isAsked && Boolean(viewer?.is_owner || viewer?.is_admin),
    // Not a no: the viewer's role could not be read.
    hasFailed: isAsked && isError && members === undefined,
    retry: () => void refetch(),
  };
}
