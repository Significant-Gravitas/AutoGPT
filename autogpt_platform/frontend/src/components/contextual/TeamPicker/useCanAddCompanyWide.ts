import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";
import { getTenantRequestInit } from "./helpers";

// Whether to offer the organization's own place, which its owner and admins
// look after. Only what is shown: the server decides who may add to it.
export function useCanAddCompanyWide(enabled = true) {
  const viewerId = useAuthStore((state) => state.user?.id);
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const isTeamOrg = useOrgTeamStore(isTeamOrgActive);
  const { data: members } = useGetV2ListOrganizationMembers(activeOrgID ?? "", {
    request: getTenantRequestInit(activeOrgID, null),
    query: {
      enabled: enabled && isTeamOrg && Boolean(viewerId),
      select: okData,
      staleTime: 60_000,
    },
  });
  if (!enabled || !isTeamOrg) return false;
  const viewer = members?.find((member) => member.user_id === viewerId);
  return Boolean(viewer?.is_owner || viewer?.is_admin);
}
