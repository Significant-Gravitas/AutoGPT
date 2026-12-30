import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";
import { getTenantRequestInit } from "./helpers";

/** What the viewer is in the open company; null until it is known, and in a
 *  person's own organization. */
export function useOrganizationRole(enabled = true) {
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
  if (!enabled || !isTeamOrg) return null;
  const viewer = members?.find((member) => member.user_id === viewerId);
  return viewer ? { isOwner: viewer.is_owner, isAdmin: viewer.is_admin } : null;
}
