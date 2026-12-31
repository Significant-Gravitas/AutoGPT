import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useOrgTeamStore } from "@/services/org-team/store";
import { getTenantRequestInit } from "./helpers";

/** What the viewer is in a company, the open one when `organizationId` is left
 *  out. `role` is null until it is known, and in a person's own organization. */
export function useOrganizationRole(
  enabled = true,
  organizationId?: string | null,
) {
  const viewerId = useAuthStore((state) => state.user?.id);
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const orgId = organizationId === undefined ? activeOrgID : organizationId;
  const isTeamOrg = useOrgTeamStore((state) =>
    state.orgs.some((org) => org.id === orgId && !org.isPersonal),
  );
  const {
    data: members,
    errorUpdateCount,
    refetch,
  } = useGetV2ListOrganizationMembers(orgId ?? "", {
    request: getTenantRequestInit(orgId, null),
    query: {
      enabled: enabled && isTeamOrg && Boolean(viewerId),
      select: okData,
      staleTime: 60_000,
    },
  });
  const isAsked = enabled && isTeamOrg;
  const viewer = members?.find((member) => member.user_id === viewerId);
  return {
    role:
      isAsked && viewer
        ? { isOwner: viewer.is_owner, isAdmin: viewer.is_admin }
        : null,
    // Not a no: the role could not be read. It stays so while it is asked for
    // again, as by a form that opens because of it.
    hasFailed: isAsked && errorUpdateCount > 0 && members === undefined,
    retry: () => void refetch(),
  };
}
