import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";

const queryPaths = {
  credentials: "/api/integrations/credentials",
  connections: "/api/chat/connections",
  transports: "/api/chat/transports",
};

/**
 * The query key and request headers for an organization's connections, and
 * whether to ask for them yet: a query built on this one adds `ready` to its
 * `enabled`. Until the workspace opens, the organization isn't known, so a
 * query asked then would be asked again once it opens, and the first request
 * dropped, possibly mid-answer.
 */
export function useOrgConnectionScope(
  resource: keyof typeof queryPaths,
  organizationOverride?: string | null,
) {
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const ready = useOrgTeamStore(isWorkspaceOpen);
  const organizationID =
    organizationOverride === undefined ? activeOrgID : organizationOverride;
  return {
    queryKey: [queryPaths[resource], "organization", organizationID],
    request: { headers: { "X-Org-Id": organizationID ?? "", "X-Team-Id": "" } },
    ready,
  };
}
