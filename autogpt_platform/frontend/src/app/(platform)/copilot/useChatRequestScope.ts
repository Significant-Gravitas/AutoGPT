import { decodeBuilderTenantScope } from "@/services/org-team/builder";
import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";
import { parseAsString, useQueryStates } from "nuqs";

// The organization and team the page reads its chat in: the link's, else the
// open ones.
export function useChatRequestScope() {
  const [{ organizationId, teamId }] = useQueryStates({
    organizationId: parseAsString,
    teamId: parseAsString,
  });
  const explicitScope = decodeBuilderTenantScope(organizationId, teamId);
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const activeTeamID = useOrgTeamStore((state) => state.activeTeamID);
  const isOrgTeamLoaded = useOrgTeamStore(isWorkspaceOpen);
  return {
    explicitScope,
    requestOrganizationId: explicitScope
      ? explicitScope.organizationId
      : activeOrgID,
    requestTeamId: explicitScope ? explicitScope.teamId : activeTeamID,
    isRequestScopeReady: explicitScope !== null || isOrgTeamLoaded,
  };
}
