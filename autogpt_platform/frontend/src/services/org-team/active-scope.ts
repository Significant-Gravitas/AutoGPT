import { useOrgTeamStore } from "./store";

/** The workspace open now, for a request made outside the API client. */
export function getActiveTenantScope() {
  const { activeOrgID, activeTeamID } = useOrgTeamStore.getState();
  return { organizationId: activeOrgID, teamId: activeTeamID };
}
