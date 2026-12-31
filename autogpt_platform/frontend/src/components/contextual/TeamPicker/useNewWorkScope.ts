import { useOrgTeamStore } from "@/services/org-team/store";

import { getTenantRequestInit } from "./helpers";
import { useCreateTeamSelection } from "./useCreateTeamSelection";

// Where something goes that the app makes without asking for a team: where
// the person's next save would go. With no organization open, or for the
// person's own, no scope is named and the server answers from their own.
export function useNewWorkScope(destinationOrgId?: string | null) {
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  const { teamId, isReady, teamsFailed, retryTeams, teamRequestInit } =
    useCreateTeamSelection(destinationOrgId);
  const orgId = destinationOrgId === undefined ? activeOrgID : destinationOrgId;

  if (orgId === null) {
    return {
      teamId: null,
      isReady: isLoaded,
      teamsFailed: false,
      retryTeams,
      request: getTenantRequestInit(null, null, isLoaded),
    };
  }
  return { teamId, isReady, teamsFailed, retryTeams, request: teamRequestInit };
}
