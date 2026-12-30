"use client";

import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV2GetWorkspaceDetailsQueryKey,
  getGetV2ListWorkspaceMembersQueryKey,
  getGetV2ListWorkspacesQueryKey,
  getV2ListWorkspaces,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { syncMemberTeams } from "@/services/org-team/member-teams";

/** After a change to a team: the sidebar's and the pickers' teams follow, and
 *  every read of the team and of the team list starts over. */
export function useRefreshTeams(orgID: string) {
  const queryClient = useQueryClient();

  return async function refreshTeams(teamID: string) {
    try {
      const teams = await getV2ListWorkspaces(orgID);
      if (teams.status === 200) syncMemberTeams(orgID, teams.data);
    } catch {
      // The change is made all the same; the list catches up on its next read.
    }
    await Promise.all(
      [
        getGetV2GetWorkspaceDetailsQueryKey(orgID, teamID),
        getGetV2ListWorkspaceMembersQueryKey(orgID, teamID),
        getGetV2ListWorkspacesQueryKey(orgID),
      ].map((queryKey) => queryClient.invalidateQueries({ queryKey })),
    );
  };
}
