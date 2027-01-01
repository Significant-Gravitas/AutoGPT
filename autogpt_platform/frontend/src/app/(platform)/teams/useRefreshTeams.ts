"use client";

import { hashKey, useQueryClient } from "@tanstack/react-query";

import {
  getGetV2GetWorkspaceDetailsQueryKey,
  getGetV2ListWorkspaceMembersQueryKey,
  getGetV2ListWorkspacesQueryKey,
  getV2ListWorkspaces,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { syncMemberTeams } from "@/services/org-team/member-teams";

// The latest refresh of each organization's teams, whichever dialog began it.
const latestRefreshes = new Map<string, number>();

/** After a change to a team: the sidebar's and the pickers' teams follow, and
 *  every read of the team and of the team list starts over. `untilListed`:
 *  waits only for the teams, for a page that is about to go. */
export function useRefreshTeams(orgID: string) {
  const queryClient = useQueryClient();

  return async function refreshTeams(
    teamID: string,
    { untilListed = false } = {},
  ) {
    const listKey = getGetV2ListWorkspacesQueryKey(orgID);
    const refresh = (latestRefreshes.get(orgID) ?? 0) + 1;
    latestRefreshes.set(orgID, refresh);
    // Any read under way may have started before the change.
    await queryClient.cancelQueries({ queryKey: listKey });
    let isListRead = false;
    try {
      const teams = await getV2ListWorkspaces(orgID);
      // Answers can arrive out of order, and only the last one asked for has
      // every change.
      if (teams.status === 200 && latestRefreshes.get(orgID) === refresh) {
        syncMemberTeams(orgID, teams.data);
        queryClient.setQueryData(listKey, teams);
        isListRead = true;
      }
    } catch {
      // The change is made all the same; the list catches up on its next read.
    }
    const reads = Promise.all([
      ...[
        getGetV2GetWorkspaceDetailsQueryKey(orgID, teamID),
        getGetV2ListWorkspaceMembersQueryKey(orgID, teamID),
      ].map((queryKey) => queryClient.invalidateQueries({ queryKey })),
      // Its fuller versions, and the list itself unless it was just read.
      queryClient.invalidateQueries({
        queryKey: listKey,
        predicate: (query) =>
          !isListRead || query.queryHash !== hashKey(listKey),
      }),
    ]);
    if (!untilListed) await reads;
  };
}
