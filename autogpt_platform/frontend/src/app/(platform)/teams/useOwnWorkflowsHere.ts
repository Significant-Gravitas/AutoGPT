"use client";

import {
  getGetV1ListUserGraphsQueryKey,
  useGetV1ListUserGraphs,
} from "@/app/api/__generated__/endpoints/graphs/graphs";
import { okData } from "@/app/api/helpers";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";

import { useTeamRights } from "./useTeamRights";

// The most the server sends at once, without saying that there are more.
const MOST_SENT = 250;

interface Args {
  orgID: string;
  teamID: string;
  isEnabled: boolean;
}

/** The names of the workflows in this team that are still the person's own,
 *  which go when the last person does. A workflow made in a team is the team's
 *  own and stays; these are from before. Asked of the workflows themselves: the
 *  library leaves out the archived ones, which go too. Null when it can't be
 *  told, or when one has no name to say. */
export function useOwnWorkflowsHere({ orgID, teamID, isEnabled }: Args) {
  const { userID } = useTeamRights(orgID);
  const { data, isLoading } = useGetV1ListUserGraphs({
    query: {
      enabled: isEnabled,
      select: okData,
      queryKey: getTeamScopedQueryKey(
        getGetV1ListUserGraphsQueryKey(),
        orgID,
        teamID,
      ),
    },
    request: getTenantRequestInit(orgID, teamID),
  });

  const isWhole =
    data !== undefined && userID !== null && data.length < MOST_SENT;
  const names = isWhole
    ? data.filter((graph) => graph.user_id === userID).map(({ name }) => name)
    : null;

  return {
    isLoading,
    names: names?.every((name) => name.trim()) ? names : null,
  };
}
