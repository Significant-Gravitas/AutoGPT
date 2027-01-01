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

/** Whether the person may still own workflows in this team, which go when the
 *  last person does. A workflow made in a team is the team's own and stays;
 *  these are from before. Asked of the workflows themselves: the library leaves
 *  out the archived ones, which go too. True as well when it can't be told. */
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

  return {
    isLoading,
    mayHaveOwn:
      !data ||
      userID === null ||
      data.length >= MOST_SENT ||
      data.some((graph) => graph.user_id === userID),
  };
}
