"use client";

import {
  getGetV2ListLibraryAgentsQueryKey,
  useGetV2ListLibraryAgents,
} from "@/app/api/__generated__/endpoints/library/library";
import { okData } from "@/app/api/helpers";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";

const PAGE_SIZE = 100;

interface Args {
  orgID: string;
  teamID: string;
  isEnabled: boolean;
}

/** The names of the workflows in this team that are still the person's own,
 *  which go when the last person does. A workflow made in a team is the team's
 *  own and stays; these are from before. Null when the list can't tell. */
export function useOwnWorkflowsHere({ orgID, teamID, isEnabled }: Args) {
  const params = { page_size: PAGE_SIZE };
  const { data, isLoading } = useGetV2ListLibraryAgents(params, {
    query: {
      enabled: isEnabled,
      select: okData,
      queryKey: getTeamScopedQueryKey(
        getGetV2ListLibraryAgentsQueryKey(params),
        orgID,
        teamID,
      ),
    },
    request: getTenantRequestInit(orgID, teamID),
  });

  const isWhole =
    data !== undefined && data.pagination.total_items <= data.agents.length;

  return {
    isLoading,
    names: isWhole
      ? data.agents
          .filter(
            // Somebody else's, added from the Marketplace, can't be opened.
            (entry) => entry.owner_type === "USER" && entry.can_access_graph,
          )
          .map((entry) => entry.name)
      : null,
  };
}
