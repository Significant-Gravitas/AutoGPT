"use client";

import {
  getAgentStatus,
  useAgentStatusMap,
} from "@/app/(platform)/library/hooks/useAgentStatus";
import {
  getGetV2ListLibraryAgentsQueryKey,
  useGetV2ListLibraryAgentsInfinite,
} from "@/app/api/__generated__/endpoints/library/library";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { getPaginationNextPageNumber, unpaginate } from "@/app/api/helpers";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";

const PAGE_SIZE = 24;

interface Args {
  orgID: string;
  teamID: string;
}

/** The team's workflows, as the Workflows page lists a team's: hidden ones
 *  left out, asked for with that team's scope. */
export function useTeamWorkflowsTab({ orgID, teamID }: Args) {
  const params = { page_size: PAGE_SIZE, is_hidden: false };
  const agentsQuery = useGetV2ListLibraryAgentsInfinite(params, {
    query: {
      getNextPageParam: getPaginationNextPageNumber,
      queryKey: getTeamScopedQueryKey(
        getGetV2ListLibraryAgentsQueryKey(params),
        orgID,
        teamID,
      ),
    },
    request: getTenantRequestInit(orgID, teamID),
  });
  const agents = agentsQuery.data ? unpaginate(agentsQuery.data, "agents") : [];
  const statusMap = useAgentStatusMap(agents);

  return {
    agents,
    statusFor: (agent: LibraryAgent) => getAgentStatus(statusMap, agent),
    hasNextPage: agentsQuery.hasNextPage,
    isFetchingNextPage: agentsQuery.isFetchingNextPage,
    fetchNextPage: agentsQuery.fetchNextPage,
    isLoading: agentsQuery.isLoading,
    isError: agentsQuery.isError,
    refetch: agentsQuery.refetch,
  };
}
