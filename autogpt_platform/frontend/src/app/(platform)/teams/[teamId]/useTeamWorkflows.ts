"use client";

import {
  getGetV2ListLibraryAgentsQueryKey,
  useGetV2ListLibraryAgentsInfinite,
} from "@/app/api/__generated__/endpoints/library/library";
import {
  getPaginatedTotalCount,
  getPaginationNextPageNumber,
  unpaginate,
} from "@/app/api/helpers";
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
export function useTeamWorkflows({ orgID, teamID }: Args) {
  const params = { page_size: PAGE_SIZE, is_hidden: false };
  const query = useGetV2ListLibraryAgentsInfinite(params, {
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
  const workflows = query.data ? unpaginate(query.data, "agents") : [];

  return {
    workflows,
    total: getPaginatedTotalCount(query.data, workflows.length),
    hasNextPage: query.hasNextPage,
    isFetchingNextPage: query.isFetchingNextPage,
    fetchNextPage: query.fetchNextPage,
    isLoading: query.isLoading,
    isError: query.isError,
    refetch: query.refetch,
  };
}
