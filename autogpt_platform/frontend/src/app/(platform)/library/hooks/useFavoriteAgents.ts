"use client";

import { keepPreviousData } from "@tanstack/react-query";
import {
  getGetV2ListFavoriteLibraryAgentsQueryKey,
  useGetV2ListFavoriteLibraryAgentsInfinite,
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
import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";
import { hasUnknownSchedules } from "@/services/schedules/scheduler-availability";
import { useRecheckWhileSchedulesUnknown } from "@/services/schedules/useRecheckWhileSchedulesUnknown";

interface Props {
  searchTerm: string;
  organizationId: string | null;
  teamId: string | null;
}

export function useFavoriteAgents({
  searchTerm,
  organizationId,
  teamId,
}: Props) {
  const params = {
    page: 1,
    page_size: 10,
    search_term: searchTerm || undefined,
  };
  const recheckWhileSchedulesUnknown = useRecheckWhileSchedulesUnknown();
  // Waits for the workspace, as the Library list does: asked before it
  // opens, the favorites would be asked again once it did, under its key.
  const isTenantReady = useOrgTeamStore(isWorkspaceOpen);
  const {
    data: agentsQueryData,
    fetchNextPage,
    hasNextPage,
    isFetching,
    isFetchingNextPage,
    isLoading,
    isPlaceholderData,
  } = useGetV2ListFavoriteLibraryAgentsInfinite(params, {
    query: {
      enabled: isTenantReady,
      getNextPageParam: getPaginationNextPageNumber,
      refetchInterval: (query) =>
        recheckWhileSchedulesUnknown(
          hasUnknownSchedules(
            query.state.data ? unpaginate(query.state.data, "agents") : [],
          ),
        ),
      placeholderData: keepPreviousData,
      queryKey: getTeamScopedQueryKey(
        getGetV2ListFavoriteLibraryAgentsQueryKey(params),
        organizationId,
        teamId,
      ),
    },
    request: getTenantRequestInit(organizationId, teamId, isTenantReady),
  });

  const allAgents =
    agentsQueryData && !isPlaceholderData
      ? unpaginate(agentsQueryData, "agents")
      : [];
  // A query that waits reports it isn't loading: the empty list would show
  // before it was asked.
  const agentLoading = isLoading || isPlaceholderData || !isTenantReady;

  const agentCount = getPaginatedTotalCount(agentsQueryData);

  return {
    allAgents,
    agentLoading,
    hasNextPage: hasNextPage && !isPlaceholderData,
    agentCount,
    isFetching,
    isFetchingNextPage,
    fetchNextPage,
  };
}
