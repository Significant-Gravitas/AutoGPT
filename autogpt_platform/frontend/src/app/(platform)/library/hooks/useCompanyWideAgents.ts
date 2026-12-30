"use client";

import {
  getGetV2ListLibraryAgentsQueryKey,
  useGetV2ListLibraryAgentsInfinite,
} from "@/app/api/__generated__/endpoints/library/library";
import type { LibraryAgentSort } from "@/app/api/__generated__/models/libraryAgentSort";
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

interface Args {
  searchTerm: string;
  librarySort: LibraryAgentSort;
  organizationId: string | null;
  isEnabled: boolean;
}

/** The workflows that belong to the organization and to none of its teams,
 *  those in folders among them. */
export function useCompanyWideAgents({
  searchTerm,
  librarySort,
  organizationId,
  isEnabled,
}: Args) {
  const params = {
    page: 1,
    page_size: 20,
    search_term: searchTerm || undefined,
    sort_by: librarySort,
    is_hidden: false,
    company_wide: true,
  };
  const isTenantReady = useOrgTeamStore(isWorkspaceOpen);
  const recheckWhileSchedulesUnknown = useRecheckWhileSchedulesUnknown();
  const query = useGetV2ListLibraryAgentsInfinite(params, {
    query: {
      enabled: isEnabled && isTenantReady,
      getNextPageParam: getPaginationNextPageNumber,
      refetchInterval: ({ state }) =>
        recheckWhileSchedulesUnknown(
          hasUnknownSchedules(
            state.data ? unpaginate(state.data, "agents") : [],
          ),
        ),
      queryKey: getTeamScopedQueryKey(
        getGetV2ListLibraryAgentsQueryKey(params),
        organizationId,
        null,
      ),
    },
    request: getTenantRequestInit(organizationId, null, isTenantReady),
  });

  return {
    allAgents: query.data ? unpaginate(query.data, "agents") : [],
    // A query that waits for the workspace reports it isn't loading.
    agentLoading: query.isLoading || !isTenantReady,
    agentCount: getPaginatedTotalCount(query.data),
    hasFailed: query.isError && !query.data,
    refetch: query.refetch,
    hasNextPage: query.hasNextPage,
    isFetchingNextPage: query.isFetchingNextPage,
    fetchNextPage: query.fetchNextPage,
  };
}
