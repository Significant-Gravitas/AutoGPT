import {
  getGetV2ListLibraryAgentsQueryKey,
  useGetV2ListLibraryAgentsInfinite,
} from "@/app/api/__generated__/endpoints/library/library";
import { getPaginationNextPageNumber, unpaginate } from "@/app/api/helpers";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";
import { hasUnknownSchedules } from "@/services/schedules/scheduler-availability";
import { useSchedulerProbe } from "@/services/schedules/useSchedulerProbe";
import { useEffect, useMemo } from "react";
import { buildAgentInfoMap } from "./store";

const PAGE_SIZE = 100;

// The Library briefing counts and the activity dropdown's agent names both
// need the whole library, so every page is fetched, up to 20 * 100 = 2000.
const MAX_PAGES = 20;

export function useLibraryAgents() {
  const activeOrgID = useOrgTeamStore((s) => s.activeOrgID);
  const activeTeamID = useOrgTeamStore((s) => s.activeTeamID);
  const isTenantReady = useOrgTeamStore(isWorkspaceOpen);
  const params = {
    page: 1,
    page_size: PAGE_SIZE,
    is_hidden: false,
  };
  const {
    data: agentsQueryData,
    isLoading: isRefreshing,
    hasNextPage,
    isFetching,
    isFetchNextPageError,
    fetchNextPage,
    refetch,
  } = useGetV2ListLibraryAgentsInfinite(params, {
    query: {
      enabled: isTenantReady,
      getNextPageParam: getPaginationNextPageNumber,
      queryKey: getTeamScopedQueryKey(
        getGetV2ListLibraryAgentsQueryKey(params),
        activeOrgID,
        activeTeamID,
      ),
      // Don't block rendering - fetch in background
      refetchOnMount: false,
      refetchOnWindowFocus: false,
      staleTime: 5 * 60 * 1000, // 5 minutes
    },
    request: getTenantRequestInit(activeOrgID, activeTeamID, isTenantReady),
  });

  // The briefing's Scheduled and Idle counts stay unknown until the
  // scheduler answers. While they are, a cheap probe — one read of the
  // user's schedule list — checks whether it is back, instead of re-reading
  // every loaded page; once it answers, this list re-reads once per answer while its schedules stay unknown.
  const schedulesUnknown = hasUnknownSchedules(
    agentsQueryData ? unpaginate(agentsQueryData, "agents") : [],
  );
  useSchedulerProbe(schedulesUnknown, refetch);

  const loadedPages = agentsQueryData?.pages.length ?? 0;
  // A failed page keeps hasNextPage true, so stop on the error instead of
  // re-requesting it forever.
  const morePagesPending =
    hasNextPage && loadedPages < MAX_PAGES && !isFetchNextPageError;

  useEffect(() => {
    // loadedPages keeps paging when React batches away the isFetching render;
    // cancelRefetch: false lets a second mounted caller join the request.
    if (morePagesPending && !isFetching) {
      void fetchNextPage({ cancelRefetch: false });
    }
  }, [morePagesPending, isFetching, loadedPages, fetchNextPage]);

  // Stable between renders, so consumers keyed on it (status maps, the
  // execution event subscription) only recompute when the data changes.
  const agents = useMemo(
    () => (agentsQueryData ? unpaginate(agentsQueryData, "agents") : []),
    [agentsQueryData],
  );

  const agentInfoMap = useMemo(() => buildAgentInfoMap(agents), [agents]);

  return { agents, agentInfoMap, isRefreshing, lastUpdatedAt: undefined };
}
