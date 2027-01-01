import {
  getGetV2ListLibraryAgentsQueryKey,
  useGetV2ListLibraryAgentsInfinite,
} from "@/app/api/__generated__/endpoints/library/library";
import { useGetV2ListStoreAgents } from "@/app/api/__generated__/endpoints/store/store";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { StoreAgentsResponse } from "@/app/api/__generated__/models/storeAgentsResponse";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { useDebouncedValue } from "@/hooks/useDebouncedValue";
import { useEffect, useState } from "react";
import type { InstallWorkflowSource } from "./helpers";

const SEARCH_DEBOUNCE_MS = 300;
const RESULTS_PAGE_SIZE = 10;

interface Args {
  isOpen: boolean;
  /** Whose library: a team's, or without it the one that is open. */
  team?: { orgID: string; teamID: string };
  /** What the expert has already isn't known yet: no more is read for it. */
  isWaiting?: boolean;
  /** Which of the library's workflows can be installed. */
  isOffered: (agent: LibraryAgent) => boolean;
}

/** The workflows to pick from: a library's, or the Marketplace's. */
export function useWorkflowSearch({
  isOpen,
  team,
  isWaiting = false,
  isOffered,
}: Args) {
  const [source, setSource] = useState<InstallWorkflowSource>("library");
  const [searchQuery, setSearchQuery] = useState("");
  const debouncedSearchQuery = useDebouncedValue(
    searchQuery,
    SEARCH_DEBOUNCE_MS,
  );

  const libraryParams = {
    search_term: debouncedSearchQuery || undefined,
    page_size: RESULTS_PAGE_SIZE,
    is_hidden: false,
  };
  const libraryKey = [
    ...getGetV2ListLibraryAgentsQueryKey(libraryParams),
    "infinite",
  ];
  const libraryQuery = useGetV2ListLibraryAgentsInfinite(libraryParams, {
    query: {
      queryKey: team
        ? getTeamScopedQueryKey(libraryKey, team.orgID, team.teamID)
        : libraryKey,
      initialPageParam: 1,
      getNextPageParam: (last) =>
        last.status === 200 &&
        last.data.pagination.current_page < last.data.pagination.total_pages
          ? last.data.pagination.current_page + 1
          : undefined,
      enabled: isOpen && source === "library",
    },
    request: team ? getTenantRequestInit(team.orgID, team.teamID) : undefined,
  });

  const libraryResults = (libraryQuery.data?.pages ?? [])
    .flatMap((page) => (page.status === 200 ? page.data.agents : []))
    .filter(isOffered);
  const { hasNextPage, isFetching, isFetchNextPageError, fetchNextPage } =
    libraryQuery;
  const needsMore =
    isOpen &&
    source === "library" &&
    !isWaiting &&
    libraryResults.length === 0 &&
    hasNextPage;
  useEffect(() => {
    if (needsMore && !isFetching && !isFetchNextPageError) void fetchNextPage();
  }, [needsMore, isFetching, isFetchNextPageError, fetchNextPage]);

  const marketplaceQuery = useGetV2ListStoreAgents(
    {
      search_query: debouncedSearchQuery || undefined,
      page_size: RESULTS_PAGE_SIZE,
    },
    {
      query: {
        select: (x) => (x.data as StoreAgentsResponse).agents,
        enabled: isOpen && source === "marketplace",
      },
    },
  );
  const resultsQuery = source === "library" ? libraryQuery : marketplaceQuery;

  return {
    source,
    setSource,
    searchQuery,
    setSearchQuery,
    isNarrowed: debouncedSearchQuery !== "",
    libraryResults,
    marketplaceResults: marketplaceQuery.data ?? [],
    isSearching: resultsQuery.isLoading || (needsMore && !isFetchNextPageError),
    isError:
      (resultsQuery.isError && !resultsQuery.data) ||
      (needsMore && isFetchNextPageError),
    retry: () =>
      void (needsMore && isFetchNextPageError
        ? fetchNextPage()
        : resultsQuery.refetch()),
    hasMore: source === "library" && hasNextPage,
    loadMore: () => void fetchNextPage(),
    isLoadingMore: libraryQuery.isFetchingNextPage,
  };
}

export type WorkflowSearch = ReturnType<typeof useWorkflowSearch>;
