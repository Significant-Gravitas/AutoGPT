import { useGetV2ListLibraryAgents } from "@/app/api/__generated__/endpoints/library/library";
import { useListCopilotSkills } from "@/app/api/__generated__/endpoints/skills/skills";
import {
  useGetV2ListMarketplaceSkills,
  useGetV2ListStoreAgents,
} from "@/app/api/__generated__/endpoints/store/store";
import { okData } from "@/app/api/helpers";
import { useDebouncedValue } from "@/hooks/useDebouncedValue";
import { useState } from "react";
import {
  combineSearchHits,
  MAX_SEARCH_RESULTS,
  SEARCH_DEBOUNCE_MS,
  type AttachmentScope,
} from "./helpers";

export function useAttachmentSearch(scope: AttachmentScope) {
  const [searchQuery, setSearchQuery] = useState("");
  const debouncedQuery = useDebouncedValue(searchQuery, SEARCH_DEBOUNCE_MS);
  const trimmed = debouncedQuery.trim();
  const isWorkflowScope = scope === "workflows";

  const storeQuery = useGetV2ListStoreAgents(
    { search_query: trimmed, page_size: MAX_SEARCH_RESULTS },
    {
      query: {
        enabled: isWorkflowScope,
        select: (response) => okData(response)?.agents ?? [],
      },
    },
  );
  const libraryQuery = useGetV2ListLibraryAgents(
    { search_term: trimmed, page_size: MAX_SEARCH_RESULTS, is_hidden: false },
    {
      query: {
        enabled: isWorkflowScope,
        select: (response) => okData(response)?.agents ?? [],
      },
    },
  );
  const hubQuery = useGetV2ListMarketplaceSkills(
    { search_query: trimmed, page_size: MAX_SEARCH_RESULTS },
    {
      query: {
        enabled: !isWorkflowScope,
        select: (response) => okData(response)?.skills ?? [],
      },
    },
  );
  const skillsQuery = useListCopilotSkills(undefined, {
    query: {
      enabled: !isWorkflowScope,
      select: (response) => okData(response) ?? [],
    },
  });

  const queries = isWorkflowScope
    ? [storeQuery, libraryQuery]
    : [hubQuery, skillsQuery];
  const failedQueries = queries.filter((query) => query.isError);

  function retry() {
    failedQueries.forEach((query) => void query.refetch());
  }

  return {
    hasFailed: failedQueries.length > 0,
    retry,
    searchQuery,
    setSearchQuery,
    hasQuery: trimmed.length > 0,
    hits: combineSearchHits({
      query: trimmed,
      storeAgents: storeQuery.data ?? [],
      libraryAgents: libraryQuery.data ?? [],
      skills: skillsQuery.data ?? [],
      marketplaceSkills: hubQuery.data ?? [],
      scope,
    }),
    isSearching:
      searchQuery !== debouncedQuery ||
      (!isWorkflowScope && (skillsQuery.isLoading || hubQuery.isFetching)) ||
      (isWorkflowScope && (storeQuery.isFetching || libraryQuery.isFetching)),
  };
}
