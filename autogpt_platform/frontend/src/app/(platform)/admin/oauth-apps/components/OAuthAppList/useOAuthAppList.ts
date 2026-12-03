"use client";

import { useState } from "react";
import { keepPreviousData } from "@tanstack/react-query";

import { useGetV2ListOauthApps } from "@/app/api/__generated__/endpoints/admin/admin";
import { okData } from "@/app/api/helpers";
import { useDebouncedValue } from "@/hooks/useDebouncedValue";

export const PAGE_SIZE = 20;
export const SEARCH_DEBOUNCE_MS = 300;

export function useOAuthAppList() {
  const [searchText, setSearchText] = useState("");
  const search = useDebouncedValue(searchText.trim(), SEARCH_DEBOUNCE_MS);
  const [paging, setPaging] = useState({ search: "", page: 1 });
  const page = paging.search === search ? paging.page : 1;

  const query = useGetV2ListOauthApps(
    { page, page_size: PAGE_SIZE, search: search || undefined },
    { query: { select: okData, placeholderData: keepPreviousData } },
  );

  function goToPage(next: number) {
    setPaging({ search, page: next });
  }

  const apps = query.data?.apps ?? [];
  const totalPages = Math.max(query.data?.pagination.total_pages ?? 1, 1);

  // The list can shrink under the page being shown (its last app deleted),
  // which leaves an empty page past the end: move to the last page there is.
  // Set during render on purpose, so no frame shows the empty page.
  const isPastLastPage =
    query.data !== undefined && !query.isPlaceholderData && page > totalPages;
  if (isPastLastPage) setPaging({ search, page: totalPages });

  const isAwaitingPage =
    isPastLastPage || (query.isPlaceholderData && apps.length === 0);

  return {
    searchText,
    setSearchText,
    search,
    apps,
    page,
    totalPages,
    goToPage,
    isLoading: query.isLoading || isAwaitingPage,
    // From the first keystroke until the rows on screen are the new ones:
    // through the debounce, then while the previous results are still shown.
    isSearching:
      searchText.trim() !== search ||
      (query.isFetching && query.isPlaceholderData),
    error: query.error,
    retry: query.refetch,
    isEmpty:
      !query.isLoading && !isAwaitingPage && !query.error && apps.length === 0,
  };
}
