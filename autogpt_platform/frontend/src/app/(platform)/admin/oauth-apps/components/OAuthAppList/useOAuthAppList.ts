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

  return {
    searchText,
    setSearchText,
    search,
    apps,
    page,
    totalPages: query.data?.pagination.total_pages ?? 1,
    goToPage,
    isLoading: query.isLoading,
    isSearching: query.isFetching && searchText.trim() !== search,
    error: query.error,
    retry: query.refetch,
    isEmpty: !query.isLoading && !query.error && apps.length === 0,
  };
}
