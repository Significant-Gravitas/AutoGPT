import {
  getListCollectionRowsQueryKey,
  listCollectionRows,
} from "@/app/api/__generated__/endpoints/collections/collections";
import type { ListCollectionRowsParams } from "@/app/api/__generated__/models/listCollectionRowsParams";
import type { RowPage } from "@/app/api/__generated__/models/rowPage";
import { okData } from "@/app/api/helpers";
import { keepPreviousData, useInfiniteQuery } from "@tanstack/react-query";
import { useState } from "react";
import type { TableRow } from "./helpers";

export const PAGE_ROWS = 50;

interface Args {
  collectionID: string;
  params: ListCollectionRowsParams;
  /** The rows were asked for differently from the ones the table was given. */
  custom: boolean;
  rows: TableRow[];
  total: number;
  nextCursor: string | null;
}

/** The rows shown, a page of 50 at a time by the rows route's cursor: the
 *  given rows and the pages after them, or, once searched, filtered by chips
 *  or sorted by a header, that query's own pages. */
export function useRowPages({
  collectionID,
  params,
  custom,
  rows,
  total,
  nextCursor,
}: Args) {
  const asked = {
    ...params,
    cursor: custom ? undefined : (nextCursor ?? undefined),
  };
  const keyText = JSON.stringify(
    getListCollectionRowsQueryKey(collectionID, asked),
  );
  const [loadedFor, setLoadedFor] = useState<string | null>(null);
  const loaded = loadedFor === keyText;

  const pages = useInfiniteQuery({
    queryKey: [...getListCollectionRowsQueryKey(collectionID, asked), "pages"],
    initialPageParam: custom ? null : nextCursor,
    queryFn: async ({ pageParam }) =>
      okData(
        await listCollectionRows(collectionID, {
          ...asked,
          // The generated client sends a null as the text "null".
          cursor: pageParam ?? undefined,
          limit: PAGE_ROWS,
        }),
      ) as RowPage | undefined,
    getNextPageParam: (last) => last?.next_cursor ?? null,
    enabled: custom || loaded,
    placeholderData: keepPreviousData,
  });

  const fetched = (pages.data?.pages ?? []).flatMap((page) => page?.rows ?? []);
  const shown = custom ? fetched : [...rows, ...(loaded ? fetched : [])];
  const hasMore = custom || loaded ? pages.hasNextPage : nextCursor !== null;

  function loadMore() {
    if (custom || loaded) return pages.fetchNextPage();
    setLoadedFor(keyText);
  }

  return {
    rows: shown,
    total: custom ? (pages.data?.pages[0]?.total ?? 0) : total,
    hasMore,
    loadMore,
    isLoading: pages.isFetching,
  };
}
