import {
  getListCollectionHistoryQueryKey,
  listCollectionHistory,
} from "@/app/api/__generated__/endpoints/collections/collections";
import type { HistoryPage } from "@/app/api/__generated__/models/historyPage";
import { okData } from "@/app/api/helpers";
import { useInfiniteQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useTakeBack } from "../../../components/TakeBack/useTakeBack";

export const EVERYONE = "everyone";

/** The collection's history, newest first, a page at a time, for everyone
 *  or one writer. */
export function useHistoryPanel(collectionID: string) {
  const [writer, setWriter] = useState(EVERYONE);
  const params = writer === EVERYONE ? {} : { writer };
  const takeBack = useTakeBack(collectionID);
  const pages = useInfiniteQuery({
    queryKey: [
      ...getListCollectionHistoryQueryKey(collectionID, params),
      "pages",
    ],
    initialPageParam: null as string | null,
    queryFn: async ({ pageParam }) =>
      okData(
        await listCollectionHistory(collectionID, {
          ...params,
          // The generated client sends a null as the text "null".
          cursor: pageParam ?? undefined,
        }),
      ) as HistoryPage | undefined,
    getNextPageParam: (last) => last?.next_cursor ?? null,
  });
  const loaded = pages.data?.pages ?? [];
  const writers = loaded[0]?.writers ?? [];

  return {
    changes: loaded.flatMap((page) => page?.changes ?? []),
    writers,
    names: Object.fromEntries(writers.map((w) => [w.writer, w.label])),
    writer,
    setWriter,
    isLoading: pages.isLoading,
    loadError: pages.error ? pages.error.message : null,
    retry: () => pages.refetch(),
    hasMore: pages.hasNextPage,
    isLoadingMore: pages.isFetchingNextPage,
    loadMore: () => pages.fetchNextPage(),
    takeBack,
  };
}
