import {
  getListCollectionTrashQueryKey,
  listCollectionTrash,
} from "@/app/api/__generated__/endpoints/collections/collections";
import type { DeletedRow } from "@/app/api/__generated__/models/deletedRow";
import type { TrashPage } from "@/app/api/__generated__/models/trashPage";
import { okData } from "@/app/api/helpers";
import { useInfiniteQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useTakeBack } from "../../../components/TakeBack/useTakeBack";

/** The collection's deleted rows still kept, newest first, with restore and
 *  delete for good. */
export function useDeletedRowsPanel(collectionID: string, kept: number) {
  const takeBack = useTakeBack(collectionID);
  const [forgetting, setForgetting] = useState<DeletedRow | null>(null);
  const pages = useInfiniteQuery({
    queryKey: [...getListCollectionTrashQueryKey(collectionID), "pages"],
    initialPageParam: null as string | null,
    queryFn: async ({ pageParam }) =>
      okData(
        await listCollectionTrash(collectionID, {
          cursor: pageParam ?? undefined,
        }),
      ) as TrashPage | undefined,
    getNextPageParam: (last) => last?.next_cursor ?? null,
    enabled: kept > 0,
  });
  const loaded = pages.data?.pages ?? [];

  async function forget() {
    if (!forgetting) return;
    await takeBack.forgetRow(forgetting.id, forgetting.title);
    setForgetting(null);
  }

  return {
    rows: loaded.flatMap((page) => page?.rows ?? []),
    total: loaded[0]?.total ?? 0,
    hasMore: pages.hasNextPage,
    isLoadingMore: pages.isFetchingNextPage,
    loadMore: () => pages.fetchNextPage(),
    restore: takeBack.restoreRow,
    isBusy: takeBack.isBusy,
    forgetting,
    setForgetting,
    forget,
  };
}
