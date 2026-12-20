import {
  getListCollectionRowsQueryKey,
  getListCollectionsQueryKey,
  useDeleteCollection,
  useGetCollection,
  useListCollectionRows,
} from "@/app/api/__generated__/endpoints/collections/collections";
import type { ViewSpec } from "@/app/api/__generated__/models/viewSpec";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { keepPreviousData, useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { whereParam } from "../components/CollectionTable/helpers";

export const COLLECTIONS_LIST_HREF = "/pages?tab=collections";
export const RECOMPUTE_POLL_MS = 3000;

export function useCollectionView(collectionID: string, spec: ViewSpec) {
  const router = useRouter();
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [confirmingDelete, setConfirmingDelete] = useState(false);

  const collection = useGetCollection(collectionID, {
    query: {
      retry: false,
      select: okData,
      // A changed formula is worked out in the background, for this page or another;
      // a 404 ends it, whatever the data it last held said.
      refetchInterval: (query) =>
        !(
          query.state.error instanceof ApiError &&
          query.state.error.status === 404
        ) && okData(query.state.data)?.collection?.recomputing
          ? RECOMPUTE_POLL_MS
          : false,
    },
  });
  const rows = useListCollectionRows(
    collectionID,
    {
      limit: 50,
      where: whereParam(spec.conditions ?? [], null, []),
      sort: spec.sort?.field,
      direction: spec.sort?.direction ?? "asc",
    },
    // A new filter keeps the rows on screen until the narrowed ones arrive.
    {
      query: {
        retry: false,
        select: okData,
        placeholderData: keepPreviousData,
      },
    },
  );
  const recomputing = collection.data?.collection?.recomputing;
  const wasRecomputing = useRef(recomputing);
  useEffect(() => {
    // Every row list of the collection, a search or filter's included.
    if (wasRecomputing.current && !recomputing) {
      const rowsKey = getListCollectionRowsQueryKey(collectionID)[0];
      queryClient.invalidateQueries({
        predicate: (query) =>
          typeof query.queryKey[0] === "string" &&
          query.queryKey[0].startsWith(rowsKey),
      });
    }
    wasRecomputing.current = recomputing;
  }, [recomputing, queryClient, collectionID]);
  // Only a 404 is a collection that is gone; any other failure is worth a retry.
  const gone =
    collection.error instanceof ApiError && collection.error.status === 404;
  const remove = useDeleteCollection({
    mutation: {
      onSuccess: async () => {
        await queryClient.invalidateQueries({
          queryKey: getListCollectionsQueryKey(),
        });
        router.push(COLLECTIONS_LIST_HREF);
      },
      onError: () =>
        toast({
          title: "Couldn't delete the collection",
          variant: "destructive",
        }),
    },
  });

  return {
    collection: collection.data?.collection,
    limits: collection.data?.limits,
    zone: collection.data?.zone,
    rows: rows.data?.rows ?? [],
    total: rows.data?.total ?? 0,
    nextCursor: rows.data?.next_cursor ?? null,
    waiting: rows.data?.waiting ?? 0,
    rowsError: rows.error,
    retryRows: () => rows.refetch(),
    isLoading: collection.isLoading || rows.isLoading,
    isMissing: gone,
    collectionError: collection.isError && !gone ? collection.error : null,
    retryCollection: () => collection.refetch(),
    confirmingDelete,
    setConfirmingDelete,
    isDeleting: remove.isPending,
    deleteCollection: () => remove.mutate({ collectionId: collectionID }),
  };
}
