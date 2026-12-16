import {
  getListCollectionsQueryKey,
  useDeleteCollection,
  useGetCollection,
  useListCollectionRows,
} from "@/app/api/__generated__/endpoints/collections/collections";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useState } from "react";

export const COLLECTIONS_LIST_HREF = "/pages?tab=collections";

export function useCollectionView(collectionID: string) {
  const router = useRouter();
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [confirmingDelete, setConfirmingDelete] = useState(false);

  const collection = useGetCollection(collectionID, {
    query: { retry: false, select: okData },
  });
  const rows = useListCollectionRows(
    collectionID,
    { limit: 50 },
    { query: { retry: false, select: okData } },
  );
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
