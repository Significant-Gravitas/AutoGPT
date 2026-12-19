import {
  useForgetCollectionRow,
  usePutBackCollectionChange,
  useRestoreCollectionRow,
} from "@/app/api/__generated__/endpoints/collections/collections";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { putBackToast, restoreToast } from "./helpers";

/** Putting a change back, and restoring or forgetting a deleted row, each
 *  refreshing every list that shows the collection. */
export function useTakeBack(collectionID: string) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  // Refreshed inside the mutation, so it stays pending until the lists are back.
  const refreshing = { mutation: { onSuccess: () => refresh() } };
  const putBack = usePutBackCollectionChange(refreshing);
  const restore = useRestoreCollectionRow(refreshing);
  const forget = useForgetCollectionRow(refreshing);

  function refresh() {
    return queryClient.invalidateQueries({
      predicate: (query) => {
        const key = query.queryKey[0];
        return (
          typeof key === "string" &&
          (key.startsWith("/api/pages") || key.startsWith("/api/collections"))
        );
      },
    });
  }

  function onError(title: string) {
    return (error: unknown) => {
      toast({
        title,
        description: error instanceof Error ? error.message : undefined,
        variant: "destructive",
      });
      return null;
    };
  }

  async function putBackChange(changeID: string) {
    const response = await putBack
      .mutateAsync({ collectionId: collectionID, changeId: changeID })
      .catch(onError("Couldn't put that back"));
    const result = response ? okData(response) : undefined;
    if (!result) return;
    toast(putBackToast(result));
  }

  async function restoreRow(rowID: string) {
    const response = await restore
      .mutateAsync({ collectionId: collectionID, rowId: rowID })
      .catch(onError("Couldn't restore that row"));
    const result = response ? okData(response) : undefined;
    if (!result) return;
    toast(restoreToast(result));
  }

  async function forgetRow(rowID: string, title: string) {
    const response = await forget
      .mutateAsync({ collectionId: collectionID, rowId: rowID })
      .catch(onError("Couldn't delete that row"));
    if (!response) return;
    toast({ title: `Deleted ${title} for good` });
  }

  return {
    putBackChange,
    restoreRow,
    forgetRow,
    isBusy: putBack.isPending || restore.isPending || forget.isPending,
  };
}
