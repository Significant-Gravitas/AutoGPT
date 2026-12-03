import {
  useDeleteCollectionRows,
  useSetCollectionRowsField,
} from "@/app/api/__generated__/endpoints/collections/collections";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useState } from "react";

/** The rows a person ticked, and what they do to all of them at once. */
export function useRowSelection(
  collectionID: string,
  refresh: () => Promise<unknown>,
) {
  const { toast } = useToast();
  const [selected, setSelected] = useState<string[]>([]);
  const remove = useDeleteCollectionRows();
  const set = useSetCollectionRowsField();

  async function run(write: () => Promise<{ status: number }>, done: string) {
    try {
      const response = await write();
      if (response.status !== 200) throw new Error(String(response.status));
      setSelected([]);
      toast({ title: done });
      return true;
    } catch (error) {
      toast({
        title: "Couldn't change those rows",
        description: error instanceof Error ? error.message : undefined,
        variant: "destructive",
      });
      return false;
    } finally {
      await refresh();
    }
  }

  return {
    selected,
    isBusy: remove.isPending || set.isPending,
    isSelected: (rowID: string) => selected.includes(rowID),
    toggle(rowID: string) {
      setSelected((current) =>
        current.includes(rowID)
          ? current.filter((id) => id !== rowID)
          : [...current, rowID],
      );
    },
    toggleAll(rowIDs: string[]) {
      setSelected((current) =>
        rowIDs.every((id) => current.includes(id)) ? [] : rowIDs,
      );
    },
    clear: () => setSelected([]),
    deleteSelected() {
      const count = selected.length;
      return run(
        () =>
          remove.mutateAsync({
            collectionId: collectionID,
            data: { row_ids: selected },
          }),
        `Deleted ${rowsText(count)}; restore them from Deleted rows`,
      );
    },
    setField(field: string, value: unknown) {
      const count = selected.length;
      return run(
        () =>
          set.mutateAsync({
            collectionId: collectionID,
            data: { row_ids: selected, field, value },
          }),
        `Set ${field} on ${rowsText(count)}`,
      );
    },
  };
}

export function rowsText(count: number) {
  return count === 1 ? "1 row" : `${count.toLocaleString("en-US")} rows`;
}
