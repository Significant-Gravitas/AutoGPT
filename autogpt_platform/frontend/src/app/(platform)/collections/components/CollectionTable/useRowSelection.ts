import {
  useDeleteCollectionRows,
  useSetCollectionRowsField,
} from "@/app/api/__generated__/endpoints/collections/collections";
import type { DeleteRowsResponse } from "@/app/api/__generated__/models/deleteRowsResponse";
import type { SetFieldResponse } from "@/app/api/__generated__/models/setFieldResponse";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useState } from "react";

/** The rows a person ticked, and what they do to all of them at once. */
export function useRowSelection(
  collectionID: string,
  refresh: () => Promise<unknown>,
  shown: { id: string }[],
) {
  const { toast } = useToast();
  const [ticked, setTicked] = useState<string[]>([]);
  // Only rows still shown count: one ticked before a new filter's rows arrived is let go.
  const selected = ticked.filter((id) => shown.some((row) => row.id === id));
  const remove = useDeleteCollectionRows();
  const set = useSetCollectionRowsField();

  async function run(
    write: () => Promise<{ status: number; data: unknown }>,
    done: (data: unknown) => string,
  ) {
    try {
      const response = await write();
      if (response.status !== 200) throw new Error(String(response.status));
      setTicked([]);
      toast({ title: done(response.data) });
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
      setTicked((current) =>
        current.includes(rowID)
          ? current.filter((id) => id !== rowID)
          : [...current, rowID],
      );
    },
    toggleAll(rowIDs: string[]) {
      setTicked((current) =>
        rowIDs.every((id) => current.includes(id)) ? [] : rowIDs,
      );
    },
    clear: () => setTicked([]),
    // The server's counts: a delete takes the rows a ticked one owns, and a row gone since isn't set.
    deleteSelected() {
      return run(
        () =>
          remove.mutateAsync({
            collectionId: collectionID,
            data: { row_ids: selected },
          }),
        (data) =>
          `Deleted ${rowsText((data as DeleteRowsResponse).deleted)}; restore them from Deleted rows`,
      );
    },
    setField(field: string, value: unknown) {
      return run(
        () =>
          set.mutateAsync({
            collectionId: collectionID,
            data: { row_ids: selected, field, value },
          }),
        (data) =>
          `Set ${field} on ${rowsText((data as SetFieldResponse).changed)}`,
      );
    },
  };
}

export function rowsText(count: number) {
  return count === 1 ? "1 row" : `${count.toLocaleString("en-US")} rows`;
}
