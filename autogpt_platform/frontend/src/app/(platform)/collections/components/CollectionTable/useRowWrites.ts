import {
  useAcceptCollectionRowValues,
  useAddCollectionRow,
  useDeleteCollectionRow,
  useEditCollectionRow,
  useKeepCollectionRowValues,
} from "@/app/api/__generated__/endpoints/collections/collections";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import type { TableRow } from "./helpers";

interface OwnedDelete {
  row: TableRow;
  children: number;
}

/** A person's writes to one collection's rows, each refreshing what shows it. */
export function useRowWrites(collectionID: string) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [owned, setOwned] = useState<OwnedDelete | null>(null);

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

  function onWriteError(
    error: unknown,
    onConflict = "It shows the new values now.",
  ) {
    if (error instanceof ApiError && error.status === 409) {
      toast({
        title: "This row changed since you opened it",
        description: onConflict,
      });
    } else {
      toast({
        title: "Couldn't save that",
        description: error instanceof Error ? error.message : undefined,
        variant: "destructive",
      });
    }
    refresh();
  }

  // A row other rows belong to answers 409 with their count; deleteRow asks.
  function onDeleteError(error: unknown) {
    if (ownedCount(error) === null) onWriteError(error);
  }

  const mutation = {
    onSuccess: refresh,
    onError: (e: unknown) => onWriteError(e),
  };
  // A refused edit keeps its text open, and a second save replaces the row.
  const edit = useEditCollectionRow({
    mutation: {
      onSuccess: refresh,
      onError: (e: unknown) =>
        onWriteError(e, "Save again to replace it with yours."),
    },
  });
  const add = useAddCollectionRow({ mutation });
  const remove = useDeleteCollectionRow({
    mutation: { onSuccess: refresh, onError: onDeleteError },
  });
  const accept = useAcceptCollectionRowValues({ mutation });
  const keep = useKeepCollectionRowValues({ mutation });

  function choose(row: TableRow, field: string, use: boolean) {
    return settled(
      (use ? accept : keep).mutateAsync({
        collectionId: collectionID,
        rowId: row.id,
        data: { fields: [field], based_on: row.revision },
      }),
    );
  }

  return {
    refresh,
    isSaving:
      edit.isPending ||
      add.isPending ||
      remove.isPending ||
      accept.isPending ||
      keep.isPending,
    saveCell(
      row: TableRow,
      field: string,
      value: unknown,
      basedOn = row.revision,
    ) {
      return settled(
        edit.mutateAsync({
          collectionId: collectionID,
          rowId: row.id,
          data: { values: { [field]: value }, based_on: basedOn },
        }),
      );
    },
    addRow(values: Record<string, unknown>) {
      return settled(
        add.mutateAsync({ collectionId: collectionID, data: { values } }),
      );
    },
    owned,
    dismissOwned() {
      setOwned(null);
    },
    async deleteRow(row: TableRow, withChildren = false) {
      try {
        await remove.mutateAsync({
          collectionId: collectionID,
          rowId: row.id,
          params: withChildren ? { with_children: true } : undefined,
        });
        setOwned(null);
        return true;
      } catch (error) {
        const children = ownedCount(error);
        if (children !== null && !withChildren) setOwned({ row, children });
        return false;
      }
    },
    acceptPending(row: TableRow, field: string) {
      return choose(row, field, true);
    },
    keepMine(row: TableRow, field: string) {
      return choose(row, field, false);
    },
  };
}

/** Whether the write landed; a refusal has already been shown as a toast. */
async function settled(write: Promise<unknown>) {
  try {
    await write;
    return true;
  } catch {
    return false;
  }
}

function ownedCount(error: unknown): number | null {
  if (!(error instanceof ApiError) || error.status !== 409) return null;
  const children = (error.response as { children?: unknown } | null)?.children;
  return typeof children === "number" ? children : null;
}
