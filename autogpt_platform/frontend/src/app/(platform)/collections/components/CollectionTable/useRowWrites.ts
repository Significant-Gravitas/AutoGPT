import {
  useAcceptCollectionRowValues,
  useAddCollectionRow,
  useDeleteCollectionRow,
  useEditCollectionRow,
  useKeepCollectionRowValues,
} from "@/app/api/__generated__/endpoints/collections/collections";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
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
  // Row id -> the version each of our saves began on -> the version it made.
  const ownSaves = useRef<Record<string, Record<number, number>>>({});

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
  // A refused edit's toast is its caller's: saveCell says how to try again.
  const edit = useEditCollectionRow({
    mutation: {
      onSuccess: (response, { rowId, data }) =>
        onSaved(rowId, data.based_on, okData(response)),
    },
  });
  const add = useAddCollectionRow({ mutation });
  const remove = useDeleteCollectionRow({
    mutation: { onSuccess: refresh, onError: onDeleteError },
  });
  const accept = useAcceptCollectionRowValues({
    mutation: {
      onSuccess: (response, { rowId, data }) =>
        onSaved(rowId, data.based_on, okData(response)),
      onError: (e: unknown) => onWriteError(e),
    },
  });
  const keep = useKeepCollectionRowValues({
    mutation: {
      onSuccess: (response, { rowId, data }) =>
        onSaved(rowId, data.based_on, okData(response)),
      onError: (e: unknown) => onWriteError(e),
    },
  });

  function choose(row: TableRow, field: string, use: boolean) {
    return settled(
      (use ? accept : keep).mutateAsync({
        collectionId: collectionID,
        rowId: row.id,
        data: { fields: [field], based_on: basedOnLatest(row, row.revision) },
      }),
    );
  }

  function onSaved(rowID: string, from: number, saved: TableRow | undefined) {
    // An accept or keep that changed nothing returns the version it began on.
    if (saved && saved.revision > from) {
      ownSaves.current[rowID] = {
        ...ownSaves.current[rowID],
        [from]: saved.revision,
      };
    }
    return refresh();
  }

  // Until the refetch lands, the row still shows the version a save of ours replaced.
  function basedOnLatest(row: TableRow, revision: number) {
    return afterOwnSaves(ownSaves.current[row.id], revision);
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
      // A refused edit keeps its text open, and a second save replaces the row.
      conflictHint = "Save again to replace it with yours.",
    ) {
      return settled(
        edit
          .mutateAsync({
            collectionId: collectionID,
            rowId: row.id,
            data: {
              values: { [field]: value },
              based_on: basedOnLatest(row, basedOn),
            },
          })
          .catch((error: unknown) => {
            onWriteError(error, conflictHint);
            throw error;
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
        // Only its own question: another row's may have opened meanwhile.
        setOwned((current) => (current?.row.id === row.id ? null : current));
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

/** *revision*, carried past every version only our own saves made; another
 * writer's version breaks the chain, so their change still refuses the save. */
function afterOwnSaves(
  saves: Record<number, number> | undefined,
  revision: number,
) {
  let at = revision;
  while (saves?.[at] !== undefined) at = saves[at];
  return at;
}

function ownedCount(error: unknown): number | null {
  if (!(error instanceof ApiError) || error.status !== 409) return null;
  const children = (error.response as { children?: unknown } | null)?.children;
  return typeof children === "number" ? children : null;
}
