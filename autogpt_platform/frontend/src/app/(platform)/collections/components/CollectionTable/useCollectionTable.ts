import {
  useAcceptCollectionRowValues,
  useAddCollectionRow,
  useDeleteCollectionRow,
  useEditCollectionRow,
  useKeepCollectionRowValues,
  useListCollectionRows,
} from "@/app/api/__generated__/endpoints/collections/collections";
import type { Condition } from "@/app/api/__generated__/models/condition";
import type { Sort } from "@/app/api/__generated__/models/sort";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { keepPreviousData, useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { chosenText, heldOf } from "./components/HeldValue/helpers";
import {
  chipColumn,
  rowLabel,
  type TableColumn,
  type TableRow,
  whereParam,
} from "./helpers";

interface Args {
  collectionID: string;
  columns: TableColumn[];
  rows: TableRow[];
  total: number;
  waiting: number;
  filter: Condition[];
  sort: Sort | null;
}

export function useCollectionTable({
  collectionID,
  columns,
  rows,
  total,
  waiting,
  filter,
  sort,
}: Args) {
  const [search, setSearch] = useState("");
  const [chips, setChips] = useState<string[]>([]);
  const [waitingOnly, setWaitingOnly] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const queryClient = useQueryClient();
  const { toast } = useToast();
  // Row id -> the version each of our saves began on -> the version it made.
  const ownSaves = useRef<Record<string, Record<number, number>>>({});
  const chipField = chipColumn(columns);
  const narrowed = Boolean(search.trim()) || chips.length > 0 || waitingOnly;

  const narrowedRows = useListCollectionRows(
    collectionID,
    {
      search: search.trim() || undefined,
      where: whereParam(filter, chipField?.field ?? null, chips),
      sort: sort?.field,
      direction: sort?.direction ?? "asc",
      waiting: waitingOnly || undefined,
      limit: 50,
    },
    {
      query: {
        enabled: narrowed,
        select: okData,
        placeholderData: keepPreviousData,
      },
    },
  );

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

  const mutation = {
    onSuccess: refresh,
    onError: (e: unknown) => onWriteError(e),
  };
  // A refused edit keeps its text open, and a second save replaces the row.
  const edit = useEditCollectionRow({
    mutation: {
      onSuccess: (response, { rowId, data }) =>
        onSaved(rowId, data.based_on, okData(response)),
      onError: (e: unknown) =>
        onWriteError(e, "Save again to replace it with yours."),
    },
  });
  const add = useAddCollectionRow({ mutation });
  const remove = useDeleteCollectionRow({ mutation });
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

  async function choose(row: TableRow, column: TableColumn, use: boolean) {
    const held = heldOf(column, row);
    const write = use ? accept : keep;
    const landed = await settled(
      write.mutateAsync({
        collectionId: collectionID,
        rowId: row.id,
        data: {
          fields: [column.field],
          based_on: basedOnLatest(row, row.revision),
        },
      }),
    );
    if (landed && held) {
      const label = `${column.field} of ${rowLabel(columns, row)}`;
      setAnnouncement(chosenText(held, label, use));
    }
    return landed;
  }

  function toggleChip(option: string) {
    setChips((current) =>
      current.includes(option)
        ? current.filter((o) => o !== option)
        : [...current, option],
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
    search,
    setSearch,
    chips,
    toggleChip,
    chipField,
    waitingOnly,
    toggleWaiting: () => setWaitingOnly((on) => !on),
    announcement,
    rows: narrowed ? (narrowedRows.data?.rows ?? []) : rows,
    total: narrowed ? (narrowedRows.data?.total ?? 0) : total,
    waiting: narrowed ? (narrowedRows.data?.waiting ?? 0) : waiting,
    isNarrowing: narrowed && narrowedRows.isFetching,
    narrowFailed: narrowed && narrowedRows.isError,
    retryNarrow: () => narrowedRows.refetch(),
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
          data: {
            values: { [field]: value },
            based_on: basedOnLatest(row, basedOn),
          },
        }),
      );
    },
    addRow(values: Record<string, unknown>) {
      return settled(
        add.mutateAsync({ collectionId: collectionID, data: { values } }),
      );
    },
    deleteRow(row: TableRow) {
      return settled(
        remove.mutateAsync({ collectionId: collectionID, rowId: row.id }),
      );
    },
    acceptPending(row: TableRow, column: TableColumn) {
      return choose(row, column, true);
    },
    keepMine(row: TableRow, column: TableColumn) {
      return choose(row, column, false);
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
