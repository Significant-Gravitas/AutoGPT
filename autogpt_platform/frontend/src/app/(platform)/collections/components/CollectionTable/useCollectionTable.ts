import { useListCollectionRows } from "@/app/api/__generated__/endpoints/collections/collections";
import type { Condition } from "@/app/api/__generated__/models/condition";
import type { Sort } from "@/app/api/__generated__/models/sort";
import { okData } from "@/app/api/helpers";
import { keepPreviousData } from "@tanstack/react-query";
import { useState } from "react";
import { chosenText, heldOf } from "./components/HeldValue/helpers";
import {
  chipColumn,
  rowLabel,
  type TableColumn,
  type TableRow,
  whereParam,
} from "./helpers";
import { useRowWrites } from "./useRowWrites";

interface Args {
  collectionID: string;
  columns: TableColumn[];
  rows: TableRow[];
  total: number;
  waiting: number;
  filter: Condition[];
  sort: Sort | null;
  hops: string[];
}

export function useCollectionTable({
  collectionID,
  columns,
  rows,
  total,
  waiting,
  filter,
  sort,
  hops,
}: Args) {
  const [search, setSearch] = useState("");
  const [chips, setChips] = useState<string[]>([]);
  const [waitingOnly, setWaitingOnly] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const writes = useRowWrites(collectionID);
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
      hops: hops.length ? hops : undefined,
    },
    {
      query: {
        enabled: narrowed,
        select: okData,
        placeholderData: keepPreviousData,
      },
    },
  );

  async function choose(row: TableRow, column: TableColumn, use: boolean) {
    const held = heldOf(column, row);
    const write = use ? writes.acceptPending : writes.keepMine;
    const landed = await write(row, column.field);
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

  return {
    ...writes,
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
    acceptPending(row: TableRow, column: TableColumn) {
      return choose(row, column, true);
    },
    keepMine(row: TableRow, column: TableColumn) {
      return choose(row, column, false);
    },
  };
}
