import type { Condition } from "@/app/api/__generated__/models/condition";
import type { Sort } from "@/app/api/__generated__/models/sort";
import { useState } from "react";
import { chosenText, heldOf } from "./components/HeldValue/helpers";
import {
  chipColumn,
  nextSort,
  rowLabel,
  type TableColumn,
  type TableRow,
  whereParam,
} from "./helpers";
import { useRowPages } from "./useRowPages";
import { useRowSelection } from "./useRowSelection";
import { useRowWrites } from "./useRowWrites";

interface Args {
  collectionID: string;
  columns: TableColumn[];
  rows: TableRow[];
  total: number;
  nextCursor: string | null;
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
  nextCursor,
  waiting,
  filter,
  sort,
  hops,
}: Args) {
  const [search, setSearch] = useState("");
  const [chips, setChips] = useState<string[]>([]);
  // undefined until a header is clicked: the table keeps the order it was given.
  const [picked, setPicked] = useState<Sort | null | undefined>(undefined);
  const [waitingOnly, setWaitingOnly] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const writes = useRowWrites(collectionID);
  const selection = useRowSelection(collectionID, writes.refresh);
  const chipField = chipColumn(columns);
  const activeSort = picked === undefined ? sort : picked;
  const narrowed = Boolean(search.trim()) || chips.length > 0 || waitingOnly;
  const custom = narrowed || picked !== undefined;

  const pages = useRowPages({
    collectionID,
    custom,
    rows,
    total,
    nextCursor,
    waiting,
    params: {
      search: search.trim() || undefined,
      where: whereParam(filter, chipField?.field ?? null, chips),
      sort: activeSort?.field,
      direction: activeSort?.direction ?? "asc",
      waiting: waitingOnly || undefined,
      hops: hops.length ? hops : undefined,
    },
  });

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
    selection,
    search,
    setSearch(text: string) {
      setSearch(text);
      selection.clear();
    },
    chips,
    toggleChip(option: string) {
      toggleChip(option);
      selection.clear();
    },
    chipField,
    sort: activeSort,
    sortBy: (field: string) => setPicked(nextSort(activeSort, field)),
    waitingOnly,
    toggleWaiting() {
      setWaitingOnly((on) => !on);
      selection.clear();
    },
    announcement,
    rows: pages.rows,
    total: pages.total,
    waiting: pages.waiting,
    hasMore: pages.hasMore,
    loadMore: pages.loadMore,
    isNarrowing: pages.isLoading,
    narrowFailed: custom && pages.failed,
    retryNarrow: pages.retry,
    acceptPending(row: TableRow, column: TableColumn) {
      return choose(row, column, true);
    },
    keepMine(row: TableRow, column: TableColumn) {
      return choose(row, column, false);
    },
  };
}
