import type { Condition } from "@/app/api/__generated__/models/condition";
import type { Sort } from "@/app/api/__generated__/models/sort";
import { useState } from "react";
import {
  chipColumn,
  nextSort,
  type TableColumn,
  type TableRow,
  whereParam,
} from "./helpers";
import { useRowPages } from "./useRowPages";
import { useRowWrites } from "./useRowWrites";

interface Args {
  collectionID: string;
  columns: TableColumn[];
  rows: TableRow[];
  total: number;
  nextCursor: string | null;
  filter: Condition[];
  sort: Sort | null;
}

export function useCollectionTable({
  collectionID,
  columns,
  rows,
  total,
  nextCursor,
  filter,
  sort,
}: Args) {
  const [search, setSearch] = useState("");
  const [chips, setChips] = useState<string[]>([]);
  // undefined until a header is clicked: the table keeps the order it was given.
  const [picked, setPicked] = useState<Sort | null | undefined>(undefined);
  const writes = useRowWrites(collectionID);
  const chipField = chipColumn(columns);
  const activeSort = picked === undefined ? sort : picked;
  const narrowed = Boolean(search.trim()) || chips.length > 0;

  const pages = useRowPages({
    collectionID,
    custom: narrowed || picked !== undefined,
    rows,
    total,
    nextCursor,
    params: {
      search: search.trim() || undefined,
      where: whereParam(filter, chipField?.field ?? null, chips),
      sort: activeSort?.field,
      direction: activeSort?.direction ?? "asc",
    },
  });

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
    sort: activeSort,
    sortBy: (field: string) => setPicked(nextSort(activeSort, field)),
    rows: pages.rows,
    total: pages.total,
    hasMore: pages.hasMore,
    loadMore: pages.loadMore,
    isNarrowing: pages.isLoading,
  };
}
