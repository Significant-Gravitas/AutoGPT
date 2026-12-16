import { useSearchCollectionTitles } from "@/app/api/__generated__/endpoints/collections/collections";
import { okData } from "@/app/api/helpers";
import { keepPreviousData } from "@tanstack/react-query";
import { useState } from "react";
import { linkedRows, type TableColumn, type TableRow } from "../../helpers";

interface Args {
  column: TableColumn;
  row: TableRow;
  onSave(value: unknown): Promise<boolean>;
}

/** A link cell's picker: the rows it can link to, and what choosing one writes. */
export function useLinkCell({ column, row, onSave }: Args) {
  const [open, setOpen] = useState(false);
  const [search, setSearch] = useState("");
  // A write is built from the links shown, so the next waits until the row refreshes.
  const [isWriting, setIsWriting] = useState(false);
  const linked = linkedRows(row, column.field);
  const ids = linked.map((ref) => ref.id);

  const results = useSearchCollectionTitles(
    column.target ?? "",
    { search: search.trim() || undefined },
    {
      query: {
        enabled: open && Boolean(column.target),
        select: okData,
        placeholderData: keepPreviousData,
      },
    },
  );

  async function choose(id: string) {
    const next = column.many ? [...ids.filter((i) => i !== id), id] : id;
    if (await write(next)) {
      setOpen(false);
      setSearch("");
    }
  }

  function remove(id: string) {
    return write(column.many ? ids.filter((i) => i !== id) : null);
  }

  async function write(value: unknown) {
    setIsWriting(true);
    try {
      return await onSave(value);
    } finally {
      setIsWriting(false);
    }
  }

  return {
    open,
    setOpen,
    search,
    setSearch,
    linked,
    isWriting,
    choose,
    remove,
    options: (results.data ?? []).filter((ref) => !ids.includes(ref.id)),
    isSearching: results.isFetching,
    isError: results.isError,
    retry() {
      void results.refetch();
    },
  };
}
