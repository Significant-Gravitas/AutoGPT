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
    if (await onSave(next)) {
      setOpen(false);
      setSearch("");
    }
  }

  function remove(id: string) {
    return onSave(column.many ? ids.filter((i) => i !== id) : null);
  }

  return {
    open,
    setOpen,
    search,
    setSearch,
    linked,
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
