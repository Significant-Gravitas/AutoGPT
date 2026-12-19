import { useKeepTableAsCollection } from "@/app/api/__generated__/endpoints/collections/collections";
import { useKeepPageResultTable } from "@/app/api/__generated__/endpoints/pages/pages";
import type { ImportResult } from "@/app/api/__generated__/models/importResult";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

export type KeepSource =
  | {
      kind: "shown";
      title?: string | null;
      columns: string[];
      rows: string[][];
    }
  | {
      kind: "page";
      title?: string | null;
      // Its workflow's name, for a table with no title of its own.
      fallbackTitle?: string | null;
      pageID: string;
      index: number;
      block: number;
      runID: string;
    };

export function useKeepTable(source: KeepSource) {
  const [isOpen, setIsOpen] = useState(false);
  const [name, setName] = useState(defaultName(source));
  const keepShown = useKeepTableAsCollection();
  const keepPage = useKeepPageResultTable();
  const queryClient = useQueryClient();
  const { toast } = useToast();

  async function keep() {
    try {
      const response =
        source.kind === "shown"
          ? await keepShown.mutateAsync({
              data: {
                name: name.trim(),
                columns: source.columns,
                rows: source.rows,
              },
            })
          : await keepPage.mutateAsync({
              pageId: source.pageID,
              index: source.index,
              data: {
                name: name.trim(),
                block: source.block,
                run_id: source.runID,
              },
            });
      const result = okData(response);
      if (!result) return;
      toast(keptToast(result));
      setIsOpen(false);
      await queryClient.invalidateQueries({
        predicate: (query) =>
          String(query.queryKey[0]).startsWith("/api/collections"),
      });
    } catch (error) {
      toast({
        title: "Couldn't keep that table",
        description: error instanceof Error ? error.message : undefined,
        variant: "destructive",
      });
    }
  }

  return {
    isOpen,
    setIsOpen,
    name,
    setName,
    keep,
    isKeeping: keepShown.isPending || keepPage.isPending,
  };
}

// A page's table title carries how many rows it shows: "Invoices · 20 of 25 rows",
// or "20 of 25 rows" alone for a table with no title.
function defaultName(source: KeepSource) {
  const plain = (source.title ?? "")
    .replace(/(?:^|\s*·\s*)\d+ of \d+ rows$/, "")
    .trim();
  const fallback = source.kind === "page" ? source.fallbackTitle : null;
  return (plain || fallback || "Kept table").slice(0, 80);
}

function keptToast(result: ImportResult) {
  const added = result.added ?? 0;
  const skipped = result.skipped ?? 0;
  const summary =
    `${added.toLocaleString("en-US")} ${added === 1 ? "row" : "rows"}` +
    (skipped ? `, ${skipped} skipped` : "") +
    ". Find it under Pages, in Collections.";
  if (result.stopped) {
    return {
      title: `Keeping ${result.collection.name} stopped part way`,
      description: `${result.stopped}. ${summary}`,
      variant: "destructive" as const,
    };
  }
  return { title: `Kept as ${result.collection.name}`, description: summary };
}
