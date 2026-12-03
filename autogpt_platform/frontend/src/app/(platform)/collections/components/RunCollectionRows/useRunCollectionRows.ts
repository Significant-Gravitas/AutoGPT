import {
  useListCollectionRunRows,
  useUndoCollectionRun,
} from "@/app/api/__generated__/endpoints/collections/collections";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { undoneToast } from "./helpers";

export function useRunCollectionRows(runID: string, enabled: boolean) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [confirming, setConfirming] = useState(false);
  const writes = useListCollectionRunRows(runID, {
    query: { enabled, retry: false, select: okData },
  });
  const undo = useUndoCollectionRun();

  async function undoRun() {
    const response = await undo
      .mutateAsync({ runId: runID })
      .catch((error: unknown) => {
        toast({
          title: "Couldn't undo the run",
          description: error instanceof Error ? error.message : undefined,
          variant: "destructive",
        });
        return null;
      });
    setConfirming(false);
    const result = response ? okData(response) : undefined;
    if (!result) return;
    toast(undoneToast(result));
    await queryClient.invalidateQueries({
      predicate: (query) => {
        const key = query.queryKey[0];
        return (
          typeof key === "string" &&
          (key.startsWith("/api/pages") || key.startsWith("/api/collections"))
        );
      },
    });
  }

  return {
    writes: writes.data,
    confirming,
    setConfirming,
    undoRun,
    isUndoing: undo.isPending,
  };
}
