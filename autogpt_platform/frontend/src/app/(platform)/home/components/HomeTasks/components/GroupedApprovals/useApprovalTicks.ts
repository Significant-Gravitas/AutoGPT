import { useState } from "react";
import type { HomeTaskApprovalGroup } from "../../types";

/** Every part starts ticked; unticking leaves it out of the answer. */
export function useApprovalTicks(group: HomeTaskApprovalGroup | null) {
  const [unticked, setUnticked] = useState<string[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const parts = group?.parts ?? [];

  const tickedIds = parts
    .filter((part) => !unticked.includes(part.id))
    .map((part) => part.id);
  const declinedIds = parts
    .filter((part) => unticked.includes(part.id))
    .map((part) => part.id);
  const selected =
    parts.find((part) => part.id === selectedId) ?? parts[0] ?? null;

  function setTicked(id: string, ticked: boolean) {
    setUnticked((current) =>
      ticked
        ? current.filter((value) => value !== id)
        : [...current.filter((value) => value !== id), id],
    );
  }

  function isTicked(id: string) {
    return !unticked.includes(id);
  }

  return {
    tickedIds,
    declinedIds,
    selected,
    select: setSelectedId,
    setTicked,
    isTicked,
  };
}

export type ApprovalTicks = ReturnType<typeof useApprovalTicks>;
