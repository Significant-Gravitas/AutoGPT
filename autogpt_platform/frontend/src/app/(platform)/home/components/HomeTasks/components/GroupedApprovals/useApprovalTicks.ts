import { useState } from "react";
import type { HomeTaskApprovalGroup } from "../../types";

interface Args {
  /** The parts the person unticked, held by the page for this card, so
   *  the card in front and its copy in an Expert's sheet agree, and
   *  nothing resets when the card leaves the front and comes back. */
  unticked: string[];
  onChange: (unticked: string[]) => void;
  /** An answer is on its way: the ticks wait for it. */
  disabled?: boolean;
}

/** Every part starts ticked; unticking leaves it out of the answer. */
export function useApprovalTicks(
  group: HomeTaskApprovalGroup | null,
  { unticked, onChange, disabled = false }: Args,
) {
  // Which part's row is open: undefined until the person opens or closes
  // one, when the first part that has something to show is open.
  const [openId, setOpenId] = useState<string | null | undefined>(undefined);
  const parts = group?.parts ?? [];

  const tickedIds = parts
    .filter((part) => !unticked.includes(part.id))
    .map((part) => part.id);
  const declinedIds = parts
    .filter((part) => unticked.includes(part.id))
    .map((part) => part.id);
  // Only a part with something more to show opens, one at a time.
  const opens = parts.filter((part) => part.preview);
  const openPartId =
    openId === undefined
      ? (opens[0]?.id ?? null)
      : (opens.find((part) => part.id === openId)?.id ?? null);

  function toggleOpen(id: string) {
    setOpenId(openPartId === id ? null : id);
  }

  function setTicked(id: string, ticked: boolean) {
    const rest = unticked.filter((value) => value !== id);
    onChange(ticked ? rest : [...rest, id]);
  }

  function isTicked(id: string) {
    return !unticked.includes(id);
  }

  return {
    tickedIds,
    declinedIds,
    openId: openPartId,
    toggleOpen,
    setTicked,
    isTicked,
    disabled,
  };
}

export type ApprovalTicks = ReturnType<typeof useApprovalTicks>;
