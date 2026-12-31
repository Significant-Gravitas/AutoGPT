import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { toast } from "@/components/molecules/Toast/use-toast";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { hasClash, isWaiting, soulOf, withTyped } from "./helpers";
import { useKeptSoul } from "./useKeptSoul";

interface Args {
  expert: ExpertSoulUpdate & { id: string };
  send: (soul: ExpertSoulUpdate) => Promise<unknown>;
  /** Has everything that shows the expert read it anew. */
  readAgain: () => Promise<unknown>;
  onClose: () => void;
}

/** The fields of an expert's Soul, one's own or a team's. */
export function useSoulForm({ expert, send, readAgain, onClose }: Args) {
  const { kept, read, type, drop, ...saving } = useKeptSoul(expert);
  const saved = soulOf(expert);
  const soul = withTyped(saved, kept);
  const isTextWaiting = isWaiting(kept, saved);
  const [wasWaiting] = useState(isTextWaiting);
  // Each opening is a panel of its own: one that was closed while it saved must
  // not close the next.
  const isCurrent = useRef(true);
  const readAtOpening = useRef(readAgain);
  useEffect(() => {
    isCurrent.current = true;
    // Another manager may have saved it since the page read it.
    void readAtOpening.current();
    return () => {
      isCurrent.current = false;
    };
  }, []);

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    saving.startSave(soul);
    try {
      await send(soul);
      await readAgain();
      saving.endSave(soul);
      toast({ title: "Soul saved", variant: "success" });
      // It stays open for what was typed since.
      if (isCurrent.current && !read()) onClose();
    } catch {
      saving.failSave();
      toast({
        title: "Couldn't save Soul",
        description: describeFailure(),
        variant: "destructive",
      });
    }
  }

  function describeFailure() {
    if (isCurrent.current)
      return "Your edits are still here. Please try again.";
    const again = read() ? ` Open ${expert.name}'s Soul to try again.` : "";
    return `Your changes weren't saved.${again}`;
  }

  function cancel() {
    drop();
    onClose();
  }

  return {
    soul,
    updateField: type,
    save,
    cancel,
    /** It was opened with what had been typed before, which still isn't saved. */
    isKept: wasWaiting && isTextWaiting,
    /** Whose Soul somebody else has saved, in a field that was changed here. */
    changedName: hasClash(kept, saved) ? expert.name : null,
    canSave: Boolean(soul.name.trim() && soul.identity.trim()),
  };
}
