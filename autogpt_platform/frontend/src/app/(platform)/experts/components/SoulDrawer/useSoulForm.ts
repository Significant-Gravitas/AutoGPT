import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { toast } from "@/components/molecules/Toast/use-toast";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { isSameSoul, isSavedAs, soulOf } from "./helpers";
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
  const keptSoul = useKeptSoul(expert.id);
  const saved = soulOf(expert);
  // Until something is typed, the fields follow what is saved.
  const [typed, setTyped] = useState(keptSoul.kept?.text ?? null);
  const [wasKept, setWasKept] = useState(keptSoul.kept !== null);
  const soul = typed ?? saved;
  // What stands in the fields by the time a save is done.
  const latest = useRef(typed);
  const isSaving = useRef(false);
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

  function show(text: ExpertSoulUpdate | null) {
    latest.current = text;
    setTyped(text);
    if (text) keptSoul.keep(text, saved);
    else keptSoul.drop();
  }

  function updateField(field: keyof ExpertSoulUpdate, value: string) {
    const text = { ...(latest.current ?? saved), [field]: value };
    // During a save, what was there before is a change again.
    show(isSameSoul(text, saved) && !isSaving.current ? null : text);
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    isSaving.current = true;
    keptSoul.startSave(soul);
    try {
      await send(soul);
      await readAgain();
      keptSoul.endSave(soul);
      toast({ title: "Soul saved", variant: "success" });
      // It stays open for what was typed since.
      const isDone = !latest.current || isSameSoul(latest.current, soul);
      if (isCurrent.current && isDone) onClose();
    } catch {
      toast({
        title: "Couldn't save Soul",
        description: isCurrent.current
          ? "Your edits are still here. Please try again."
          : `Your changes weren't saved. Open ${expert.name}'s Soul to try again.`,
        variant: "destructive",
      });
    } finally {
      isSaving.current = false;
    }
  }

  const hasChanged =
    keptSoul.kept !== null &&
    !keptSoul.kept.basedOn.some((known) => isSavedAs(known, saved));

  function cancel() {
    show(null);
    setWasKept(false);
    // It shows the new one then.
    if (!hasChanged) onClose();
  }

  return {
    soul,
    updateField,
    save,
    cancel,
    /** It was opened with what had been typed before, which still isn't saved. */
    isKept: wasKept && keptSoul.kept !== null,
    /** Somebody else saved it since this was begun: whose Soul it is. */
    changedName: hasChanged ? expert.name : null,
    canSave: Boolean(soul.name.trim() && soul.identity.trim()),
  };
}
