import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { toast } from "@/components/molecules/Toast/use-toast";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { isSameSoul, soulOf } from "./helpers";
import type { KeptSoul } from "./useKeptSoul";

interface Args {
  expert: ExpertSoulUpdate;
  /** On a page that keeps what isn't saved while the panel is away. */
  keptSoul?: KeptSoul;
  /** Saves it, and has everything that shows it read it anew. */
  send: (soul: ExpertSoulUpdate) => Promise<unknown>;
  onClose: () => void;
}

/** The fields of an expert's Soul, one's own or a team's. */
export function useSoulForm({ expert, keptSoul, send, onClose }: Args) {
  const [soul, setSoul] = useState(() => keptSoul?.kept ?? soulOf(expert));
  const [wasKept] = useState(() => Boolean(keptSoul?.kept));
  // What stands in the fields by the time a save is done.
  const latest = useRef(soul);
  // Each opening is a panel of its own: one that was closed while it saved must
  // not close the next.
  const isCurrent = useRef(true);
  useEffect(() => {
    isCurrent.current = true;
    return () => {
      isCurrent.current = false;
    };
  }, []);

  function updateField(field: keyof ExpertSoulUpdate, value: string) {
    latest.current = { ...latest.current, [field]: value };
    setSoul(latest.current);
    if (isSameSoul(latest.current, soulOf(expert))) keptSoul?.drop();
    else keptSoul?.keep(latest.current);
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    try {
      await send(soul);
      keptSoul?.dropSaved(soul);
      toast({ title: "Soul saved", variant: "success" });
      // It stays open for what was typed since.
      if (isCurrent.current && isSameSoul(latest.current, soul)) onClose();
    } catch {
      toast({
        title: "Couldn't save Soul",
        description: isCurrent.current
          ? "Your edits are still here. Please try again."
          : `Your changes weren't saved. Open ${expert.name}'s Soul to try again.`,
        variant: "destructive",
      });
    }
  }

  function cancel() {
    keptSoul?.drop();
    onClose();
  }

  return {
    soul,
    updateField,
    save,
    cancel,
    /** It was opened with what had been typed before, which still isn't saved. */
    isKept: wasKept && keptSoul?.kept != null,
    canSave: Boolean(soul.name.trim() && soul.identity.trim()),
  };
}
