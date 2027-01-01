import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { toast } from "@/components/molecules/Toast/use-toast";
import {
  getSoul,
  hasSoulClash,
  isSoulWaiting,
  type SoulField,
  soulOf,
  soulToShow,
  tellSoul,
} from "@/services/experts/kept-souls";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { useKeptSoul, useReadSouls } from "./useKeptSoul";

type Expert = ExpertSoulUpdate & { id: string };

interface Args {
  /** As the page has it. */
  expert: Expert;
  /** As it was read for this panel: it may have been saved elsewhere since the
   *  page read it. */
  read: { expert: Expert | undefined; at: number };
  /** Answers with the Soul as the server has it then. */
  send: (soul: ExpertSoulUpdate) => Promise<ExpertSoulUpdate>;
  /** Has everything that shows the expert read it anew, after a save. */
  readAgain: () => Promise<unknown>;
  onClose: () => void;
}

/** The fields of an expert's Soul, one's own or a team's. */
export function useSoulForm({ expert, read, send, readAgain, onClose }: Args) {
  const { key, state } = useKeptSoul(expert.id);
  const soul = soulToShow(state) ?? soulOf(expert);
  const isTextWaiting = isSoulWaiting(state);
  const [wasWaiting] = useState(isTextWaiting);
  // Each opening is a panel of its own: one that was closed while it saved must
  // not close the next.
  const isCurrent = useRef(true);
  useEffect(() => {
    isCurrent.current = true;
    tellSoul(key, { type: "opened" });
    return () => {
      isCurrent.current = false;
      tellSoul(key, { type: "closed" });
    };
  }, [key]);
  // Older than any answer, for when there is none yet.
  useReadSouls([expert], 0);
  useReadSouls(read.expert ? [read.expert] : [], read.at);

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    tellSoul(key, { type: "sent", soul });
    try {
      const answer = await send(soul);
      tellSoul(key, {
        type: "saved",
        sent: soul,
        soul: answer,
        at: Date.now(),
      });
    } catch {
      tellSoul(key, { type: "refused", soul });
      toast({
        title: "Couldn't save Soul",
        description: describeFailure(),
        variant: "destructive",
      });
      return;
    }
    // It is saved, also when it can't be read again.
    await readAgain().catch(() => undefined);
    toast({ title: "Soul saved", variant: "success" });
    // It stays open for what was typed since.
    if (isCurrent.current && !isSoulWaiting(getSoul(key))) onClose();
  }

  function describeFailure() {
    if (isCurrent.current)
      return "Your edits are still here. Please try again.";
    const again = isSoulWaiting(getSoul(key))
      ? ` Open ${expert.name}'s Soul to try again.`
      : "";
    return `Your changes weren't saved.${again}`;
  }

  function cancel() {
    tellSoul(key, { type: "cancelled" });
    onClose();
  }

  return {
    soul,
    updateField: (field: SoulField, text: string) =>
      tellSoul(key, { type: "typed", field, text }),
    save,
    cancel,
    /** It was opened with what had been typed before, which still isn't saved. */
    isKept: wasWaiting && isTextWaiting,
    /** Whose Soul somebody else has saved, in a field that was changed here. */
    changedName: hasSoulClash(state) ? expert.name : null,
    canSave: Boolean(soul.name.trim() && soul.identity.trim()),
  };
}
