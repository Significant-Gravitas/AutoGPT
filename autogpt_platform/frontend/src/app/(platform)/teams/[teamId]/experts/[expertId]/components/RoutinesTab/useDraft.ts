import { useState } from "react";

/** A field over something that somebody else may save meanwhile. It follows that
 *  until it is typed in, and then keeps what was typed. */
export function useDraft(now: string) {
  const [draft, setDraft] = useState<{
    text: string;
    /** What stood there when it was begun. */
    basedOn: string;
  } | null>(null);

  /** What was typed isn't what the routine has. */
  function isNew(latest = now) {
    return draft !== null && draft.text.trim() !== latest.trim();
  }

  /** Saving it would replace something newer than what it was written on. */
  function isBehind(latest = now) {
    return isNew(latest) && latest.trim() !== draft?.basedOn.trim();
  }

  return {
    value: draft?.text ?? now,
    setValue: (text: string) =>
      setDraft((before) => ({ text, basedOn: before?.basedOn ?? now })),
    isNew,
    isBehind,
    /** Whatever it has by now, maybe just that from somebody else. */
    isTyped: draft !== null && draft.text.trim() !== draft.basedOn.trim(),
  };
}
