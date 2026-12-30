import { useRef, useState } from "react";

/** Which cards have an answer on its way, from which button, and what to
 *  say on a card whose last answer did not land. Kept for the page, not
 *  the card, so stepping to another card and back never sends the same
 *  answer twice. One answer at a time per card. */
export function useCardAnswers() {
  const [busy, setBusy] = useState<Record<string, string>>({});
  const [errors, setErrors] = useState<Record<string, string>>({});
  const sending = useRef(new Set<string>());

  async function run(
    cardId: string,
    key: string,
    answer: () => Promise<string | null> | null,
  ) {
    if (sending.current.has(cardId)) return;
    setErrors((prev) => without(prev, cardId));
    const pending = answer();
    if (!pending) return;
    sending.current.add(cardId);
    setBusy((prev) => ({ ...prev, [cardId]: key }));
    const message = await pending;
    sending.current.delete(cardId);
    setBusy((prev) => without(prev, cardId));
    if (message) setErrors((prev) => ({ ...prev, [cardId]: message }));
  }

  return {
    busyKeyOf: (cardId: string) => busy[cardId] ?? null,
    errorOf: (cardId: string) => errors[cardId] ?? null,
    run,
  };
}

export function without<T>(record: Record<string, T>, key: string) {
  if (!(key in record)) return record;
  const next = { ...record };
  delete next[key];
  return next;
}
