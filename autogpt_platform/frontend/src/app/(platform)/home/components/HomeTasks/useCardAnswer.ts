import { useState } from "react";

/** Which button on a card is waiting on its answer, and what to say when
 *  the answer did not land. One answer at a time per card. */
export function useCardAnswer() {
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function run(key: string, answer: () => Promise<string | null> | void) {
    if (busyKey) return;
    setError(null);
    const pending = answer();
    if (!pending) return;
    setBusyKey(key);
    const message = await pending;
    setBusyKey(null);
    setError(message);
  }

  return { busyKey, error, isBusy: busyKey !== null, run };
}
