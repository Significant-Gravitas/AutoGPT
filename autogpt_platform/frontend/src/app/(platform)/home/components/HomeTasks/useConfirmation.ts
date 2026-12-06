import { useEffect, useState } from "react";

const CONFIRMATION_MS = 4_000;

export interface ConfirmationView {
  text: string;
  /** New for every confirmation, so the same words twice are said twice. */
  id: number;
}

/** The short line after an answer or a skip, gone after a few seconds. */
export function useConfirmation() {
  const [confirmation, setConfirmation] = useState<ConfirmationView | null>(
    null,
  );
  const id = confirmation?.id ?? null;

  useEffect(() => {
    if (id === null) return;
    const timer = window.setTimeout(
      () => setConfirmation(null),
      CONFIRMATION_MS,
    );
    return () => window.clearTimeout(timer);
  }, [id]);

  return {
    confirmation,
    show(text: string) {
      setConfirmation((prev) => ({ text, id: (prev?.id ?? 0) + 1 }));
    },
  };
}
