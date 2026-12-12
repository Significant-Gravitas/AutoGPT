import { useEffect, useRef } from "react";
import type { HomeTaskCardView } from "./types";

/** Calls back once each time a different card comes to the front. */
export function useCardShown(
  card: HomeTaskCardView | null,
  onShown: ((card: HomeTaskCardView) => void) | undefined,
) {
  const latest = useRef({ card, onShown });
  useEffect(() => {
    latest.current = { card, onShown };
  });
  const id = card?.id ?? null;
  useEffect(() => {
    const { card: shown, onShown: notify } = latest.current;
    if (id && shown) notify?.(shown);
  }, [id]);
}
