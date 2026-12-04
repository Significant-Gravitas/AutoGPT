import { useEffect } from "react";

/** `always` after the person's own step (an answer, a pick); `if-lost`
 *  when the card changed under them, so focus they hold elsewhere stays
 *  put and only focus that fell to the page moves. */
export type AutoFocus = "always" | "if-lost" | null;

/** Moves focus to the element with this id when a card arrives after an
 *  answer, so keyboard and screen reader users land on the next card
 *  instead of on nothing. */
export function useFocusOnMount(id: string, mode: AutoFocus) {
  useEffect(() => {
    if (!mode) return;
    const held = document.activeElement;
    if (mode === "if-lost" && held && held !== document.body) return;
    document.getElementById(id)?.focus({ preventScroll: true });
  }, [id, mode]);
}
