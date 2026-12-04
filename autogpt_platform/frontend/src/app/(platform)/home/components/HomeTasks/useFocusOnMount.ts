import { useEffect } from "react";

/** Moves focus to the element with this id when a card arrives after an
 *  answer, so keyboard and screen reader users land on the next card
 *  instead of on nothing. */
export function useFocusOnMount(id: string, enabled: boolean) {
  useEffect(() => {
    if (enabled) document.getElementById(id)?.focus({ preventScroll: true });
  }, [id, enabled]);
}
