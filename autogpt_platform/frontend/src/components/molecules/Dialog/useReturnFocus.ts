import { useLayoutEffect, useRef } from "react";
import { getOpeners, returnFocus } from "./helpers";

// A dialog gives focus back, as it closes, to what had it as it opened. Radix
// gives it only to its own trigger, which Dialog doesn't use, so it would
// otherwise land on the page.
export function useReturnFocus(isOpen: boolean) {
  const openersRef = useRef<HTMLElement[]>([]);

  // Runs before the content mounts, so before anything in it takes focus
  useLayoutEffect(() => {
    if (isOpen) openersRef.current = getOpeners();
  }, [isOpen]);

  function handleCloseAutoFocus(event: Event) {
    returnFocus(openersRef.current, event);
  }

  return { handleCloseAutoFocus };
}
