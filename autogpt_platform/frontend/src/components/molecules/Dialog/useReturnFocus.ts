import { useLayoutEffect, useRef } from "react";
import { getOpeners, returnFocus } from "./helpers";

// A dialog gives focus back, as it closes, to what had it as it opened. Radix
// gives it only to its own trigger, which Dialog doesn't use, so it would
// otherwise land on the page.
export function useReturnFocus(isOpen: boolean, isContentMounted: boolean) {
  const openersRef = useRef<HTMLElement[]>([]);

  // Runs before the content mounts, so before anything in it takes focus. A
  // dialog opened again before its content has gone keeps its openers: focus
  // may be on a control in that content, which goes when it closes.
  useLayoutEffect(() => {
    if (isOpen && !isContentMounted) openersRef.current = getOpeners();
  }, [isOpen, isContentMounted]);

  function handleCloseAutoFocus(event: Event) {
    returnFocus(openersRef.current, event);
    openersRef.current = [];
  }

  return { handleCloseAutoFocus };
}
