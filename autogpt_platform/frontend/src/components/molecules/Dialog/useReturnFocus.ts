import { useState } from "react";
import { getOpeners, returnFocus } from "./helpers";

// A dialog gives focus back, as it closes, to what had it as it opened. Radix
// gives it only to its own trigger, which Dialog doesn't use, so it would
// otherwise land on the page.
export function useReturnFocus(isOpen: boolean, isContentMounted: boolean) {
  const [openers, setOpeners] = useState<HTMLElement[]>([]);
  const [wasOpening, setWasOpening] = useState(false);

  // Read while rendering: the content mounts in the same commit, so an effect
  // would run after an autoFocus field in it has taken focus. A dialog opened
  // again before its content has gone keeps its openers: focus may be on a
  // control in that content, which goes when it closes.
  const isOpening = isOpen && !isContentMounted;
  if (isOpening !== wasOpening) {
    setWasOpening(isOpening);
    if (isOpening) setOpeners(getOpeners());
  }

  function handleCloseAutoFocus(event: Event) {
    returnFocus(openers, event);
  }

  return { handleCloseAutoFocus };
}
