import { useEffect, useRef } from "react";

import { CHARGES_ID } from "../../helpers";

// The focus stays on the card when another list takes this one's place, and
// takes the button that asked for it along.
export function useFocusKept() {
  const isKeptRef = useRef(false);
  useEffect(function focusTheListShownNow() {
    if (!isKeptRef.current) return;
    isKeptRef.current = false;
    document.getElementById(CHARGES_ID)?.focus({ preventScroll: true });
  });
  return function keepFocus() {
    isKeptRef.current = true;
  };
}
