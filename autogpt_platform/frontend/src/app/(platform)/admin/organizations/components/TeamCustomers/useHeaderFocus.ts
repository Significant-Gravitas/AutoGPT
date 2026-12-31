"use client";

import { useEffect, useRef } from "react";

/** Takes the focus when a panel closes and what opened it is gone. */
export const PAGE_HEADER_ID = "team-customers-header";

// The sheet and the dialog give the focus back a moment after they are gone.
const THEIR_TURN_MS = 100;

/** The row that opened a panel goes with a setup that is canceled or given.
 * The focus then goes to the page's header, not to the page's body. */
export function useHeaderFocus(isPanelOpen: boolean) {
  const wasOpen = useRef(false);

  useEffect(() => {
    if (isPanelOpen) {
      wasOpen.current = true;
      return;
    }
    if (!wasOpen.current) return;
    wasOpen.current = false;
    const timer = window.setTimeout(focusHeaderIfLost, THEIR_TURN_MS);
    return () => window.clearTimeout(timer);
  }, [isPanelOpen]);
}

function focusHeaderIfLost() {
  if (document.activeElement !== document.body) return;
  document.getElementById(PAGE_HEADER_ID)?.focus({ preventScroll: true });
}
