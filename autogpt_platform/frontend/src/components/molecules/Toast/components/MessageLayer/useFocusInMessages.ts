import { type FocusEvent, useEffect, useRef } from "react";

import { getOpenSurface, getTabStops, useMessageLayer } from "./helpers";

/**
 * While the focus is in a message, messages that go by themselves wait, and
 * when the message goes with the focus in it, the focus goes back to where it
 * came from. Chromium and Sonner do that by themselves; other browsers say
 * nothing when a focused element is removed.
 */
export function useFocusInMessages() {
  const layer = useMessageLayer();
  const isInside = useRef(false);
  const cameFrom = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!layer) return;
    const observer = new MutationObserver(() => {
      const isLost =
        isInside.current && document.activeElement === document.body;
      if (!isLost) return;
      isInside.current = false;
      tell(layer, "mouseout");
      const surface = getOpenSurface(cameFrom.current);
      const target = cameFrom.current?.isConnected
        ? cameFrom.current
        : surface && getTabStops(surface)[0];
      target?.focus();
    });
    observer.observe(layer, { childList: true, subtree: true });
    return () => observer.disconnect();
  }, [layer]);

  const handlers = {
    onFocus({ currentTarget, relatedTarget }: FocusEvent<HTMLElement>) {
      if (!currentTarget.contains(relatedTarget)) {
        cameFrom.current =
          relatedTarget instanceof HTMLElement ? relatedTarget : null;
      }
      isInside.current = true;
      tell(currentTarget, "mousemove");
    },
    onBlur({ currentTarget, relatedTarget }: FocusEvent<HTMLElement>) {
      if (currentTarget.contains(relatedTarget)) return;
      isInside.current = false;
      tell(currentTarget, "mouseout");
    },
    /** A mouse that only passes by doesn't start the clock again. */
    onMouseLeave() {
      if (layer && isInside.current) tell(layer, "mousemove");
    },
  };
  return { cameFrom, handlers };
}

/** Sonner (2.0.8) stops its clock for a mouse over a message alone, so it is
 * told of one. Any of its lists stands for all. Whether that still works after
 * an update, messages-over-dialogs.browser.spec.ts says. */
function tell(layer: HTMLElement, type: "mousemove" | "mouseout") {
  layer
    .querySelector("[data-sonner-toaster]")
    ?.dispatchEvent(
      new MouseEvent(type, { bubbles: true, relatedTarget: document.body }),
    );
}
