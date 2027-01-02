import { type FocusEvent, useEffect, useRef } from "react";

import { giveFocusBack, useMessageLayer } from "./helpers";

const CLOCK_RUNS = '[data-sonner-toast][data-expanded="false"]';

/**
 * While somebody is in a message with the keyboard, messages that go by
 * themselves wait. A mouse press moves the focus there too, but they wait for a
 * mouse only while it is over them. When a message goes with the focus in it,
 * the focus goes back to where it came from. Chromium and Sonner do that by
 * themselves; other browsers say nothing when a focused element is removed.
 */
export function useFocusInMessages() {
  const layer = useMessageLayer();
  const isInside = useRef(false);
  const cameFrom = useRef<HTMLElement | null>(null);
  // Not `:focus-visible`: in Safari a focus that a script moves, as on Tab
  // here, doesn't match it.
  const isByPointer = useRef(false);

  useEffect(() => {
    function notePointer() {
      isByPointer.current = true;
    }
    function noteKey() {
      isByPointer.current = false;
    }
    window.addEventListener("pointerdown", notePointer, true);
    window.addEventListener("keydown", noteKey, true);
    return () => {
      window.removeEventListener("pointerdown", notePointer, true);
      window.removeEventListener("keydown", noteKey, true);
    };
  }, []);

  useEffect(() => {
    if (!layer) return;
    const observer = new MutationObserver(() => {
      if (!isInside.current) return;
      if (document.activeElement !== document.body) {
        // Sonner starts the clock again when the mouse leaves, and when only
        // one message is left. The focus is still there.
        if (!isByPointer.current && layer.querySelector(CLOCK_RUNS)) {
          tell(layer, "mousemove");
        }
        return;
      }
      isInside.current = false;
      tell(layer, "mouseout");
      giveFocusBack(cameFrom.current);
    });
    observer.observe(layer, {
      childList: true,
      subtree: true,
      attributeFilter: ["data-expanded"],
    });
    return () => observer.disconnect();
  }, [layer]);

  const handlers = {
    onFocus({ currentTarget, relatedTarget }: FocusEvent<HTMLElement>) {
      if (!currentTarget.contains(relatedTarget)) {
        cameFrom.current =
          relatedTarget instanceof HTMLElement ? relatedTarget : null;
      }
      isInside.current = true;
      if (!isByPointer.current) tell(currentTarget, "mousemove");
    },
    onBlur({ currentTarget, relatedTarget }: FocusEvent<HTMLElement>) {
      if (currentTarget.contains(relatedTarget)) return;
      isInside.current = false;
      tell(currentTarget, "mouseout");
      // Sonner gives the focus back to where it came from, also when it is on
      // its way to something else, such as a field that was pressed.
      if (relatedTarget instanceof HTMLElement) {
        relatedTarget.focus({ preventScroll: true });
      }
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
