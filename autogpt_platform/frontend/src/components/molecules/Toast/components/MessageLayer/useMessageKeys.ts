import { type RefObject, useEffect } from "react";

import { isKey } from "@/lib/keyboard";

import {
  getMessages,
  getOpenSurface,
  getTabStops,
  giveFocusBack,
} from "./helpers";

/**
 * While something is open, Tab goes round in it. Messages come at the end of
 * that round: after the last stop, before the first. Escape leads back from a
 * message instead of closing what is under it.
 *
 * On the window, ahead of the focus trap and of the dialog's own Escape.
 */
export function useMessageKeys(cameFrom: RefObject<HTMLElement | null>) {
  useEffect(() => {
    function handle(event: KeyboardEvent) {
      handleKeyDown(event, cameFrom.current);
    }
    window.addEventListener("keydown", handle, true);
    return () => window.removeEventListener("keydown", handle, true);
  }, [cameFrom]);
}

function handleKeyDown(event: KeyboardEvent, cameFrom: HTMLElement | null) {
  const messages = getMessages();
  const focused = document.activeElement;
  if (!messages || !(focused instanceof HTMLElement)) return;
  const isInMessages = messages.contains(focused);
  const surface = getOpenSurface(isInMessages ? cameFrom : focused);
  if (!surface) return;

  if (isKey(event, "Escape") && isInMessages) {
    take(event);
    // Sonner gives the focus back to where it came from, if that can take it.
    focused.blur();
    if (document.activeElement === document.body) giveFocusBack(cameFrom);
    return;
  }

  const isTab =
    isKey(event, "Tab") && !event.altKey && !event.ctrlKey && !event.metaKey;
  if (!isTab || !(isInMessages || surface.contains(focused))) return;
  const [here, there] = isInMessages
    ? [messages, surface]
    : [surface, messages];
  const stops = getTabStops(here);
  const edge = stops.at(event.shiftKey ? 0 : -1);
  const isAtEdge = !edge || edge === focused;
  // From one message to another too: each place on the page has a list of its
  // own, and Sonner takes the focus back when it leaves one.
  if (!isAtEdge && !isInMessages) return;
  const next = isAtEdge
    ? (getTabStops(there).at(event.shiftKey ? -1 : 0) ??
      // A hint with nothing to press holds the focus itself.
      (isInMessages ? surface : null))
    : stops[stops.indexOf(focused) + (event.shiftKey ? -1 : 1)];
  if (!next) return;
  take(event);
  next.focus();
  // Leaving a list, Sonner first gives the focus back by itself.
  if (document.activeElement !== next) next.focus();
}

function take(event: KeyboardEvent) {
  event.preventDefault();
  event.stopPropagation();
}
