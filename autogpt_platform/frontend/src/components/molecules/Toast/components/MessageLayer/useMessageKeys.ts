import { useEffect } from "react";

import { isKey } from "@/lib/keyboard";

import { getMessages, getOpenModal, getTabStops } from "./helpers";

/**
 * While something is open, Tab goes round in it. Messages come at the end of
 * that round: after the last stop, before the first. Escape leads back from a
 * message instead of closing what is under it.
 *
 * On the window, ahead of the focus trap and of the dialog's own Escape.
 */
export function useMessageKeys() {
  useEffect(() => {
    window.addEventListener("keydown", handleKeyDown, true);
    return () => window.removeEventListener("keydown", handleKeyDown, true);
  }, []);
}

function handleKeyDown(event: KeyboardEvent) {
  const messages = getMessages();
  const modal = getOpenModal();
  const focused = document.activeElement;
  if (!messages || !modal || !(focused instanceof HTMLElement)) return;
  const isInMessages = messages.contains(focused);

  if (isKey(event, "Escape") && isInMessages) {
    take(event);
    // Sonner gives the focus back to where it came from.
    focused.blur();
    return;
  }

  const isTab =
    isKey(event, "Tab") && !event.altKey && !event.ctrlKey && !event.metaKey;
  if (!isTab || !(isInMessages || modal.contains(focused))) return;
  const [here, there] = isInMessages ? [messages, modal] : [modal, messages];
  const edge = getTabStops(here).at(event.shiftKey ? 0 : -1);
  if (edge && edge !== focused) return;
  const next = getTabStops(there).at(event.shiftKey ? -1 : 0);
  if (!next) return;
  take(event);
  next.focus();
  // Leaving the messages, Sonner first gives the focus back by itself.
  if (document.activeElement !== next) next.focus();
}

function take(event: KeyboardEvent) {
  event.preventDefault();
  event.stopPropagation();
}
