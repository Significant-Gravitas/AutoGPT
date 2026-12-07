import { useEffect, useRef } from "react";
import { isKey } from "@/lib/keyboard";

// Marks a docked panel's element, so a key press can be told apart as one
// made inside it.
export const DOCKED_PANEL_ATTRIBUTE = "data-docked-panel";

const TEXT_INPUT_TYPES = new Set([
  "text",
  "search",
  "email",
  "url",
  "tel",
  "password",
  "number",
]);

interface Args {
  /** The value of the panel's DOCKED_PANEL_ATTRIBUTE. */
  id: string;
  open: boolean;
  onEscape: (() => void) | undefined;
}

// A field with text keeps its Escape (it may clear or blur it); an empty one
// lets the panel close.
function holdsText(element: Element) {
  if (element instanceof HTMLTextAreaElement) return element.value.length > 0;
  if (element instanceof HTMLInputElement) {
    return TEXT_INPUT_TYPES.has(element.type) && element.value.length > 0;
  }
  if (element instanceof HTMLElement && element.isContentEditable) {
    return (element.textContent ?? "").trim().length > 0;
  }
  return false;
}

// Escape closes the panel while focus is inside it. A press something else
// already handled (a menu or popover closing, a mention list) is skipped.
export function useCloseOnEscape({ id, open, onEscape }: Args) {
  const onEscapeRef = useRef(onEscape);
  useEffect(() => {
    onEscapeRef.current = onEscape;
  });
  const enabled = open && onEscape != null;

  useEffect(() => {
    if (!enabled) return;
    function handleKeyDown(event: KeyboardEvent) {
      if (event.defaultPrevented || !isKey(event, "Escape")) return;
      const target = event.target;
      if (!(target instanceof Element)) return;
      const scope = target.closest(`[${DOCKED_PANEL_ATTRIBUTE}]`);
      if (scope?.getAttribute(DOCKED_PANEL_ATTRIBUTE) !== id) return;
      if (holdsText(target)) return;
      onEscapeRef.current?.();
    }
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [enabled, id]);
}
