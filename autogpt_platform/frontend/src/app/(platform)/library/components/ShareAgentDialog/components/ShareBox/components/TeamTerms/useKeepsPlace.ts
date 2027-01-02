import { useEffect, useRef } from "react";

/**
 * For a button that can't be pressed while what it asked for is under way, and so
 * can't keep the keyboard either: the keyboard is back on it once that is done,
 * unless the person has gone on to something else.
 */
export function useKeepsPlace(isBusy: boolean) {
  const place = useRef<HTMLSpanElement>(null);
  const wasBusy = useRef(isBusy);

  function focus() {
    place.current?.querySelector("button")?.focus();
  }

  useEffect(() => {
    if (wasBusy.current && !isBusy && isNowhere(document.activeElement)) {
      focus();
    }
    wasBusy.current = isBusy;
  }, [isBusy]);

  return { place, focus };
}

/** On the page, or on the dialog as a whole, where a lost focus ends up. */
function isNowhere(element: Element | null) {
  return (
    element === null ||
    element === document.body ||
    element.matches('[role="dialog"]')
  );
}
