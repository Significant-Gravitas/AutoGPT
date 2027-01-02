import { create } from "zustand";

interface Layer {
  layer: HTMLElement | null;
  /** How many things are open that render `ReachMessages`. */
  surfaces: number;
}

const useLayer = create<Layer>(() => ({ layer: null, surfaces: 0 }));

export function setMessageLayer(layer: HTMLElement | null) {
  useLayer.setState({ layer });
}

/** Something opened. Answers what to call once it has closed. */
export function noteSurface() {
  useLayer.setState(({ surfaces }) => ({ surfaces: surfaces + 1 }));
  return () =>
    useLayer.setState(({ surfaces }) => ({ surfaces: surfaces - 1 }));
}

export function useMessageLayer() {
  return useLayer((state) => state.layer);
}

/** What holds the messages, wherever on the page they show; null while there
 * are none. */
export function getMessages() {
  const { layer } = useLayer.getState();
  return layer?.querySelector("[data-sonner-toast]") ? layer : null;
}

const MODAL = '[aria-modal="true"]';
// Radix marks what is open, but not whether it keeps the focus. A popover that
// doesn't counts only beside something that does.
const OPEN = `${MODAL}, [role="dialog"][data-state="open"], [role="alertdialog"][data-state="open"]`;

/** What is open over the page and has `element` in it, or else the last one
 * opened. */
export function getOpenSurface(element: Element | null) {
  const lastFirst = [
    ...document.querySelectorAll<HTMLElement>(
      useLayer.getState().surfaces > 0 ? OPEN : MODAL,
    ),
  ].reverse();
  return (
    lastFirst.find((surface) => surface.contains(element)) ??
    lastFirst[0] ??
    null
  );
}

// A message on its way out, or behind the last three.
const GONE = '[data-removed="true"], [data-visible="false"]';

/** Like Radix's own: what is only transparent counts, such as a message that
 * is still fading in. */
export function getTabStops(container: HTMLElement) {
  return [...container.querySelectorAll<HTMLElement>("*")].filter(
    (element) =>
      element.tabIndex >= 0 &&
      !element.matches(':disabled, input[type="hidden"]') &&
      !element.closest(GONE) &&
      (element.checkVisibility?.({ checkVisibilityCSS: true }) ?? true),
  );
}

/** Back to where it came from, or else, when that is gone or switched off by
 * now, to the first stop of what is open. */
export function giveFocusBack(cameFrom: HTMLElement | null) {
  if (cameFrom?.isConnected) cameFrom.focus({ preventScroll: true });
  if (document.activeElement !== document.body) return;
  const surface = getOpenSurface(cameFrom);
  if (surface) {
    (getTabStops(surface)[0] ?? surface).focus({ preventScroll: true });
  }
}
