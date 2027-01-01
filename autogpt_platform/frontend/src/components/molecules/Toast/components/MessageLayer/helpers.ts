import { create } from "zustand";

const useLayer = create<{ layer: HTMLElement | null }>(() => ({ layer: null }));

export function setMessageLayer(layer: HTMLElement | null) {
  useLayer.setState({ layer });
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
// Radix marks what is open, but not whether the rest of the page is shut out:
// that shows on the body.
const SHUTS_OUT_THE_PAGE = `${MODAL}, [role="dialog"][data-state="open"], [role="alertdialog"][data-state="open"]`;

/** What is open over the page and has `element` in it, or else the last one
 * opened. */
export function getOpenSurface(element: Element | null) {
  const isPageShutOut = document.body.style.pointerEvents === "none";
  const lastFirst = [
    ...document.querySelectorAll<HTMLElement>(
      isPageShutOut ? SHUTS_OUT_THE_PAGE : MODAL,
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
