import { create } from "zustand";

const useLayer = create<{ layer: HTMLElement | null }>(() => ({ layer: null }));

export function setMessageLayer(layer: HTMLElement | null) {
  useLayer.setState({ layer });
}

export function useMessageLayer() {
  return useLayer((state) => state.layer);
}

/** The messages on the page; null while there are none. */
export function getMessages() {
  return (
    useLayer
      .getState()
      .layer?.querySelector<HTMLElement>("[data-sonner-toaster]") ?? null
  );
}

/** What is open and keeps the rest of the page from being pressed, the last
 * one opened first. */
export function getOpenModal() {
  if (document.body.style.pointerEvents !== "none") return null;
  const open = document.querySelectorAll<HTMLElement>(
    '[role="dialog"][data-state="open"]',
  );
  return open[open.length - 1] ?? null;
}

const FOCUSABLE = "a[href], button, input, select, textarea, [tabindex]";

export function getTabStops(container: HTMLElement) {
  return [...container.querySelectorAll<HTMLElement>(FOCUSABLE)].filter(
    (element) =>
      element.tabIndex >= 0 &&
      !element.matches(":disabled") &&
      (element.checkVisibility?.({
        checkOpacity: true,
        checkVisibilityCSS: true,
      }) ??
        true),
  );
}
