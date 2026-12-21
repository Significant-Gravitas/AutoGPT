import { useSyncExternalStore } from "react";

// Pinch zoom shrinks innerHeight as well; the chat keeps the height it had
// until the page is back at its normal scale, so zooming never moves it.
const ZOOMED_IN_SCALE = 1.01;

let unzoomedHeight: number | null = null;

function subscribe(onChange: () => void) {
  const viewport = window.visualViewport;
  window.addEventListener("resize", onChange);
  viewport?.addEventListener("resize", onChange);
  return () => {
    window.removeEventListener("resize", onChange);
    viewport?.removeEventListener("resize", onChange);
  };
}

function readVisibleHeight() {
  const scale = window.visualViewport?.scale ?? 1;
  if (unzoomedHeight === null || scale < ZOOMED_IN_SCALE)
    unzoomedHeight = window.innerHeight;
  return unzoomedHeight;
}

function readNoHeightOnTheServer() {
  return null;
}

export function useCopilotViewport() {
  const visibleHeight = useSyncExternalStore(
    subscribe,
    readVisibleHeight,
    readNoHeightOnTheServer,
  );
  return { visibleHeight };
}
