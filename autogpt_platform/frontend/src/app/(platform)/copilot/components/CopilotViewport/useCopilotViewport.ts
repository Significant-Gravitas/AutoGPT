import { useSyncExternalStore } from "react";

// Pinch zoom shrinks innerHeight as well; the chat keeps the height it had
// until the page is back at its normal scale, so zooming never moves it. A
// page that is not on screen can report 0, which is skipped the same way.
// The kept height lasts only while a chat is mounted: a later visit, perhaps
// after the phone has turned, starts again from the 100svh fallback.
const ZOOMED_IN_SCALE = 1.01;

let lastVisibleHeight: number | null = null;
let mountedChats = 0;

function subscribe(onChange: () => void) {
  const viewport = window.visualViewport;
  mountedChats += 1;
  window.addEventListener("resize", onChange);
  viewport?.addEventListener("resize", onChange);
  return () => {
    window.removeEventListener("resize", onChange);
    viewport?.removeEventListener("resize", onChange);
    mountedChats -= 1;
    if (mountedChats === 0) lastVisibleHeight = null;
  };
}

function readVisibleHeight() {
  const height = window.innerHeight;
  const isZoomedIn = (window.visualViewport?.scale ?? 1) >= ZOOMED_IN_SCALE;
  if (height > 0 && !isZoomedIn) lastVisibleHeight = height;
  return lastVisibleHeight;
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
