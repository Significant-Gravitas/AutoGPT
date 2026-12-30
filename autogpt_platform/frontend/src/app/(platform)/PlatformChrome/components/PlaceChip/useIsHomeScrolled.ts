import { HOME_SCROLLER } from "@/app/(platform)/copilot/helpers/floatingControlsBand";
import { useSyncExternalStore } from "react";

const SCROLLED_PX = 8;

// Home scrolls in a box of its own, under a header that stays: everywhere else
// the header leaves with the page.
export function useIsHomeScrolled() {
  return useSyncExternalStore(subscribe, isHomeScrolled, () => false);
}

function subscribe(onChange: () => void) {
  // A scroll doesn't bubble, so it is caught on its way down.
  document.addEventListener("scroll", onChange, true);
  return () => document.removeEventListener("scroll", onChange, true);
}

function isHomeScrolled() {
  const scroller = document.querySelector(`[data-slot="${HOME_SCROLLER}"]`);
  return (scroller?.scrollTop ?? 0) > SCROLLED_PX;
}
