import { HOME_SCROLLER } from "@/app/(platform)/copilot/helpers/floatingControlsBand";
import { usePathname } from "next/navigation";
import { useSyncExternalStore } from "react";
import { isCopilotPathname } from "../../helpers";

const SCROLLED_PX = 8;

// Home scrolls in a box of its own, under a header that stays: everywhere else
// the header leaves with the page.
export function useIsHomeScrolled(isWatched: boolean) {
  const isHome = isCopilotPathname(usePathname()) && isWatched;
  return useSyncExternalStore(
    isHome ? subscribe : ignore,
    isHome ? isHomeScrolled : never,
    never,
  );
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

function ignore() {
  return () => {};
}

function never() {
  return false;
}
