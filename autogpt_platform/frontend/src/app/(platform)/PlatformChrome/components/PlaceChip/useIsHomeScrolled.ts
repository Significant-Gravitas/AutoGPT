import { HOME_SCROLLER } from "@/app/(platform)/copilot/helpers/floatingControlsBand";
import { useEffect, useState } from "react";

const SCROLLED_PX = 8;

// Home scrolls in a box of its own, under a header that stays: everywhere else
// the header leaves with the page.
export function useIsHomeScrolled() {
  const [isScrolled, setIsScrolled] = useState(false);

  useEffect(() => {
    function handleScroll({ target }: Event) {
      if (
        target instanceof HTMLElement &&
        target.dataset.slot === HOME_SCROLLER
      )
        setIsScrolled(target.scrollTop > SCROLLED_PX);
    }
    // A scroll doesn't bubble, so it is caught on its way down.
    document.addEventListener("scroll", handleScroll, true);
    return () => document.removeEventListener("scroll", handleScroll, true);
  }, []);

  return isScrolled;
}
