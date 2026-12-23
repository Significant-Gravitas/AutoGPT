import { useEffect, useState } from "react";
import { useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { FLOATING_CONTROLS_BAND_ID } from "../../../../helpers/floatingControlsBand";

const NOWHERE = { offPage: false, underBand: false };

// Whether most of an element is scrolled out of sight: off the page, or under
// the band behind a phone's floating controls. `isPaused` keeps the last
// answer: a drawer closes the keyboard, which can bring the element back and
// would take away the button that opened the drawer.
export function useIsOffScreen(isPaused: boolean) {
  const [element, setElement] = useState<HTMLElement | null>(null);
  const [hidden, setHidden] = useState(NOWHERE);
  // The band comes and goes with the screen's width.
  const breakpoint = useBreakpoint();

  useEffect(() => {
    if (!element || isPaused) return;
    const band = document.getElementById(FLOATING_CONTROLS_BAND_ID);
    const bandHeight = band?.offsetHeight ?? 0;
    const observers = [
      observe(element, {}, (offPage) =>
        setHidden((last) => ({
          offPage,
          underBand: bandHeight > 0 && last.underBand,
        })),
      ),
    ];
    // Measured in the box the band is the top of, which an admin's banner
    // moves down the page.
    if (band && bandHeight > 0) {
      const root = band.parentElement;
      const rootMargin = `-${bandHeight}px 0px 0px 0px`;
      observers.push(
        observe(element, { root, rootMargin }, (underBand) =>
          setHidden((last) => ({ ...last, underBand })),
        ),
      );
    }
    return () => observers.forEach((observer) => observer.disconnect());
  }, [element, isPaused, breakpoint]);

  return {
    ref: setElement,
    isOffScreen: element !== null && (hidden.offPage || hidden.underBand),
  };
}

function observe(
  element: HTMLElement,
  options: Pick<IntersectionObserverInit, "root" | "rootMargin">,
  onChange: (isHidden: boolean) => void,
) {
  const observer = new IntersectionObserver(
    (entries) => {
      const latest = entries.at(-1);
      if (latest) onChange(latest.intersectionRatio < 0.5);
    },
    { ...options, threshold: 0.5 },
  );
  observer.observe(element);
  return observer;
}
