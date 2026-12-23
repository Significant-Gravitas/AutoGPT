import { useEffect, useState } from "react";

// The band at the top of the page that a phone's floating controls sit on
// (`CopilotPage`). What scrolls under it is out of sight too.
const COVERED_TOP = "-64px 0px 0px 0px";

// Whether most of an element is scrolled out of sight. `isPaused` keeps the
// last answer: a drawer closes the keyboard, which can bring the element back
// and would take away the button that opened the drawer.
export function useIsOffScreen(isPaused: boolean) {
  const [element, setElement] = useState<HTMLElement | null>(null);
  const [isOffScreen, setIsOffScreen] = useState(false);

  useEffect(() => {
    if (!element || isPaused) return;
    const observer = new IntersectionObserver(
      (entries) => {
        const latest = entries.at(-1);
        if (latest) setIsOffScreen(latest.intersectionRatio < 0.5);
      },
      { threshold: 0.5, rootMargin: COVERED_TOP },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [element, isPaused]);

  return { ref: setElement, isOffScreen: element !== null && isOffScreen };
}
