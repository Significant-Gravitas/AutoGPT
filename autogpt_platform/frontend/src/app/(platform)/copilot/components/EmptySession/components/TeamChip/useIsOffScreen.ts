import { useEffect, useState } from "react";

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
      { threshold: 0.5 },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [element, isPaused]);

  return { ref: setElement, isOffScreen: element !== null && isOffScreen };
}
