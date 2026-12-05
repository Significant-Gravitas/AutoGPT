import { useEffect, useRef } from "react";

/** Calls `onSeen` once, the first time the element is at least partly on
 *  screen while `enabled`: a finished task's result has been shown. */
export function useSeenWhenShown(enabled: boolean, onSeen: () => void) {
  const ref = useRef<HTMLDivElement>(null);
  const done = useRef(false);

  useEffect(() => {
    const element = ref.current;
    if (!enabled || done.current || !element) return;
    function see() {
      if (done.current) return;
      done.current = true;
      onSeen();
    }
    if (typeof IntersectionObserver === "undefined") {
      see();
      return;
    }
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (!entry?.isIntersecting) return;
        observer.disconnect();
        see();
      },
      { threshold: 0.3 },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [enabled, onSeen]);

  return ref;
}
